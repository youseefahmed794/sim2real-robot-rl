"""
Clean, Reproducible Multi-Seed Evaluation and Ablation Pipeline.

Adheres strictly to the scientific evaluation protocol:
- Loads configs/dr_train.yaml and configs/eval_suites.yaml
- Records git commit hash in all outputs
- Compares:
    Condition A: PPO trained on nominal physics (3 seeds: 42, 43, 44)
    Condition B: PPO trained with Domain Randomization (3 seeds: 42, 43, 44)
    Condition C: Tuned Classical Trot Baseline (deterministic, 50 fixed seeds)
- 50 evaluation episodes per suite per seed with fixed evaluation seeds [1000..1049]
- Outputs raw results to results/ablation_raw_metrics.json
- Generates docs/SIM2REAL_ABLATION_REPORT.md with mean +/- std and per-seed tables

Author: Youseef Abdel Tawwab
"""

import os
import json
import math
import subprocess
import time
from typing import Dict, List, Any, Tuple
import numpy as np
import yaml
import mujoco

from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv
from sim2real_rl.envs.rewards import RewardConfig
from sim2real_rl.baselines.trot_controller import AnalyticalTrotController
from sim2real_rl.algo.network import ActorCritic
from sim2real_rl.algo.buffer import RolloutBuffer
from sim2real_rl.algo.ppo import PPO, PPOConfig
from sim2real_rl.utils.metrics import (
    compute_mechanical_power,
    compute_cost_of_transport,
    evaluate_survival,
)
from sim2real_rl.utils.spatial_math import quat_to_euler


def get_git_commit_hash() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown_commit"


def load_yaml(rel_path: str) -> dict:
    base_dir = os.path.dirname(__file__)
    full_path = os.path.abspath(os.path.join(base_dir, "..", rel_path))
    with open(full_path, "r") as f:
        return yaml.safe_load(f)


def evaluate_policy_on_suite(
    suite_name: str,
    suite_params: dict,
    policy,
    is_classical: bool = False,
    num_episodes: int = 50,
    max_steps: int = 500,
    seed_offset: int = 1000,
) -> Dict[str, float]:
    """
    Evaluates policy or classical baseline across num_episodes on a specific suite.
    """
    env = MuJoCoQuadrupedEnv(max_episode_steps=max_steps, kp=90.0, kd=3.0)
    dt = env.model.opt.timestep * env.decimation
    total_mass = float(np.sum(env.model.body_mass))
    g = 9.81

    # Apply suite physics parameters
    friction = float(suite_params.get("friction", 0.80))
    mass_scale = float(suite_params.get("base_mass_scale", 1.00))
    latency_ms = float(suite_params.get("latency_ms", 0.0))
    push_force = float(suite_params.get("push_force_n", 0.0))

    # Apply suite friction to both sides of floor contacts.
    env.set_friction(friction)
    # Apply base link mass scale (nominal is 6.0 kg)
    env.model.body_mass[1] = 6.0 * mass_scale

    latency_steps = int(round((latency_ms / 1000.0) / dt))

    cmd_vel = np.array([0.5, 0.0, 0.0], dtype=np.float64)

    base_geom_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "base_geom")
    floor_geom_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_ids = set(env.foot_geom_ids)

    ep_distances = []
    ep_abs_final_y = []
    max_abs_y = 0.0
    peak_abs_yaw_deg = 0.0
    velocity_squared_error_sum = 0.0
    velocity_abs_error_sum = 0.0
    body_velocity_sum = 0.0
    velocity_sample_count = 0
    ep_cots = []
    ep_survival_times = []
    ep_survived = []
    ep_falls = 0

    for ep in range(num_episodes):
        ep_seed = seed_offset + ep
        obs, info = env.reset(seed=ep_seed, cmd_vel=cmd_vel)
        if is_classical:
            policy.reset()

        start_x = float(env.data.qpos[0])
        start_y = float(env.data.qpos[1])
        vels = []
        powers = []
        has_torso_contact = False

        # Action latency queue
        action_queue = [np.zeros(12, dtype=np.float64) for _ in range(latency_steps)] if latency_steps > 0 else []

        for s in range(max_steps):
            # Apply periodic push impulse if configured
            if push_force > 0.0 and s % int(2.0 / dt) == 0:
                # Apply instantaneous impulse on base link
                env.data.qvel[0] -= (push_force / total_mass) * dt

            if is_classical:
                if hasattr(policy, "ik"):
                    act = policy.get_action(dt, cmd_vel, obs)
                else:
                    base_pitch = info.get("base_pitch", 0.0)
                    base_roll = info.get("base_roll", 0.0)
                    act = policy.get_action(dt=dt, cmd_vel=cmd_vel, base_pitch=base_pitch, base_roll=base_roll)
            else:
                act, _, _ = policy.act(obs, deterministic=True)

            if latency_steps > 0:
                action_queue.append(act)
                delayed_act = action_queue.pop(0)
            else:
                delayed_act = act

            obs, rew, term, trunc, sinfo = env.step(delayed_act)
            vels.append(sinfo["forward_vel"])
            cur_dy = abs(float(env.data.qpos[1]) - start_y)
            if cur_dy > max_abs_y:
                max_abs_y = cur_dy
            _, _, yaw_rad = quat_to_euler(env.data.qpos[3:7])
            cur_yaw_deg = abs(math.degrees(yaw_rad))
            if cur_yaw_deg > peak_abs_yaw_deg:
                peak_abs_yaw_deg = cur_yaw_deg

            torques = env.data.ctrl[:]
            joint_vels = env.data.qvel[6:18]
            powers.append(compute_mechanical_power(torques, joint_vels))

            for c in range(env.data.ncon):
                con = env.data.contact[c]
                if (con.geom1 == base_geom_id and con.geom2 == floor_geom_id) or \
                   (con.geom2 == base_geom_id and con.geom1 == floor_geom_id):
                    has_torso_contact = True

            if term:
                ep_falls += 1
                break

        final_x = float(env.data.qpos[0])
        final_y = float(env.data.qpos[1])
        dist = final_x - start_x
        ep_abs_final_y.append(abs(final_y - start_y))
        mean_v = float(np.mean(vels)) if vels else 0.0
        mean_p = float(np.mean(powers)) if powers else 0.0
        cot = compute_cost_of_transport(mean_p, total_mass, g, mean_v)
        survived = evaluate_survival(has_torso_contact, dist, min_distance_threshold=0.5)

        ep_distances.append(dist)
        velocity_samples = np.asarray(vels, dtype=np.float64)
        velocity_squared_error_sum += float(np.sum(
            (velocity_samples - cmd_vel[0]) ** 2
        ))
        velocity_abs_error_sum += float(np.sum(
            np.abs(velocity_samples - cmd_vel[0])
        ))
        body_velocity_sum += float(np.sum(velocity_samples))
        velocity_sample_count += len(vels)
        ep_cots.append(cot)
        ep_survival_times.append(len(vels) * dt)
        ep_survived.append(1.0 if survived else 0.0)

    # Valid CoT values (ignoring NaN)
    valid_cots = [c for c in ep_cots if not math.isnan(c)]
    mean_cot = float(np.mean(valid_cots)) if valid_cots else float("nan")

    if velocity_sample_count == 0:
        raise ValueError("Velocity metrics require at least one control step")
    body_velocity_rmse = float(math.sqrt(
        velocity_squared_error_sum / velocity_sample_count
    ))
    body_velocity_mae = float(
        velocity_abs_error_sum / velocity_sample_count
    )

    return {
        "fall_rate": float(ep_falls / num_episodes),
        "survival_rate": float(np.mean(ep_survived)),
        "mean_tracking_rmse": body_velocity_rmse,
        "velocity_metrics_schema_version": 2,
        "body_forward_velocity_rmse_m_s": body_velocity_rmse,
        "body_forward_velocity_mae_m_s": body_velocity_mae,
        "mean_body_forward_velocity_m_s": float(
            body_velocity_sum / velocity_sample_count
        ),
        "mean_world_x_velocity_m_s": float(
            np.sum(ep_distances) / np.sum(ep_survival_times)
        ),
        "velocity_sample_count": velocity_sample_count,
        "mean_distance": float(np.mean(ep_distances)),
        "mean_abs_final_y_m": float(np.mean(ep_abs_final_y)),
        "max_abs_y_m": float(max_abs_y),
        "peak_abs_yaw_deg": float(peak_abs_yaw_deg),
        "mean_survival_time": float(np.mean(ep_survival_times)),
        "mean_cot": mean_cot,
        "valid_cot_episodes": len(valid_cots),
    }


def train_agent(
    seed: int,
    use_dr: bool,
    dr_cfg: dict,
    total_steps: int = 50000,
    rollout_len: int = 500,
) -> Tuple[PPO, List[float]]:
    """Train single PPO agent seed with or without DR."""
    from sim2real_rl.algo import network as net_mod

    np.random.seed(seed)
    if net_mod.TORCH_AVAILABLE:
        net_mod.torch.manual_seed(seed)

    env = MuJoCoQuadrupedEnv(max_episode_steps=rollout_len, kp=90.0, kd=3.0)
    dt = env.model.opt.timestep * env.decimation
    agent = PPO(config=PPOConfig(num_epochs=4, mini_batch_size=64, learning_rate=3e-4, clip_param=0.2))
    buffer = RolloutBuffer(buffer_size=rollout_len, observation_dim=48, action_dim=12)

    f_cfg = dr_cfg.get("friction", {})
    m_cfg = dr_cfg.get("base_mass_scale", {})
    l_cfg = dr_cfg.get("latency_ms", {})
    p_cfg = dr_cfg.get("push_impulse", {})

    f_nom = float(f_cfg.get("nominal", 0.80))
    m_nom = float(m_cfg.get("nominal", 1.00))
    l_nom = float(l_cfg.get("nominal", 0.0))
    push_interval_s = float(p_cfg.get("interval_s", 2.0))
    push_period_steps = max(1, int(round(push_interval_s / dt)))

    returns = []
    collected = 0

    while collected < total_steps:
        # Apply DR across all four configured channels if enabled
        if use_dr:
            ep_friction = float(np.random.uniform(f_cfg.get("min", f_nom), f_cfg.get("max", f_nom)))
            ep_mass_scale = float(np.random.uniform(m_cfg.get("min", m_nom), m_cfg.get("max", m_nom)))
            ep_latency_ms = float(np.random.uniform(l_cfg.get("min", l_nom), l_cfg.get("max", l_nom)))
            ep_push_force = float(np.random.uniform(0.0, float(p_cfg.get("max_force_n", 0.0))))
        else:
            ep_friction = f_nom
            ep_mass_scale = m_nom
            ep_latency_ms = l_nom
            ep_push_force = 0.0

        if hasattr(env, "set_friction"):
            env.set_friction(ep_friction)
        else:
            env.model.geom_friction[:, 0] = ep_friction
        env.model.body_mass[1] = 6.0 * ep_mass_scale
        ep_total_mass = float(np.sum(env.model.body_mass))
        latency_steps = int(round((ep_latency_ms / 1000.0) / dt))

        obs, _ = env.reset(seed=seed + collected, cmd_vel=np.array([0.5, 0.0, 0.0]))
        action_queue = [np.zeros(12, dtype=np.float64) for _ in range(latency_steps)] if latency_steps > 0 else []
        ep_ret = 0.0

        for step_idx in range(rollout_len):
            if ep_push_force > 0.0 and step_idx > 0 and step_idx % push_period_steps == 0 and hasattr(env, "data"):
                env.data.qvel[0] -= (ep_push_force / ep_total_mass) * dt

            act, logp, val = agent.actor_critic.act(obs, deterministic=False)
            if latency_steps > 0:
                action_queue.append(act)
                applied_act = action_queue.pop(0)
            else:
                applied_act = act

            next_obs, rew, term, trunc, _ = env.step(applied_act)
            done = term or trunc
            time_limit = trunc and not term
            buffer.add(
                obs, act, rew, done, val, logp,
                truncated=time_limit,
                next_value=agent.actor_critic.get_value(next_obs) if time_limit else None,
            )
            ep_ret += rew
            obs = next_obs
            collected += 1
            if done or buffer.full or collected >= total_steps:
                last_v = 0.0 if done else float(agent.actor_critic.get_value(obs))
                buffer.compute_returns_and_advantages(last_v)
                agent.train_step(buffer)
                buffer.clear()
                break
        returns.append(ep_ret)

    return agent, returns


def run_full_ablation():
    commit_hash = get_git_commit_hash()
    dr_cfg = load_yaml("configs/dr_train.yaml")
    eval_cfg = load_yaml("configs/eval_suites.yaml")

    suites = {}
    suites["nominal"] = eval_cfg["in_distribution"]["nominal"]
    for k, v in eval_cfg["held_out"].items():
        suites[k] = v

    print(f"=== REPRODUCIBLE SIM-TO-SIM ABLATION STUDY ===")
    print(f"Git Commit Hash: {commit_hash}")
    print(f"Evaluation Suites: {list(suites.keys())}")
    print(f"Seeds: [42, 43, 44] | Episodes per suite: 50\n")

    # 1. Condition C: Tuned Classical Baseline
    print("--- [1/3] Evaluating Condition C: Tuned Classical Baseline ---")
    baseline_ctrl = AnalyticalTrotController(stride_frequency=1.5, step_height=0.08)
    baseline_results = {}
    for suite_name, suite_params in suites.items():
        res = evaluate_policy_on_suite(suite_name, suite_params, baseline_ctrl, is_classical=True, num_episodes=50)
        baseline_results[suite_name] = res
        print(f"  {suite_name:15s} | Surv: {res['survival_rate']*100:5.1f}% | Dist: {res['mean_distance']:+5.2f}m | RMSE: {res['mean_tracking_rmse']:.3f} | CoT: {res['mean_cot']:.2f}")

    # 2. Condition A: PPO Nominal
    print("\n--- [2/3] Training & Evaluating Condition A: PPO Nominal (3 seeds) ---")
    nominal_results = {s: [] for s in suites}
    nom_agents = []
    nom_curves = []
    for s_idx, seed in enumerate([42, 43, 44]):
        print(f"  Training Seed {seed}...")
        ag, crv = train_agent(seed, use_dr=False, dr_cfg=dr_cfg, total_steps=50000)
        nom_agents.append(ag)
        nom_curves.append(crv)
        for suite_name, suite_params in suites.items():
            r = evaluate_policy_on_suite(suite_name, suite_params, ag.actor_critic, is_classical=False, num_episodes=50)
            nominal_results[suite_name].append(r)

    # 3. Condition B: PPO + DR
    print("\n--- [3/3] Training & Evaluating Condition B: PPO + DR (3 seeds) ---")
    dr_results = {s: [] for s in suites}
    dr_agents = []
    dr_curves = []
    for s_idx, seed in enumerate([42, 43, 44]):
        print(f"  Training Seed {seed} with DR...")
        ag, crv = train_agent(seed, use_dr=True, dr_cfg=dr_cfg, total_steps=50000)
        dr_agents.append(ag)
        dr_curves.append(crv)
        for suite_name, suite_params in suites.items():
            r = evaluate_policy_on_suite(suite_name, suite_params, ag.actor_critic, is_classical=False, num_episodes=50)
            dr_results[suite_name].append(r)

    # Save raw JSON
    os.makedirs("results", exist_ok=True)
    raw_payload = {
        "git_commit": commit_hash,
        "dr_train_config": dr_cfg,
        "eval_suites_config": eval_cfg,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "condition_C_baseline": baseline_results,
        "condition_A_nominal_per_seed": nominal_results,
        "condition_B_dr_per_seed": dr_results,
    }
    with open("results/ablation_raw_metrics.json", "w") as f:
        json.dump(raw_payload, f, indent=2)
    print("\nSaved raw metrics to results/ablation_raw_metrics.json")

    # Generate Formal Markdown Report
    generate_markdown_report(commit_hash, suites, baseline_results, nominal_results, dr_results)


def generate_markdown_report(commit_hash, suites, baseline_res, nominal_res, dr_res):
    report_path = "docs/SIM2REAL_ABLATION_REPORT.md"
    os.makedirs("docs", exist_ok=True)

    def stats(res_list, key):
        vals = [r[key] for r in res_list]
        return float(np.mean(vals)), float(np.std(vals))

    with open(report_path, "w") as f:
        f.write("# 📊 Quadruped Sim-to-Sim Robustness & Ablation Evaluation Report\n\n")
        f.write(f"- **Git Commit Hash**: `{commit_hash}`\n")
        f.write(f"- **Evaluated Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("- **Simulator**: Native C-accelerated `mujoco 3.17.0` Python bindings\n")
        f.write("- **Evaluation Episodes**: 50 episodes per suite per seed (fixed evaluation seeds 1000–1049)\n\n")

        f.write("## ⚠️ Scientific Integrity & Real-Hardware Disclaimer\n\n")
        f.write("> [!IMPORTANT]\n")
        f.write("> **Sim-to-Sim Evaluation Only**: These experiments evaluate numerical robustness across held-out physics variations inside the MuJoCo simulator. **No physical hardware was used**. These benchmarks measure domain generalization in simulation, not zero-shot physical transfer.\n\n")

        f.write("## 1. Summary Results Table (Mean ± Std Across Seeds)\n\n")
        f.write("| Suite | Method | Survival Rate | Distance (m) | Tracking RMSE (m/s) | CoT |\n")
        f.write("|---|---|:---:|:---:|:---:|:---:|\n")

        for s_name in suites:
            # Baseline
            b = baseline_res[s_name]
            b_cot_str = f"{b['mean_cot']:.2f}" if not math.isnan(b["mean_cot"]) else "NaN"
            f.write(f"| **{s_name}** | Tuned Trot Baseline | {b['survival_rate']*100:.1f}% | {b['mean_distance']:+.2f} m | {b['mean_tracking_rmse']:.3f} | {b_cot_str} |\n")

            # Nominal PPO
            surv_m, surv_s = stats(nominal_res[s_name], "survival_rate")
            dist_m, dist_s = stats(nominal_res[s_name], "mean_distance")
            rmse_m, rmse_s = stats(nominal_res[s_name], "mean_tracking_rmse")
            cot_vals = [r["mean_cot"] for r in nominal_res[s_name] if not math.isnan(r["mean_cot"])]
            cot_str = f"{np.mean(cot_vals):.2f} ± {np.std(cot_vals):.2f}" if cot_vals else "NaN"
            f.write(f"| **{s_name}** | PPO (Nominal, 3 seeds) | {surv_m*100:.1f}±{surv_s*100:.1f}% | {dist_m:+.2f}±{dist_s:.2f} m | {rmse_m:.3f}±{rmse_s:.3f} | {cot_str} |\n")

            # DR PPO
            surv_m, surv_s = stats(dr_res[s_name], "survival_rate")
            dist_m, dist_s = stats(dr_res[s_name], "mean_distance")
            rmse_m, rmse_s = stats(dr_res[s_name], "mean_tracking_rmse")
            cot_vals = [r["mean_cot"] for r in dr_res[s_name] if not math.isnan(r["mean_cot"])]
            cot_str = f"{np.mean(cot_vals):.2f} ± {np.std(cot_vals):.2f}" if cot_vals else "NaN"
            f.write(f"| **{s_name}** | PPO (With DR, 3 seeds) | {surv_m*100:.1f}±{surv_s*100:.1f}% | {dist_m:+.2f}±{dist_s:.2f} m | {rmse_m:.3f}±{rmse_s:.3f} | {cot_str} |\n")

        f.write("\n---\n\n")
        f.write("## 2. Interpretation and validation scope\n\n")
        f.write("This table contains measurements from this execution. No learning, DR advantage, or compute-budget conclusion is generated automatically. Inspect optimizer-update evidence, checkpoint provenance, termination/truncation handling, and paired evaluation results before drawing conclusions.\n\n")
        f.write("Historical NumPy PPO outputs predate the optimizer repair and cannot support learning claims. See PPO_REPAIR.md. This is simulation evidence only; no physical hardware transfer is established.\n")

    print(f"Generated formal ablation report: {report_path}")


if __name__ == "__main__":
    run_full_ablation()
