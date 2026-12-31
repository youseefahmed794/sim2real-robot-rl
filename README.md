# 🦿 Sim-to-Real RL for Dynamic Quadruped Locomotion (PPO + Domain Randomization)

> [!IMPORTANT]
> The historical NumPy PPO path calculated losses without updating weights; learning and DR conclusions from those early runs remain withdrawn.
> Earlier benchmark tables are [retained in Git history](https://github.com/youseefahmed794/sim2real-robot-rl/blob/6fd44200c5bda735324ea583be87fadc13d5878f/README.md) for provenance only, not as validated learning or generalization claims. The recorded December demo uses the classical tracking trot, not a learned policy. The repaired bounded PPO experiments remained at an upright-standing local optimum; learned forward locomotion remains unvalidated.
> The integrated repair stack passed **122 automated tests** (114 existing + 8 vector GAE input-contract tests) and a bounded contextual-bandit learning gate in [combined candidate CI on 2026-12-31](https://github.com/youseefahmed794/sim2real-robot-rl/actions/runs/52957809073) and again in [separate merged-main CI](https://github.com/youseefahmed794/sim2real-robot-rl/actions/runs/52985448456) at commit `40fd8cee7380eabe6dff5924147fc37839fcc2d9`. The separately archived seeded 3-axis evaluation covers **velocity/heading tracking, `0–40 ms` discrete action latency, and six evaluation suites (nominal plus five held-out perturbations)** ([docs/TRACKING_LATENCY_DR_EVALUATION.md](docs/TRACKING_LATENCY_DR_EVALUATION.md)). It was not replayed by that CI run. Archived benchmark measurements are simulation-only (`mujoco 3.17.0`); physical hardware transfer is unvalidated. See [PPO repair](docs/PPO_REPAIR.md) and [verification guide](docs/VERIFICATION.md).


[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Development Status](https://img.shields.io/badge/Status-Research%20prototype-blue)](docs/ROADMAP.md)
[![PPO repair CI](https://github.com/youseefahmed794/sim2real-robot-rl/actions/workflows/ppo.yml/badge.svg)](https://github.com/youseefahmed794/sim2real-robot-rl/actions/workflows/ppo.yml)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%203.17-blue)](https://mujoco.org)

A research prototype for quadruped locomotion simulation, analytical gait baselines, and PPO algorithm development. The current repair validates differentiable PPO updates on a controlled task and separately archives a MuJoCo evaluation of `TrackingTrotController`, discrete action latency, and five held-out perturbations plus the nominal reference. ROS 2 deployment and physical Sim-to-Real transfer remain planned work.

Developed by **[Youseef Abdel Tawwab](https://github.com/youseefahmed794)** as part of the [Robotics & Embodied AI Graduate Portfolio Roadmap](https://github.com/youseefahmed794).

---

## 📑 Table of Contents

- [Motivation & Core Insights](#-motivation--core-insights)
- [System Architecture](#-system-architecture)
- [Progressive 7-Day Roadmap](#-progressive-7-day-roadmap)
- [Theoretical & Mathematical Formulation](#-theoretical--mathematical-formulation)
- [Seeded Sim-to-Sim Benchmark: Tracking, Latency & Domain Randomization](#-seeded-sim-to-sim-benchmark-tracking-latency--domain-randomization)
- [Quickstart & Reproduction](#-quickstart--reproduction)
- [Robot Kinematic & Dynamic Specification](#-robot-kinematic--dynamic-specification)
- [License & Contact](#-license--contact)

---

## 🌟 Motivation & Core Insights

Deploying reinforcement learning policies trained in simulation directly to physical quadruped robots (*Sim-to-Real Transfer*) presents severe challenges:
1. **Unmodeled Actuator Dynamics**: High-speed brushless DC motors exhibit non-linear friction, thermal derating, and rotor inertia discrepancies.
2. **Contact Non-Smoothness**: Ground reaction forces and terrain coefficient of restitution vary unpredictably.
3. **Sensor Latency & Noise**: Microcontroller SPI/CAN communication loops introduce 10–30 ms of stochastic delay.

This project addresses these fundamental gaps through:
- **Dynamics Randomization**: Link mass ($\pm 15\%$), bilateral ground friction (`set_friction`, $\mu \in [0.4, 1.0]$ during training), observation/action delay, and periodic push disturbances.
- **Discrete Control-Step Latency Evaluation**: Testing controllers across `0–40 ms` (`0–5` control steps) of action delay.
- **Comparative Baseline**: Analytical inverse-kinematics trot baselines (`AnalyticalTrotController` and onboard-gyro `TrackingTrotController`); no convex MPC baseline is claimed.

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph Sim["MuJoCo 3.17 Simulation Environment"]
        PHYS["Rigid-Body Dynamics + Contact Solver"]
        DR["Bilateral Contact Friction & Mass DR"]
        LAT["Discrete Action Latency Queue (0–40 ms)"]
        DR --> PHYS
    end

    subgraph Controllers["Controllers Under Evaluation"]
        TROT["TrackingTrotController (Onboard Gyro/Gravity)"]
        subgraph RL["PyTorch PPO + Vector GAE"]
            ACTOR["Actor Network: pi_theta(a | s)"]
            CRITIC["Critic Network: V_phi(s)"]
            PPO["PPO-Clip Loss + Time-Limit Bootstrap"]
            PPO --> ACTOR
            PPO --> CRITIC
        end
    end

    subgraph Eval["Evaluation & Verification"]
        SUITE["Nominal + 5 Held-Out Perturbations + Latency Sweep"]
        VIEW["Optional Live Viewer (scripts/live_baseline.py)"]
    end

    PHYS -->|"48-D Obs / IMU"| ACTOR
    PHYS -->|"Gyro & Gravity"| TROT
    ACTOR -->|"12 Joint Targets -> PD"| LAT
    TROT -->|"12 Joint Targets -> PD"| LAT
    LAT --> PHYS
    PHYS --> SUITE
    PHYS -.-> VIEW
```

---


## 📅 Progressive 7-Day Roadmap

Development is structured into daily verified milestones:

| Day | Focus Area | Status | Deliverables |
|---|---|---|---|
| **Day 1** | **Robot Modeling & Kinematics** | 🚀 **Completed** | 12-DOF URDF + MJCF models, $SO(3)$ spatial math, unit tests |
| **Day 2** | **Gymnasium Locomotion Env** | 🚀 **Completed** | 48-dim state, 12-dim action, multi-reward decomposition, terrain generator |
| **Day 3** | **PPO Policy & Rollout Buffer** | 🚀 **Completed** | Actor-Critic networks, vectorized GAE buffer, clipped surrogate loss |
| **Day 4** | **Native MuJoCo Physics & Domain Randomization** | 🚀 **Completed** | Official `mujoco` 3.17 engine, standing equilibrium, mass/friction randomization, latency queue |
| **Day 5** | **Tracking Trot & Seeded 3-Axis Evaluation** | ✅ **Archived MuJoCo study** | Onboard `TrackingTrotController`, `0–40 ms` latency sweep, nominal + five perturbation suites ([report](docs/TRACKING_LATENCY_DR_EVALUATION.md)) |
| **Day 6** | **Algorithm & Protocol Verification** | ✅ **122 tests (bounded CI)** | PyTorch PPO repair, time-limit bootstrap, vector GAE input contract, 4-axis DR parity, contextual-bandit gate ([guide](docs/VERIFICATION.md)) |
| **Day 7** | **ROS 2 Real-Time Inference** | ⏳ Planned | ROS 2 Jazzy node, real-time loop, TorchScript/ONNX export |

See [docs/ROADMAP.md](docs/ROADMAP.md) for detailed architectural specifications.

---

## 🔬 Theoretical & Mathematical Formulation

### 1. Markov Decision Process (MDP) for Legged Locomotion

We formulate locomotion as an infinite-horizon discounted Markov Decision Process $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:
- **Observation Space $\boldsymbol{s}_t \in \mathbb{R}^{48}$**:
  $$\boldsymbol{s}_t = \left[ \boldsymbol{\omega}_b, \boldsymbol{g}_b, \boldsymbol{v}_{\text{cmd}}, (\boldsymbol{q} - \boldsymbol{q}_{\text{nominal}}), \dot{\boldsymbol{q}}, \boldsymbol{a}_{t-1} \right]$$
  where $\boldsymbol{\omega}_b$ is base angular velocity, $\boldsymbol{g}_b = \boldsymbol{R}_b^T \boldsymbol{e}_z$ is projected gravity vector, $\boldsymbol{v}_{\text{cmd}} = [v_{x,\text{cmd}}, v_{y,\text{cmd}}, \omega_{z,\text{cmd}}]^T$ is user velocity command, $\boldsymbol{q} \in \mathbb{R}^{12}$ are joint positions, and $\dot{\boldsymbol{q}} \in \mathbb{R}^{12}$ are joint velocities.

- **Action Space $\boldsymbol{a}_t \in \mathbb{R}^{12}$**: Target joint angles passed to low-level PD controllers:
  $$\boldsymbol{\tau}_t = \boldsymbol{K}_p (\boldsymbol{q}_{\text{nominal}} + k_{\text{scale}} \boldsymbol{a}_t - \boldsymbol{q}) - \boldsymbol{K}_d \dot{\boldsymbol{q}}$$

- **Composite Reward Function $\mathcal{R}_t$**:
  $$\mathcal{R}_t = w_{\text{lin}} r_{\text{lin}} + w_{\text{ang}} r_{\text{ang}} + w_{\text{energy}} r_{\text{energy}} + w_{\text{smooth}} r_{\text{smooth}} + w_{\text{orient}} r_{\text{orient}}$$

---

## 📊 Seeded Sim-to-Sim Benchmark: Tracking, Latency & Domain Randomization

Full provenance, optimizer-step logs, velocity profiles (`0.00–0.60 m/s` + mid-run stop), and `0–40 ms` discrete latency curves are documented in **[docs/TRACKING_LATENCY_DR_EVALUATION.md](docs/TRACKING_LATENCY_DR_EVALUATION.md)** and **[docs/evaluation/tracking_latency_dr_benchmark.json](docs/evaluation/tracking_latency_dr_benchmark.json)**.

> [!IMPORTANT]
> **Sim-to-Sim Verification Only**: These benchmarks evaluate numerical robustness and domain generalization within the native **MuJoCo 3.17.0** rigid-body physics simulator using Schema-2 per-step body-frame velocity RMSE and repaired bilateral `set_friction`. **No physical hardware was used**, and zero-shot physical transfer is not claimed.

All evaluations follow [`configs/dr_train.yaml`](configs/dr_train.yaml) and [`configs/eval_suites.yaml`](configs/eval_suites.yaml), where every held-out stress parameter lies strictly outside training bounds (enforced by `test/test_eval_protocol.py`). Raw metrics are stored in [`results/ablation_raw_metrics.json`](results/ablation_raw_metrics.json).

### Evaluation Setup (`50` Episodes/Suite, Fixed Seeds `1000–1049`, `500` Steps = `4.0 s` @ `0.50 m/s`)
- **Nominal** (In-distribution): $\mu = 0.80$, base mass $6.0\,\text{kg}$, $0\,\text{ms}$ delay, $0\,\text{N}$ push.
- **Low Friction** (Held-out): $\mu = 0.15$ ($< 0.40$ training min).
- **High Friction** (Held-out): $\mu = 1.40$ ($> 1.00$ training max).
- **Heavy Payload** (Held-out): Base mass $+30\%$ ($> +15\%$ training max).
- **High Latency** (Held-out): $40\,\text{ms}$ / $5$-step action delay ($> 10\,\text{ms}$ training max).
- **Strong Push** (Held-out): $30\,\text{N}$ periodic impulse ($> 15\,\text{N}$ training max).

### Archived Domain-Randomization Evaluation (`4.0 s` Suites, Mean ± Std Across Seeds)

The six suites comprise the in-distribution nominal reference and five held-out perturbations. Here `Surv` is **task-progress survival**, not simply absence of a fall: in these fixed forward-command suites it requires no torso/body ground contact and at least 0.5 m forward progress. `Fall` is a separate measure. The PPO policies' `Surv 0%` with `Fall 0%` indicates that upright standing did not satisfy the progress criterion, not universal falls. The table remains the archived benchmark; the latest bounded CI did not rerun it.

| Suite | Legacy Trot (`1.5 Hz`) | Tracking Trot (Onboard Gyro) | PPO Nominal (`3 seeds`, `50k` steps) | PPO + DR (`3 seeds`, `50k` steps) |
|---|---|---|---|---|
| **nominal** | Surv `100%` \| `+0.95 m` \| RMSE `0.319` | **Surv `100%` \| `+1.86 m` \| RMSE `0.148`** | Surv `0%` (Fall `0%`) \| `+0.05±0.07 m` \| RMSE `0.611±0.158` | Surv `0%` (Fall `0%`) \| `-0.02±0.02 m` \| RMSE `0.509±0.006` |
| **low_friction** ($\mu=0.15$) | Surv `100%` \| `+0.91 m` \| RMSE `0.305` | **Surv `100%` \| `+1.75 m` \| RMSE `0.162`** | Surv `0%` (Fall `0%`) \| `+0.01±0.02 m` \| RMSE `0.614±0.161` | Surv `0%` (Fall `0%`) \| `+0.00±0.02 m` \| RMSE `0.501±0.005` |
| **high_friction** ($\mu=1.40$) | Surv `60%` \| `+0.58 m` \| RMSE `0.394` | **Surv `100%` \| `+1.85 m` \| RMSE `0.147`** | Surv `0%` (Fall `0%`) \| `+0.04±0.12 m` \| RMSE `0.593±0.133` | Surv `0%` (Fall `0%`) \| `-0.02±0.03 m` \| RMSE `0.509±0.006` |
| **heavy_payload** ($+30\%$) | Surv `100%` \| `+0.68 m` \| RMSE `0.353` | **Surv `100%` \| `+1.70 m` \| RMSE `0.153`** | Surv `0%` (Fall `0%`) \| `+0.05±0.08 m` \| RMSE `0.605±0.147` | Surv `0%` (Fall `0%`) \| `-0.02±0.02 m` \| RMSE `0.509±0.006` |
| **high_latency** ($40\,\text{ms}$) | Surv `100%` \| `+0.99 m` \| RMSE `0.324` | **Surv `100%` \| `+1.82 m` \| RMSE `0.164`** | Surv `0%` (Fall `0%`) \| `-0.18±0.37 m` \| RMSE `0.622±0.173` | Surv `0%` (Fall `0%`) \| `-0.02±0.01 m` \| RMSE `0.507±0.003` |
| **strong_push** ($30\,\text{N}$) | Surv `100%` \| `+0.96 m` \| RMSE `0.314` | **Surv `100%` \| `+1.85 m` \| RMSE `0.151`** | Surv `0%` (Fall `0%`) \| `+0.05±0.07 m` \| RMSE `0.612±0.159` | Surv `0%` (Fall `0%`) \| `-0.02±0.02 m` \| RMSE `0.509±0.006` |

### Key Technical Findings & Honest Limitations
1. **Onboard Tracking Trot Calibration (`20 s` Rollouts)**: Adding `0.125`-cycle stride phase-lead and onboard gyro/gravity heading integration (`TrackingTrotController`) reduces `0.50 m/s` body-velocity RMSE from `0.320` to `0.079 m/s` (MAE `0.250 -> 0.049 m/s`) and lateral drift from `2.624 m` to `0.009 m` (`+10.07 m` travel, `0` falls), while increasing high-friction task-progress survival from `60%` to `100%` in the archived suite and settling to `0.0001 m/s` on a mid-run stop command.
2. **Action-Latency Sensitivity (`0–40 ms`)**: Across `0, 8, 16, 24, 32, 40 ms` (`0..5` discrete control steps), `TrackingTrotController` maintains `100%` survival with smooth RMSE growth (`0.148 -> 0.164 m/s`).
3. **Bounded `50k`-Step From-Scratch PPO Diagnosis**: All 6 PPO seeds execute `2,456–2,935` verified Adam updates (returns climbing to `+150.8..+509.0`). At `50,000` transitions/seed from random initialization, 12-DoF from-scratch PPO converges to a **conservative upright standing local optimum** (`0.0%` fall rate across every suite, `< 0.50 m` displacement). In these bounded archived runs, `PPO + DR` showed lower standing error (`0.004 m/s` standing MAE, `5.40°` peak yaw) and less `40 ms` delay drift (`-0.02±0.01 m` vs `-0.18±0.37 m`). These are descriptive simulation observations, not a statistical or hardware transfer claim. Larger training budgets or residual RL are possible follow-up experiments; their necessity, sufficiency and resulting locomotion performance are unverified.
4. **Hardware Gap**: Real hardware introduces gear backlash, thermal derating, IMU bias drift, and voltage sag not modeled here.

---

## 🚀 Quickstart & Reproduction

```bash
pip install -r requirements.txt
pytest -v test/
REPLAY_DIR="$(mktemp -d)"
python3 scripts/prove_ppo_learning.py --output "$REPLAY_DIR/learning-gate"
printf 'Verification evidence directory: %s\n' "$REPLAY_DIR"
```

This is the bounded verification path, not the full six-seed training benchmark. For an optional, compute-intensive reproducibility run that preserves the tracked evidence, follow [the full benchmark instructions](docs/VERIFICATION.md#2-reproduction-commands). Do not pass `--update-ablation` or omit the explicit output paths unless intentionally regenerating the tracked archival files for a separately reviewed result. The historical report contains a reproduction command without those paths; treat it as a preserved record rather than running it directly. Use the current verification guide's non-destructive command instead.

Optional interactive live viewer for the classical `TrackingTrotController` baseline (requires a display): `scripts/live_baseline.py` (archived demo release: [`demo-cloud-simulation-2026-12`](https://github.com/youseefahmed794/sim2real-robot-rl/releases/tag/demo-cloud-simulation-2026-12)).

Note: the archived PPO rollout video `results/videos/ppo_nominal_standing_rollout.mp4` (formerly `ppo_nominal_walk.mp4`) shows the conservative upright standing outcome rather than forward locomotion.

---

## 🤖 Robot Kinematic & Dynamic Specification

- **Total Mass**: $12.5\,\text{kg}$ (Body: $6.0\,\text{kg}$, Legs: $4 \times 1.625\,\text{kg}$)
- **Degrees of Freedom**: 12 (3 actuated revolute joints per leg: Abduction/Adduction Hip, Hip Pitch, Knee Pitch)
- **Torque Limit**: $\pm 35.5\,\text{N}\cdot\text{m}$ per joint
- **Maximum Velocity**: $21.0\,\text{rad/s}$
- **Nominal Standing Height**: $0.28\,\text{m}$

---

## 📄 License & Contact

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

**Author**: Youseef Abdel Tawwab  
**Email**: [youseefahmed794@gmail.com](mailto:youseefahmed794@gmail.com)  
**GitHub**: [@youseefahmed794](https://github.com/youseefahmed794)
