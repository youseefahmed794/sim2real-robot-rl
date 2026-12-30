# Sim-to-Real RL Verification Guide

## 1. Completed Corrections and Evidence Index

| Milestone / Correction | Validation Record | Dedicated Regression Tests |
|---|---|---|
| PPO PyTorch optimizer repair | [docs/PPO_REPAIR.md](PPO_REPAIR.md) | `test/test_ppo_behavior.py`, `test/test_buffer.py` |
| Effective contact friction (`set_friction`) | [docs/CONTACT_FRICTION_VALIDATION.md](CONTACT_FRICTION_VALIDATION.md) | `test/test_evaluation_contact_friction.py` |
| Discrete control-step action latency | [docs/ACTION_LATENCY_VALIDATION.md](ACTION_LATENCY_VALIDATION.md) | `test/test_evaluation_action_latency.py` |
| Schema-2 forward-velocity RMSE & frame separation | [docs/VELOCITY_METRICS_VALIDATION.md](VELOCITY_METRICS_VALIDATION.md) | `test/test_evaluation_velocity_metrics.py` |
| Time-limit return bootstrapping (`RolloutBuffer` & `vector_gae`) | [docs/TRACKING_LATENCY_DR_EVALUATION.md](TRACKING_LATENCY_DR_EVALUATION.md) | `test/test_trainer_time_limits.py`, `test/test_vector_gae.py`, `test/test_vector_mujoco_integration.py` |
| Training Domain Randomization 4-axis parity | [docs/TRACKING_LATENCY_DR_EVALUATION.md](TRACKING_LATENCY_DR_EVALUATION.md) | `test/test_training_dr_parity.py` |
| Onboard `TrackingTrotController` & seeded 3-axis benchmark | [docs/TRACKING_LATENCY_DR_EVALUATION.md](TRACKING_LATENCY_DR_EVALUATION.md), [docs/evaluation/tracking_latency_dr_benchmark.json](evaluation/tracking_latency_dr_benchmark.json) | `test/test_tracking_trot.py`, `test/test_evaluate_tracking_latency_dr.py` |

## 2. Reproduction Commands

From the repository root, matching the `PPO repair verification` CI workflow:

```bash
PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python -m pytest -c /dev/null --noconftest -o addopts= -p no:cacheprovider --color=no -ra test

PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python scripts/prove_ppo_learning.py --output /tmp/ppo-learning-gate
```

For an optional full seeded 3-axis tracking, latency (`0–40 ms`), and held-out domain-randomization benchmark (`50,000` steps/seed for each of the nominal and DR policies across seeds `42, 43, 44`), use fresh output paths outside the repository. This is a separate, compute-intensive run; it is not required for the bounded CI verification above.

```bash
REPLAY_DIR="$(mktemp -d)"
PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python scripts/evaluate_tracking_latency_dr.py \
    --json-out "$REPLAY_DIR/tracking_latency_dr_benchmark.json" \
    --md-out "$REPLAY_DIR/TRACKING_LATENCY_DR_EVALUATION.md"
printf 'Replay output: %s\n' "$REPLAY_DIR"
```

The benchmark CLI defaults its JSON and Markdown output paths to the tracked `docs/` evidence files. The optional `--update-ablation` flag also overwrites the tracked ablation results and report. The replay command above deliberately uses neither of those defaults and leaves the original archives intact. Compare the new outputs against the archived record before any separate review. Exact equality is not guaranteed across dependency versions, platforms, or scheduling; record the actual versions and commit for each replay.

## 3. Recorded Verification

- **Unit & Integration Test Suite (`2026-12-13`):** **114 passed, 0 failed, 0 skipped** (`python 3.12.3`, `torch 2.14.1+cpu`, `mujoco 3.17.0`, `numpy 2.5.4`), plus clean pure-algorithm package import when `mujoco` is absent.
- **Contextual-Bandit Learning Gate:** Held-out MSE `0.123564` -> `0.0000976805` (`mse_reduction = 0.999209`, `optimizer_steps = 1116`, `identical_checkpoint_reload = true`, `passed = true`).
- **Seeded 3-Axis MuJoCo Evaluation (`docs/TRACKING_LATENCY_DR_EVALUATION.md`):**
  - `TrackingTrotController` (onboard gyro + projected gravity + stride phase-lead, zero ground truth): `100.0%` survival across `0.00–0.60 m/s` and mid-run stop (`0.50 m/s` body RMSE `0.079 m/s`, MAE `0.049 m/s`, lateral drift `0.009 m` vs `Legacy Trot` `2.624 m`), monotonic `0–40 ms` latency scaling (`RMSE 0.148 -> 0.164 m/s`), and `300/300` (`100.0%`) survival across all 6 held-out DR suites.
  - Repaired `PPO Nominal` & `PPO + DR` (`50,000` steps/seed, `2,456–2,935` Adam steps/seed): verified parameter updates and return growth to `+150.8..+509.0`, converging at this bounded CPU budget to a conservative upright standing optimum (`0.0%` fall rate across all suites; `PPO + DR` achieves `0.004 m/s` standing MAE and `-0.02 m` drift under `40 ms` delay, but `0.0%` forward-distance survival on `vx >= 0.30 m/s`).

## 4. Scope and Non-Claims

- **Simulation-only evidence:** All evaluations run in native MuJoCo `3.17.0`; zero-shot physical hardware transfer is not claimed.
- **From-scratch RL compute boundary:** Bounded `50,000`-step/seed from-scratch PPO does not learn agile forward trotting; competitive RL locomotion requires multi-million-step parallel rollouts or residual policies layered over `TrackingTrotController`.
