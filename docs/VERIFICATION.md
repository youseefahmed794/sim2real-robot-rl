# Sim-to-Real RL Verification Guide

## 1. Completed Corrections and Evidence Index

| Correction | Validation Record | Dedicated Regression Tests |
|---|---|---|
| PPO PyTorch optimizer repair | [docs/PPO_REPAIR.md](PPO_REPAIR.md) | `test/test_ppo_behavior.py`, `test/test_buffer.py` |
| Effective contact friction | [docs/CONTACT_FRICTION_VALIDATION.md](CONTACT_FRICTION_VALIDATION.md) | `test/test_evaluation_contact_friction.py` |
| Control-step action latency | [docs/ACTION_LATENCY_VALIDATION.md](ACTION_LATENCY_VALIDATION.md) | `test/test_evaluation_action_latency.py` |
| Forward-velocity RMSE metrics | [docs/VELOCITY_METRICS_VALIDATION.md](VELOCITY_METRICS_VALIDATION.md) | `test/test_evaluation_velocity_metrics.py` |

## 2. Reproduction Commands

From the repository root, matching the `PPO repair verification` CI workflow:

```bash
PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''   python -m pytest -c /dev/null --noconftest -o addopts= -p no:cacheprovider --color=no -ra test

PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''   python scripts/prove_ppo_learning.py --output /tmp/ppo-learning-gate
```

## 3. Recorded Verification

- **Recorded 2026-12-09:** 77 passed, 0 failed, 0 skipped in 28.39 s (`torch 2.14.1+cpu`, `mujoco 3.17.0`); learning gate held-out MSE `0.123564` -> `0.0000976805` (`mse_reduction=0.999209`, `passed=true`).

## 4. Scope and Non-Claims

- Not established: learned quadruped locomotion, domain-randomization robustness, or physical hardware transfer.
- The historical PPO/DR tables in [README.md](../README.md) come from the non-updating NumPy backend and remain withdrawn.
