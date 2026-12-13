# 📊 Quadruped Sim-to-Sim Robustness & Ablation Evaluation Report

- **Git Commit Hash**: `cd28654200b73b48b8a253f7421f4340984b9bcd`
- **Evaluated Date**: 2026-12-13 18:51:50
- **Simulator**: Native C-accelerated `mujoco 3.17.0` Python bindings
- **Evaluation Episodes**: 50 episodes per suite per seed (fixed evaluation seeds 1000–1049)

## ⚠️ Scientific Integrity & Real-Hardware Disclaimer

> [!IMPORTANT]
> **Sim-to-Sim Evaluation Only**: These experiments evaluate numerical robustness across held-out physics variations inside the MuJoCo simulator. **No physical hardware was used**. These benchmarks measure domain generalization in simulation, not zero-shot physical transfer.

## 1. Summary Results Table (Mean ± Std Across Seeds)

| Suite | Method | Survival Rate | Distance (m) | Tracking RMSE (m/s) | CoT |
|---|---|:---:|:---:|:---:|:---:|
| **nominal** | Tuned Trot Baseline | 100.0% | +1.86 m | 0.148 | 0.28 |
| **nominal** | PPO (Nominal, 3 seeds) | 0.0±0.0% | +0.05±0.07 m | 0.611±0.158 | NaN |
| **nominal** | PPO (With DR, 3 seeds) | 0.0±0.0% | -0.02±0.02 m | 0.509±0.006 | NaN |
| **low_friction** | Tuned Trot Baseline | 100.0% | +1.75 m | 0.162 | 0.33 |
| **low_friction** | PPO (Nominal, 3 seeds) | 0.0±0.0% | +0.01±0.02 m | 0.614±0.161 | NaN |
| **low_friction** | PPO (With DR, 3 seeds) | 0.0±0.0% | +0.00±0.02 m | 0.501±0.005 | NaN |
| **high_friction** | Tuned Trot Baseline | 100.0% | +1.85 m | 0.147 | 0.29 |
| **high_friction** | PPO (Nominal, 3 seeds) | 0.0±0.0% | +0.04±0.12 m | 0.593±0.133 | 0.64 ± 0.00 |
| **high_friction** | PPO (With DR, 3 seeds) | 0.0±0.0% | -0.02±0.03 m | 0.509±0.006 | NaN |
| **heavy_payload** | Tuned Trot Baseline | 100.0% | +1.70 m | 0.153 | 0.32 |
| **heavy_payload** | PPO (Nominal, 3 seeds) | 0.0±0.0% | +0.05±0.08 m | 0.605±0.147 | NaN |
| **heavy_payload** | PPO (With DR, 3 seeds) | 0.0±0.0% | -0.02±0.02 m | 0.509±0.006 | NaN |
| **high_latency** | Tuned Trot Baseline | 100.0% | +1.82 m | 0.164 | 0.28 |
| **high_latency** | PPO (Nominal, 3 seeds) | 0.0±0.0% | -0.18±0.37 m | 0.622±0.173 | NaN |
| **high_latency** | PPO (With DR, 3 seeds) | 0.0±0.0% | -0.02±0.01 m | 0.507±0.003 | NaN |
| **strong_push** | Tuned Trot Baseline | 100.0% | +1.85 m | 0.151 | 0.28 |
| **strong_push** | PPO (Nominal, 3 seeds) | 0.0±0.0% | +0.05±0.07 m | 0.612±0.159 | NaN |
| **strong_push** | PPO (With DR, 3 seeds) | 0.0±0.0% | -0.02±0.02 m | 0.509±0.006 | NaN |

---

## 2. Interpretation and validation scope

This table contains measurements from this execution. No learning, DR advantage, or compute-budget conclusion is generated automatically. Inspect optimizer-update evidence, checkpoint provenance, termination/truncation handling, and paired evaluation results before drawing conclusions.

Historical NumPy PPO outputs predate the optimizer repair and cannot support learning claims. See PPO_REPAIR.md. This is simulation evidence only; no physical hardware transfer is established.
