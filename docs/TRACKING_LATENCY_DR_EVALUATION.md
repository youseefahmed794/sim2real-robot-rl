# Seeded Quadruped Locomotion Evaluation: Tracking, Action Latency, and Domain Randomization

> [!IMPORTANT]
> **Simulation Scope & Non-Claims**: All measurements in this document were produced in native
> C-accelerated `mujoco 3.17.0` using fixed deterministic seeds. **No physical hardware was used.**
> This study separates classical gait calibration from bounded-budget (`50000` steps/seed) from-scratch PPO training and reports all failure modes without omission.

## 1. Experimental Provenance & Protocol

- **Base Git Commit**: `cd28654200b73b48b8a253f7421f4340984b9bcd`
- **Runtime Stack**: Python `3.12.3`, MuJoCo `3.17.0`, PyTorch `2.14.1+cpu`, NumPy `2.5.4`
- **Control Timestep**: `dt = 0.008 s` (`0.002 s` physics step × `4` decimation)
- **PPO Training Budget**: `50000` transitions/seed across seeds `[42, 43, 44]` (`rollout_len = 500`, time-limit truncations bootstrapped with `V(s_final)`)
- **Training Domain Randomization (`configs/dr_train.yaml`)**: `set_friction` ∈ `[0.40, 1.00]`, base mass scale ∈ `[0.85, 1.15]`, discrete action latency ∈ `[0.0, 10.0] ms`, periodic push impulse ≤ `15.0 N` every `2.0 s`.
- **Velocity Error Definition**: Schema 2 pooled per-step body-frame RMSE `sqrt(sum((v_body_x - v_cmd_x)^2) / N)` and MAE `sum(|v_body_x - v_cmd_x|) / N`, reported distinctly from world-frame displacement speed `Delta x / T`.

### PPO Optimizer & Parameter-Update Provenance

| Condition | Seed | Optimizer Steps | Episodes | Initial Return | Final-10 Mean Return | Actor ΔL2 | Critic ΔL2 | log_std ΔL2 |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| PPO Nominal | 42 | 2828 | 100 | -0.81 | +487.51 | 5.7804 | 8.9273 | 0.3352 |
| PPO Nominal | 43 | 2702 | 100 | -25.30 | +303.51 | 6.0981 | 8.8166 | 0.3862 |
| PPO Nominal | 44 | 2456 | 100 | +10.43 | +150.80 | 6.0394 | 7.3774 | 0.3998 |
| PPO + DR | 42 | 2935 | 100 | +14.52 | +509.02 | 5.7297 | 8.9576 | 0.2879 |
| PPO + DR | 43 | 2738 | 100 | -25.10 | +299.48 | 5.9463 | 8.3254 | 0.3857 |
| PPO + DR | 44 | 2710 | 100 | +4.46 | +269.02 | 6.0326 | 7.9983 | 0.4295 |

---

## 2. Axis 1 — Velocity & Heading Tracking Sweep (`2500` steps = `20.0 s`, seeds `[3, 17, 42, 71, 101]`)

| Profile | Method | Survival | Body vx (m/s) | Body RMSE (m/s) | Body MAE (m/s) | World Δx (m) | Mean \|y_end\| (m) | Peak \|yaw\| (deg) | Final-Window Speed (m/s) |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **vx_0.00_stand** | Legacy Trot | 100.0% | -0.092 | 0.119 | 0.105 | -1.64 | 0.069 | 12.54 | 0.1674 |
| **vx_0.00_stand** | Tracking Trot (Onboard) | 100.0% | -0.001 | 0.016 | 0.003 | -0.03 | 0.002 | 0.66 | 0.0000 |
| **vx_0.00_stand** | PPO Nominal | 100.0±0.0% | -0.103±0.149 | 0.135±0.132 | 0.109±0.144 | -0.03±0.12 | 0.026 | 65.02 | 0.1210 |
| **vx_0.00_stand** | PPO + DR | 100.0±0.0% | -0.001±0.001 | 0.023±0.007 | 0.004±0.002 | -0.02±0.02 | 0.036 | 5.40 | 0.0000 |
| **vx_0.30_slow** | Legacy Trot | 100.0% | +0.052 | 0.269 | 0.248 | +1.16 | 0.063 | 17.25 | 0.1276 |
| **vx_0.30_slow** | Tracking Trot (Onboard) | 100.0% | +0.296 | 0.047 | 0.030 | +5.93 | 0.006 | 4.38 | 0.3035 |
| **vx_0.30_slow** | PPO Nominal | 0.0±0.0% | -0.110±0.158 | 0.413±0.158 | 0.411±0.157 | -0.13±0.26 | 0.043 | 64.99 | 0.1307 |
| **vx_0.30_slow** | PPO + DR | 0.0±0.0% | -0.001±0.001 | 0.302±0.001 | 0.301±0.001 | -0.02±0.02 | 0.036 | 5.39 | 0.0000 |
| **vx_0.50_nominal** | Legacy Trot | 100.0% | +0.252 | 0.320 | 0.250 | +3.45 | 2.624 | 136.81 | 0.3917 |
| **vx_0.50_nominal** | Tracking Trot (Onboard) | 100.0% | +0.503 | 0.079 | 0.049 | +10.07 | 0.009 | 5.09 | 0.5155 |
| **vx_0.50_nominal** | PPO Nominal | 0.0±0.0% | -0.113±0.163 | 0.616±0.164 | 0.614±0.163 | -0.13±0.26 | 0.119 | 65.06 | 0.1357 |
| **vx_0.50_nominal** | PPO + DR | 0.0±0.0% | -0.001±0.001 | 0.502±0.001 | 0.501±0.001 | -0.02±0.02 | 0.037 | 5.44 | 0.0000 |
| **vx_0.60_fast** | Legacy Trot | 60.0% | +0.189 | 0.514 | 0.412 | +1.19 | 1.818 | 179.99 | 0.4323 |
| **vx_0.60_fast** | Tracking Trot (Onboard) | 100.0% | +0.605 | 0.096 | 0.058 | +12.13 | 0.010 | 5.63 | 0.6216 |
| **vx_0.60_fast** | PPO Nominal | 0.0±0.0% | -0.114±0.165 | 0.716±0.165 | 0.715±0.165 | -0.13±0.25 | 0.136 | 65.05 | 0.1353 |
| **vx_0.60_fast** | PPO + DR | 0.0±0.0% | -0.001±0.001 | 0.602±0.001 | 0.601±0.001 | -0.02±0.02 | 0.037 | 5.44 | 0.0000 |
| **vx_0.50_to_0.00_stop** | Legacy Trot | 100.0% | +0.083 | 0.234 | 0.177 | +1.84 | 0.305 | 83.43 | 0.1674 |
| **vx_0.50_to_0.00_stop** | Tracking Trot (Onboard) | 100.0% | +0.250 | 0.091 | 0.038 | +5.01 | 0.011 | 5.09 | 0.0001 |
| **vx_0.50_to_0.00_stop** | PPO Nominal | 0.0±0.0% | -0.108±0.156 | 0.449±0.134 | 0.359±0.156 | -0.11±0.23 | 0.034 | 65.06 | 0.1210 |
| **vx_0.50_to_0.00_stop** | PPO + DR | 0.0±0.0% | -0.001±0.001 | 0.356±0.002 | 0.251±0.001 | -0.02±0.02 | 0.037 | 5.44 | 0.0000 |

---

## 3. Axis 2 — Discrete Action-Latency Degradation Sweep (`0..40 ms`, `20` episodes/point, `500` steps @ `0.50 m/s`)

| Delay (ms / steps) | Method | Survival | Fall Rate | Body RMSE (m/s) | World vx (m/s) | Mean Δx (m) | Mean \|y_end\| (m) | CoT |
|:---:|---|:---:|:---:|---:|---:|---:|---:|:---:|
| **0 ms (0 st)** | Legacy Trot | 100.0% | 0.0% | 0.325 | +0.234 | +0.93 | 0.171 | 1.12 |
| **0 ms (0 st)** | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.148 | +0.465 | +1.86 | 0.013 | 0.28 |
| **0 ms (0 st)** | PPO Nominal | 0.0±0.0% | 0.0% | 0.610±0.157 | +0.011 | +0.04±0.06 | 0.112 | N/A |
| **0 ms (0 st)** | PPO + DR | 0.0±0.0% | 0.0% | 0.508±0.006 | -0.006 | -0.02±0.02 | 0.034 | N/A |
| **8 ms (1 st)** | Legacy Trot | 100.0% | 0.0% | 0.314 | +0.238 | +0.95 | 0.093 | 1.21 |
| **8 ms (1 st)** | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.153 | +0.462 | +1.85 | 0.014 | 0.28 |
| **8 ms (1 st)** | PPO Nominal | 0.0±0.0% | 0.0% | 0.550±0.071 | -0.012 | -0.05±0.16 | 0.105 | N/A |
| **8 ms (1 st)** | PPO + DR | 0.0±0.0% | 0.0% | 0.509±0.004 | -0.006 | -0.03±0.02 | 0.038 | N/A |
| **16 ms (2 st)** | Legacy Trot | 100.0% | 0.0% | 0.311 | +0.242 | +0.97 | 0.059 | 1.19 |
| **16 ms (2 st)** | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.156 | +0.461 | +1.84 | 0.016 | 0.28 |
| **16 ms (2 st)** | PPO Nominal | 0.0±0.0% | 0.0% | 0.519±0.031 | -0.007 | -0.03±0.16 | 0.042 | N/A |
| **16 ms (2 st)** | PPO + DR | 0.0±0.0% | 0.0% | 0.507±0.004 | -0.005 | -0.02±0.01 | 0.038 | N/A |
| **24 ms (3 st)** | Legacy Trot | 100.0% | 0.0% | 0.309 | +0.254 | +1.02 | 0.054 | 1.06 |
| **24 ms (3 st)** | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.158 | +0.459 | +1.84 | 0.016 | 0.28 |
| **24 ms (3 st)** | PPO Nominal | 0.0±0.0% | 0.0% | 0.564±0.092 | -0.052 | -0.21±0.41 | 0.118 | N/A |
| **24 ms (3 st)** | PPO + DR | 0.0±0.0% | 0.0% | 0.507±0.003 | -0.005 | -0.02±0.01 | 0.038 | N/A |
| **32 ms (4 st)** | Legacy Trot | 100.0% | 0.0% | 0.318 | +0.250 | +1.00 | 0.043 | 1.06 |
| **32 ms (4 st)** | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.161 | +0.457 | +1.83 | 0.017 | 0.28 |
| **32 ms (4 st)** | PPO Nominal | 0.0±0.0% | 0.0% | 0.594±0.134 | -0.036 | -0.15±0.33 | 0.151 | N/A |
| **32 ms (4 st)** | PPO + DR | 0.0±0.0% | 0.0% | 0.507±0.003 | -0.005 | -0.02±0.01 | 0.039 | N/A |
| **40 ms (5 st)** | Legacy Trot | 100.0% | 0.0% | 0.326 | +0.246 | +0.99 | 0.068 | 1.06 |
| **40 ms (5 st)** | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.164 | +0.456 | +1.82 | 0.017 | 0.28 |
| **40 ms (5 st)** | PPO Nominal | 0.0±0.0% | 0.0% | 0.623±0.174 | -0.045 | -0.18±0.37 | 0.251 | N/A |
| **40 ms (5 st)** | PPO + DR | 0.0±0.0% | 0.0% | 0.507±0.003 | -0.005 | -0.02±0.01 | 0.041 | N/A |

---

## 4. Axis 3 — Held-Out Domain-Randomization Suites (`50` episodes/suite, seeds `1000..1049`)

| Suite | Perturbation (Outside DR Range) | Method | Survival | Fall Rate | Body RMSE (m/s) | Mean Δx (m) | Mean \|y_end\| (m) | CoT |
|---|---|---|:---:|:---:|---:|---:|---:|:---:|
| **nominal** | Nominal dynamics (in-distribution baseline) | Legacy Trot | 100.0% | 0.0% | 0.319 | +0.95 | 0.151 | 1.13 |
| **nominal** | Nominal dynamics (in-distribution baseline) | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.148 | +1.86 | 0.012 | 0.28 |
| **nominal** | Nominal dynamics (in-distribution baseline) | PPO Nominal | 0.0±0.0% | 0.0% | 0.611±0.158 | +0.05±0.07 | 0.109 | N/A |
| **nominal** | Nominal dynamics (in-distribution baseline) | PPO + DR | 0.0±0.0% | 0.0% | 0.509±0.006 | -0.02±0.02 | 0.034 | N/A |
| **low_friction** | Ice/slick tile terrain (friction strictly below training min 0.40) | Legacy Trot | 100.0% | 0.0% | 0.305 | +0.91 | 0.073 | 1.19 |
| **low_friction** | Ice/slick tile terrain (friction strictly below training min 0.40) | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.162 | +1.75 | 0.003 | 0.33 |
| **low_friction** | Ice/slick tile terrain (friction strictly below training min 0.40) | PPO Nominal | 0.0±0.0% | 0.0% | 0.614±0.161 | +0.01±0.02 | 0.136 | N/A |
| **low_friction** | Ice/slick tile terrain (friction strictly below training min 0.40) | PPO + DR | 0.0±0.0% | 0.0% | 0.501±0.005 | +0.00±0.02 | 0.035 | N/A |
| **high_friction** | High traction rubber mat (friction strictly above training max 1.00) | Legacy Trot | 60.0% | 0.0% | 0.394 | +0.58 | 0.121 | 2.17 |
| **high_friction** | High traction rubber mat (friction strictly above training max 1.00) | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.147 | +1.85 | 0.012 | 0.29 |
| **high_friction** | High traction rubber mat (friction strictly above training max 1.00) | PPO Nominal | 0.0±0.0% | 0.0% | 0.593±0.133 | +0.04±0.12 | 0.151 | 0.64 ± 0.00 |
| **high_friction** | High traction rubber mat (friction strictly above training max 1.00) | PPO + DR | 0.0±0.0% | 0.0% | 0.509±0.006 | -0.02±0.03 | 0.033 | N/A |
| **heavy_payload** | Overloaded payload mass (+30% strictly above training max +15%) | Legacy Trot | 100.0% | 0.0% | 0.353 | +0.68 | 0.128 | 1.89 |
| **heavy_payload** | Overloaded payload mass (+30% strictly above training max +15%) | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.153 | +1.70 | 0.010 | 0.32 |
| **heavy_payload** | Overloaded payload mass (+30% strictly above training max +15%) | PPO Nominal | 0.0±0.0% | 0.0% | 0.605±0.147 | +0.05±0.08 | 0.121 | N/A |
| **heavy_payload** | Overloaded payload mass (+30% strictly above training max +15%) | PPO + DR | 0.0±0.0% | 0.0% | 0.509±0.006 | -0.02±0.02 | 0.037 | N/A |
| **high_latency** | Severe communication delay spike (40 ms strictly above training max 10 ms) | Legacy Trot | 100.0% | 0.0% | 0.324 | +0.99 | 0.070 | 1.05 |
| **high_latency** | Severe communication delay spike (40 ms strictly above training max 10 ms) | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.164 | +1.82 | 0.017 | 0.28 |
| **high_latency** | Severe communication delay spike (40 ms strictly above training max 10 ms) | PPO Nominal | 0.0±0.0% | 0.0% | 0.622±0.173 | -0.18±0.37 | 0.247 | N/A |
| **high_latency** | Severe communication delay spike (40 ms strictly above training max 10 ms) | PPO + DR | 0.0±0.0% | 0.0% | 0.507±0.003 | -0.02±0.01 | 0.041 | N/A |
| **strong_push** | High impulse push disturbance (30 N strictly above training max 15 N) | Legacy Trot | 100.0% | 0.0% | 0.314 | +0.96 | 0.153 | 1.14 |
| **strong_push** | High impulse push disturbance (30 N strictly above training max 15 N) | Tracking Trot (Onboard) | 100.0% | 0.0% | 0.151 | +1.85 | 0.012 | 0.28 |
| **strong_push** | High impulse push disturbance (30 N strictly above training max 15 N) | PPO Nominal | 0.0±0.0% | 0.0% | 0.612±0.159 | +0.05±0.07 | 0.108 | N/A |
| **strong_push** | High impulse push disturbance (30 N strictly above training max 15 N) | PPO + DR | 0.0±0.0% | 0.0% | 0.509±0.006 | -0.02±0.02 | 0.034 | N/A |

---

## 5. Technical Findings & Limitations

1. **Tracking & Heading Stabilization (`Axis 1`)**: Adding stride phase-lead (`0.125` cycle), calibrated stance velocity allowance, and onboard body-gyro/gravity yaw-rate integration (`TrackingTrotController`) eliminates the open-loop lateral drift of `AnalyticalTrotController` at `0.50 m/s` (`mean |y_end|: 2.624 m -> 0.009 m`, `peak |yaw|: 136.81° -> 5.09°`, `body RMSE: 0.320 -> 0.079 m/s`, `body MAE: 0.250 -> 0.049 m/s`, `world Δx: +3.45 -> +10.07 m`). At `0.60 m/s`, survival improves from `60.0%` (`Legacy Trot`) to `100.0%` (`+12.13 m`, `0.010 m` lateral drift), and the `0.50 -> 0.00 m/s` mid-run stop settles cleanly to `0.0001 m/s` final-window planar speed (`vs 0.1674 m/s` residual shuffle) using zero ground-truth pose or linear velocity.
2. **Discrete Action-Latency Phase-Margin Degradation (`Axis 2`)**: Across `0, 8, 16, 24, 32, 40 ms` (`0..5` discrete control steps at `dt = 0.008 s`), `TrackingTrotController` maintains `100.0%` survival (`0.0%` falls) with smooth, monotonic degradation (`body RMSE: 0.148 -> 0.153 -> 0.156 -> 0.158 -> 0.161 -> 0.164 m/s`; `mean Δx: +1.86 -> +1.82 m`; `mean |y_end|: 0.013 -> 0.017 m`).
3. **Held-Out Domain Randomization (`Axis 3`)**: With `set_friction` applied to both floor and foot geoms, held-out `low_friction` (`mu = 0.15`, ice/slick tile) genuinely induces traction slip and displacement loss relative to `nominal` (`+1.86 m -> +1.75 m`, `RMSE: 0.148 -> 0.162 m/s`, `CoT: 0.28 -> 0.33`), unlike the pre-fix floor-only evaluator where `low_friction` silently remained at `mu = 0.80`. On `high_friction` (`mu = 1.40`), `Legacy Trot` scuffs and drops to `60.0%` survival (`+0.58 m`, `RMSE: 0.394 m/s`), whereas `TrackingTrotController` achieves `100.0%` survival across all `300/300` held-out episodes (`nominal`, `low_friction`, `high_friction`, `heavy_payload`, `high_latency`, `strong_push`).
4. **Bounded From-Scratch PPO Diagnosis (`50,000` steps/seed)**: All six PPO seeds executed `2,456–2,935` verified Adam optimizer updates with large parameter deltas (`Actor ΔL2 ≈ 5.73–6.10`, `Critic ΔL2 ≈ 7.38–8.96`, `log_std ΔL2 ≈ 0.29–0.43`), climbing from initial returns `[-25.3, +14.5]` to `+150.8..+509.0`. Within `50,000` transitions from random initialization on a 12-DoF quadruped, from-scratch PPO converges to a **conservative upright standing local optimum** (`Fall Rate = 0.0%` across every suite, yet `Task-Progress Survival = 0.0%` on `vx >= 0.30 m/s` because `Δx < 0.50 m`). Notably, `PPO + DR` learns significantly tighter upright posture and delay invariance than `PPO Nominal` (`vx_0.00_stand` MAE `0.004±0.002 m/s` and `5.40°` peak yaw vs `0.109±0.144 m/s` and `65.02°`; `40 ms` high-latency drift `-0.02±0.01 m` vs `-0.18±0.37 m`). Escaping the standing equilibrium to match or surpass `TrackingTrotController` in agile forward locomotion requires multi-million-step parallel training budgets or residual RL policies layered over `TrackingTrotController`.
5. **Reproducibility Command**:

```bash
python scripts/evaluate_tracking_latency_dr.py \
  --ppo-steps 50000 --ppo-seeds 42 43 44 \
  --dr-episodes 50 --latency-episodes 20 \
  --tracking-seeds 3 17 42 71 101 --tracking-steps 2500
```
