# Evaluation velocity metrics: schema 2

The previous mean_tracking_rmse used errors of episode-average velocity.
Samples [0, 1] m/s around a 0.5 m/s command reported zero error, although
their per-control-step RMSE is 0.5 m/s.

Schema 2 reports:
- body_forward_velocity_rmse_m_s: sqrt(sum((body_vx-commanded_vx)^2)/N).
- mean_body_forward_velocity_m_s: sum(body_vx)/N.
- mean_world_x_velocity_m_s: total episode world-x displacement divided
  by total executed episode simulation duration.
- velocity_sample_count: total executed control-step samples N.
- velocity_metrics_schema_version: 2.
- mean_tracking_rmse: compatibility alias for corrected body-forward RMSE.

Samples are pooled across episodes; longer episodes contribute more samples.
World-x velocity is signed progress along the fixed world x axis, not speed
magnitude or body-frame velocity. The current command is constant body-forward
0.5 m/s. These metrics do not cover lateral or yaw-rate tracking.

Five controlled evaluator fixtures cover steady tracking, oscillation, frame
distinction, reverse motion, and unequal episode lengths. The oscillation
regression fails numerically before correction; all 77 tests pass afterward.

    python -m pytest test/test_evaluation_velocity_metrics.py -v

The fixtures prescribe observations and positions. They validate evaluator
arithmetic and aggregation, not dynamics or learned locomotion. Measured
outputs are in evaluation/velocity_metrics.json.

The meaning of mean_tracking_rmse changed. Historical reports remain intact
and require recomputation before comparison with schema-2 measurements.

CoT calculations remain unchanged, including their existing body-velocity
denominator and payload-related limitations. This correction does not certify
CoT, domain-randomization robustness, reward design, or hardware transfer.
