"""Controlled evaluator fixtures, not physics or learning validation."""

import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv
import scripts.run_reproducible_ablation as evaluator


@pytest.mark.parametrize(
    "body,world_x,rmse,body_mean,world_mean",
    [
        ([[0.5, 0.5]], [[0.5, 0.5]], 0.0, 0.5, 0.5),
        ([[0.0, 1.0]], [[0.0, 1.0]], 0.5, 0.5, 0.5),
        ([[0.5, 0.5]], [[0.0, 0.0]], 0.0, 0.5, 0.0),
        ([[-0.5, -0.5]], [[-0.5, -0.5]], 1.0, -0.5, -0.5),
        ([[0.0], [0.5, 0.5, 0.5]], [[0.0], [0.5, 0.5, 0.5]],
         0.25, 0.375, 0.375),
    ],
    ids=["steady", "oscillation", "frame_distinction", "reverse", "unequal_episodes"],
)
def test_velocity_metrics(
    monkeypatch, tmp_path, body, world_x, rmse, body_mean, world_mean
):
    instances = []
    maximum_steps = max(map(len, body))

    class ControlledEnv(MuJoCoQuadrupedEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.episode_index = -1
            self.fixture_index = 0
            self.total_fixture_steps = 0
            instances.append(self)

        def reset(self, *args, **kwargs):
            observation, info = super().reset(*args, **kwargs)
            self.episode_index += 1
            self.fixture_index = 0
            return observation, info

        def step(self, action):
            episode = self.episode_index
            index = self.fixture_index
            dt = float(self.model.opt.timestep * self.decimation)
            self.data.qpos[0] += world_x[episode][index] * dt
            value = body[episode][index]
            self.fixture_index += 1
            self.total_fixture_steps += 1
            ended = self.fixture_index == len(body[episode])
            terminated = ended and len(body[episode]) < maximum_steps
            return (
                np.zeros(48), 0.0, terminated, ended,
                {"forward_vel": value},
            )

    class ZeroPolicy:
        def act(self, observation, deterministic=True):
            return np.zeros(12), None, None

    monkeypatch.setattr(evaluator, "MuJoCoQuadrupedEnv", ControlledEnv)
    try:
        metrics = evaluator.evaluate_policy_on_suite(
            "velocity-metrics-regression",
            {
                "friction": 0.8, "base_mass_scale": 1.0,
                "latency_ms": 0.0, "push_force_n": 0.0,
            },
            ZeroPolicy(), num_episodes=len(body),
            max_steps=maximum_steps, seed_offset=1000,
        )
        # This assertion fails numerically on the original oscillation fixture.
        assert metrics["mean_tracking_rmse"] == pytest.approx(rmse, abs=1e-10)
        assert metrics["body_forward_velocity_rmse_m_s"] == pytest.approx(rmse, abs=1e-10)
        assert metrics["mean_body_forward_velocity_m_s"] == pytest.approx(body_mean, abs=1e-10)
        assert metrics["mean_world_x_velocity_m_s"] == pytest.approx(world_mean, abs=1e-10)
        assert metrics["velocity_metrics_schema_version"] == 2
        count = sum(map(len, body))
        assert metrics["velocity_sample_count"] == count
        assert len(instances) == 1
        assert instances[0].total_fixture_steps == count
        keys = (
            "mean_tracking_rmse", "body_forward_velocity_rmse_m_s",
            "mean_body_forward_velocity_m_s", "mean_world_x_velocity_m_s",
            "velocity_sample_count", "velocity_metrics_schema_version",
        )
        report = {
            "body_forward_samples_m_s": body,
            "world_x_velocity_samples_m_s": world_x,
            "measured_metrics": {key: metrics[key] for key in keys},
            "controlled_fixture_only": True,
        }
        (tmp_path / "velocity-metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    finally:
        for env in instances:
            env.close()
