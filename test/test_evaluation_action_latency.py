"""Check evaluator action ordering at discrete control-step boundaries."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv
import scripts.run_reproducible_ablation as evaluator


@pytest.mark.parametrize("latency_ms,expected", [
    (0.0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
    (8.0, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
    (16.0, [0.0, 0.0, 0.1, 0.2, 0.3, 0.4]),
])
def test_evaluator_applies_exact_action_delay(monkeypatch, latency_ms, expected):
    instances = []

    class RecordingEnv(MuJoCoQuadrupedEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.applied = []
            instances.append(self)

        def step(self, action):
            self.applied.append(np.asarray(action).copy())
            return super().step(action)

    class SequencePolicy:
        def __init__(self):
            self.commands = []

        def act(self, observation, deterministic=True):
            value = (len(self.commands) + 1) / 10.0
            self.commands.append(value)
            return np.full(12, value), None, None

    policy = SequencePolicy()
    monkeypatch.setattr(evaluator, "MuJoCoQuadrupedEnv", RecordingEnv)
    try:
        evaluator.evaluate_policy_on_suite(
            "action-latency-regression",
            {
                "friction": 0.8,
                "base_mass_scale": 1.0,
                "latency_ms": latency_ms,
                "push_force_n": 0.0,
            },
            policy, num_episodes=1, max_steps=6, seed_offset=1000,
        )
        assert len(instances) == 1
        env = instances[0]
        assert env.model.opt.timestep * env.decimation == pytest.approx(0.008)
        np.testing.assert_allclose(
            policy.commands, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            rtol=0, atol=1e-12,
        )
        actual = np.asarray(env.applied)
        assert actual.shape == (6, 12)
        np.testing.assert_allclose(
            actual, np.repeat(np.asarray(expected)[:, None], 12, axis=1),
            rtol=0, atol=1e-12,
        )
    finally:
        for env in instances:
            env.close()
