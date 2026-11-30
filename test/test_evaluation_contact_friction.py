"""Measure effective contacts through the actual evaluation entry point."""

from pathlib import Path
import sys
import numpy as np
import pytest
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv
import scripts.run_reproducible_ablation as evaluator


def floor_contact_values(env):
    floor = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )
    assert floor >= 0
    return [
        float(env.data.contact[index].friction[0])
        for index in range(env.data.ncon)
        if (
            env.data.contact[index].geom1 == floor
            or env.data.contact[index].geom2 == floor
        )
    ]


def test_floor_only_change_reproduces_low_friction_mismatch():
    env = MuJoCoQuadrupedEnv(max_episode_steps=40)
    values = []
    try:
        env.reset(seed=1000)
        floor = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        assert floor >= 0
        env.model.geom_friction[floor, 0] = 0.15
        for _ in range(40):
            env.step(np.zeros(12))
            values.extend(floor_contact_values(env))
    finally:
        env.close()
    assert values, "No floor contacts measured"
    np.testing.assert_allclose(values, 0.80, rtol=0, atol=1e-5)


@pytest.mark.parametrize("target", [0.15, 0.40, 0.80, 1.40])
def test_evaluator_applies_requested_effective_contact_friction(monkeypatch, target):
    instances = []

    class RecordingEnv(MuJoCoQuadrupedEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.measured_contacts = []
            instances.append(self)

        def step(self, action):
            result = super().step(action)
            self.measured_contacts.extend(floor_contact_values(self))
            return result

    class ZeroPolicy:
        def act(self, observation, deterministic=True):
            return np.zeros(12), None, None

    monkeypatch.setattr(evaluator, "MuJoCoQuadrupedEnv", RecordingEnv)
    try:
        evaluator.evaluate_policy_on_suite(
            "friction-regression",
            {
                "friction": target,
                "base_mass_scale": 1.0,
                "latency_ms": 0.0,
                "push_force_n": 0.0,
            },
            ZeroPolicy(),
            num_episodes=1,
            max_steps=40,
            seed_offset=1000,
        )
        assert len(instances) == 1
        values = instances[0].measured_contacts
        assert values, "No floor contacts measured"
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, target, rtol=0, atol=1e-5)
    finally:
        for env in instances:
            env.close()
