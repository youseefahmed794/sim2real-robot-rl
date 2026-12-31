"""Regression tests for training Domain Randomization parity in scripts/run_reproducible_ablation.py."""

from pathlib import Path
import runpy

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from sim2real_rl.algo.network import PyTorchActorCritic
from sim2real_rl.algo.ppo import PPO
from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv


def _load_train_agent():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_reproducible_ablation.py"
    return runpy.run_path(str(script))["train_agent"]


def test_train_agent_dr_applies_contact_friction_below_nominal(monkeypatch):
    """Floor-only geom_friction[0, 0] left contact friction at 0.80; set_friction updates contacts to 0.45."""
    train_agent = _load_train_agent()
    measured_contacts = []
    floor_id = None
    orig_step = MuJoCoQuadrupedEnv.step

    def spy_step(self, action):
        nonlocal floor_id
        res = orig_step(self, np.zeros(12, dtype=np.float64))
        floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        for idx in range(self.data.ncon):
            con = self.data.contact[idx]
            if con.geom1 == floor_id or con.geom2 == floor_id:
                measured_contacts.append(float(con.friction[0]))
        return res

    monkeypatch.setattr(MuJoCoQuadrupedEnv, "step", spy_step)
    dr_cfg = {
        "friction": {"min": 0.45, "max": 0.45, "nominal": 0.80},
        "base_mass_scale": {"min": 1.10, "max": 1.10, "nominal": 1.00},
        "latency_ms": {"min": 0.0, "max": 0.0, "nominal": 0.0},
        "push_impulse": {"max_force_n": 0.0, "interval_s": 2.0},
    }
    train_agent(seed=42, use_dr=True, dr_cfg=dr_cfg, total_steps=12, rollout_len=12)
    assert measured_contacts, "Expected floor contacts during standing rollout"
    assert all(abs(mu - 0.45) < 1e-6 for mu in measured_contacts), measured_contacts


def test_train_agent_dr_applies_action_latency_while_buffering_latent_actions(monkeypatch):
    """At 8 ms delay (1 control step), env receives [0, a0, a1] while buffer stores [a0, a1, a2]."""
    train_agent = _load_train_agent()
    applied_actions = []
    buffered_actions = []
    call_idx = [0]
    orig_step = MuJoCoQuadrupedEnv.step

    def scripted_act(self, obs, deterministic=False):
        call_idx[0] += 1
        act = np.full(12, float(call_idx[0]) * 0.1, dtype=np.float64)
        return act, 0.0, 0.5

    def spy_step(self, action):
        applied_actions.append(np.asarray(action, dtype=np.float64).copy())
        return orig_step(self, action)

    def spy_train_step(self, buffer):
        buffered_actions.extend(buffer.actions[:buffer.ptr].copy())
        return {"optimizer_steps": 1}

    monkeypatch.setattr(PyTorchActorCritic, "act", scripted_act)
    monkeypatch.setattr(MuJoCoQuadrupedEnv, "step", spy_step)
    monkeypatch.setattr(PPO, "train_step", spy_train_step)

    dr_cfg = {
        "friction": {"min": 0.80, "max": 0.80, "nominal": 0.80},
        "base_mass_scale": {"min": 1.00, "max": 1.00, "nominal": 1.00},
        "latency_ms": {"min": 8.0, "max": 8.0, "nominal": 0.0},
        "push_impulse": {"max_force_n": 0.0, "interval_s": 2.0},
    }
    train_agent(seed=7, use_dr=True, dr_cfg=dr_cfg, total_steps=3, rollout_len=3)

    assert len(applied_actions) == 3
    np.testing.assert_allclose(applied_actions[0], np.zeros(12), atol=1e-12)
    np.testing.assert_allclose(applied_actions[1], np.full(12, 0.1), atol=1e-12)
    np.testing.assert_allclose(applied_actions[2], np.full(12, 0.2), atol=1e-12)

    assert len(buffered_actions) == 3
    np.testing.assert_allclose(buffered_actions[0], np.full(12, 0.1), atol=1e-12)
    np.testing.assert_allclose(buffered_actions[1], np.full(12, 0.2), atol=1e-12)
    np.testing.assert_allclose(buffered_actions[2], np.full(12, 0.3), atol=1e-12)


def test_train_agent_nominal_ignores_dr_ranges(monkeypatch):
    """When use_dr=False, nominal friction (0.80), nominal mass (6.0 kg), and zero latency are enforced."""
    train_agent = _load_train_agent()
    observed = {}
    orig_step = MuJoCoQuadrupedEnv.step

    def spy_step(self, action):
        observed.setdefault("first_action", np.asarray(action, dtype=np.float64).copy())
        observed["base_mass"] = float(self.model.body_mass[1])
        observed["floor_mu"] = float(self.model.geom_friction[0, 0])
        return orig_step(self, action)

    monkeypatch.setattr(MuJoCoQuadrupedEnv, "step", spy_step)
    dr_cfg = {
        "friction": {"min": 0.40, "max": 0.45, "nominal": 0.80},
        "base_mass_scale": {"min": 1.15, "max": 1.15, "nominal": 1.00},
        "latency_ms": {"min": 16.0, "max": 16.0, "nominal": 0.0},
        "push_impulse": {"max_force_n": 15.0, "interval_s": 0.008},
    }
    train_agent(seed=11, use_dr=False, dr_cfg=dr_cfg, total_steps=2, rollout_len=2)
    assert observed["base_mass"] == pytest.approx(6.0)
    assert observed["floor_mu"] == pytest.approx(0.80)
    assert np.any(np.abs(observed["first_action"]) > 0.0)
