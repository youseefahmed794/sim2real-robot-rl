"""Check the return targets handed to PPO by the three single-environment trainers."""

from pathlib import Path
import runpy
import sys
from types import ModuleType

import numpy as np
import pytest

from sim2real_rl.algo.network import PyTorchActorCritic
from sim2real_rl.algo.ppo import PPO
from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv


@pytest.mark.parametrize("script, entrypoint, options", [
    ("run_reproducible_ablation", "train_agent", {"seed": 42, "use_dr": False, "dr_cfg": {}}),
    ("train_and_evaluate", "train_policy_seeds", {"num_seeds": 1}),
    ("test_ppo_learns_walk", "train_ppo_nominal", {}),
], ids=["ablation", "multi_seed", "nominal"])
@pytest.mark.parametrize("terminated, truncated, expected", [
    (True, False, 1.0),
    (True, True, 1.0),
    (False, True, 4.96),
    (False, False, 4.96),
], ids=["terminal", "terminal_at_limit", "time_limit", "rollout_cutoff"])
def test_trainer_returns(monkeypatch, tmp_path, script, entrypoint, options,
                         terminated, truncated, expected):
    """Use V(obs) = obs[0] and stop at the first update, before optimization or rendering."""
    monkeypatch.chdir(tmp_path)
    if script == "test_ppo_learns_walk":
        # Optional reporting imports are unnecessary for rollout collection.
        for name in ("cv2", "matplotlib", "matplotlib.pyplot"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{script}.py"
    train = runpy.run_path(str(path))[entrypoint]

    class RolloutChecked(Exception):
        pass

    def reset(self, **kwargs):
        return np.full(48, 2.0), {}

    def step(self, action):
        return np.full(48, 4.0), 1.0, terminated, truncated, {"forward_vel": 0.0}

    def act(self, obs, deterministic=False):
        return np.zeros(12), 0.0, obs[0]

    def get_value(self, obs):
        assert not terminated, "A true terminal has no bootstrap"
        return obs[0]

    def check_update(self, buffer):
        assert buffer.ptr == 1
        assert buffer.dones[0] == (terminated or truncated)
        assert buffer.returns[0] == pytest.approx(expected)
        assert buffer.advantages[0] == pytest.approx(expected - 2.0)
        raise RolloutChecked

    monkeypatch.setattr(MuJoCoQuadrupedEnv, "reset", reset)
    monkeypatch.setattr(MuJoCoQuadrupedEnv, "step", step)
    monkeypatch.setattr(PyTorchActorCritic, "act", act)
    monkeypatch.setattr(PyTorchActorCritic, "get_value", get_value)
    monkeypatch.setattr(PPO, "train_step", check_update)
    with pytest.raises(RolloutChecked):
        train(total_steps=1, rollout_len=1, **options)
