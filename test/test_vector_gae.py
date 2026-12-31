"""Unit tests for vector rollout GAE, autoreset bootstrap handling, and lazy package imports."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sim2real_rl.algo.vector_gae import (
    compute_vector_gae,
    truncation_bootstrap_values,
    vector_autoreset_mode,
)


@pytest.mark.parametrize("terminated,final_value,expected", [
    (True, 0.0, 1.0),
    (True, 4.0, 1.0),  # True termination takes precedence over simultaneous truncation
    (False, 4.0, 4.6),
])
def test_vector_gae_episode_end_precedence(terminated, final_value, expected):
    advantages, returns = compute_vector_gae(
        np.array([[1.0]], dtype=np.float32),
        np.array([[2.0]], dtype=np.float32),
        np.array([[True]]),
        np.array([1000.0], dtype=np.float32),
        gamma=0.9,
        lam=0.8,
        terminations=np.array([[terminated]]),
        truncation_values=np.array([[final_value]], dtype=np.float32),
    )
    assert returns[0, 0] == pytest.approx(expected)
    assert advantages[0, 0] == pytest.approx(expected - 2.0)


def test_vector_gae_blocks_cross_episode_reward_leakage():
    # Worker 0 truncates at t=0, Worker 1 terminates at t=0, Worker 2 both, Worker 3 continues.
    base_rewards = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    values = np.array([[2.0, 2.0, 2.0, 2.0], [5.0, 5.0, 5.0, 5.0]], dtype=np.float32)
    dones = np.array([[True, True, True, False], [False, False, False, False]])
    terms = np.array([[False, True, True, False], [False, False, False, False]])
    trunc_vals = np.array([[4.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    next_val = np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float32)

    _, ret_a = compute_vector_gae(
        base_rewards, values, dones, next_val,
        gamma=0.9, lam=0.8, terminations=terms, truncation_values=trunc_vals,
    )
    shocked_rewards = base_rewards.copy()
    shocked_rewards[1] += 10000.0
    _, ret_b = compute_vector_gae(
        shocked_rewards, values, dones, next_val,
        gamma=0.9, lam=0.8, terminations=terms, truncation_values=trunc_vals,
    )
    # Workers 0, 1, 2 had episode boundaries at t=0 -> zero leakage into t=0 returns
    np.testing.assert_allclose(ret_b[0, :3] - ret_a[0, :3], [0.0, 0.0, 0.0], atol=1e-6)
    # Continuing worker 3 propagates gamma * lam * 10000 = 0.9 * 0.8 * 10000 = 7200
    assert (ret_b[0, 3] - ret_a[0, 3]) == pytest.approx(7200.0, rel=1e-5)


def test_vector_gae_requires_truncation_values_on_nonterminal_boundary():
    with pytest.raises(ValueError, match="Time limits require final-observation truncation_values"):
        compute_vector_gae(
            np.ones((1, 1), dtype=np.float32),
            np.ones((1, 1), dtype=np.float32),
            np.array([[True]]),
            np.ones(1, dtype=np.float32),
            terminations=np.array([[False]]),
            truncation_values=None,
        )


@pytest.mark.parametrize("key", ["final_obs", "final_observation"])
def test_same_step_bootstrap_uses_final_observation_not_reset(key):
    seen = []

    def value(observations):
        seen.append(observations.copy())
        return observations[:, 0]

    info = {key: [np.array([4.0]), np.array([np.nan])], f"_{key}": [True, True]}
    result = truncation_bootstrap_values(
        value, np.array([[1000.0], [2000.0]]), [False, True], [True, True], info,
        autoreset_mode="SameStep",
    )
    np.testing.assert_array_equal(seen, [[[4.0]]])
    np.testing.assert_array_equal(result, [4.0, 0.0])


@pytest.mark.parametrize("mode", ["NextStep", "Disabled"])
def test_final_observation_returned_before_reset(mode):
    result = truncation_bootstrap_values(
        lambda obs: obs[:, 0], np.array([[4.0], [99.0]]),
        [False, False], [True, False], {}, autoreset_mode=mode,
    )
    np.testing.assert_array_equal(result, [4.0, 0.0])


def test_reset_mode_visible_through_wrappers():
    wrapper = SimpleNamespace(env=SimpleNamespace(autoreset_mode="NextStep"))
    assert vector_autoreset_mode(wrapper) == "NextStep"
    assert vector_autoreset_mode(SimpleNamespace(metadata={"autoreset_mode": "SameStep"})) == "SameStep"
    assert vector_autoreset_mode(SimpleNamespace()) is None


@pytest.mark.parametrize("mode", [None, "SameStep"])
def test_missing_or_masked_final_observation_raises(mode):
    with pytest.raises(ValueError, match="Missing final observation"):
        truncation_bootstrap_values(
            lambda obs: pytest.fail("Must not evaluate a reset observation"),
            np.array([[1000.0]]), [False], [True],
            {"final_obs": [np.array([4.0])], "_final_obs": [False]}, autoreset_mode=mode,
        )


def test_lazy_package_import_succeeds_without_mujoco():
    code = (
        "import sys; sys.modules['mujoco'] = None; "
        "import sim2real_rl; "
        "from sim2real_rl.algo import compute_vector_gae; "
        "assert callable(compute_vector_gae)"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
