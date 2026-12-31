"""Bounded MuJoCo AsyncVectorEnv rollout, vector GAE bootstrap, PPO update, and checkpoint reload test."""

from functools import partial

import numpy as np
import pytest

pytest.importorskip("mujoco")
gym = pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from sim2real_rl.algo.buffer import RolloutBuffer
from sim2real_rl.algo.network import PyTorchActorCritic
from sim2real_rl.algo.ppo import PPO, PPOConfig
from sim2real_rl.algo.vector_gae import compute_vector_gae, truncation_bootstrap_values
from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv


def test_mujoco_vector_update_and_checkpoint_resume(tmp_path):
    torch.manual_seed(20261031)
    np.random.seed(20261031)
    model = PyTorchActorCritic(48, 12, [16, 16], init_std=0.1)
    agent = PPO(model, PPOConfig(num_epochs=1, mini_batch_size=256, target_kl=None))
    env = gym.vector.AsyncVectorEnv(
        [partial(MuJoCoQuadrupedEnv, max_episode_steps=limit) for limit in (31, 47)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    observations, actions, log_probs, values, rewards, terms, boundaries, final_values = ([] for _ in range(8))
    time_limits = 0
    try:
        obs, _ = env.reset(seed=12345)
        for _ in range(128):
            action, logp, value = model.act(obs)
            observations.append(obs.copy())
            actions.append(action)
            log_probs.append(logp)
            values.append(value)
            next_obs, reward, terminated, truncated, info = env.step(action)
            bootstrap = truncation_bootstrap_values(
                model.get_value, next_obs, terminated, truncated, info,
                autoreset_mode=env.autoreset_mode,
            )
            for index in np.flatnonzero(truncated & ~terminated):
                final_obs = info["final_obs"][index]
                assert not np.array_equal(final_obs, next_obs[index])
                np.testing.assert_allclose(bootstrap[index], model.get_value(final_obs[None])[0], atol=1e-6)
                time_limits += 1
            rewards.append(reward)
            terms.append(terminated)
            boundaries.append(terminated | truncated)
            final_values.append(bootstrap)
            obs = next_obs
        next_value = model.get_value(obs)
    finally:
        env.close()

    assert time_limits > 0
    observations, actions, log_probs, values, rewards, terms, boundaries, final_values = (
        np.asarray(data) for data in (observations, actions, log_probs, values, rewards, terms, boundaries, final_values)
    )
    advantages, returns = compute_vector_gae(
        rewards, values, boundaries, next_value,
        terminations=terms, truncation_values=final_values,
    )
    expected_boundary_targets = rewards + 0.99 * np.where(terms, 0.0, final_values)
    np.testing.assert_allclose(returns[boundaries], expected_boundary_targets[boundaries], atol=2e-6)
    np.testing.assert_allclose(returns[-1], rewards[-1] + 0.99 * next_value, atol=2e-6)

    buf = RolloutBuffer(256, 48, 12)
    for target, source in (
        (buf.observations, observations), (buf.actions, actions),
        (buf.log_probs, log_probs), (buf.values, values), (buf.rewards, rewards),
        (buf.dones, boundaries), (buf.truncation_values, final_values),
        (buf.advantages, advantages), (buf.returns, returns),
    ):
        target[:] = source.reshape(target.shape)
    buf.ptr, buf.full = 256, True

    recomputed, _, _ = model.evaluate_actions(buf.observations, buf.actions)
    np.testing.assert_allclose(recomputed.detach().numpy(), buf.log_probs, atol=2e-5)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    metrics = agent.train_step(buf)
    assert metrics["optimizer_steps"] == agent.update_count == 1
    assert np.isfinite(metrics["total_loss"]) and metrics["grad_norm"] > 0
    for group in ("actor", "critic", "log_std"):
        assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items() if key.startswith(group))

    checkpoint = tmp_path / "mujoco_vector_resume.pt"
    agent.save(checkpoint)
    next_action = agent.actor_critic.act(obs, deterministic=True)[0]
    reference_metrics = agent.train_step(buf)
    resumed = PPO()
    resumed.load(checkpoint)
    np.testing.assert_array_equal(resumed.actor_critic.act(obs, deterministic=True)[0], next_action)
    assert resumed.train_step(buf) == reference_metrics
    assert resumed.update_count == agent.update_count == 2
    for key, value in agent.actor_critic.state_dict().items():
        torch.testing.assert_close(value, resumed.actor_critic.state_dict()[key], rtol=0, atol=0)
    for key, state in agent.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, resumed.optimizer.state_dict()["state"][key][name], rtol=0, atol=0)
