"""Straight-trot regression checks on the unchanged MuJoCo model."""
import numpy as np
import pytest

from sim2real_rl.baselines.tracking_trot import TrackingTrotController


def test_heading_sign_reset_and_stand():
    ctrl = TrackingTrotController()
    obs = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0])
    ctrl.get_action(0.008, [0.5, 0, 0], obs)
    assert ctrl.heading == pytest.approx(0.008)
    ctrl.reset()
    assert (ctrl.time, ctrl.heading, ctrl.speed) == (0, 0, 0)
    assert np.array_equal(ctrl.get_action(0.008, [0, 0, 0], obs), np.zeros(12))


@pytest.mark.parametrize("bad", [[0.5, 0, 1], [-0.1, 0, 0], [np.nan, 0, 0]])
def test_unsupported_command(bad):
    with pytest.raises(ValueError):
        TrackingTrotController().get_action(0.008, bad, np.zeros(6))


@pytest.mark.parametrize("vx,stop_at", [(0.5, None), (0.5, 1250), (0.0, None)])
def test_tracking_and_stopping(vx, stop_at):
    pytest.importorskip("mujoco")
    from sim2real_rl.envs.mujoco_env import MuJoCoQuadrupedEnv

    sim = MuJoCoQuadrupedEnv(max_episode_steps=2500)
    ctrl = TrackingTrotController()
    obs, _ = sim.reset(seed=42, cmd_vel=np.array([vx, 0.0, 0.0]))
    dt = sim.decimation * sim.model.opt.timestep
    velocity, error, lateral = [], [], []
    for k in range(2500):
        if k == stop_at:
            sim.cmd_vel[0] = 0.0
            x_stop = sim.data.qpos[0]
        act = ctrl.get_action(dt, sim.cmd_vel, obs)
        assert act.shape == (12,) and np.max(np.abs(act)) <= 1
        obs, _, terminated, truncated, info = sim.step(act)
        assert not terminated and truncated == (k == 2499)
        velocity.append(info["forward_vel"])
        error.append(abs(info["forward_vel"] - sim.cmd_vel[0]))
        lateral.append(sim.data.qpos[1])
    assert np.max(np.abs(lateral)) < 0.15
    assert np.mean(error) < 0.10
    if vx == 0 or stop_at is not None:
        assert np.array_equal(act, np.zeros(12))
        assert np.mean(np.abs(velocity[-250:])) < 0.01
        assert abs(sim.data.qpos[0] - (x_stop if stop_at else 0.0)) < 0.20
    else:
        assert abs(np.mean(velocity) - vx) < 0.04
        assert abs(sim.data.qpos[0] - 10.0) < 0.8
