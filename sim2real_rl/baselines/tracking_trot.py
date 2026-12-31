"""Straight-line classical trot for the supplied 12-DoF MuJoCo model."""
import math

import numpy as np

from .trot_controller import AnalyticalTrotController


class TrackingTrotController:
    """Feedforward speed and relative heading hold on a level surface.

    Call reset once per episode. Inputs are a body-frame forward command and
    the existing body gyro / projected gravity. No pose or linear velocity
    measurements are used. Heading integration assumes an unbiased gyro.
    """

    phase_lead = 0.125  # retract before touchdown, in cycles
    heading_gain = 2.5  # rad/s per rad of relative yaw
    max_turn = 0.45    # rad/s
    acceleration = 2.0  # m/s^2

    def __init__(self):
        # 40 control ticks per stride. Keep the raised foot within the
        # available knee travel under the existing +/-0.25 rad action scale.
        self.ik = AnalyticalTrotController(
            stride_frequency=3.125, step_height=0.036, nominal_height=0.316
        )
        self.reset()

    def reset(self):
        self.time = self.speed = self.heading = 0.0

    def get_action(self, dt, cmd_vel, observation):
        """Track 0.05 to 0.60 m/s or ramp to stand for a zero command."""
        vx, vy, wz = cmd_vel
        if vy != 0 or wz != 0 or not (vx == 0 or 0.05 <= vx <= 0.60):
            raise ValueError("Expected straight forward speed in [0.05, 0.60] or zero")
        _, q, r, _, gy, gz = observation[:6]
        if dt <= 0 or not all(map(math.isfinite, (dt, q, r, gy, gz))):
            raise ValueError("Invalid control period or inertial observation")

        # ZYX yaw rate from body rates (q, r) and body-frame unit gravity.
        yaw_rate = -(q * gy + r * gz) / max(0.2, gy * gy + gz * gz)
        self.heading += yaw_rate * dt
        dv = self.acceleration * dt
        self.speed += min(dv, max(-dv, vx - self.speed))
        if self.speed < 1e-6:
            self.time = 0.0
            return np.zeros(12)  # stand at the environment's nominal pose

        self.time += dt
        phase = (self.time * self.ik.stride_frequency) % 1.0
        scale = min(1.0, self.speed / 0.05)
        turn = max(-self.max_turn, min(self.max_turn, -self.heading_gain * self.heading)) * scale
        # A half-cycle stance covers 2 * half_stride. The empirical offset
        # and slope account for finite contact time and PD tracking lag.
        quarter_period = self.ik.stride_period / 4
        allowance = (0.015 + 0.005 * self.speed) * scale
        targets = []
        for leg in range(4):  # FL, FR, RL, RR
            left = leg % 2 == 0
            side = 1 if left else -1
            fore = 1 if leg < 2 else -1
            p = (phase + (0.5 if leg in (1, 2) else 0)) % 1.0
            sweep = (p + self.phase_lead) % 1.0
            if sweep < 0.5:
                s = 2 * sweep
                u = 2 * s - 1 - math.sin(math.tau * s) / math.pi
            else:
                u = 4 * (1 - sweep) - 1
            # Rigid-body velocity at each foot, v + omega x r. The hip
            # offsets are +/-0.19 m fore/aft and +/-0.10 m lateral.
            dx = (self.speed - turn * side * (0.10 + self.ik.l_hip)) * quarter_period
            dy = turn * fore * 0.19 * quarter_period
            x = -0.008 * scale + u * (dx + allowance)
            y = side * self.ik.l_hip + u * dy
            lift = max(0.0, math.sin(math.tau * p))
            z = -self.ik.nominal_height + self.ik.step_height * scale * lift
            targets.extend(self.ik.compute_leg_ik([x, y, z], is_left=left))
        return np.clip((targets - self.ik.q_nominal) / self.ik.action_scale, -1, 1)
