"""Optional live view of the diagnostic's running model. Never reads recorded frames or poses."""
import csv
import math
import time
import threading
import mujoco.viewer
import numpy as np


class LiveRun:
    def __init__(self, env, telemetry, ruler=False):
        self.log = open(telemetry, 'x', newline='') if telemetry else None
        if self.log:
            self.writer = csv.writer(self.log)
            self.writer.writerow('step sim_s x y z yaw_rad vx_body vx_world roll_rad pitch_rad FL FR RL RR torso_seen'.split())
        # Presentation only. Leave the MJCF file, actuators and physics unchanged.
        env.model.vis.headlight.ambient[:] = (.86, .89, .92)
        env.model.vis.headlight.diffuse[:] = (.89, .90, .94)
        env.model.vis.headlight.specular[:] = (.18, .18, .18)
        existing = set(threading.enumerate())
        self.window = mujoco.viewer.launch_passive(
            env.model, env.data, show_left_ui=True, show_right_ui=False)
        # On Linux launch_passive starts a daemon. close() requests exit
        # asynchronously, so let it release its GL context before Python exits.
        self.viewer_threads = [t for t in threading.enumerate()
                               if t not in existing and t.daemon]
        if ruler:
            self.add_ruler()
        self.focus(env.data)
        self.window.sync(state_only=True)
        print('MuJoCo viewer connected to the running model', flush=True)
        time.sleep(1.7)  # give the window manager time to position the viewer
        self.wall0 = time.monotonic()
        self.last = self.wall0

    def add_ruler(self):
        """Static world X guide in the viewer only. No simulation geoms."""
        with self.window.lock():
            scene = self.window.user_scn
            gold = np.array([1.0, 0.70, 0.20, 1.0], dtype=np.float32)

            def stripe(x, half_length, half_width):
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    geom, mujoco.mjtGeom.mjGEOM_BOX,
                    np.array([half_length, half_width, 0.0005]),
                    np.array([x, 0.0, 0.001]), np.eye(3).ravel(), gold,
                )
                scene.ngeom += 1

            stripe(6.0, 7.0, 0.002)
            for x in range(14):
                stripe(x, 0.004, 0.060)

    def focus(self, data):
        with self.window.lock():
            cam = self.window.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [data.qpos[0], data.qpos[1], .231]
            cam.distance = 1.07
            cam.azimuth = 114.0
            cam.elevation = -21.0

    def update(self, step, env, info, torso, roll, pitch):
        m = env.data
        t = float(m.time)
        x, y, z = m.qpos[:3]
        w, a, b, c = m.qpos[3:7]
        yaw = math.atan2(2*(w*c+a*b), 1-2*(b*b+c*c))
        feet = [int(v) for v in info['foot_contacts']]
        if self.log:
            self.writer.writerow([step, t, x, y, z, yaw, info['forward_vel'], m.qvel[0], roll, pitch, *feet, int(torso)])
        if step % 5 == 0:
            if not self.window.is_running():
                raise RuntimeError('The native viewer was closed before the simulation ended')
            self.focus(m)
            self.window.sync(state_only=True)
            # Pace live integration at most 0.8 simulated s per wall s, with no frame skipping.
            time.sleep(max(0., self.last + .05 - time.monotonic()))
            self.last = time.monotonic()
        if step % 25 == 0:
            if self.log:
                self.log.flush()
            print('STEP', step, f'{t:.2f} {x:.3f} {y:.3f} {z:.3f}',
                  f"{info['forward_vel']:.3f} {math.degrees(yaw):.1f}",
                  ''.join(map(str, feet)), int(torso), flush=True)

    def finish(self):
        if self.log:
            self.log.close()
        print('Live integration wall time %.3f s' % (time.monotonic()-self.wall0), flush=True)
        time.sleep(3.0)
        self.window.close()
        for thread in self.viewer_threads:
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError('MuJoCo viewer did not finish shutdown')
