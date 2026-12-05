"""Nominal native standup replay with command handoff and training-time action bounds."""

import mujoco
import numpy as np

from ..walk import robot
from ..walk.replay import DT, SUBSTEPS, WalkReplay
from . import assets


class RecoveryReplay(WalkReplay):
    def __init__(self, delay_ticks):
        xml, self.info = assets.load("real")
        super().__init__(xml, delay_ticks)
        limits = np.array([self.info["hard_limits"][n] for n in robot.ACTION_NAMES])
        limits[:, 0] += np.deg2rad([0 if n.endswith("_knee") else 5 for n in robot.ACTION_NAMES])
        limits[:, 1] -= np.deg2rad(5)
        self.servo_bounds = limits
        self.bounds = np.column_stack(
            (np.minimum(robot.BOUNDS[:, 0], limits[:, 0]), np.maximum(robot.BOUNDS[:, 1], limits[:, 1]))
        )

    @staticmethod
    def configure_contacts(spec):
        assets.add_hull_excludes(spec)
        for geom in spec.geoms:
            if "_collision" in geom.name:
                geom.condim = 3
                geom.priority = 1
                extremity = "foot_collision" in geom.name or geom.name in {
                    "right_elbow_collision",
                    "left_elbow_collision",
                }
                geom.friction[0] = 0.8 if extremity else 1.0

    def reset(self, command, start="home"):
        super().reset(command)
        self.recovering = start == "four-point"
        self.stable_ticks = 0
        if self.recovering:
            self.data.qpos[self.root : self.root + 7] = self.info["root_pos"] + self.info["root_quat"]
            pose = np.array([self.info["joint_pos"][n] for n in robot.MODEL_NAMES])
            self.data.qpos[self.motor.qpos_ids] = pose
            self.motor.reset(pose)
            self.targets.clear()
            self.targets.extend(pose.copy() for _ in range(self.delay_ticks))
            mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def policy_observation(self, obs):
        tilt = np.rad2deg(np.arccos(np.clip(-obs[5], -1.0, 1.0)))
        # Root angular qvel is expressed in the trunk frame. Actor gyro uses the IMU site.
        root_dof = self.model.joint("trunk_freejoint").dofadr.item()
        omega = np.linalg.norm(self.data.qvel[root_dof + 3 : root_dof + 5])
        height = self.data.qpos[self.root + 2] / self.info["stand_height"]
        upright = tilt < 15 and height > 0.85 and omega < 1
        self.stable_ticks = self.stable_ticks + 1 if upright else 0
        if tilt > np.clip(26 - 2.5 * omega, 15, 26) or height < 0.6:
            self.recovering = True
        elif self.stable_ticks >= round(0.2 / (DT * SUBSTEPS)):
            self.recovering = False
        result = obs.copy()
        if self.recovering:
            result[-3:] = 0.0
        return result
