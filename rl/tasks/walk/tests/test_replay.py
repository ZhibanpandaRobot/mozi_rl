"""Check nontrivial sensor frames and the named MJCF wiring independently of actor parity."""

import unittest

import mujoco
import numpy as np

from rl.tasks.walk import robot
from rl.tasks.walk.replay import WalkReplay


class TestWalkReplay(unittest.TestCase):
    def test_observation_frames_and_joint_order(self):
        env = WalkReplay()
        obs = env.reset((0.1, 0.0, 0.0))
        np.testing.assert_allclose(obs, np.r_[np.zeros(5), -1.0, np.zeros(54), 0.1, 0.0, 0.0], atol=1e-7)
        # Tilt around x and give the free joint a body-frame angular velocity.
        env.data.qpos[3:7] = [np.cos(0.15), np.sin(0.15), 0.0, 0.0]
        env.data.qvel[3:6] = [1.0, 2.0, 3.0]
        offsets = np.arange(1, 19) * 0.002
        for name, offset in zip(robot.ACTION_NAMES, offsets, strict=True):
            env.data.joint(name).qpos[0] += offset
            env.data.joint(name).qvel[0] = -offset
        mujoco.mj_forward(env.model, env.data)
        # Site quaternion in the walk MJCF is (0.5,-0.5,-0.5,0.5) relative to the trunk.
        obs = env.observe()
        np.testing.assert_allclose(obs[:3], [2.0, -3.0, -1.0], atol=1e-6)
        np.testing.assert_allclose(obs[3:6], [0.0, -np.sin(0.3), -np.cos(0.3)], atol=1e-6)
        np.testing.assert_allclose(obs[6:24], offsets, atol=1e-7)
        np.testing.assert_allclose(obs[24:42], -offsets, atol=1e-7)

    def test_named_targets_bounds_history_and_reset(self):
        env = WalkReplay()

        def run():
            initial = env.reset((0.0, 0.0, 0.0))
            np.testing.assert_allclose(initial[42:60], 0.0)
            # Saturate both sides of the arm envelope and knee margins.
            action = np.linspace(-0.09, 0.08, 18)
            action[[0, 1, 6, 9, 10, 15]] = [9, -9, -9, -9, 9, 9]
            obs, targets = env.step(action)
            expected = dict(zip(robot.ACTION_NAMES, robot.HOME[1:] + action, strict=True))
            expected.update(
                right_shoulder_pitch=np.deg2rad(30),
                right_shoulder_roll=np.deg2rad(-25),
                right_knee=np.deg2rad(-9),
                left_shoulder_pitch=np.deg2rad(-30),
                left_shoulder_roll=np.deg2rad(25),
                left_knee=np.deg2rad(139),
                head=0.0,
            )
            for i, name in enumerate(robot.MODEL_NAMES):
                self.assertAlmostEqual(targets[i], expected[name])
                self.assertAlmostEqual(env.motor.q_target[i], expected[name])
                self.assertEqual(env.model.actuator(name).trnid[0], env.model.joint(name).id)
            np.testing.assert_allclose(obs[42:60], targets[1:] - robot.HOME[1:], atol=1e-7)
            return obs

        np.testing.assert_array_equal(run(), run())
