"""Acceptance environment: latency scheduling, ankle gap, randomization and grading."""

import unittest

import numpy as np

from rl.tasks.walk import robot
from rl.tasks.walk.accept import suite
from rl.tasks.walk.accept.env import AcceptEnv, Latency, load_trace


def arrivals(ms, steps, seed=0):
    """Tick at which each of `steps` commands (issued every 4 ticks) is first applied."""
    link = Latency(ms, np.random.default_rng(seed))
    applied, first = -1, {}
    for step in range(steps):
        link.issue(step)
        for _ in range(4):
            tick = link.tick
            applied = link.current(applied)
            first.setdefault(applied, tick)
    return np.array([first[s] - 4 * s for s in range(steps - 2) if s in first])


class TestAccept(unittest.TestCase):
    def test_fixed_latency_keeps_its_mean_on_the_5ms_clock(self):
        np.testing.assert_array_equal(arrivals(10.0, 50), 2)
        np.testing.assert_array_equal(arrivals(20.0, 50), 4)
        delays = arrivals(12.0, 2000)
        self.assertEqual(set(delays), {2, 3})
        self.assertAlmostEqual(delays.mean() * 5.0, 12.0, delta=0.3)

    def test_trace_replays_the_calibrated_fw1130_delays(self):
        trace = load_trace()
        self.assertEqual(len(trace), 4495)
        delays = arrivals(trace, 2000, seed=3)
        self.assertTrue(set(delays) <= {1, 2, 3})
        self.assertAlmostEqual(delays.mean() * 5.0, trace.mean(), delta=0.3)

    def test_gap_joints_and_randomized_reset(self):
        env = AcceptEnv(seed=1, latency_ms=12.0, gap=(5.0, 1.5))
        self.assertEqual(env.model.nq, AcceptEnv(seed=0).model.nq + 2)
        obs = env.reset((0.1, 0.0, 0.0))
        self.assertEqual(obs.shape, (robot.OBS_DIM,))
        np.testing.assert_allclose(obs[60:], [0.1, 0.0, 0.0])
        for _ in range(25):
            obs, fell, info = env.step(np.zeros(18))
        self.assertFalse(fell)
        self.assertTrue(info["contact"].all())
        self.assertTrue(np.isfinite(obs).all())

    def test_seed_zero_is_deterministic(self):
        def run():
            env = AcceptEnv(seed=0, latency_ms=load_trace())
            env.reset((0.0, 0.0, 0.0))
            for _ in range(10):
                env.step(np.full(18, 0.05))
            return env.data.qpos.copy()

        np.testing.assert_array_equal(run(), run())

    def test_graded_case_count_and_grading(self):
        graded = [c for c in suite.cases((12, 16, 20), 2) if c["kind"] not in suite.DIAG_KINDS]
        self.assertEqual(len(graded), 120)
        row = dict(kind="speed", cmd=[0.2, 0.0, 0.0], result=dict(fell=False, vx=0.25, double_support=0.1))
        self.assertEqual(len(suite.grade(row)), 1)
        row["result"]["vx"] = 0.22
        self.assertEqual(suite.grade(row), [])
        row["result"].update(fell=True, fell_at=3.0)
        self.assertEqual(len(suite.grade(row)), 1)


if __name__ == "__main__":
    unittest.main()
