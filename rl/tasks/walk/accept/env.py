"""Walk replay with the acceptance conditions: command latency, ankle gap, randomization, kicks and fall detection.

Physics, contacts and the HD1910M BAM law come from ``WalkReplay`` (5 ms step, 4 substeps per 20 ms policy step).
"""

import functools
import math
from pathlib import Path

import mujoco
import numpy as np

from .. import robot
from ..replay import DT, SUBSTEPS, WalkReplay

TRACE = Path(__file__).resolve().parents[1] / "training/latency_fw1130_us.txt"
FALL_HEIGHT = 0.064  # root height of a fall, as in walk training
FALL_GRAVITY_Z = -0.65  # projected gravity z above this = tilted past ~49 deg
CONTACT_DIST = 0.001
VIN_NOMINAL, VIN_RANGE = 7.7, (7.4, 8.0)
SAG_NOMINAL, SAG_RANGE = 0.12, (0.05, 0.2)
# Hidden ankle-pitch backlash: dead zone +-gap/2, outside it a spring k and damper GAP_C push it back.
GAP_C, GAP_ARMATURE, GAP_DAMPING, GAP_FRICTION = 0.02, 3e-4, 0.002, 0.002
GAPS = {"rigid": None, "gap3": (3.0, 3.0), "gap51": (5.0, 1.5)}  # (right, left) total gap in degrees
GAP_K = 2.0  # N m/rad
LEGS = ("hip", "knee", "ankle")


@functools.cache
def load_trace():
    trace = np.array([int(line) for line in TRACE.read_text().split()], dtype=float) / 1000.0
    if len(trace) != 4495 or (trace.min(), trace.max()) != (8.187, 12.238):
        raise ValueError(f"{TRACE} differs from the calibrated fw1130 trace")
    return trace


class Latency:
    """Command transport delay on the physics clock.

    ``ms`` is either a fixed delay or a measured trace replayed in order from a random start. Each delay is rounded
    stochastically to physics ticks, so 12 ms keeps its mean on the 5 ms clock. Commands never overtake each other,
    and every tick applies the newest command that has arrived (as in walk training).
    """

    def __init__(self, ms, rng):
        self.trace = np.atleast_1d(np.asarray(ms, dtype=float))
        self.rng = rng
        self.cursor = int(rng.integers(len(self.trace))) if len(self.trace) > 1 else 0
        self.pending = []  # (arrival tick, target), arrival non-decreasing
        self.tick = 0

    def issue(self, target):
        ms = self.trace[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.trace)
        ticks = ms / (DT * 1000.0)
        lower = math.floor(ticks)
        arrival = self.tick + lower + int(self.rng.random() < ticks - lower)
        if self.pending:
            arrival = max(arrival, self.pending[-1][0])
        self.pending.append((arrival, target))

    def current(self, applied):
        """Target applied at this tick (``applied`` = the target applied at the previous tick); advances the clock."""
        while self.pending and self.pending[0][0] <= self.tick:
            applied = self.pending.pop(0)[1]
        self.tick += 1
        return applied


class AcceptEnv(WalkReplay):
    """One acceptance rollout. ``seed`` 0 is the nominal robot; other seeds randomize the model and observations."""

    def __init__(self, seed=0, latency_ms=12.0, gap=None, gap_k=GAP_K, kp_scale=1.0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.randomize = seed > 0
        self.latency_ms = latency_ms
        self.gap = None if gap is None else np.radians(np.asarray(gap, dtype=float))
        self.gap_k = gap_k
        self.kp_scale = kp_scale
        self.bias = np.zeros(18)
        self.quiet = True  # observe() without bias or noise while WalkReplay sets up and resets
        super().__init__(delay_ticks=0)
        self.foot_bodies = [int(self.model.site_bodyid[s]) for s in self.feet]
        if self.gap is not None:
            ids = [self.model.joint(f"{side}_ankle_gap").id for side in ("right", "left")]
            self.gap_dofs = self.model.jnt_dofadr[ids]
            self.gap_qpos = self.model.jnt_qposadr[ids]
        legs = np.array([any(k in n for k in LEGS) for n in robot.MODEL_NAMES])
        self.motor.kp_fw = np.where(legs, self.motor.kp_fw * kp_scale, self.motor.kp_fw)
        if self.randomize:
            self._randomize_model()
        self.reset((0.0, 0.0, 0.0))

    def edit_spec(self, spec):
        if self.gap is None:
            return
        for side in ("right", "left"):
            joint = spec.body(f"{side}_ankle_pitch").add_joint()
            joint.name = f"{side}_ankle_gap"
            joint.type = mujoco.mjtJoint.mjJNT_HINGE
            joint.axis = list(spec.joint(f"{side}_ankle_pitch").axis)
            joint.armature = GAP_ARMATURE
            joint.frictionloss = GAP_FRICTION
            try:
                joint.damping = GAP_DAMPING
            except TypeError:  # newer MjSpec stores damping as a 3-vector
                joint.damping = [GAP_DAMPING, 0.0, 0.0]

    def _randomize_model(self):
        m, rng = self.model, self.rng
        scale = rng.uniform(0.96, 1.04, m.nbody)
        m.body_mass[:] *= scale
        m.body_inertia[:] *= scale[:, None]
        m.body_ipos[self.trunk] += rng.uniform(-0.002, 0.002, 3)
        m.geom_friction[:, 0] = rng.uniform(0.65, 1.0)
        m.dof_armature[self.motor.dof_ids] *= rng.uniform(0.9, 1.1, len(self.motor.dof_ids))
        self.motor.friction_scale = rng.uniform(0.9, 1.1)
        mujoco.mj_setConst(m, self.data)

    def reset(self, command):
        self.quiet = True
        super().reset(command)
        self.quiet = False
        rng = self.rng
        self.motor.vin = rng.uniform(*VIN_RANGE) if self.randomize else VIN_NOMINAL
        self.motor.vin_drop_gain = rng.uniform(*SAG_RANGE) if self.randomize else SAG_NOMINAL
        self.bias = rng.uniform(-0.006, 0.006, 18) if self.randomize else np.zeros(18)
        if self.randomize:
            self.data.qpos[self.motor.qpos_ids[1:]] += rng.uniform(-0.015, 0.015, 18)
            self.data.qvel[self.motor.dof_ids] = rng.uniform(-0.02, 0.02, len(self.motor.dof_ids))
            mujoco.mj_forward(self.model, self.data)
            self.data.qpos[self.root + 2] += 0.001 - self.data.site_xpos[self.feet, 2].min()
            mujoco.mj_forward(self.model, self.data)
        self.latency = Latency(self.latency_ms, np.random.default_rng([self.seed, 1]))
        self.applied = robot.HOME.copy()
        self.issued = robot.HOME.copy()
        self.steps = 0
        return self.observe()

    def observe(self):
        obs = super().observe()
        if self.quiet:
            return obs
        obs[6:24] += self.bias
        if self.randomize:
            rng = self.rng
            obs[:3] += rng.uniform(-0.025, 0.025, 3)
            obs[3:6] += rng.uniform(-0.015, 0.015, 3)
            obs[6:24] += rng.uniform(-0.005, 0.005, 18)
            obs[24:42] += rng.uniform(-0.15, 0.15, 18)
        return obs

    def kick(self, body_velocity):
        """Add a body-frame linear velocity to the trunk."""
        rot = self.data.xmat[self.trunk].reshape(3, 3)
        self.data.qvel[:3] += rot @ np.asarray(body_velocity, dtype=float)

    def step(self, action):
        raw = np.asarray(action)
        if raw.shape != (18,) or not np.isfinite(raw).all():
            raise ValueError("Expected 18 finite policy actions")
        target = np.clip(robot.HOME[1:] + robot.ACTION_SCALE * raw, *self.bounds.T)
        self.last_action = ((target - robot.HOME[1:]) / robot.ACTION_SCALE).astype(np.float32)
        self.issued = np.r_[robot.HOME[0], target]
        self.latency.issue(np.r_[robot.HOME[0], target - self.bias])
        for _ in range(SUBSTEPS):
            self.applied = self.latency.current(self.applied)
            self.motor.q_target[:] = self.applied
            self.motor.update(DT)
            if self.gap is not None:
                theta = self.data.qpos[self.gap_qpos]
                half = self.gap / 2.0
                dz = np.where(theta > half, theta - half, np.where(theta < -half, theta + half, 0.0))
                damping = GAP_C * self.data.qvel[self.gap_dofs] * (dz != 0)
                self.data.qfrc_applied[self.gap_dofs] = -self.gap_k * dz - damping
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        info = self.info()
        fell = info["height"] < FALL_HEIGHT or info["gravity"][2] > FALL_GRAVITY_Z or info["illegal_contact"]
        return self.observe(), bool(fell), info

    def info(self):
        contact = np.zeros(2, dtype=bool)
        illegal = False
        for c in self.data.contact[: self.data.ncon]:
            if c.dist > CONTACT_DIST:
                continue
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if b1 and b2:
                continue
            other = b1 or b2
            if other in self.foot_bodies:
                contact[self.foot_bodies.index(other)] = True
            else:
                illegal = True
        rot = self.data.xmat[self.trunk].reshape(3, 3)
        return {
            "velocity": rot.T @ self.data.qvel[self.root : self.root + 3],
            "yaw_rate": float(self.data.qvel[5]),
            "height": float(self.data.qpos[self.root + 2]),
            "gravity": rot.T @ np.array([0.0, 0.0, -1.0]),
            "contact": contact,
            "illegal_contact": illegal,
            "position": self.data.qpos[self.root : self.root + 3].copy(),
        }
