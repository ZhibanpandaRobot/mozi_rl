"""Deterministic, single-robot walk replay at 50 Hz with 200 Hz native MuJoCo physics."""

import json
from collections import deque

import mujoco
import numpy as np

from tools.sim2sim import BamM6Hd1910MController

from . import robot

DT = 0.005
SUBSTEPS = 4
# Two physics ticks of transport delay, fixed across both reference cases.
DELAY_TICKS = 2


class WalkReplay:
    def __init__(self, xml=robot.XML, delay_ticks=DELAY_TICKS):
        self.delay_ticks = delay_ticks
        self.bounds = robot.BOUNDS
        self.servo_bounds = robot.BOUNDS
        spec = mujoco.MjSpec.from_file(str(xml))
        spec.option.timestep = DT
        spec.option.iterations = 10
        spec.option.ls_iterations = 20
        spec.option.ccd_iterations = 100
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[1.0, 0.0, 0.0001]
        )
        self.configure_contacts(spec)
        self.edit_spec(spec)
        for joint in spec.joints:
            if joint.name in robot.KP:
                joint.solref_friction = [-50000, -200]
                joint.solimp_friction = [0.99, 0.9999, 0.001, 0.5, 2]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.motor = BamM6Hd1910MController(
            json.loads(robot.BAM.read_text()),
            list(robot.MODEL_NAMES),
            self.model,
            self.data,
            kp_fw=np.array([robot.KP[n] for n in robot.MODEL_NAMES]),
        )
        if self.model.nu != len(robot.MODEL_NAMES) or any(
            self.model.joint(n).id != joint for n, joint in zip(robot.MODEL_NAMES, self.motor.jnt_ids, strict=True)
        ):
            raise ValueError("MJCF actuator/joint mapping differs from the walk contract")
        self.gyro = self.model.sensor("imu_ang_vel").id
        self.trunk = self.model.body("trunk").id
        self.feet = [self.model.site(n).id for n in ("right_foot", "left_foot")]
        self.root = self.model.joint("trunk_freejoint").qposadr.item()
        self.reset((0.0, 0.0, 0.0))

    @staticmethod
    def configure_contacts(spec):
        for geom in spec.geoms:
            if "_collision" in geom.name:
                geom.condim = 1
            if "_foot_collision" in geom.name:
                geom.condim = 4
                geom.priority = 1
                geom.friction = [0.8, 0.011, 0.0001]

    def edit_spec(self, spec):
        """Subclass hook: change the MuJoCo spec before it is compiled."""

    def reset(self, command):
        self.command = np.asarray(command, dtype=np.float32).copy()
        if self.command.shape != (3,) or not np.isfinite(self.command).all():
            raise ValueError("Expected finite (vx, vy, yaw rate)")
        mujoco.mj_resetData(self.model, self.data)
        self.model.dof_frictionloss[self.motor.dof_ids] = self.motor.friction_base
        self.model.dof_damping[self.motor.dof_ids] = self.motor.friction_viscous
        self.data.qpos[self.motor.qpos_ids] = robot.HOME
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[self.root + 2] += 0.001 - self.data.site_xpos[self.feet, 2].min()
        mujoco.mj_forward(self.model, self.data)
        self.motor.reset(robot.HOME)
        self.targets = deque(robot.HOME.copy() for _ in range(self.delay_ticks))
        self.last_action = np.zeros(18, dtype=np.float32)
        return self.observe()

    def observe(self):
        gravity = -self.data.xmat[self.trunk].reshape(3, 3)[2]
        return np.concatenate(
            (
                self.data.sensor(self.gyro).data,
                gravity,
                self.data.qpos[self.motor.qpos_ids[1:]] - robot.HOME[1:],
                self.data.qvel[self.motor.dof_ids[1:]],
                self.last_action,
                self.command,
            )
        ).astype(np.float32)

    def step(self, action):
        raw = np.asarray(action)
        if raw.shape != (18,) or not np.isfinite(raw).all():
            raise ValueError("Expected 18 finite policy actions")
        target = np.clip(robot.HOME[1:] + robot.ACTION_SCALE * raw, *self.bounds.T)
        self.last_action = ((target - robot.HOME[1:]) / robot.ACTION_SCALE).astype(np.float32)
        issued = np.r_[robot.HOME[0], np.clip(target, *self.servo_bounds.T)]
        for _ in range(SUBSTEPS):
            self.targets.append(issued)
            self.motor.q_target[:] = self.targets.popleft()
            self.motor.update(DT)
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self.observe(), issued


def validate_metadata(session):
    meta = session.get_modelmeta().custom_metadata_map
    if (
        tuple(meta["joint_names"].split(",")) != robot.MODEL_NAMES
        or float(meta["action_scale"]) != robot.ACTION_SCALE
        or meta["observation_names"] != robot.OBSERVATION_NAMES
        or meta["command_names"] != "twist"
    ):
        raise ValueError("ONNX metadata differs from the walk contract")
    # Accept default positions serialized to three decimal places by earlier exporters.
    np.testing.assert_allclose(np.fromstring(meta["default_joint_pos"], sep=","), robot.HOME, atol=0.0005, rtol=0.0)
    expected = ([1, robot.OBS_DIM], [1, robot.ACTION_DIM])
    if (session.get_inputs()[0].shape, session.get_outputs()[0].shape) != expected:
        raise ValueError("Expected a 63-input, 18-output actor")


def compare_rollouts(policy, session, steps, trace_path):
    import torch

    validate_metadata(session)
    env = WalkReplay()
    trace = {"joint_names": robot.MODEL_NAMES, "policy_dt": DT * SUBSTEPS}
    max_error = 0.0
    for case, vx in (("stand", 0.0), ("forward", 0.1)):
        obs = env.reset((vx, 0.0, 0.0))
        rows = []
        for _ in range(steps):
            raw = policy.actions(torch.from_numpy(obs[None])).numpy()[0]
            (reference,) = session.run(None, {session.get_inputs()[0].name: obs[None]})
            if reference.shape != (1, 18) or not np.isfinite(reference).all():
                raise ValueError("Invalid reference action")
            next_obs, target = env.step(raw)
            if not np.isfinite(next_obs).all():
                raise ValueError("Nonfinite simulation observation")
            rows.append((obs, raw, reference[0], env.last_action, target, env.data.qpos[:3].copy()))
            obs = next_obs
        columns = ("obs", "pt_action", "onnx_action", "bounded_action", "target_rad", "root_xyz")
        for field, array in zip(columns, zip(*rows, strict=True), strict=True):
            trace[f"{case}_{field}"] = np.stack(array)
        error = np.abs(trace[f"{case}_pt_action"] - trace[f"{case}_onnx_action"]).max()
        max_error = max(max_error, error)
        print(f"{case}: {steps} steps, max action error {error:.8g}, final xyz {rows[-1][-1]}")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("xb") as out:
        np.savez_compressed(out, **trace)
    if max_error >= 1e-4:
        raise ValueError(f"Rollout action error {max_error} exceeds tolerance")
