"""Regenerate assets/robot_standup.json from the robot MJCF.

The four-point start keeps its joint pose; its root pose is found by lowering the robot until it touches the floor and
letting it settle for SETTLE_S with the servos holding the pose (native MuJoCo + HD1910M BAM, no policy).

    python -m rl.tasks.standup.calibrate
"""

import json

import mujoco
import numpy as np

from ..walk import robot
from ..walk.replay import DT
from . import assets
from .replay import RecoveryReplay

SETTLE_S = 3.0


def stand_height(model, data):
    """Root height that puts the lower foot site 1 mm above the floor at HOME (the walk training rule)."""
    mujoco.mj_resetData(model, data)
    for name, value in zip(robot.MODEL_NAMES, robot.HOME, strict=True):
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)
    return float(data.qpos[2] + 0.001 - min(data.site(n).xpos[2] for n in ("left_foot", "right_foot")))


def touches_floor(env):
    floor = env.model.geom("floor").id
    return any(floor in (c.geom1, c.geom2) for c in env.data.contact[: env.data.ncon])


def settle(env, pose, quat):
    model, data = env.model, env.data
    mujoco.mj_resetData(model, data)
    model.dof_frictionloss[env.motor.dof_ids] = env.motor.friction_base
    model.dof_damping[env.motor.dof_ids] = env.motor.friction_viscous
    data.qpos[env.motor.qpos_ids] = pose
    data.qpos[env.root + 3 : env.root + 7] = quat
    data.qpos[env.root + 2] = 0.3
    mujoco.mj_forward(model, data)
    while not touches_floor(env):
        data.qpos[env.root + 2] -= 0.0005
        mujoco.mj_forward(model, data)
    data.qpos[env.root + 2] += 0.001
    mujoco.mj_forward(model, data)
    env.motor.reset(pose)
    env.motor.q_target[:] = pose
    for _ in range(round(SETTLE_S / DT)):
        env.motor.update(DT)
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    root = data.qpos[env.root : env.root + 7].copy()
    joint_err = np.rad2deg(np.abs(data.qpos[env.motor.qpos_ids] - pose)).max()
    return root, float(np.abs(data.qvel).max()), float(joint_err), data.subtree_com[env.trunk].copy()


def main():
    _, old = assets.load("real")
    model = mujoco.MjModel.from_xml_path(str(robot.XML))
    hard = {n: [round(float(x), 4) for x in model.jnt_range[model.joint(n).id]] for n in robot.MODEL_NAMES}
    env = RecoveryReplay(delay_ticks=0)
    pose = np.array([old["joint_pos"][n] for n in robot.MODEL_NAMES])
    root, max_qvel, joint_err, com = settle(env, pose, np.asarray(old["root_quat"]))
    data = mujoco.MjData(model)
    result = dict(
        robot="real",
        xml=robot.XML.relative_to(robot.ROOT).as_posix(),
        mass_kg=float(model.body_mass.sum()),
        root_pos=[0.0, 0.0, float(root[2])],  # spawn at the origin; only the settled height and attitude matter
        root_quat=(root[3:] / np.linalg.norm(root[3:])).tolist(),
        joint_pos=old["joint_pos"],
        start_trunk_height=float(root[2]),
        start_com=com.tolist(),
        stand_height=stand_height(model, data),
        hard_limits=hard,
        hull_excludes_added=[list(pair) for pair in assets.HULL_EXCLUDES],
        settle_s=SETTLE_S,
        settle_max_qvel=max_qvel,
        settle_joint_err_deg=joint_err,
    )
    assets.CALIBRATION.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("mass_kg", "root_pos", "root_quat", "stand_height", "settle_max_qvel")}))


if __name__ == "__main__":
    main()
