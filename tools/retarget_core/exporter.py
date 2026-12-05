"""SuperMimic-native & mozi_rl MotionLibrary-compatible .npz exporter."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .robot_model import MoziV1Model


def _ensure_quat_continuity(quats_wxyz: np.ndarray) -> np.ndarray:
    out = np.asarray(quats_wxyz, dtype=np.float64).copy()
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    for t in range(1, out.shape[0]):
        flip = np.sum(out[t] * out[t - 1], axis=-1) < 0.0
        if out.ndim == 2:
            if flip:
                out[t] *= -1.0
        else:
            out[t, flip] *= -1.0
    return out


def _so3_central_diff_ang_vel(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
    rots = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    omega_mid = (rots[2:] * rots[:-2].inv()).as_rotvec() / (2.0 * dt)
    return np.vstack([omega_mid[:1], omega_mid, omega_mid[-1:]])


def export_supermimic_npz(
    output_path: str | Path,
    robot: MoziV1Model,
    *,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    contact: np.ndarray,
    fps: float = 50.0,
    metadata: dict | None = None,
) -> dict[str, np.ndarray]:
    """Run exact MuJoCo FK on robot_moziv1.1.xml and save SuperMimic-ready .npz."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root_pos = np.asarray(root_pos, dtype=np.float64)
    root_quat_wxyz = _ensure_quat_continuity(root_quat_wxyz)
    lo, hi = robot.joint_limits[:, 0], robot.joint_limits[:, 1]
    joint_pos = np.clip(np.asarray(joint_pos, dtype=np.float64), lo, hi)
    contact_i8 = np.asarray(contact, dtype=np.int8)

    mj_model = mujoco.MjModel.from_xml_path(str(robot.mjcf_path))
    mj_data = mujoco.MjData(mj_model)
    qids = [mj_model.joint(name).qposadr[0] for name in robot.joint_names]
    site_ids = [mj_model.site("right_foot").id, mj_model.site("left_foot").id]

    n, n_bodies = root_pos.shape[0], mj_model.nbody - 1
    body_pos_w = np.empty((n, n_bodies, 3), dtype=np.float64)
    body_quat_w = np.empty((n, n_bodies, 4), dtype=np.float64)
    foot_pos_w = np.empty((n, 2, 3), dtype=np.float64)

    for t in range(n):
        mj_data.qpos[:] = 0.0
        mj_data.qpos[:3] = root_pos[t]
        mj_data.qpos[3:7] = root_quat_wxyz[t]
        mj_data.qpos[qids] = joint_pos[t]
        mujoco.mj_forward(mj_model, mj_data)
        body_pos_w[t] = mj_data.xpos[1:]
        body_quat_w[t] = mj_data.xquat[1:]
        foot_pos_w[t] = mj_data.site_xpos[site_ids]

    body_quat_w = _ensure_quat_continuity(body_quat_w)
    dt = 1.0 / float(fps)
    joint_vel = np.gradient(joint_pos, dt, axis=0)
    root_lin_vel_w = np.gradient(root_pos, dt, axis=0)
    root_ang_vel_w = _so3_central_diff_ang_vel(root_quat_wxyz, dt)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0)
    body_ang_vel_w = np.stack([_so3_central_diff_ang_vel(body_quat_w[:, b, :], dt) for b in range(n_bodies)], axis=1)

    meta_dict = {
        "schema": "supermimic-moziv1-v2",
        "robot": "moziv1.1",
        "mjcf": robot.mjcf_path.name,
        "retargeter": "PyRoki spacetime LM + OmniRetarget Interaction Mesh",
        "fps": float(fps),
        "num_frames": int(n),
        "duration_s": float((n - 1) * dt),
        "num_dof": len(robot.joint_names),
        "includes_head": True,
        **(metadata or {}),
    }
    arrays: dict[str, np.ndarray] = {
        "fps": np.array([float(fps)], dtype=np.float32),
        "joint_names": np.array(robot.joint_names),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
        "root_pos_w": root_pos.astype(np.float32),
        "root_quat_w": root_quat_wxyz.astype(np.float32),
        "root_lin_vel_w": root_lin_vel_w.astype(np.float32),
        "root_ang_vel_w": root_ang_vel_w.astype(np.float32),
        "body_names": np.array(robot.body_names),
        "body_pos_w": body_pos_w.astype(np.float32),
        "body_quat_w": body_quat_w.astype(np.float32),
        "body_lin_vel_w": body_lin_vel_w.astype(np.float32),
        "body_ang_vel_w": body_ang_vel_w.astype(np.float32),
        "foot_pos_w": foot_pos_w.astype(np.float32),
        "contact": contact_i8,
        "metadata": np.array(json.dumps(meta_dict, ensure_ascii=False)),
    }
    np.savez_compressed(output_path, **arrays)
    return arrays
