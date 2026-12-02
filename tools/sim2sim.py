#!/usr/bin/env python3
"""Replay MOZI policies in native MuJoCo. Select a model by its JSON description or motion name.

    python tools/sim2sim.py --policy path/to/policy.json --headless
    python tools/sim2sim.py --motion_name popping_c01
    python tools/sim2sim.py --motion_name popping_c01 --stress

With no arguments the interactive picker offers available motion runs. Pin a timestamp with --run."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

# =============================================================================
# Leave the model unset to choose a run by motion name or from the menu.
# =============================================================================
ONNX_PATH: str | None = None
ROBOT_XML: str = "model/mjcf/robot_moziv1.0.xml"
BAM_JSON: str = "bam/1910_hd1910A_sts3215.json"

# Optional reference NPZ. Leave unset to read the embedded ONNX motion.
MOTION_NPZ: str | None = None

# Read actuator delay from the ONNX metadata or the training manifest unless overridden.
DELAY_MS: float | None = None    # Use the trained delay, e.g. 16 or 52 ms, or supply a numeric override.
DEFAULT_FALLBACK_DELAY_MS: float = 16.0  # Default for older exports without delay metadata, matching apply-on-arrival firmware.
VIN_NOMINAL: float = 7.7         # Nominal battery voltage in volts. Training range 7.4 to 8.0.
VIN_DROP_GAIN: float = 0.12      # Voltage sag coefficient in V/Nm. Training range 0.05 to 0.20.
VIN_MIN: float = 7.0             # Minimum battery voltage in volts.
KP_FW: float = 5.0               # STS3215 default firmware position-loop gain.

# Playback controls
# LOOP_MODE:
# "seamless" wraps the reference to the first frame while preserving physical state and accumulated yaw.
# "reset" restores the first-frame state at the end of each cycle.
# "hold" keeps the final reference frame.
LOOP_MODE: str = "seamless"
AUTO_RESET_ON_FALL: bool = True  # Reset after a fall to continue playback.
FALL_PAUSE_SEC: float = 0.4      # Pause after a fall before resetting, in seconds.
PLAYBACK_SPEED: float = 1.0      # Playback rate. 1.0 runs at real-time 50 Hz and 0.5 runs at half speed.
CAMERA_TRACK_ROOT: bool = True   # Follow the horizontal position of the trunk with the camera.

# Default to ONNX action_clip or 3.0 for legacy exports. Zero disables clipping.
ACTION_CLIP: float | None = None

# Gyroscope frame. "auto" reads the model contract, "trunk" and "imu" select explicit frames.
GYRO_FRAME: str = "auto"

# =============================================================================
# Constants and asset paths
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
DT = 0.004           # Physics timestep at 250 Hz.
DECIMATION = 5       # Policy control rate at 50 Hz.
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
FOOT_BODIES = ("foot", "foot_2")
GRID_CELL = 0.05     # Floor checkerboard cell size in metres.


def _resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    candidate = REPO_ROOT / p
    return candidate.resolve()


# =============================================================================
# Math helpers using the MuJoCo and mjlab wxyz quaternion convention.
# =============================================================================
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions of shape (..., 4) to rotation matrices of shape (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.clip(norm, 1e-12, None)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def yaw_from_quat(q: np.ndarray) -> float:
    """Extract yaw about the world Z axis from a wxyz quaternion, in radians."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def rot_z_mats(yaws: np.ndarray) -> np.ndarray:
    """Convert N yaw angles to rotations about Z, with shape (N, 3, 3)."""
    c = np.cos(yaws)
    s = np.sin(yaws)
    R = np.zeros((len(yaws), 3, 3), dtype=np.float64)
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1.0
    return R


def relative_ori_rot6d(
    root_mat: np.ndarray,
    target_quats: np.ndarray,
    yaw_shifts: np.ndarray | None = None,
    *,
    yaw_align: str = "none",
) -> np.ndarray:
    """Express target anchor orientations relative to the base as N flattened 6D rotations. In current-yaw mode, align the first reference yaw to the current ZYX heading to remove sensitivity to absolute yaw drift."""
    tgt_mats = quat_to_mat(target_quats)  # (N, 3, 3)
    eff_shifts = None if yaw_shifts is None else np.asarray(yaw_shifts, dtype=np.float64)
    if yaw_align == "current":
        yaw_r = float(np.arctan2(root_mat[1, 0], root_mat[0, 0]))
        yaw_0 = yaw_from_quat(target_quats[0]) + (float(eff_shifts[0]) if eff_shifts is not None else 0.0)
        base = np.zeros(len(target_quats), dtype=np.float64) if eff_shifts is None else eff_shifts
        eff_shifts = base + (yaw_r - yaw_0)
    elif yaw_align != "none":
        raise ValueError(f"Unsupported yaw_align={yaw_align!r}")
    if eff_shifts is not None:
        tgt_mats = np.einsum("nij,njk->nik", rot_z_mats(eff_shifts), tgt_mats)
    rel_mats = np.einsum("ij,njk->nik", root_mat.T, tgt_mats)  # R_robot^T @ R_target
    return rel_mats[:, :, :2].reshape(-1).astype(np.float32)


# =============================================================================
# NumPy implementation of the BAM M6 STS3215 equations used by bam.mjlab.BamActuator.
# =============================================================================
class BamM6Sts3215Controller:
    """Apply the BAM M6 STS3215 actuator law using NumPy."""

    ERROR_GAIN = 0.166
    ERROR_GAIN_RATIO = 1.0
    MAX_PWM = 0.97

    def __init__(
        self,
        bam_params: dict[str, Any],
        joint_names: list[str],
        mj_model: Any,
        mj_data: Any,
        *,
        kp_fw: float | np.ndarray = KP_FW,
        vin: float = VIN_NOMINAL,
        vin_drop_gain: float = VIN_DROP_GAIN,
        vin_min: float = VIN_MIN,
        friction_scale: float = 1.0,
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        self.p = bam_params
        self.model = mj_model
        self.data = mj_data
        kp_arr = np.asarray(kp_fw, dtype=np.float64)
        self.kp_fw: float | np.ndarray = float(kp_arr) if kp_arr.ndim == 0 else kp_arr.copy()
        self.vin = float(vin)
        self.vin_drop_gain = float(vin_drop_gain)
        self.vin_min = float(vin_min)
        self.friction_scale = float(friction_scale)

        self.joint_names = list(joint_names)
        self.act_ids = np.array(
            [mj_model.actuator(n).id for n in self.joint_names], dtype=np.int64
        )
        self.jnt_ids = np.array(
            [mj_model.actuator(n).trnid[0] for n in self.joint_names], dtype=np.int64
        )
        self.qpos_ids = mj_model.jnt_qposadr[self.jnt_ids].astype(np.int64)
        self.dof_ids = mj_model.jnt_dofadr[self.jnt_ids].astype(np.int64)

        self.kt = float(bam_params["kt"])
        self.R = float(bam_params["R"])
        self.max_velocity = float(bam_params.get("max_velocity", 100.0))
        self.friction_base = float(bam_params["friction_base"])
        self.friction_stribeck = float(bam_params["friction_stribeck"])
        self.load_motor = float(bam_params["load_friction_motor"])
        self.load_ext = float(bam_params["load_friction_external"])
        self.load_motor_sb = float(bam_params["load_friction_motor_stribeck"])
        self.load_ext_sb = float(bam_params["load_friction_external_stribeck"])
        self.load_motor_q = float(bam_params["load_friction_motor_quad"])
        self.load_ext_q = float(bam_params["load_friction_external_quad"])
        self.dtheta_sb = float(bam_params["dtheta_stribeck"])
        self.alpha = float(bam_params["alpha"])
        self.friction_viscous = float(bam_params["friction_viscous"])

        self.q_target = np.zeros(len(self.joint_names), dtype=np.float64)
        self.q_target_smooth = np.zeros(len(self.joint_names), dtype=np.float64)
        self._prev_motor_torque = np.zeros(len(self.joint_names), dtype=np.float64)

    def reset(self, q_init: np.ndarray) -> None:
        q = np.asarray(q_init, dtype=np.float64).copy()
        self.q_target[:] = q
        self.q_target_smooth[:] = q
        self._prev_motor_torque[:] = 0.0

    def _dof_friction_forces(self) -> np.ndarray:
        """Read the previous MuJoCo constraint solver's DOF friction forces on the controlled joints."""
        out = np.zeros(len(self.dof_ids), dtype=np.float64)
        nefc = int(self.data.nefc)
        if nefc == 0:
            return out
        cnstr_type = int(self._mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
        efc_type = self.data.efc_type[:nefc]
        efc_id = self.data.efc_id[:nefc]
        efc_force = self.data.efc_force[:nefc]
        mask = efc_type == cnstr_type
        if not np.any(mask):
            return out
        f_ids = efc_id[mask]
        f_vals = efc_force[mask]
        for i, dof in enumerate(self.dof_ids):
            hits = f_ids == dof
            if np.any(hits):
                out[i] = float(np.sum(f_vals[hits]))
        return out

    def update(self, dt: float) -> None:
        """Update motor torque and the joint friction budget using the BAM M6 STS3215 model."""
        q = self.data.qpos[self.qpos_ids]
        dq = self.data.qvel[self.dof_ids]

        # Apply battery voltage sag.
        load = float(np.sum(np.abs(self._prev_motor_torque)))
        vin_eff = max(self.vin_min, self.vin - self.vin_drop_gain * load)

        # Apply the STS3215 firmware position loop and target velocity limit.
        max_step = self.max_velocity * dt
        self.q_target_smooth = np.clip(
            self.q_target,
            self.q_target_smooth - max_step,
            self.q_target_smooth + max_step,
        )
        duty = np.clip(
            (self.q_target_smooth - q) * self.kp_fw * self.ERROR_GAIN * self.ERROR_GAIN_RATIO,
            -self.MAX_PWM,
            self.MAX_PWM,
        )
        volts = vin_eff * duty

        # Apply the DC motor equation including back EMF.
        motor_torque = (self.kt * volts - (self.kt ** 2) * dq) / self.R
        self.data.ctrl[self.act_ids] = motor_torque

        # Combine load and previous motor torque with directional, Stribeck and quadratic friction.
        qfrc_friction = self._dof_friction_forces()
        ext_torque = (
            -self.data.qfrc_bias[self.dof_ids]
            + self.data.qfrc_constraint[self.dof_ids]
            - qfrc_friction
        )
        prev_act_torque = self.data.qfrc_actuator[self.dof_ids]

        stribeck = np.exp(-((np.abs(dq) / self.dtheta_sb) ** self.alpha))
        gb_lin = np.abs(ext_torque * self.load_ext - prev_act_torque * self.load_motor)
        gb_sb = np.abs(ext_torque * self.load_ext_sb - prev_act_torque * self.load_motor_sb)

        frictionloss = (
            self.friction_base
            + gb_lin
            + stribeck * self.friction_stribeck
            + gb_sb * stribeck
        )
        enable_quad = (np.sign(ext_torque) != np.sign(prev_act_torque)).astype(np.float64)
        abs_ext = np.abs(ext_torque)
        abs_mot = np.abs(prev_act_torque)
        quad_term = (
            (abs_ext < abs_mot).astype(np.float64) * (self.load_ext_q * abs_ext ** 2)
            + (abs_ext > abs_mot).astype(np.float64) * (self.load_motor_q * abs_mot ** 2)
        )
        frictionloss = (frictionloss + stribeck * quad_term * enable_quad) * self.friction_scale

        self.model.dof_frictionloss[self.dof_ids] = frictionloss
        self.model.dof_damping[self.dof_ids] = self.friction_viscous
        self._prev_motor_torque = motor_torque.copy()


# =============================================================================
# Build the MOZI V1.0 scene using the robot and MoziSts3215BamCfg settings.
# =============================================================================
def build_mozi_model(
    robot_xml: Path,
    bam_params: dict[str, Any],
    tree_joint_names: tuple[str, ...],
):
    import mujoco

    if not robot_xml.is_file():
        raise FileNotFoundError(f"找不到机器人 MJCF 模型: {robot_xml}")

    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.option.timestep = DT
    spec.option.iterations = 20
    spec.option.ls_iterations = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Add the visual checkerboard floor with the training friction coefficient of 0.8.
    spec.add_texture(
        name="floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=64,
        height=64,
        rgb1=[0.86, 0.88, 0.90],
        rgb2=[0.74, 0.77, 0.80],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.18, 0.18, 0.18],
    )
    grid_mat = spec.add_material(
        name="floor_grid",
        texuniform=True,
        texrepeat=[1.0 / (2.0 * GRID_CELL)] * 2,
    )
    grid_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        condim=4,
        friction=[0.8, 0.01, 0.0001],
        material="floor_grid",
    )
    spec.worldbody.add_light(pos=[0.0, -1.2, 2.2], dir=[0.0, 0.4, -1.0])

    # Match training contacts and foot priority (condim=4, solref=(0.01, 0.7)).
    for body in spec.bodies:
        for geom in body.geoms:
            if geom.contype or geom.conaffinity:
                geom.friction = [0.8, 0.01, 0.0001]
                geom.condim = 4
                if body.name in FOOT_BODIES:
                    side = "right" if body.name == "foot" else "left"
                    geom.name = f"{side}_sole_collision"
                    geom.solref = [0.01, 0.7]
                    geom.priority = 1

    # Exclude parent and grandparent self-contacts as in robot.robot_spec.
    existing = {tuple(sorted((ex.bodyname1, ex.bodyname2))) for ex in spec.excludes}
    bodies = {b.name: b for b in spec.bodies}
    for body in spec.bodies:
        if body.name == "world":
            continue
        parent = body.parent
        for _ in range(2):
            if parent is None or parent.name not in bodies or parent.name == "world":
                break
            pair = tuple(sorted((body.name, parent.name)))
            if pair not in existing:
                spec.add_exclude(bodyname1=pair[0], bodyname2=pair[1])
                existing.add(pair)
            parent = parent.parent

    # Configure BAM motors with symmetric force limits, armature and rigid friction constraints.
    force_limit = 8.0 * float(bam_params["kt"]) / float(bam_params["R"])
    armature = float(bam_params["armature"])
    target_set = set(tree_joint_names)
    for mjact in spec.actuators:
        tgt = mjact.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name in target_set:
            mjact.set_to_motor()
            mjact.forcelimited = True
            mjact.forcerange = (-force_limit, force_limit)
            mjact.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    for joint in spec.joints:
        if joint.name in target_set:
            joint.armature = armature
            joint.damping = np.zeros((3, 1))
            joint.frictionloss = 0.0
            joint.solref_friction = [-50000.0, -200.0]
            joint.solimp_friction = [0.99, 0.9999, 0.001, 0.5, 2.0]

    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


# =============================================================================
# Load the ONNX actor and reference motion.
# =============================================================================
class SuperMimicOnnxBundle:
    """Load a mozi-supermimic-v1 actor, its metadata and the reference trajectory."""

    def __init__(self, onnx_path: Path, motion_npz: Path | None = None) -> None:
        import onnxruntime as ort

        if not onnx_path.is_file():
            raise FileNotFoundError(f"找不到 ONNX 模型文件: {onnx_path}")

        self.onnx_path = onnx_path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.meta = dict(self.session.get_modelmeta().custom_metadata_map)

        # Read the policy contract.
        self.contract_version = self.meta.get("contract_version", "")
        self.joint_names = tuple(self.meta["joint_names"].split(","))
        self.action_joint_names = tuple(self.meta["action_joint_names"].split(","))
        self.tree_joint_names = tuple(self.meta["tree_joint_names"].split(","))
        self.body_names = tuple(self.meta["body_names"].split(","))
        self.anchor_body_name = self.meta.get("anchor_body_name", "trunk")
        self.anchor_body_idx = self.body_names.index(self.anchor_body_name)

        self.history_length = int(self.meta["history_length"])
        self.proprio_obs_dim = int(self.meta["proprio_obs_dim"])
        self.term_widths = [int(w) for w in json.loads(self.meta["term_widths"])]
        self.input_dim = int(self.meta["input_dim"])
        self.action_dim = int(self.meta["action_dim"])
        self.policy_dt = float(self.meta["policy_dt"])
        self.has_motion_buffers = self.meta.get("has_motion_buffers") == "true"
        self.anchor_ori_yaw_align = self.meta.get("anchor_ori_yaw_align", "none")
        self.joint_vel_source = self.meta.get("joint_vel_source", "servo")
        self.kp_fw_legs = float(self.meta.get("kp_fw_legs", self.meta.get("firmware_kp", KP_FW)))
        self.kp_fw_others = float(self.meta.get("kp_fw_others", self.meta.get("firmware_kp", KP_FW)))
        self.kp_fw_tree = self._resolve_per_joint_kp(onnx_path, self.meta)
        self.default_delay_ms = self._resolve_default_delay_ms(onnx_path, self.meta)
        raw_clip = self.meta.get("action_clip")
        if raw_clip is None or str(raw_clip).strip() == "":
            self.action_clip: float | None = 3.0
        elif str(raw_clip).strip().lower() in ("none", "null", "0", "0.0", "false"):
            self.action_clip = None
        else:
            self.action_clip = float(raw_clip)

        default_all = {
            n: float(v)
            for n, v in zip(
                self.joint_names, self.meta["default_joint_pos"].split(","), strict=True
            )
        }
        self.default_q_action = np.array(
            [default_all[n] for n in self.action_joint_names], dtype=np.float64
        )
        self.action_scale = np.array(
            [float(x) for x in self.meta["action_scale"].split(",")], dtype=np.float64
        )
        limits_map = json.loads(self.meta["joint_limits"])
        self.action_lo = np.array(
            [float(limits_map[n][0]) for n in self.action_joint_names], dtype=np.float64
        )
        self.action_hi = np.array(
            [float(limits_map[n][1]) for n in self.action_joint_names], dtype=np.float64
        )

        # Map kinematic tree order C to policy order A and back.
        self.policy_in_tree_idx = np.array(
            [self.tree_joint_names.index(n) for n in self.action_joint_names], dtype=np.int64
        )

        # Prefer an external NPZ if supplied, otherwise use the embedded reference.
        if motion_npz is not None:
            self.motion = self._load_motion_from_npz(motion_npz)
        elif self.has_motion_buffers:
            self.motion = self._extract_baked_motion()
        else:
            raise ValueError(
                "该 ONNX 未烘焙参考动作缓冲，请在顶部配置 MOTION_NPZ 或传入 --motion"
            )

        self.num_frames = int(self.motion["joint_pos"].shape[0])
        self.ref_joint_pos_A = self.motion["joint_pos"][:, self.policy_in_tree_idx].astype(
            np.float32
        )
        self.ref_joint_vel_A = self.motion["joint_vel"][:, self.policy_in_tree_idx].astype(
            np.float32
        )
        self.ref_anchor_quat_w = self.motion["body_quat_w"][:, self.anchor_body_idx].astype(
            np.float64
        )

    def _resolve_per_joint_kp(self, onnx_path: Path, meta: dict[str, str]) -> np.ndarray:
        leg_tokens = ("hip_", "knee", "ankle_")
        kp_map: dict[str, float] = {}

        def _parse_gain_entry(raw: Any) -> dict[str, float]:
            if isinstance(raw, dict):
                return {str(k): float(v) for k, v in raw.items()}
            if isinstance(raw, str):
                s = raw.strip()
                if s.startswith("{"):
                    return {str(k): float(v) for k, v in json.loads(s).items()}
                vals = [x.strip() for x in s.split(",") if x.strip()]
                if len(vals) == len(self.action_joint_names):
                    return {n: float(v) for n, v in zip(self.action_joint_names, vals, strict=True)}
            return {}

        if "kp_fw_per_joint" in meta:
            kp_map.update(_parse_gain_entry(meta["kp_fw_per_joint"]))
        motor_path = onnx_path.parent / "motor.json"
        if motor_path.is_file() and not kp_map:
            try:
                mj = json.loads(motor_path.read_text())
                if isinstance(mj, dict) and "kp_fw_per_joint" in mj:
                    kp_map.update(_parse_gain_entry(mj["kp_fw_per_joint"]))
            except Exception:
                pass

        return np.array(
            [
                kp_map.get(n, self.kp_fw_legs if any(tok in n for tok in leg_tokens) else self.kp_fw_others)
                for n in self.tree_joint_names
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _resolve_default_delay_ms(onnx_path: Path, meta: dict[str, str]) -> float:
        step_ms = DT * 1000.0
        if "delay_nominal_ms" in meta:
            return float(meta["delay_nominal_ms"])
        if "delay_nominal_lag" in meta:
            return float(meta["delay_nominal_lag"]) * step_ms
        if "delay_min_lag" in meta:
            return float(meta["delay_min_lag"]) * step_ms
        motor_path = onnx_path.parent / "motor.json"
        if motor_path.is_file():
            try:
                mj = json.loads(motor_path.read_text())
                if isinstance(mj, dict) and mj.get("delay_nominal_ms") is not None:
                    return float(mj["delay_nominal_ms"])
            except Exception:
                pass
        manifest_path = onnx_path.parent / "manifest.json"
        if manifest_path.is_file():
            try:
                rec = json.loads(manifest_path.read_text()).get("recipe", {})
                if isinstance(rec, dict):
                    if rec.get("delay_nominal_lag") is not None:
                        return float(rec["delay_nominal_lag"]) * step_ms
                    if rec.get("delay_min_lag") is not None:
                        return float(rec["delay_min_lag"]) * step_ms
            except Exception:
                pass
        return DEFAULT_FALLBACK_DELAY_MS

    def _load_motion_from_npz(self, npz_path: Path) -> dict[str, np.ndarray]:
        if not npz_path.is_file():
            raise FileNotFoundError(f"找不到参考动作 NPZ: {npz_path}")
        with np.load(npz_path, allow_pickle=True) as d:
            jp = np.asarray(d["joint_pos"], dtype=np.float32)
            jv = np.asarray(d["joint_vel"], dtype=np.float32)
            bp = np.asarray(d["body_pos_w"], dtype=np.float32)
            bq = np.asarray(d["body_quat_w"], dtype=np.float32)
            blv = np.asarray(d["body_lin_vel_w"], dtype=np.float32)
            bav = np.asarray(d["body_ang_vel_w"], dtype=np.float32)
            if "joint_names" in d:
                src_names = [str(x) for x in d["joint_names"].tolist()]
                if tuple(src_names) != self.tree_joint_names:
                    idx = [src_names.index(n) for n in self.tree_joint_names]
                    jp = jp[:, idx]
                    jv = jv[:, idx]
            if "body_names" in d:
                src_bodies = [str(x) for x in d["body_names"].tolist()]
                if tuple(src_bodies) != self.body_names:
                    bidx = [src_bodies.index(n) for n in self.body_names]
                    bp, bq, blv, bav = bp[:, bidx], bq[:, bidx], blv[:, bidx], bav[:, bidx]
        return {
            "joint_pos": jp,
            "joint_vel": jv,
            "body_pos_w": bp,
            "body_quat_w": bq,
            "body_lin_vel_w": blv,
            "body_ang_vel_w": bav,
        }

    def _extract_baked_motion(self) -> dict[str, np.ndarray]:
        # Read ONNX constant tensors directly to recover all frames and the exact count.
        try:
            import onnx
            from onnx import numpy_helper

            proto = onnx.load(str(self.onnx_path))
            inits = {init.name: numpy_helper.to_array(init) for init in proto.graph.initializer}
            keys = (
                "_joint_pos",
                "_joint_vel",
                "_body_pos_w",
                "_body_quat_w",
                "_body_lin_vel_w",
                "_body_ang_vel_w",
            )
            if all(k in inits for k in keys):
                return {k.lstrip("_"): np.asarray(inits[k], dtype=np.float32) for k in keys}
        except Exception:
            pass

        # Fall back to ONNX Runtime by finding the last embedded frame with binary search.
        dummy_obs = np.zeros((1, self.input_dim), dtype=np.float32)

        def probe(t: int) -> list[np.ndarray]:
            return self.session.run(
                None,
                {"obs": dummy_obs, "time_step": np.array([[float(t)]], dtype=np.float32)},
            )[1:]

        def same_frame(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
            return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))

        if "motion_length" in self.meta:
            total = int(self.meta["motion_length"])
        else:
            last_out = probe(1_000_000)
            hi = 1
            while hi < 65536 and not same_frame(probe(hi), last_out):
                hi *= 2
            lo = hi // 2
            while lo < hi:
                mid = (lo + hi) // 2
                if same_frame(probe(mid), last_out):
                    hi = mid
                else:
                    lo = mid + 1
            total = lo + 1

        bufs: list[list[np.ndarray]] = [[] for _ in range(6)]
        for t in range(total):
            outs = probe(t)
            for k in range(6):
                bufs[k].append(outs[k][0])
        names = (
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
        )
        return {name: np.stack(arrs, axis=0).astype(np.float32) for name, arrs in zip(names, bufs, strict=True)}

    def act(self, obs: np.ndarray, time_step: int) -> np.ndarray:
        feed: dict[str, np.ndarray] = {"obs": obs.astype(np.float32)[None, :]}
        if self.has_motion_buffers:
            feed["time_step"] = np.array([[float(time_step)]], dtype=np.float32)
        return self.session.run(None, feed)[0][0].astype(np.float64)


# =============================================================================
# Native Sim2Sim runner
# =============================================================================
class MoziSuperMimicSim2Sim:
    """Run the actor in closed loop with native MuJoCo and BAM M6 STS3215 actuators."""

    def __init__(
        self,
        bundle: SuperMimicOnnxBundle,
        robot_xml: Path,
        bam_json: Path,
        *,
        delay_ms: float | None = DELAY_MS,
        gyro_frame: str = GYRO_FRAME,
        loop_mode: str = LOOP_MODE,
        action_clip: float | None = ACTION_CLIP,
        kp_legs: float | None = None,
        kp_others: float | None = None,
        kp_tree: np.ndarray | None = None,
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        self.bundle = bundle
        self.loop_mode = loop_mode
        if action_clip is None:
            self.action_clip = bundle.action_clip
        elif action_clip <= 0.0:
            self.action_clip = None
        else:
            self.action_clip = float(action_clip)
        bam_params = json.loads(bam_json.read_text())
        self.model, self.data = build_mozi_model(robot_xml, bam_params, bundle.tree_joint_names)

        self.trunk_id = self.model.body(bundle.anchor_body_name).id
        self.tree_qids = np.array(
            [self.model.jnt_qposadr[self.model.joint(n).id] for n in bundle.tree_joint_names],
            dtype=np.int64,
        )
        self.tree_dids = np.array(
            [self.model.jnt_dofadr[self.model.joint(n).id] for n in bundle.tree_joint_names],
            dtype=np.int64,
        )
        self.policy_qids = np.array(
            [self.model.jnt_qposadr[self.model.joint(n).id] for n in bundle.action_joint_names],
            dtype=np.int64,
        )
        self.policy_dids = np.array(
            [self.model.jnt_dofadr[self.model.joint(n).id] for n in bundle.action_joint_names],
            dtype=np.int64,
        )

        # Resolve the gyroscope frame. SuperMimic WorldModelEnv uses trunk-frame angular velocity.
        if gyro_frame == "auto":
            self.gyro_frame = bundle.meta.get("gyro_frame", "trunk")
        else:
            self.gyro_frame = gyro_frame
        self.imu_gyro_adr: int | None = None
        if self.gyro_frame == "imu":
            self.imu_gyro_adr = int(self.model.sensor("imu_ang_vel").adr[0])

        # Accumulate each clip's yaw displacement to join successive loop headings.
        yaw_start = yaw_from_quat(bundle.ref_anchor_quat_w[0])
        yaw_end = yaw_from_quat(bundle.ref_anchor_quat_w[-1])
        self.clip_yaw_delta = wrap_to_pi(yaw_end - yaw_start)
        self.loop_yaw_offset = 0.0

        # Initialize the BAM M6 actuator and its configured delay queue.
        self.kp_legs = bundle.kp_fw_legs if kp_legs is None else float(kp_legs)
        self.kp_others = bundle.kp_fw_others if kp_others is None else float(kp_others)
        leg_tokens = ("hip_", "knee", "ankle_")
        if kp_tree is not None:
            kp_vec = np.asarray(kp_tree, dtype=np.float64).copy()
        elif kp_legs is None and kp_others is None:
            kp_vec = bundle.kp_fw_tree.copy()
        else:
            kp_vec = np.array(
                [
                    self.kp_legs if any(tok in n for tok in leg_tokens) else self.kp_others
                    for n in bundle.tree_joint_names
                ],
                dtype=np.float64,
            )
        self.bam = BamM6Sts3215Controller(
            bam_params,
            list(bundle.tree_joint_names),
            self.model,
            self.data,
            kp_fw=kp_vec,
        )
        self.delay_ms = bundle.default_delay_ms if delay_ms is None else float(delay_ms)
        self.delay_steps = max(0, int(round(self.delay_ms / (DT * 1000.0))))
        self.delay_queue: deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)

        # Policy history buffers
        self.proprio_hist: deque[np.ndarray] = deque(maxlen=bundle.history_length)
        self.last_action = np.zeros(bundle.action_dim, dtype=np.float64)
        self._prev_q_policy: np.ndarray | None = None
        self.time_step = 0
        self.reset(frame=0)

    def reset(self, frame: int = 0) -> None:
        m = self.bundle.motion
        idx = int(np.clip(frame, 0, self.bundle.num_frames - 1))
        anchor = self.bundle.anchor_body_idx

        self._mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = m["body_pos_w"][idx, anchor]
        self.data.qpos[3:7] = m["body_quat_w"][idx, anchor]
        self.data.qpos[self.tree_qids] = m["joint_pos"][idx]

        self.data.qvel[0:3] = m["body_lin_vel_w"][idx, anchor]
        R0 = quat_to_mat(self.data.qpos[3:7])
        self.data.qvel[3:6] = R0.T @ m["body_ang_vel_w"][idx, anchor]
        self.data.qvel[self.tree_dids] = m["joint_vel"][idx]
        self._mujoco.mj_forward(self.model, self.data)

        q0_tree = self.data.qpos[self.tree_qids].copy()
        self.bam.reset(q0_tree)
        self.delay_queue.clear()
        for _ in range(self.delay_steps + 1):
            self.delay_queue.append(q0_tree.copy())

        self.time_step = idx
        self.loop_yaw_offset = 0.0
        self.last_action[:] = 0.0
        self._prev_q_policy = None
        s0 = self._current_proprio()
        self.proprio_hist.clear()
        for _ in range(self.bundle.history_length):
            self.proprio_hist.append(s0.copy())

    def _current_proprio(self) -> np.ndarray:
        R_trunk = self.data.xmat[self.trunk_id].reshape(3, 3)
        proj_grav = R_trunk.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if self.gyro_frame == "imu" and self.imu_gyro_adr is not None:
            ang_vel = self.data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3].copy()
        else:
            ang_vel = self.data.qvel[3:6].copy()
        q_cur = self.data.qpos[self.policy_qids].copy()
        q_rel = q_cur - self.bundle.default_q_action
        if self.bundle.joint_vel_source == "encoder_fd":
            if self._prev_q_policy is None:
                dq = self.data.qvel[self.policy_dids].copy()
            else:
                dq = (q_cur - self._prev_q_policy) / self.bundle.policy_dt
            self._prev_q_policy = q_cur
        else:
            dq = self.data.qvel[self.policy_dids]
        return np.concatenate([proj_grav, ang_vel, q_rel, dq, self.last_action]).astype(np.float32)

    def _build_obs(self) -> np.ndarray:
        # Term-major proprioception history (H times 63, e.g. 252 values).
        frames = np.stack(list(self.proprio_hist), axis=0)  # (H, 63)
        term_chunks: list[np.ndarray] = []
        off = 0
        for w in self.bundle.term_widths:
            term_chunks.append(frames[:, off : off + w].reshape(-1))
            off += w
        hist_flat = np.concatenate(term_chunks, axis=0)

        # Future reference window (e.g. 10 frames with 380 joint and 60 anchor values).
        offsets = np.arange(NUM_GOAL_FRAMES, dtype=np.int64) * GOAL_FRAME_STRIDE
        T = self.bundle.num_frames
        if self.loop_mode == "seamless":
            raw_t = self.time_step + offsets
            n_wraps = raw_t // T
            idx = raw_t % T
            yaw_shifts = self.loop_yaw_offset + n_wraps.astype(np.float64) * self.clip_yaw_delta
        else:
            idx = np.minimum(self.time_step + offsets, T - 1)
            yaw_shifts = None

        qj_win = self.bundle.ref_joint_pos_A[idx]  # (10, A)
        vj_win = self.bundle.ref_joint_vel_A[idx]  # (10, A)
        command = np.concatenate([qj_win, vj_win], axis=-1).reshape(-1)  # (380,)

        R_trunk = self.data.xmat[self.trunk_id].reshape(3, 3)
        ori_b = relative_ori_rot6d(
            R_trunk,
            self.bundle.ref_anchor_quat_w[idx],
            yaw_shifts,
            yaw_align=self.bundle.anchor_ori_yaw_align,
        )  # (60,)

        obs = np.concatenate([hist_flat, command, ori_b], axis=0).astype(np.float32)
        if obs.shape[0] != self.bundle.input_dim:
            raise RuntimeError(
                f"观测维度不匹配: 构造出 {obs.shape[0]} 维，但 ONNX 需要 {self.bundle.input_dim} 维"
            )
        return obs

    def step(self) -> dict[str, float | bool | int]:
        obs = self._build_obs()
        raw_action = self.bundle.act(obs, self.time_step)
        if self.action_clip is not None:
            action = np.clip(raw_action, -self.action_clip, self.action_clip)
        else:
            action = raw_action

        # Convert actions to clipped targets in policy order A, then map them to tree order C.
        q_target_A = np.clip(
            self.bundle.default_q_action + self.bundle.action_scale * action,
            self.bundle.action_lo,
            self.bundle.action_hi,
        )
        q_target_tree = np.zeros(len(self.bundle.tree_joint_names), dtype=np.float64)
        q_target_tree[self.bundle.policy_in_tree_idx] = q_target_A

        # Run the delay queue and BAM M6 actuator for five 4 ms physics substeps per policy step.
        for _ in range(DECIMATION):
            self.delay_queue.append(q_target_tree.copy())
            self.bam.q_target[:] = self.delay_queue[0]
            self.bam.update(DT)
            self._mujoco.mj_step(self.model, self.data)

        self.last_action = action.copy()
        self.proprio_hist.append(self._current_proprio())

        # Collect replay metrics.
        cur_frame = self.time_step
        ref_q = self.bundle.motion["joint_pos"][cur_frame]
        cur_q = self.data.qpos[self.tree_qids]
        joint_mae = float(np.mean(np.abs(cur_q - ref_q)))
        head_err = float(abs(cur_q[0] - ref_q[0]))
        root_z = float(self.data.qpos[2])
        R_trunk = self.data.xmat[self.trunk_id].reshape(3, 3)
        grav_z = float((R_trunk.T @ np.array([0.0, 0.0, -1.0]))[2])
        fallen = bool(root_z < 0.09 or grav_z > -0.35)

        clip_done = cur_frame >= self.bundle.num_frames - 1
        if not clip_done:
            self.time_step += 1
        elif self.loop_mode == "seamless":
            # Wrap the reference to frame zero and accumulate yaw while retaining the physical state.
            self.time_step = 0
            self.loop_yaw_offset += self.clip_yaw_delta

        return {
            "frame": cur_frame,
            "root_z": root_z,
            "grav_z": grav_z,
            "joint_mae_rad": joint_mae,
            "head_err_rad": head_err,
            "fallen": fallen,
            "clip_done": clip_done,
        }


# =============================================================================
# Command-line interface and main loop
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MOZI V1.0 SuperMimic ONNX MuJoCo Sim2Sim 回放与 Sim2Real 压测工具")
    p.add_argument(
        "--motion_name",
        "--motion-name",
        "-n",
        dest="motion_name",
        type=str,
        default=None,
        help="rl/runs/<motion_name>/ 下的动作名（默认加载最新时间戳）",
    )
    p.add_argument("--policy", type=Path, help="Read the JSON description next to the ONNX")
    p.add_argument("--report", type=Path, help="Write velocity Sim2Sim measurements to this JSON file")
    p.add_argument("--recipe", choices=("walk", "standup"), help="Require this locomotion recipe in the ONNX metadata")
    p.add_argument(
        "--start", choices=("home", "four-point"), default="home", help="Four-point start for standup recovery replay"
    )
    p.add_argument("--command", nargs=3, type=float, default=(0.1, 0.0, 0.0), metavar=("VX", "VY", "YAW"))
    p.add_argument("--run", dest="run_id", type=str, default=None, help="可选：指定历史时间戳子目录")
    p.add_argument("--onnx", type=str, default=ONNX_PATH, help="可选：直接指定 policy.onnx 路径")
    p.add_argument("--xml", type=str, default=ROBOT_XML, help="机器人 MJCF 模型路径")
    p.add_argument("--bam-json", type=str, default=BAM_JSON, help="BAM STS3215 参数 JSON 路径")
    p.add_argument("--motion", type=str, default=MOTION_NPZ, help="可选：外部参考动作 .npz")
    p.add_argument("--delay-ms", type=float, default=DELAY_MS, help="BAM 舵机延迟 (ms)，省略则按模型元数据/manifest 自动匹配")
    p.add_argument("--kp-legs", type=float, default=None, help="覆写 12 个腿部关节 BAM Kp（默认读 ONNX 元数据）")
    p.add_argument("--kp-others", type=float, default=None, help="覆写 7 个臂/头关节 BAM Kp（默认读 ONNX 元数据）")
    p.add_argument("--speed", type=float, default=PLAYBACK_SPEED, help="播放倍速 (默认 1.0)")
    p.add_argument("--gyro-frame", choices=("auto", "trunk", "imu"), default=GYRO_FRAME)
    p.add_argument(
        "--action-clip",
        type=float,
        default=ACTION_CLIP,
        help="动作裁剪上限（默认按 ONNX 元数据/3.0 自动对齐训练期；传 0 关闭裁剪）",
    )
    p.add_argument(
        "--loop-mode",
        choices=("seamless", "reset", "hold"),
        default=LOOP_MODE,
        help="循环模式：seamless(无缝物理连跳，默认) | reset(每遍瞬移重置) | hold(停在末尾)",
    )
    p.add_argument("--no-fall-reset", action="store_true", help="摔倒后不自动重置")
    p.add_argument("--headless", action="store_true", help="无界面模式（适合无显示器服务器测标称指标）")
    p.add_argument("--steps", type=int, default=0, help="headless 模式运行总步数（0 表示跑完整段动作）")
    p.add_argument(
        "--stress",
        action="store_true",
        help="运行上真机前 7 项 Sim2Real 极端压力测试门禁，并保存 sim2real_stress_report.json",
    )
    p.add_argument("--stress-steps", type=int, default=1050, help="--stress 每场景测试步数（默认 1050 ~= 2 遍）")
    p.add_argument("--stress-seed", type=int, default=42, help="--stress 随机种子")
    p.add_argument(
        "--stress-profile",
        choices=("auto", "lowdelay", "highdelay"),
        default="auto",
        help="--stress 延迟档位：auto（跟随模型元数据）| lowdelay（当前真机 12-28ms）| highdelay（旧版 52-72ms）",
    )
    p.add_argument("--stress-min-delay-ms", type=float, default=None, help="--stress 覆写最低测试延迟 (ms)")
    p.add_argument("--stress-max-delay-ms", type=float, default=None, help="--stress 覆写最高测试延迟 (ms)")
    p.add_argument("--no-save-report", action="store_true", help="--stress 模式下不写 JSON 报告")
    return p.parse_args()


def main() -> None:
    import sys

    args = parse_args()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tools._run_picker import resolve_policy_onnx
    from tools._sim_policy import replay_locomotion, resolve_description

    if args.steps < 0 or not 0 < args.speed < float("inf"):
        raise SystemExit("Expected nonnegative steps and positive finite speed")
    if args.policy and any((args.onnx, args.motion_name, args.run_id)):
        raise SystemExit("--policy already identifies a model; use one selector")
    selected = None if args.policy else resolve_policy_onnx(
        onnx=args.onnx, motion_name=args.motion_name, run_id=args.run_id)
    onnx_path, family = resolve_description(selected, args.policy)
    if args.start != "home" and family != "standup":
        raise SystemExit("--start four-point requires a standup policy")
    if args.report and family not in ("walk", "standup"):
        raise SystemExit("--report requires a walk or standup policy")
    if args.recipe and args.recipe != family:
        raise SystemExit(f"--recipe {args.recipe} differs from the policy recipe {family!r}")
    if family != "supermimic":
        if args.stress:
            raise SystemExit("Motion tracking stress tests require a SuperMimic policy")
        replay_locomotion(onnx_path, family, args)
        return

    if args.stress:
        from rl.tasks.supermimic.eval_sim2real import run_stress_gate

        json_out = None if args.no_save_report else (onnx_path.parent / "sim2real_stress_report.json")
        _, rc = run_stress_gate(
            onnx_path,
            steps=args.stress_steps,
            seed=args.stress_seed,
            kp_legs=args.kp_legs,
            kp_others=args.kp_others,
            profile=args.stress_profile,
            delay_ms=args.delay_ms,
            min_delay_ms=args.stress_min_delay_ms,
            max_delay_ms=args.stress_max_delay_ms,
            json_out=json_out,
        )
        raise SystemExit(rc)

    if not args.headless:
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            print(
                "[Sim2Sim] 当前终端无图形显示环境 (DISPLAY 未设置)。\n"
                "  - 标称无头测试请加: --headless\n"
                "  - 7 项上机压测请加: --stress",
                file=sys.stderr,
            )
            raise SystemExit(2)
        # Prefer GLFW for interactive windows.
        os.environ.setdefault("MUJOCO_GL", "glfw")
    xml_path = _resolve_path(args.xml)
    bam_path = _resolve_path(args.bam_json)
    motion_path = _resolve_path(args.motion) if args.motion else None

    bundle = SuperMimicOnnxBundle(onnx_path, motion_npz=motion_path)
    sim = MoziSuperMimicSim2Sim(
        bundle,
        xml_path,
        bam_path,
        delay_ms=args.delay_ms,
        gyro_frame=args.gyro_frame,
        loop_mode=args.loop_mode,
        action_clip=args.action_clip,
        kp_legs=args.kp_legs,
        kp_others=args.kp_others,
    )

    auto_reset_on_fall = (not args.no_fall_reset) and AUTO_RESET_ON_FALL
    policy_dt = bundle.policy_dt / max(args.speed, 1e-3)

    print("=" * 72)
    print(f"[Sim2Sim] ONNX   : {onnx_path}")
    print(f"[Sim2Sim] Model  : {xml_path}")
    print(
        f"[Sim2Sim] Action : {bundle.action_dim}-DoF "
        f"(head={'ON' if 'head' in bundle.action_joint_names else 'OFF'}), "
        f"Clip={sim.action_clip}, "
        f"Frames={bundle.num_frames} ({bundle.num_frames * bundle.policy_dt:.2f}s @ 50Hz), "
        f"CyclicTrain={bundle.meta.get('cyclic_motion', 'false')}"
    )
    print(
        f"[Sim2Sim] BAM    : STS3215 M6, Kp(legs={sim.kp_legs:.1f}, others={sim.kp_others:.1f}), Vin={VIN_NOMINAL}V, "
        f"Delay={sim.delay_ms:.1f}ms ({sim.delay_steps} substeps), Gyro={sim.gyro_frame}"
    )
    print(
        f"[Sim2Sim] Play   : loop_mode={args.loop_mode}, "
        f"clip_yaw_delta={np.degrees(sim.clip_yaw_delta):+.1f} deg, "
        f"auto_reset_on_fall={auto_reset_on_fall}, speed={args.speed}x"
    )
    print("=" * 72)

    if args.headless:
        total_steps = args.steps if args.steps > 0 else bundle.num_frames
        maes, head_errs, heights = [], [], []
        first_fall: int | None = None
        falls = 0
        loops = 0
        for s in range(total_steps):
            info = sim.step()
            maes.append(float(info["joint_mae_rad"]))
            head_errs.append(float(info["head_err_rad"]))
            heights.append(float(info["root_z"]))
            if info["fallen"]:
                falls += 1
                if first_fall is None:
                    first_fall = s
                if auto_reset_on_fall:
                    sim.reset(frame=0)
            elif info["clip_done"]:
                loops += 1
                if args.loop_mode == "reset":
                    sim.reset(frame=0)
        print(
            f"[Headless Summary] steps={total_steps} | loops={loops} | "
            f"first_fall={first_fall if first_fall is not None else 'None'} | "
            f"falls={falls} | "
            f"joint_MAE={np.mean(maes):.4f} rad | "
            f"head_MAE={np.mean(head_errs):.4f} rad | "
            f"mean_z={np.mean(heights):.3f} m"
        )
        return

    import mujoco.viewer

    loops = 0
    falls = 0
    fall_hold_until: float | None = None
    last_print = 0.0

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.distance = 0.95
        viewer.cam.elevation = -15.0
        viewer.cam.azimuth = 135.0
        viewer.cam.lookat[:] = sim.data.xpos[sim.trunk_id]
        print("[Sim2Sim] 窗口已打开，动作无缝循环播放中（关闭窗口或 Ctrl+C 退出）...")

        try:
            while viewer.is_running():
                t0 = time.monotonic()

                if fall_hold_until is not None:
                    if t0 >= fall_hold_until:
                        sim.reset(frame=0)
                        fall_hold_until = None
                    viewer.sync()
                    time.sleep(max(0.0, policy_dt - (time.monotonic() - t0)))
                    continue

                info = sim.step()

                if CAMERA_TRACK_ROOT:
                    pos = sim.data.xpos[sim.trunk_id]
                    viewer.cam.lookat[0] = pos[0]
                    viewer.cam.lookat[1] = pos[1]
                    viewer.cam.lookat[2] = max(0.18, pos[2])

                viewer.sync()

                if info["fallen"] and auto_reset_on_fall:
                    falls += 1
                    print(
                        f"\n[Reset] 第 {info['frame']} 帧检测到跌倒 "
                        f"(z={info['root_z']:.3f}m, grav_z={info['grav_z']:.2f})，"
                        f"{FALL_PAUSE_SEC:.1f}s 后重新播放..."
                    )
                    fall_hold_until = time.monotonic() + FALL_PAUSE_SEC
                elif info["clip_done"]:
                    loops += 1
                    if args.loop_mode == "seamless":
                        print(
                            f"\n[Seamless Loop #{loops}] 第 {bundle.num_frames - 1} -> 0 帧无缝衔接继续跳！"
                        )
                    elif args.loop_mode == "reset":
                        print(
                            f"\n[Reset Loop #{loops}] 完整播完 {bundle.num_frames} 帧，重置回第 0 帧..."
                        )
                        sim.reset(frame=0)

                now = time.monotonic()
                if now - last_print >= 0.5:
                    print(
                        f"\rFrame {int(info['frame']):4d}/{bundle.num_frames} | "
                        f"Loop {loops} | Fall {falls} | "
                        f"z={info['root_z']:.3f}m | "
                        f"joint_MAE={info['joint_mae_rad']:.3f}rad | "
                        f"head_err={info['head_err_rad']:.3f}rad   ",
                        end="",
                        flush=True,
                    )
                    last_print = now

                sleep_s = policy_dt - (time.monotonic() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("\n[Sim2Sim] 已退出播放。")


if __name__ == "__main__":
    main()
