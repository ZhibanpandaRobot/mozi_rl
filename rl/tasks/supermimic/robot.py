"""Self-contained MOZI V1.0 (`model/`) robot runtime contract for SuperMimic.

Declarative constants (paths, 19-DoF Policy A-order / MJCF Tree C-order, HOME,
action scales, timing, expected axes) live in `configs/asset_cfg.py` and
`configs/actuator_cfg.py` and are re-exported here for backward compatibility.

This module provides runtime MuJoCo/PyTorch helpers:
- `robot_spec()` / `_verify_compiled_model()`
- `hard_limits()` / `soft_limits()` / `policy_hard_limits()` / `policy_soft_limits()`
- `standing_height()` / `home_height()`
- `tree_to_policy()` / `policy_to_tree()`
- `build_fk()` / `audit()`
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from typing import Sequence

import mujoco
import numpy as np

from .configs.actuator_cfg import (
    kp_fw_per_policy_joint,
    kp_fw_per_tree_joint,
)
from .configs.asset_cfg import (
    ACTION_CLIP,
    ACTION_SCALE,
    BAM_JSON,
    BODY_JOINTS,
    CONTACT_CONDIM,
    CONTACT_FRICTION,
    CONTACT_SOLREF,
    DECIMATION,
    DEFAULT_SOFT_LIMIT_MARGIN_DEG,
    DT,
    EXPECTED_AXES,
    FOOT_BODIES,
    FOOT_BODY_INDICES,
    FOOT_SITES,
    FPS,
    HEAD_IN_TREE_IDX,
    HEAD_JOINT,
    HOME,
    HOME_POLICY,
    HOME_TREE,
    JOINTS,
    LEG_JOINTS,
    MESHES,
    MODEL_DIR,
    MODEL_ID,
    ONNX_JOINT_NAMES,
    POLICY_DT,
    POLICY_IN_TREE_IDX,
    ROOT,
    ROOT_BODY,
    SOFT_JOINT_POS_LIMIT_FACTOR,
    SOLE_SITES,
    TRACKED_BODIES,
    TREE_BODIES,
    TREE_IN_ONNX_IDX,
    TREE_IN_POLICY_IDX,
    TREE_JOINTS,
    UPPER_BODY_JOINTS,
    URDF,
    XML,
)

__all__ = [
    "ACTION_CLIP",
    "ACTION_SCALE",
    "BAM_JSON",
    "BODY_JOINTS",
    "CONTACT_CONDIM",
    "CONTACT_FRICTION",
    "CONTACT_SOLREF",
    "DECIMATION",
    "DEFAULT_SOFT_LIMIT_MARGIN_DEG",
    "DT",
    "EXPECTED_AXES",
    "FOOT_BODIES",
    "FOOT_BODY_INDICES",
    "FOOT_SITES",
    "FPS",
    "HEAD_IN_TREE_IDX",
    "HEAD_JOINT",
    "HOME",
    "HOME_POLICY",
    "HOME_TREE",
    "JOINTS",
    "LEG_JOINTS",
    "MESHES",
    "MODEL_DIR",
    "MODEL_ID",
    "ONNX_JOINT_NAMES",
    "POLICY_DT",
    "POLICY_IN_TREE_IDX",
    "ROOT",
    "ROOT_BODY",
    "SOFT_JOINT_POS_LIMIT_FACTOR",
    "SOLE_SITES",
    "TRACKED_BODIES",
    "TREE_BODIES",
    "TREE_IN_ONNX_IDX",
    "TREE_IN_POLICY_IDX",
    "TREE_JOINTS",
    "UPPER_BODY_JOINTS",
    "URDF",
    "XML",
    "audit",
    "build_fk",
    "hard_limits",
    "home_height",
    "kp_fw_per_policy_joint",
    "kp_fw_per_tree_joint",
    "policy_hard_limits",
    "policy_soft_limits",
    "policy_to_tree",
    "robot_spec",
    "soft_limits",
    "standing_height",
    "tree_to_policy",
]


def robot_spec(*, add_sole_sites: bool = True, exclude_adjacent: bool = True) -> mujoco.MjSpec:
    """Load `robot_moziv1.0.xml` into an MjSpec with standard SuperMimic settings.

    - Sets physics timestep to `DT` (0.004s -> 50 Hz at decimation=5).
    - Configures contact friction/condim and prioritizes sole collision geoms.
    - Adds `right_sole` / `left_sole` sites aligned with `right_foot` / `left_foot`.
    - Excludes parent and grandparent body self-contacts (CAD servo housings near hinges).
    - Verifies exact body order, hinge joint C-order, and actuator-to-hinge alignment.
    """
    if not XML.is_file():
        raise FileNotFoundError(f"Missing MOZI V1.0 MJCF: {XML}")
    spec = mujoco.MjSpec.from_file(str(XML))
    spec.modelname = MODEL_ID
    spec.option.timestep = DT

    sites = {s.name: s for s in spec.sites}
    for body in spec.bodies:
        for geom in body.geoms:
            if geom.contype or geom.conaffinity:
                geom.friction = list(CONTACT_FRICTION)
                geom.condim = CONTACT_CONDIM
                if body.name in FOOT_BODIES:
                    side = "right" if body.name == "foot" else "left"
                    geom.name = f"{side}_sole_collision"
                    geom.solref = list(CONTACT_SOLREF)
                    geom.priority = 1
        if add_sole_sites and body.name in FOOT_BODIES:
            side = "right" if body.name == "foot" else "left"
            sole_name = f"{side}_sole"
            if sole_name not in sites:
                ref_site = sites[f"{side}_foot"]
                sole = body.add_site(name=sole_name)
                sole.pos = ref_site.pos.copy()
                sole.quat = ref_site.quat.copy()
                sole.size = [0.003, 0.003, 0.003]
                sole.group = 3

    if exclude_adjacent:
        existing = {
            tuple(sorted((ex.bodyname1, ex.bodyname2))) for ex in spec.excludes
        }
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

    # Compile-time structural integrity check.
    model = spec.compile()
    _verify_compiled_model(model)
    return spec


def _verify_compiled_model(model: mujoco.MjModel) -> None:
    body_names = tuple(model.body(b).name for b in range(1, model.nbody))
    if body_names != TREE_BODIES:
        raise ValueError(f"Body order mismatch: got {body_names}, expected {TREE_BODIES}")
    hinge_ids = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    hinge_names = tuple(model.joint(int(j)).name for j in hinge_ids)
    if hinge_names != TREE_JOINTS:
        raise ValueError(f"Hinge joint order mismatch: got {hinge_names}, expected {TREE_JOINTS}")
    actuator_joints = model.actuator_trnid[:, 0]
    if not np.array_equal(actuator_joints, hinge_ids):
        raise RuntimeError(
            f"Actuator target order {actuator_joints.tolist()} != hinge order {hinge_ids.tolist()}"
        )
    for j in hinge_ids:
        name = model.joint(int(j)).name
        expected_axis = np.asarray(EXPECTED_AXES[name], dtype=np.float64)
        actual_axis = np.asarray(model.jnt_axis[int(j)], dtype=np.float64)
        if not np.allclose(actual_axis, expected_axis, atol=1e-6):
            raise ValueError(f"Joint {name} axis {actual_axis.tolist()} != expected {expected_axis.tolist()}")


@lru_cache(maxsize=1)
def hard_limits() -> dict[str, tuple[float, float]]:
    """Mechanical hard limits (rad) read directly from `robot_moziv1.0.xml`."""
    model = robot_spec().compile()
    bounds: dict[str, tuple[float, float]] = {}
    for name in TREE_JOINTS:
        lo, hi = (float(x) for x in model.joint(name).range)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid hard limits for {name}: ({lo}, {hi})")
        if not (lo <= HOME[name] <= hi):
            raise ValueError(f"HOME {HOME[name]} outside hard limits ({lo}, {hi}) for {name}")
        bounds[name] = (lo, hi)
    return bounds


def soft_limits(
    margin_deg: float = DEFAULT_SOFT_LIMIT_MARGIN_DEG,
    *,
    include_home: bool = True,
) -> dict[str, tuple[float, float]]:
    """Soft joint limits (rad) inset from `hard_limits()` by `margin_deg`.

    With all-zero HOME (`include_home=True`), endpoints that touch `0.0` in CAD
    (`right_shoulder_roll` upper, `left_shoulder_roll` lower, knees lower) keep
    zero inset on that boundary so HOME always lies inside the soft envelope.
    """
    if not math.isfinite(margin_deg) or margin_deg < 0.0:
        raise ValueError(f"margin_deg must be finite and non-negative, got {margin_deg}")
    margin = math.radians(margin_deg)
    out: dict[str, tuple[float, float]] = {}
    for name, (hlo, hhi) in hard_limits().items():
        lo = hlo + margin
        hi = hhi - margin
        if include_home:
            home = HOME[name]
            lo = min(lo, home)
            hi = max(hi, home)
        if not (hlo <= lo < hi <= hhi):
            raise ValueError(f"Soft limits ({lo}, {hi}) invalid inside hard ({hlo}, {hhi}) for {name}")
        out[name] = (float(lo), float(hi))
    return out


def policy_hard_limits() -> dict[str, tuple[float, float]]:
    """Hard limits (rad) ordered in 19-DoF Policy A-order (`head` + 18 body joints)."""
    hard = hard_limits()
    return {name: hard[name] for name in JOINTS}


def policy_soft_limits(
    margin_deg: float = DEFAULT_SOFT_LIMIT_MARGIN_DEG,
) -> dict[str, tuple[float, float]]:
    """Soft limits (rad) ordered in 19-DoF Policy A-order (`head` + 18 body joints)."""
    soft = soft_limits(margin_deg=margin_deg, include_home=True)
    return {name: soft[name] for name in JOINTS}


def standing_height(pose: dict[str, float] | None = None) -> float:
    """Root Z height placing the lower sole site 1 mm above the floor (z=0)."""
    model = robot_spec().compile()
    data = mujoco.MjData(model)
    joint_pose = HOME if pose is None else pose
    for name, value in joint_pose.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = float(value)
    mujoco.mj_forward(model, data)
    bottom = min(float(data.site_xpos[model.site(s).id, 2]) for s in SOLE_SITES)
    return float(-bottom + 0.001)


@lru_cache(maxsize=1)
def home_height() -> float:
    """Default root Z spawn height for all-zero HOME pose."""
    return standing_height(HOME)


def tree_to_policy(q_tree):
    """Map 19-DoF Tree C-order tensor/array -> 19-DoF Policy A-order (`head` + body)."""
    if q_tree.shape[-1] != len(TREE_JOINTS):
        raise ValueError(f"Expected last dim {len(TREE_JOINTS)}, got {q_tree.shape[-1]}")
    return q_tree[..., list(POLICY_IN_TREE_IDX)]


def policy_to_tree(q_policy):
    """Map 19-DoF Policy A-order (`head` + body) array/tensor -> 19-DoF Tree C-order."""
    if q_policy.shape[-1] != len(JOINTS):
        raise ValueError(f"Expected last dim {len(JOINTS)}, got {q_policy.shape[-1]}")
    return q_policy[..., list(TREE_IN_POLICY_IDX)]


def build_fk(
    body_names: Sequence[str] | None = None,
    *,
    joint_names: Sequence[str] | None = None,
    device: str = "cpu",
    dtype=None,
):
    """Construct differentiable `ForwardKinematics` for MOZI V1.0."""
    import torch
    from .utils.forward_kinematics import ForwardKinematics

    model = robot_spec().compile()
    return ForwardKinematics.from_mj_model(
        model,
        body_names=TRACKED_BODIES if body_names is None else body_names,
        joint_names=TREE_JOINTS if joint_names is None else joint_names,
        device=device,
        dtype=torch.float32 if dtype is None else dtype,
    )


def audit() -> dict:
    """Run a full structural, physical, and contract audit of MOZI V1.0."""
    model = robot_spec().compile()
    data = mujoco.MjData(model)
    h = home_height()
    data.qpos[2] = h
    for name, value in HOME.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_forward(model, data)

    if not np.all(model.body_inertia[1:] > 0):
        raise ValueError("Non-positive principal inertia detected in compiled MJCF")
    if data.ncon != 0:
        raise ValueError(f"Unexpected self-contacts at zero HOME pose: ncon={data.ncon}")

    return {
        "model_id": MODEL_ID,
        "xml": str(XML),
        "xml_sha256": hashlib.sha256(XML.read_bytes()).hexdigest(),
        "bam_json": str(BAM_JSON),
        "bam_sha256": hashlib.sha256(BAM_JSON.read_bytes()).hexdigest(),
        "mass_kg": float(model.body_mass.sum()),
        "n_bodies": int(model.nbody - 1),
        "dof": int(model.nv - 6),
        "action_dof": len(JOINTS),
        "home_pose": "all_zero",
        "home_root_height_m": h,
        "home_com_m": data.subtree_com[model.body(ROOT_BODY).id].tolist(),
        "sole_positions_m": {
            s: data.site_xpos[model.site(s).id].tolist() for s in SOLE_SITES
        },
        "policy_joints_A": list(JOINTS),
        "tree_joints_C": list(TREE_JOINTS),
        "onnx_joint_names": list(ONNX_JOINT_NAMES),
        "body_names": list(TREE_BODIES),
        "policy_in_tree_idx": list(POLICY_IN_TREE_IDX),
        "hard_limits_rad": hard_limits(),
        "soft_limits_rad": soft_limits(),
        "action_clip": ACTION_CLIP,
        "action_scale": dict(ACTION_SCALE),
        "physics_dt": DT,
        "decimation": DECIMATION,
        "policy_dt": POLICY_DT,
        "fps": FPS,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
