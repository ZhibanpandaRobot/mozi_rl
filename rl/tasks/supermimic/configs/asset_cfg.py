"""Pure-Python robot asset configuration for SuperMimic on MOZI V1.0.

Single source of truth for paths, 19-DoF Policy A-order / MJCF Tree C-order,
joint groups, HOME pose, action scale/clip, timing, contact defaults, and
expected CAD joint axes. Zero torch / mujoco / mjlab imports.
"""

from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[4]
MODEL_DIR: Path = ROOT / "model"
XML: Path = MODEL_DIR / "mjcf" / "robot_moziv1.0.xml"
URDF: Path = MODEL_DIR / "urdf" / "MOZI-V1.0-1119-1801.SLDASM.urdf"
MESHES: Path = MODEL_DIR / "meshes"
BAM_JSON: Path = ROOT / "bam" / "1910_hd1910A_sts3215.json"

MODEL_ID: str = "moziv1.0-1119-zero"
HEAD_JOINT: str = "head"
ROOT_BODY: str = "trunk"
FOOT_BODIES: tuple[str, str] = ("foot", "foot_2")  # (right, left)
FOOT_SITES: tuple[str, str] = ("right_foot", "left_foot")
SOLE_SITES: tuple[str, str] = ("right_sole", "left_sole")

# Strategy A-order body joints (18 joints, right then left, hip yaw -> roll -> pitch).
BODY_JOINTS: tuple[str, ...] = tuple(
    f"{side}_{name}"
    for side in ("right", "left")
    for name in (
        "shoulder_pitch",
        "shoulder_roll",
        "elbow",
        "hip_yaw",
        "hip_roll",
        "hip_pitch",
        "knee",
        "ankle_pitch",
        "ankle_roll",
    )
)
# Full 19-DoF whole-body policy order: leading `head` + 18 Strategy A-order body joints.
JOINTS: tuple[str, ...] = (HEAD_JOINT,) + BODY_JOINTS
ONNX_JOINT_NAMES: tuple[str, ...] = JOINTS

# Leg vs upper-body joint groups (used for hardware-calibrated Kp split & DR).
LEG_JOINTS: tuple[str, ...] = tuple(
    f"{side}_{name}"
    for side in ("right", "left")
    for name in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
)
UPPER_BODY_JOINTS: tuple[str, ...] = tuple(j for j in JOINTS if j not in LEG_JOINTS)

# MJCF Tree C-order: 19 hinge joints matching robot_moziv1.0.xml (hip pitch -> roll -> yaw).
TREE_JOINTS: tuple[str, ...] = (
    HEAD_JOINT,
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_elbow",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_elbow",
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
)

TREE_BODIES: tuple[str, ...] = (
    "trunk",
    "head",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_elbow",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "foot",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_elbow",
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "foot_2",
)

# Name-derived bijections between 19-DoF Policy A-order and 19-DoF Tree C-order.
POLICY_IN_TREE_IDX: tuple[int, ...] = tuple(TREE_JOINTS.index(n) for n in JOINTS)
HEAD_IN_TREE_IDX: int = TREE_JOINTS.index(HEAD_JOINT)
TREE_IN_POLICY_IDX: tuple[int, ...] = tuple(JOINTS.index(n) for n in TREE_JOINTS)
TREE_IN_ONNX_IDX: tuple[int, ...] = TREE_IN_POLICY_IDX

# All-zero HOME pose across all 19 joints.
HOME: dict[str, float] = dict.fromkeys(TREE_JOINTS, 0.0)
HOME_POLICY: tuple[float, ...] = tuple(HOME[n] for n in JOINTS)
HOME_TREE: tuple[float, ...] = tuple(HOME[n] for n in TREE_JOINTS)

# Uniform action clip and per-joint scale (radians per unit action) in 19-DoF Policy A-order.
ACTION_CLIP: float = 3.0
ACTION_SCALE: dict[str, float] = {
    HEAD_JOINT: 0.25,
    **dict(
        zip(BODY_JOINTS, [1.05, 1.05, 0.55, 0.55, 0.60, 0.55, 0.75, 0.35, 0.20] * 2)
    ),
}

# 250 Hz physics / 50 Hz policy timing matching mozi_rl & 50 Hz motion clips.
DT: float = 0.004
DECIMATION: int = 5
POLICY_DT: float = DT * DECIMATION
FPS: int = round(1.0 / POLICY_DT)

# Default tracked bodies for whole-body tracking (all 20 robot links).
TRACKED_BODIES: tuple[str, ...] = TREE_BODIES
FOOT_BODY_INDICES: tuple[int, int] = (
    TREE_BODIES.index(FOOT_BODIES[0]),
    TREE_BODIES.index(FOOT_BODIES[1]),
)

# Contact & joint-limit defaults applied when building the MuJoCo scene/entity.
# condim=4 enables sliding + torsional sole friction (rubber pad twist resistance on real floors);
# solref=(0.01, 0.7) replaces MuJoCo's overdamped (0.02, 1.0) marshmallow default with firm-floor contact.
CONTACT_FRICTION: tuple[float, float, float] = (0.8, 0.01, 0.0001)
CONTACT_CONDIM: int = 4
CONTACT_SOLREF: tuple[float, float] = (0.01, 0.7)
SOFT_JOINT_POS_LIMIT_FACTOR: float = 0.95
DEFAULT_SOFT_LIMIT_MARGIN_DEG: float = 5.0

# Expected joint axes in robot_moziv1.0.xml (MOZI-V1.0-1119-1801 CAD).
EXPECTED_AXES: dict[str, tuple[float, float, float]] = {
    "head": (0.0, 0.0, -1.0),
    "right_shoulder_pitch": (0.0, 1.0, 0.0),
    "right_shoulder_roll": (1.0, 0.0, 0.0),
    "right_elbow": (1.0, 0.0, 0.0),
    "right_hip_pitch": (0.0, 1.0, 0.0),
    "right_hip_roll": (1.0, 0.0, 0.0),
    "right_hip_yaw": (0.0, 0.0, 1.0),
    "right_knee": (0.0, 1.0, 0.0),
    "right_ankle_pitch": (0.0, 1.0, 0.0),
    "right_ankle_roll": (1.0, 0.0, 0.0),
    "left_shoulder_pitch": (0.0, 1.0, 0.0),
    "left_shoulder_roll": (1.0, 0.0, 0.0),
    "left_elbow": (1.0, 0.0, 0.0),
    "left_hip_pitch": (0.0, 1.0, 0.0),
    "left_hip_roll": (1.0, 0.0, 0.0),
    "left_hip_yaw": (0.0, 0.0, 1.0),
    "left_knee": (0.0, 1.0, 0.0),
    "left_ankle_pitch": (0.0, 1.0, 0.0),
    "left_ankle_roll": (1.0, 0.0, 0.0),
}


def asset_summary() -> dict:
    """Compact serializable summary of MOZI V1.0 asset settings for `manifest.json`."""
    return {
        "model_id": MODEL_ID,
        "xml_rel_path": XML.relative_to(ROOT).as_posix(),
        "bam_json_rel_path": BAM_JSON.relative_to(ROOT).as_posix(),
        "action_clip": ACTION_CLIP,
        "action_scale": dict(ACTION_SCALE),
        "dt": DT,
        "decimation": DECIMATION,
        "policy_dt": POLICY_DT,
        "soft_joint_pos_limit_factor": SOFT_JOINT_POS_LIMIT_FACTOR,
        "soft_limit_margin_deg": DEFAULT_SOFT_LIMIT_MARGIN_DEG,
    }
