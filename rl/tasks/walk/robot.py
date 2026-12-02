"""Nominal moziv2 joint contract shared by walk and standup, in policy order (right side first)."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
XML = ROOT / "model/mjcf/robot_moziv1.0.xml"
BAM = ROOT / "bam/1910_hd1910A_sts3215.json"

# name, right/left HOME (deg), right/left soft range (deg), nominal BAM Kp.
# Soft ranges are the mechanical stops moved 5 deg inwards (HARD_MARGIN_DEG).
_JOINTS = (
    ("shoulder_pitch", (0, 0), ((-175, 85), (-175, 85)), 10.2),
    ("shoulder_roll", (-5, 5), ((-175, -5), (5, 175)), 10.2),
    ("elbow", (0, 0), ((-85, 85), (-85, 85)), 10.2),
    ("hip_yaw", (0, 0), ((-85, 85), (-85, 85)), 12.4),
    ("hip_roll", (0, 0), ((-95, 25), (-25, 95)), 12.4),
    ("hip_pitch", (-2.5, -2.5), ((-85, 85), (-85, 85)), 12.4),
    ("knee", (5, 5), ((5, 125), (5, 125)), 12.4),
    ("ankle_pitch", (-2.5, -2.5), ((-45, 45), (-45, 45)), 12.4),
    ("ankle_roll", (0, 0), ((-25, 25), (-25, 25)), 12.4),
)
HOME_DEG = {"head": 0}
SOFT_DEG = {"head": (-40, 40)}
KP = {"head": 5.0}
for i, side in enumerate(("right", "left")):
    for joint, home, soft, kp in _JOINTS:
        name = f"{side}_{joint}"
        HOME_DEG[name], SOFT_DEG[name], KP[name] = home[i], soft[i], kp

HARD_MARGIN_DEG = 5.0
MODEL_NAMES = tuple(HOME_DEG)
ACTION_NAMES = MODEL_NAMES[1:]
HOME = np.deg2rad(list(HOME_DEG.values()))
ACTION_SCALE = 1.0
OBSERVATION_NAMES = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command"
OBS_DIM, ACTION_DIM = 63, 18


def target_bounds(name):
    arm = "shoulder" in name or "elbow" in name
    margin = 30 if arm else 14
    lo, hi = SOFT_DEG[name]
    lo, hi = max(-175, lo - margin), min(175, hi + margin)
    if arm:
        envelope = 30 if "shoulder_pitch" in name else 20
        lo = max(lo, HOME_DEG[name] - envelope)
        hi = min(hi, HOME_DEG[name] + envelope)
    return np.deg2rad((lo, hi))


BOUNDS = np.array([target_bounds(name) for name in ACTION_NAMES])


def onnx_metadata(recipe):
    """ONNX metadata of a 63-input locomotion actor; ``recipe`` selects the replay adapter."""
    if recipe not in ("walk", "standup"):
        raise ValueError(f"Unknown locomotion recipe {recipe!r}")
    return {
        "joint_names": ",".join(MODEL_NAMES),
        "default_joint_pos": ",".join(format(x, ".17g") for x in HOME),
        "action_scale": str(ACTION_SCALE),
        "observation_names": OBSERVATION_NAMES,
        "command_names": "twist",
        "recipe": recipe,
    }
