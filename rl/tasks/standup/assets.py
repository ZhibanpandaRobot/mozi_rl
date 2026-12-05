"""Standup robot geometry and local training inputs."""

import json
import os
from pathlib import Path

import mujoco

from ..walk import robot

ASSETS = Path(__file__).with_name("assets")
CALIBRATION = ASSETS / "robot_standup.json"
MODEL_DIR = Path(os.environ.get("MOZI_STANDUP_INPUTS", robot.ROOT / "rl/runs/standup_inputs"))
FEET = ("foot", "foot_2")
HANDS = ("right_elbow", "left_elbow")
# The trunk collision hull overlaps the hip roll / yaw hulls in deep crouches; contacts between them are not physical.
HULL_EXCLUDES = (("trunk", "right_hip_roll"), ("trunk", "right_hip_yaw"), ("trunk", "left_hip_roll"), ("trunk", "left_hip_yaw"))


def load(name):
    if name != "real":
        raise ValueError(f"Expected the calibrated real robot, got {name}")
    return robot.XML, json.loads(CALIBRATION.read_text())


def spec(xml=robot.XML):
    """Robot MjSpec with the standup self-contact exclusions."""
    result = mujoco.MjSpec.from_file(str(xml))
    add_hull_excludes(result)
    return result


def add_hull_excludes(target):
    existing = {tuple(sorted((ex.bodyname1, ex.bodyname2))) for ex in target.excludes}
    for a, b in HULL_EXCLUDES:
        if tuple(sorted((a, b))) not in existing:
            target.add_exclude(bodyname1=a, bodyname2=b)


def home():
    return dict(zip(robot.MODEL_NAMES, robot.HOME.tolist(), strict=True))
