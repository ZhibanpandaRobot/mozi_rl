"""Calibrated real moziv2 geometry and local training inputs for standup."""

import json
import os
from pathlib import Path

from ..walk import robot

ASSETS = Path(__file__).with_name("assets")
MODEL_DIR = Path(os.environ.get("MOZI_STANDUP_INPUTS", robot.ROOT / "rl/runs/standup_inputs"))
FEET = ("foot", "foot_2")
HANDS = ("right_elbow", "left_elbow")


def load(name):
    if name != "real":
        raise ValueError(f"Expected the calibrated real moziv2 robot, got {name}")
    return ASSETS / "robot_standup.xml", json.loads((ASSETS / "robot_standup.json").read_text())


def home():
    return dict(zip(robot.MODEL_NAMES, robot.HOME.tolist(), strict=True))
