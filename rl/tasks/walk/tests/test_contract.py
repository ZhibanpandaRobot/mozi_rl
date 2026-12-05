"""The shared walk/standup ONNX contract and the derived joint limit tables."""

import math

import pytest

from rl.tasks.walk import robot
from rl.tasks.walk.training import joint_limits


@pytest.mark.parametrize("recipe", ["walk", "standup"])
def test_onnx_metadata_names_the_replay_recipe(recipe):
    meta = robot.onnx_metadata(recipe)
    assert meta["recipe"] == recipe
    assert tuple(meta["joint_names"].split(",")) == robot.MODEL_NAMES
    assert meta["observation_names"] == robot.OBSERVATION_NAMES
    assert len(meta["default_joint_pos"].split(",")) == len(robot.MODEL_NAMES)


def test_onnx_metadata_rejects_unknown_recipes():
    with pytest.raises(ValueError):
        robot.onnx_metadata("velocity")


def test_joint_limits_follow_the_walk_contract():
    assert joint_limits.resolve() == joint_limits.robot_table() == "moziv1.1"
    soft, hard = joint_limits.soft_rad(), joint_limits.hard_rad()
    assert set(soft) == set(hard) == set(robot.MODEL_NAMES)
    margin = math.radians(robot.HARD_MARGIN_DEG)
    for name, (lo, hi) in soft.items():
        assert (lo, hi) == pytest.approx(tuple(math.radians(x) for x in robot.SOFT_DEG[name]))
        assert hard[name] == pytest.approx((lo - margin, hi + margin))
    with pytest.raises(ValueError):
        joint_limits.resolve("moziv1")
