"""MOZI V1.1 joint limits for walk training, derived from the walk joint contract.

SOFT = the joint range the policy may use (deg), taken from ``rl.tasks.walk.robot.SOFT_DEG``.
HARD = the mechanical stops, ``robot.HARD_MARGIN_DEG`` outside the soft range on both ends.
Left and right are mirror images: roll joints are negated, all other joints are identical.

``"current"`` is accepted wherever a table name is expected and resolves to the MOZI V1.1 table.
"""

import math

from .. import robot

TABLE = "moziv1.1"
SOFT_DEG = dict(robot.SOFT_DEG)
HARD_DEG = {k: (lo - robot.HARD_MARGIN_DEG, hi + robot.HARD_MARGIN_DEG) for k, (lo, hi) in SOFT_DEG.items()}
HARD_RAD = {k: (math.radians(lo), math.radians(hi)) for k, (lo, hi) in HARD_DEG.items()}
TABLES = {"current": SOFT_DEG, TABLE: SOFT_DEG}


def robot_table():
    """Name of the limit table of the trained robot."""
    return TABLE


def resolve(table="current"):
    """Map ``"current"`` to the MOZI V1.1 table name and reject unknown names."""
    if table not in TABLES:
        raise ValueError(f"Unknown joint limit table {table!r}")
    return TABLE


def soft_rad(table="current"):
    """Soft limits in radians."""
    resolve(table)
    return {k: (math.radians(lo), math.radians(hi)) for k, (lo, hi) in SOFT_DEG.items()}


def hard_rad(table="current"):
    """Mechanical stops in radians."""
    resolve(table)
    return dict(HARD_RAD)


def check():
    """Soft limits lie strictly inside the stops and the left side mirrors the right side."""
    soft = soft_rad()
    if set(soft) != set(HARD_RAD):
        raise ValueError("Soft and hard limit tables cover different joints")
    for name, (lo, hi) in soft.items():
        hard_lo, hard_hi = HARD_RAD[name]
        if not hard_lo < lo < hi < hard_hi:
            raise ValueError(f"{name}: soft range {lo, hi} not inside {hard_lo, hard_hi}")
    for name, (lo, hi) in SOFT_DEG.items():
        if not name.startswith("right_"):
            continue
        mirrored = (-hi, -lo) if "roll" in name else (lo, hi)
        if SOFT_DEG["left_" + name[6:]] != mirrored:
            raise ValueError(f"{name}: left side does not mirror the right side")


check()
