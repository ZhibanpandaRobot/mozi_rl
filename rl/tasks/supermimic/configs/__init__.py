"""Pure-Python SuperMimic configuration package (zero torch / mjlab / mujoco imports).

Each file holds ONE active configuration — edit values in place:
- `asset_cfg.py`         : Robot asset paths, 19-DoF joint orders, HOME, action scales, limits & timing.
- `actuator_cfg.py`      : BAM STS3215 nominal Kp split, voltage/sag, and command latency (`ACTUATOR`).
- `randomization_cfg.py` : Physics DR, reset perturbations, and deployment DR (`RANDOMIZATION`).
- `reward_cfg.py`        : Shared tracking reward weights & kernel stds (`REWARD`).
- `train_cfg.py`         : Active recipe (`TRAIN_CFG`), algorithm & launch defaults (`DEFAULT_TRAIN_LAUNCH`).
"""

from __future__ import annotations

from .actuator_cfg import (
    ACTUATOR,
    ActuatorCfg,
    kp_fw_per_policy_joint,
    kp_fw_per_tree_joint,
    min_action_history_len,
)
from .randomization_cfg import (
    DeploymentDrCfg,
    FootFrictionDrCfg,
    PROPRIO_NOISE_HALF_WIDTHS,
    PhysicsDrCfg,
    RANDOMIZATION,
    RandomizationCfg,
    ResetPerturbCfg,
    SlopDrCfg,
)
from .reward_cfg import (
    DEFAULT_TRACKING_REWARD_CFG,
    REWARD,
    TrackingRewardCfg,
    mozi_sim2real_tracking_reward_cfg,
    mozi_tracking_reward_cfg,
    resolve_tracking_reward_cfg,
)
from .train_cfg import (
    AlgoCfg,
    DEFAULT_RECIPE,
    DEFAULT_TRAIN_LAUNCH,
    RECIPES,
    SuperMimicRecipe,
    TRAIN_CFG,
    TrainLaunchCfg,
    get_recipe,
)

__all__ = [
    "ACTUATOR",
    "ActuatorCfg",
    "AlgoCfg",
    "DEFAULT_RECIPE",
    "DEFAULT_TRACKING_REWARD_CFG",
    "DEFAULT_TRAIN_LAUNCH",
    "DeploymentDrCfg",
    "FootFrictionDrCfg",
    "PROPRIO_NOISE_HALF_WIDTHS",
    "PhysicsDrCfg",
    "RANDOMIZATION",
    "RECIPES",
    "REWARD",
    "RandomizationCfg",
    "ResetPerturbCfg",
    "SlopDrCfg",
    "SuperMimicRecipe",
    "TRAIN_CFG",
    "TrackingRewardCfg",
    "TrainLaunchCfg",
    "get_recipe",
    "kp_fw_per_policy_joint",
    "kp_fw_per_tree_joint",
    "min_action_history_len",
    "mozi_sim2real_tracking_reward_cfg",
    "mozi_tracking_reward_cfg",
    "resolve_tracking_reward_cfg",
]
