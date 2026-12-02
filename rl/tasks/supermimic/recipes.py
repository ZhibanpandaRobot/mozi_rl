"""Pure-Python SuperMimic recipes facade for MOZI V1.0 (no torch/mjlab/mujoco imports).

The canonical modular definitions now live in `rl/tasks/supermimic/configs/`:
- `configs/asset_cfg.py`
- `configs/actuator_cfg.py`
- `configs/randomization_cfg.py`
- `configs/reward_cfg.py`
- `configs/train_cfg.py`

This module re-exports the recipe symbols for full backward compatibility.
"""

from __future__ import annotations

from .configs.actuator_cfg import min_action_history_len
from .configs.train_cfg import DEFAULT_RECIPE, RECIPES, SuperMimicRecipe, get_recipe

__all__ = [
    "DEFAULT_RECIPE",
    "RECIPES",
    "SuperMimicRecipe",
    "get_recipe",
    "min_action_history_len",
]
