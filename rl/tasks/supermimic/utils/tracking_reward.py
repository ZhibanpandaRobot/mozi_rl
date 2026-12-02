"""Backward-compatible facade for SuperMimic tracking rewards.

Canonical definitions now live in:
- `rl/tasks/supermimic/configs/reward_cfg.py` (pure-Python `TrackingRewardCfg` & profiles)
- `rl/tasks/supermimic/rewards.py`            (differentiable `tracking_reward` & `apply_env_rewards`)
"""

from __future__ import annotations

from ..rewards import (
    DEFAULT_TRACKING_REWARD_CFG,
    REWARD,
    TrackingRewardCfg,
    apply_env_rewards,
    mozi_sim2real_tracking_reward_cfg,
    mozi_tracking_reward_cfg,
    resolve_tracking_reward_cfg,
    tracking_reward,
)

__all__ = [
    "DEFAULT_TRACKING_REWARD_CFG",
    "REWARD",
    "TrackingRewardCfg",
    "apply_env_rewards",
    "mozi_sim2real_tracking_reward_cfg",
    "mozi_tracking_reward_cfg",
    "resolve_tracking_reward_cfg",
    "tracking_reward",
]
