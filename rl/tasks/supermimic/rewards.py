"""Differentiable tracking reward & real-env reward binding for SuperMimic.

Declarative reward weights and profiles (`TrackingRewardCfg`, `REWARD_PROFILES`,
`resolve_tracking_reward_cfg`) live in `configs/reward_cfg.py` and are re-exported
here. This module implements:
- `tracking_reward()`  : Differentiable Gaussian-kernel reward + Sim2Real regularizers
                         for WorldModelEnv BPTT.
- `apply_env_rewards()`: 1-to-1 reward weight & std wiring onto `ManagerBasedRlEnvCfg`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers import RewardTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from .configs.asset_cfg import TREE_JOINTS
from .configs.reward_cfg import (
    DEFAULT_TRACKING_REWARD_CFG,
    REWARD,
    TrackingRewardCfg,
    mozi_sim2real_tracking_reward_cfg,
    mozi_tracking_reward_cfg,
    resolve_tracking_reward_cfg,
)

ARM_TREE_INDICES: tuple[int, ...] = tuple(
    TREE_JOINTS.index(name)
    for name in (
        "right_shoulder_pitch",
        "right_shoulder_roll",
        "right_elbow",
        "left_shoulder_pitch",
        "left_shoulder_roll",
        "left_elbow",
    )
)
from .utils.helpers import rotation_error_magnitude, small_matmul

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnvCfg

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


def motion_joint_pos_error_exp(
    env,
    command_name: str,
    std: float,
    joint_indices: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Direct joint-position tracking kernel matching differentiable `tracking_reward()`."""
    command = env.command_manager.get_term(command_name)
    ref_q = command.motion.joint_pos[command.time_steps]
    cur_q = env.scene["robot"].data.joint_pos
    if joint_indices is not None:
        idx = list(joint_indices)
        err = torch.mean((cur_q[:, idx] - ref_q[:, idx]) ** 2, dim=-1)
    else:
        err = torch.mean((cur_q - ref_q) ** 2, dim=-1)
    return torch.exp(-err / (std**2))


def apply_env_rewards(env_cfg: ManagerBasedRlEnvCfg, rcfg: TrackingRewardCfg) -> None:
    """Align real-env mjlab reward weights/stds 1-to-1 with differentiable `TrackingRewardCfg`."""
    env_cfg.rewards.pop("self_collisions", None)
    env_cfg.rewards["motion_global_root_pos"].weight = rcfg.anchor_pos_weight
    env_cfg.rewards["motion_global_root_pos"].params["std"] = rcfg.anchor_pos_std
    env_cfg.rewards["motion_global_root_ori"].weight = rcfg.anchor_ori_weight
    env_cfg.rewards["motion_global_root_ori"].params["std"] = rcfg.anchor_ori_std
    env_cfg.rewards["motion_body_pos"].weight = rcfg.body_pos_weight
    env_cfg.rewards["motion_body_pos"].params["std"] = rcfg.body_pos_std
    if rcfg.foot_pos_weight > 0.0:
        from mjlab.tasks.tracking.mdp import rewards as tr_rewards

        env_cfg.rewards["motion_foot_pos"] = RewardTermCfg(
            func=tr_rewards.motion_relative_body_position_error_exp,
            weight=rcfg.foot_pos_weight,
            params={
                "command_name": "motion",
                "std": rcfg.foot_pos_std,
                "body_names": ("foot", "foot_2"),
            },
        )
    else:
        env_cfg.rewards.pop("motion_foot_pos", None)
    env_cfg.rewards["motion_body_ori"].weight = rcfg.body_ori_weight
    env_cfg.rewards["motion_body_ori"].params["std"] = rcfg.body_ori_std
    env_cfg.rewards["motion_body_lin_vel"].weight = rcfg.body_lin_vel_weight
    env_cfg.rewards["motion_body_lin_vel"].params["std"] = rcfg.body_lin_vel_std
    env_cfg.rewards["motion_body_ang_vel"].weight = rcfg.body_ang_vel_weight
    env_cfg.rewards["motion_body_ang_vel"].params["std"] = rcfg.body_ang_vel_std
    if rcfg.joint_pos_weight > 0.0:
        env_cfg.rewards["motion_joint_pos"] = RewardTermCfg(
            func=motion_joint_pos_error_exp,
            weight=rcfg.joint_pos_weight,
            params={"command_name": "motion", "std": rcfg.joint_pos_std},
        )
    else:
        env_cfg.rewards.pop("motion_joint_pos", None)
    if rcfg.arm_joint_pos_weight > 0.0:
        env_cfg.rewards["motion_arm_joint_pos"] = RewardTermCfg(
            func=motion_joint_pos_error_exp,
            weight=rcfg.arm_joint_pos_weight,
            params={
                "command_name": "motion",
                "std": rcfg.arm_joint_pos_std,
                "joint_indices": ARM_TREE_INDICES,
            },
        )
    else:
        env_cfg.rewards.pop("motion_arm_joint_pos", None)
    env_cfg.rewards["action_rate_l2"].weight = -rcfg.action_rate_weight
    env_cfg.rewards["joint_limit"].weight = -rcfg.joint_limit_weight


def _reanchor_targets(
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    pred_root_pos: torch.Tensor,
    pred_root_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-anchor target body poses to predicted root xy + yaw."""
    anchor_pos = target_pos[..., 0:1, :]
    delta_pos = torch.cat([pred_root_pos[..., :2], target_pos[..., 0, 2:3]], dim=-1)
    delta_mat = matrix_from_quat(
        yaw_quat(quat_mul(pred_root_quat, quat_inv(target_quat[..., 0, :])))
    ).unsqueeze(-3)

    rel_pos = target_pos - anchor_pos
    tgt_pos = (
        delta_pos.unsqueeze(-2) + small_matmul(delta_mat, rel_pos.unsqueeze(-1))[..., 0]
    )
    tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
    return tgt_pos, tgt_mat


def tracking_reward(
    aux_state: torch.Tensor,
    pred_pos: torch.Tensor,
    pred_rot_mat: torch.Tensor,
    pred_lin_vel: torch.Tensor,
    pred_ang_vel: torch.Tensor,
    joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    target_lin_vel: torch.Tensor,
    target_ang_vel: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    dt: float,
    cfg: TrackingRewardCfg = DEFAULT_TRACKING_REWARD_CFG,
    *,
    target_joint_pos: torch.Tensor | None = None,
    prev_last_action: torch.Tensor | None = None,
    action_scale: torch.Tensor | None = None,
    action_to_tree_idx: torch.Tensor | None = None,
    action_hard_limits: torch.Tensor | None = None,
    foot_body_indices: tuple[int, int] = (10, 19),
) -> torch.Tensor:
    """Differentiable Gaussian-kernel motion tracking reward + regularizers."""
    tgt_pos, tgt_mat = _reanchor_targets(
        target_pos, target_quat, aux_state[..., :3], aux_state[..., 3:7]
    )

    terms: list[tuple[torch.Tensor, float, float]] = [
        (
            torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1),
            cfg.anchor_pos_weight,
            cfg.anchor_pos_std,
        ),
        (
            rotation_error_magnitude(
                pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
            )
            ** 2,
            cfg.anchor_ori_weight,
            cfg.anchor_ori_std,
        ),
        (
            torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1),
            cfg.body_pos_weight,
            cfg.body_pos_std,
        ),
        (
            (rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1),
            cfg.body_ori_weight,
            cfg.body_ori_std,
        ),
        (
            torch.sum((pred_lin_vel - target_lin_vel) ** 2, dim=-1).mean(-1),
            cfg.body_lin_vel_weight,
            cfg.body_lin_vel_std,
        ),
        (
            torch.sum((pred_ang_vel - target_ang_vel) ** 2, dim=-1).mean(-1),
            cfg.body_ang_vel_weight,
            cfg.body_ang_vel_std,
        ),
    ]
    reward = sum(w * torch.exp(-err / (std**2)) for err, w, std in terms)

    if cfg.foot_pos_weight > 0.0 and pred_pos.shape[-2] > max(foot_body_indices):
        fidx = list(foot_body_indices)
        foot_err = torch.sum(
            (pred_pos[..., fidx, :] - tgt_pos[..., fidx, :]) ** 2, dim=-1
        ).mean(-1)
        reward = reward + cfg.foot_pos_weight * torch.exp(-foot_err / (cfg.foot_pos_std**2))

    joint_pos, _ = joint_state.chunk(2, dim=-1)
    if cfg.joint_pos_weight > 0.0 and target_joint_pos is not None:
        j_err = torch.mean((joint_pos - target_joint_pos) ** 2, dim=-1)
        reward = reward + cfg.joint_pos_weight * torch.exp(-j_err / (cfg.joint_pos_std**2))
    if cfg.arm_joint_pos_weight > 0.0 and target_joint_pos is not None:
        arm_idx = list(ARM_TREE_INDICES)
        arm_err = torch.mean(
            (joint_pos[..., arm_idx] - target_joint_pos[..., arm_idx]) ** 2, dim=-1
        )
        reward = reward + cfg.arm_joint_pos_weight * torch.exp(
            -arm_err / (cfg.arm_joint_pos_std**2)
        )

    delta1 = action - last_action
    if cfg.use_scaled_action_rate and action_scale is not None:
        delta1 = delta1 * action_scale
    action_rate = torch.sum(delta1 * delta1, dim=-1)
    penalties = cfg.action_rate_weight * action_rate

    if cfg.action_accel_weight > 0.0 and prev_last_action is not None:
        delta2 = action - 2.0 * last_action + prev_last_action
        if action_scale is not None:
            delta2 = delta2 * action_scale
        penalties = penalties + cfg.action_accel_weight * torch.sum(delta2 * delta2, dim=-1)

    lo, hi = soft_joint_pos_limits.unbind(-1)
    excess = (lo - joint_pos).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
    if cfg.joint_limit_quad_coeff > 0.0:
        joint_limit = (excess + cfg.joint_limit_quad_coeff * excess.square()).sum(-1)
    else:
        joint_limit = excess.sum(-1)
    penalties = penalties + cfg.joint_limit_weight * joint_limit

    if cfg.foot_slip_weight > 0.0 and pred_pos.shape[-2] > max(foot_body_indices):
        fidx = list(foot_body_indices)
        foot_z = pred_pos[..., fidx, 2]
        contact = torch.sigmoid((cfg.foot_slip_height_thresh - foot_z) / 0.008)
        ref_xy_speed = torch.linalg.norm(target_lin_vel[..., fidx, :2], dim=-1)
        stance_mask = contact * (ref_xy_speed < cfg.foot_slip_ref_vel_thresh).to(contact.dtype)
        foot_xy_sq = torch.sum(pred_lin_vel[..., fidx, :2] ** 2, dim=-1)
        penalties = penalties + cfg.foot_slip_weight * (stance_mask * foot_xy_sq).sum(-1)

    if cfg.torque_proxy_weight > 0.0 and action_scale is not None:
        q_tgt = action * action_scale
        if action_to_tree_idx is not None:
            q_tgt = q_tgt[..., action_to_tree_idx]
        if q_tgt.shape[-1] == joint_pos.shape[-1]:
            penalties = penalties + cfg.torque_proxy_weight * torch.sum(
                (q_tgt - joint_pos) ** 2, dim=-1
            )

    if (
        cfg.action_bounds_weight > 0.0
        and action_hard_limits is not None
        and action_scale is not None
    ):
        q_cmd = action * action_scale
        a_lo, a_hi = action_hard_limits.unbind(-1)
        oob = (a_lo - q_cmd).clamp(min=0.0) + (q_cmd - a_hi).clamp(min=0.0)
        penalties = penalties + cfg.action_bounds_weight * torch.sum(oob * oob, dim=-1)

    return dt * (reward - penalties)
