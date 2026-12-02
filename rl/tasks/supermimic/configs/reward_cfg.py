"""Pure-Python tracking reward configuration for SuperMimic on MOZI V1.0.

Single active configuration: edit the weights and Gaussian kernel stds directly
on `TrackingRewardCfg`. Shared 1-to-1 between real-env rewards
(`rewards.apply_env_rewards`) and World Model BPTT (`rewards.tracking_reward`).
Zero torch / mjlab / mujoco imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrackingRewardCfg:
    """Weights and Gaussian kernel widths for MOZI V1.0 tracking reward (edit directly)."""

    anchor_pos_weight: float = 0.5
    anchor_pos_std: float = 0.11
    anchor_ori_weight: float = 0.5
    anchor_ori_std: float = 0.35
    body_pos_weight: float = 1.0
    body_pos_std: float = 0.10
    # Dedicated 2-foot endpoint position tracking (3.8 cm kernel): preserves crisp high kicks
    # while APA CoM pre-shift in retargeting guarantees balanced liftoff.
    foot_pos_weight: float = 1.0
    foot_pos_std: float = 0.038
    body_ori_weight: float = 1.0
    body_ori_std: float = 0.35
    body_lin_vel_weight: float = 1.0
    body_lin_vel_std: float = 0.45
    body_ang_vel_weight: float = 1.0
    body_ang_vel_std: float = 2.50
    # Direct joint-angle tracking term prevents single-leg straight-knee local optima
    # that Cartesian body_pos/ori rewards alone fail to disambiguate (e.g. freestyle/popping left_knee).
    # Weight 0.90 / std 0.25 (~15.7% total joint tracking alongside arm_joint_pos) keeps balance dominant (84.3%).
    joint_pos_weight: float = 0.90
    joint_pos_std: float = 0.25
    # Dedicated 6-DOF upper-limb joint-angle tracking (0.15 rad ~= 8.6 deg Gaussian kernel, weight 0.22):
    # gives 7.6x tighter local restoring stiffness than baseline joint_pos to eliminate parallel-X-axis
    # (shoulder_roll + elbow) Z-kinks and standing flare, while keeping max saturation cost (0.22) strictly
    # subordinate to trunk/body balance (anchor_ori=0.50 + body_ori=1.00) during dynamic jump landings.
    arm_joint_pos_weight: float = 0.22
    arm_joint_pos_std: float = 0.15
    # Smoothness & Sim2Real regularizers (set any weight to 0.0 to disable).
    # Keep light action_rate (0.28) + stronger 2nd-order action_accel (0.16) to suppress
    # 5-15 Hz limit-cycle whips under real loop delay without killing knee bend.
    action_rate_weight: float = 0.28
    use_scaled_action_rate: bool = True
    action_accel_weight: float = 0.20
    foot_slip_weight: float = 0.30
    foot_slip_height_thresh: float = 0.035
    foot_slip_ref_vel_thresh: float = 0.08
    torque_proxy_weight: float = 0.04
    # K17 quadratic soft-limit barrier: excess + quad_coeff * excess^2.
    joint_limit_weight: float = 2.0
    joint_limit_quad_coeff: float = 20.0
    # Analytical dead-zone barrier on commanded target q_cmd = action * scale outside hard limits:
    # gives direct restoring BPTT gradient on one-sided 0-bounded joints (knees, shoulder_roll)
    # where MuJoCo hard-clips out-of-bounds actions and flattens World Model Jacobians.
    action_bounds_weight: float = 2.0

    def to_dict(self) -> dict:
        return asdict(self)


REWARD = TrackingRewardCfg()
DEFAULT_TRACKING_REWARD_CFG = REWARD


def mozi_tracking_reward_cfg() -> TrackingRewardCfg:
    return REWARD


def mozi_sim2real_tracking_reward_cfg() -> TrackingRewardCfg:
    return REWARD


def resolve_tracking_reward_cfg(
    reward_profile: str = "sim2real",
    *,
    use_mozi_reward_scale: bool = True,
) -> TrackingRewardCfg:
    del reward_profile, use_mozi_reward_scale
    return REWARD
