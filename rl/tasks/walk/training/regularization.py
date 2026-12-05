"""Smoothness, hip-yaw and joint-limit regularization for the final walk task."""

import torch

HIP_YAW = dict(deviation_weight=-10.0, rate_weight=-1.0, turn_relax=1.0, min_gate=0.2)
HIP_YAW_JOINTS = ("right_hip_yaw", "left_hip_yaw")


def hip_yaw_deviation(env, turn_relax=1.0, min_gate=0.2):
    """sum (q_hip_yaw - q_home)^2, scaled by clamp(1 - |yaw cmd| / turn_relax, min_gate, 1)."""
    r = env.scene["robot"]
    ids = r.find_joints(HIP_YAW_JOINTS, preserve_order=True)[0]
    dev = (r.data.joint_pos[:, ids] - r.data.default_joint_pos[:, ids]).square().sum(-1)
    yaw = env.command_manager.get_command("twist")[:, 2].abs()
    return dev * (1.0 - yaw / turn_relax).clamp(min_gate, 1.0)


def hip_yaw_action_rate(env):
    """sum over the two hip-yaw action channels of (a_t - a_{t-1})^2 (raw policy output, like action_rate_l2)."""
    names = list(env.action_manager.get_term("joint_pos").target_names)
    ids = [names.index(n) for n in HIP_YAW_JOINTS]
    am = env.action_manager
    return (am.action[:, ids] - am.prev_action[:, ids]).square().sum(-1)


def hip_yaw_penalty(cfg):
    """Add the HIP_YAW reward terms to an official.environment() cfg."""
    from mjlab.managers.reward_manager import RewardTermCfg

    h = HIP_YAW
    cfg.rewards["hip_yaw_deviation"] = RewardTermCfg(
        func=hip_yaw_deviation,
        weight=h["deviation_weight"],
        params={"turn_relax": h["turn_relax"], "min_gate": h["min_gate"]},
    )
    cfg.rewards["hip_yaw_action_rate"] = RewardTermCfg(func=hip_yaw_action_rate, weight=h["rate_weight"])
    return cfg


class joint_vel_change:
    def __init__(self, cfg, env):
        from rl.tasks.walk.training.model import JOINTS

        self.ids = env.scene["robot"].find_joints(JOINTS, preserve_order=True)[0]
        self.prev = None
        self.fresh = None

    def __call__(self, env):
        qd = env.scene["robot"].data.joint_vel[:, self.ids]
        if self.prev is None:
            self.prev = qd.clone()
            self.fresh = torch.ones(qd.shape[0], dtype=torch.bool, device=qd.device)
        out = ((qd - self.prev) / env.step_dt).square().sum(-1) * ~self.fresh
        self.prev.copy_(qd)
        self.fresh.zero_()
        return out

    def reset(self, env_ids=None):
        if self.fresh is not None:
            self.fresh[slice(None) if env_ids is None else env_ids] = True


def action_acc(env):
    """mjlab action_acc_l2: sum (a_t - 2 a_{t-1} + a_{t-2})^2 over the raw policy actions.  Zig-zag targets (the policy's
    target reverses 8-14 times/s vs ~3 joint reversals/s, S2 @13000) have a much larger second difference than the gait
    swing, so this suppresses the per-step target reversals a real servo with backlash would follow."""
    from mjlab.envs.mdp.rewards import action_acc_l2

    return action_acc_l2(env)


def action_reversal(env):
    """sum over joints of max(0, -da_t * da_{t-1}), da_t = a_t - a_{t-1} (raw policy actions).  Non-zero only when a target
    changes direction; a smooth gait turnaround slows to da ~ 0 first and costs ~nothing, a zig-zag (fast on both
    sides) costs |da|^2.  A1 @14499 with observation noise: ~8 target reversals per joint per gait cycle vs 2 needed."""
    am = env.action_manager
    d1 = am.action - am.prev_action
    d0 = am.prev_action - am.prev_prev_action
    return (-(d1 * d0)).clamp(min=0.0).sum(-1)


REVERSAL_JOINTS = (
    "right_hip_roll",
    "left_hip_roll",
    "right_ankle_roll",
    "left_ankle_roll",
    "right_shoulder_roll",
    "left_shoulder_roll",
    "right_elbow",
    "left_elbow",
)


class joint_reversal:
    """sum over REVERSAL_JOINTS of max(0, -qd_t * qd_{t-1}) (joint velocity at policy rate): non-zero only when the output
    shaft actually turns around, scaled by the speed on both sides.  Only the joints still above 2 reversals per gait cycle
    on the 30%-heavier robot (M1 @17497: hip roll 4.0, ankle roll 4.7 at vx 0.1; shoulder roll / elbow 2.8-3.9); hip
    pitch / knee / ankle pitch are left alone so the sagittal gait is not touched."""

    JOINTS = REVERSAL_JOINTS

    def __init__(self, cfg, env):
        self.ids = env.scene["robot"].find_joints(self.JOINTS, preserve_order=True)[0]
        self.prev = None
        self.fresh = None

    def __call__(self, env):
        qd = env.scene["robot"].data.joint_vel[:, self.ids]
        if self.prev is None:
            self.prev = qd.clone()
            self.fresh = torch.ones(qd.shape[0], dtype=torch.bool, device=qd.device)
        out = (-(qd * self.prev)).clamp(min=0.0).sum(-1) * ~self.fresh
        self.prev.copy_(qd)
        self.fresh.zero_()
        return out

    def reset(self, env_ids=None):
        if self.fresh is not None:
            self.fresh[slice(None) if env_ids is None else env_ids] = True


class hip_yaw_reversal(joint_reversal):
    """joint_reversal on the two hip yaw joints only (K3a @21998: 4.7 reversals per gait cycle at vx 0.3)."""

    JOINTS = ("right_hip_yaw", "left_hip_yaw")


class soft_limit_excess:
    """Joint POSITION beyond the soft limit (joint_limits.SOFT_DEG), per joint e = max(0, q - hi, lo - q)
    (rad); value = sum(e) + quad * sum(e^2).  The linear part makes any excursion cost something, the quadratic part
    makes larger ones expensive (small occasional excursions are tolerated).  Targets are NOT clipped at the soft limit
    (--soft-limits bounds them to soft +- 30 deg), so the policy must keep the joints inside by itself.
    param table: joint_limits.TABLES 的名字（"current" = moziv1.1）。"""

    def __init__(self, cfg, env):
        from .joint_limits import soft_rad

        lim = soft_rad(cfg.params.get("table", "current"))
        names = list(lim)
        self.ids = env.scene["robot"].find_joints(names, preserve_order=True)[0]
        self.lo = torch.tensor([lim[n][0] for n in names], device=env.device)
        self.hi = torch.tensor([lim[n][1] for n in names], device=env.device)

    def __call__(self, env, quad=20.0, table="current"):
        q = env.scene["robot"].data.joint_pos[:, self.ids]
        e = (q - self.hi).clamp(min=0.0) + (self.lo - q).clamp(min=0.0)
        return e.sum(-1) + quad * e.square().sum(-1)


TERMS = {
    "joint_vel_change": joint_vel_change,
    "action_acc": action_acc,
    "action_reversal": action_reversal,
    "joint_reversal": joint_reversal,
    "hip_yaw_reversal": hip_yaw_reversal,
    "soft_limit_excess": soft_limit_excess,
}
