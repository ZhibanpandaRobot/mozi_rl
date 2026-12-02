"""Bounded policy actions: target within joint limit +- margin (``--action-bound DEG``).

Real robot (2026-11-11, K11 capture 066f1c10): a shoulder target went past its limit, the policy kept pushing, and
because the policy observes its own RAW last action the output grew ~10% per step (to 1e10) and dragged every joint,
legs included, to its limit.  mozi now bounds the action so that the servo target stays within
[joint limit - margin, joint limit + margin] (margin 30 deg: 60% stall torque at firmware P 5, BAM 1910_m6) and uses
the BOUNDED action as the last-action input.  This module makes the simulation identical: the raw action is clamped
to the same bound at the ActionManager entry (before it stores the action history), so the processed target, the
actor/critic `actions` observation and the action-rate rewards all see the bounded action (mjlab's own `clip` only
clamps the processed target, not the observed raw action).
Optional arm envelope (--arm-envelope DEG): shoulder/elbow targets additionally within default pose +- DEG
(K11 in sim uses shoulder pitch -38..+5 deg; on the real robot the arm was driven to +60 deg, where the runaway began).
Bounds come from the simulated joint ranges (URDF ranges = runtime policy target limits) and the actuator
default positions; the servo single-turn guard (+-175 deg) is applied as in mozi.
Optional shoulder-pitch range (--shoulder-pitch-envelope LO HI, with --arm-envelope): shoulder pitch targets within
default + [LO, HI] deg instead of +-DEG (K12a @37000: the symmetric +-35 deg cut the normal back swing — real K11
066f1c10 walks below -35 deg in 6-10% of steps, p1 -49/-63 deg — the policy mean sat beyond -35 deg and, with no
gradient there, the shoulder-pitch std grew 0.05/0.09 -> 0.34/0.32 rad).  Shoulder pitch has mirror sign +1, so one
range serves both sides.
Optional soft-limit bound (--soft-limits): for the joints of joint_limits.SOFT_DEG the bound is the SOFT limit
+- margin instead of the simulated (rigid = hard-stop) range +- margin; the soft limit is enforced by the
soft_limit_excess penalty, and the target may go beyond the hard stop (torque reserve of the P controller).
margin 0 只允许和 --soft-limits 一起用（否则目标会截在仿真刚性范围上，等于压着硬限位）。
soft_limits: False / True（= "current" 表）/ joint_limits.TABLES 的名字。
Optional out-of-bound penalty (--bound-penalty W, W < 0): reward term `action_bound_excess` = sum over joints of
(raw action - bounded action)^2, computed from the RAW (sampled) action before the clamp, so a mean outside the
bound is pulled back instead of the entropy bonus inflating the std.
"""

import math
import types

SERVO_ABS_MAX = math.radians(175.0)
ARM_KEYS = ("shoulder", "elbow")


def _install(env, margin_rad, arm_rad=None, shoulder_pitch_rad=None, soft_limits=False, others_margin_rad=None):
    import torch

    term = env.action_manager.get_term("joint_pos")
    if getattr(term, "_bounded", False):
        return term
    r = env.scene["robot"]
    m = env.sim.mj_model
    names = [r.joint_names[i] for i in term._target_ids.tolist()] if hasattr(term, "_target_ids") else None
    lim = r.data.joint_pos_limits[0] if hasattr(r.data, "joint_pos_limits") else None
    lo, hi = [], []
    for n in names:
        jr = m.jnt_range[m.joint("robot/" + n).id] if lim is None else lim[r.joint_names.index(n)].cpu().numpy()
        if soft_limits:  # 软限位表里的关节：边界 = 软限位 ± margin（margin 0 = 截在软限位）
            from .joint_limits import soft_rad

            jr = soft_rad(_table(soft_limits)).get(n, jr)
        margin = margin_rad if others_margin_rad is None or _is_leg(n) else others_margin_rad
        lo.append(max(float(jr[0]) - margin, -SERVO_ABS_MAX))
        hi.append(min(float(jr[1]) + margin, SERVO_ABS_MAX))
    offset = term._offset[0] if term._offset.dim() == 2 else term._offset
    if arm_rad is not None:  # arms: default pose +- arm_rad, inside the limit +- margin bound
        for k, n in enumerate(names):
            if any(key in n for key in ARM_KEYS):
                d = float(offset[k])
                a_lo, a_hi = shoulder_pitch_rad if shoulder_pitch_rad and "shoulder_pitch" in n else (-arm_rad, arm_rad)
                lo[k] = max(lo[k], d + a_lo)
                hi[k] = min(hi[k], d + a_hi)
    lo = torch.tensor(lo, device=env.device)
    hi = torch.tensor(hi, device=env.device)
    scale = term._scale[0] if torch.is_tensor(term._scale) and term._scale.dim() == 2 else term._scale
    a_lo = (lo - offset) / scale
    a_hi = (hi - offset) / scale
    term._bound = (torch.minimum(a_lo, a_hi), torch.maximum(a_lo, a_hi))
    term._bound_names = names
    term._arm_cols = torch.tensor(
        [i for i, name in enumerate(names) if any(key in name for key in ARM_KEYS)], device=env.device
    )
    # Clamp at the ActionManager entry: it stores the raw action (history -> `actions` observation, action-rate
    # rewards) BEFORE routing slices to the terms.  Single term, so the bound covers the whole action vector.
    mgr = env.action_manager
    assert mgr.total_action_dim == len(names), (mgr.total_action_dim, len(names))
    original = mgr.process_action

    def process_action(self, action):
        action = action.to(term._bound[0].device)
        bounded = torch.clamp(action, term._bound[0], term._bound[1])
        term._bound_excess = (action - bounded).square().sum(-1)  # read by the action_bound_excess reward
        term._arm_excess = (action - bounded)[:, term._arm_cols].square().sum(-1)
        observer = getattr(term, "_action_observer", None)
        if observer is not None:
            observer(action, bounded)
        return original(bounded)

    mgr.process_action = types.MethodType(process_action, mgr)
    term._bounded = True
    return term


LEG_KEYS = ("hip", "knee", "ankle")


def _is_leg(name):
    return any(k in name for k in LEG_KEYS)


def _table(soft_limits):
    """--soft-limits 的取值 -> joint_limits.TABLES 的名字（True = 最新表）。"""
    return "current" if soft_limits is True else soft_limits


def reset_install(
    env, env_ids, margin_rad, arm_rad=None, shoulder_pitch_rad=None, soft_limits=False, others_margin_rad=None
):
    _install(env, margin_rad, arm_rad, shoulder_pitch_rad, soft_limits, others_margin_rad)


def action_bound_excess(env):
    """Sum over joints of (raw action - bounded action)^2 for the current step (0 before the bound is installed)."""
    import torch

    term = env.action_manager.get_term("joint_pos")
    ex = getattr(term, "_bound_excess", None)
    return torch.zeros(env.num_envs, device=env.device) if ex is None else ex


def configure(
    cfg, margin_deg, arm_deg=None, shoulder_pitch_deg=None, penalty_weight=None, soft_limits=False, others_deg=None
):
    """others_deg (2026-11-17, --action-bound-others): margin for the non-leg joints (arms), margin_deg then applies to
    the legs only -- target margin by Kp: P12 legs 14 deg, P5 arms 30 deg.  None = margin_deg for every joint."""
    from mjlab.managers.event_manager import EventTermCfg

    if not 0.0 <= margin_deg <= 90.0:
        raise ValueError(f"--action-bound must be in [0, 90] deg, got {margin_deg}")
    if margin_deg == 0.0 and not soft_limits:
        raise ValueError("--action-bound 0 needs --soft-limits (clip at the soft limit)")
    if others_deg is not None and not 0.0 <= others_deg <= 90.0:
        raise ValueError(f"--action-bound-others must be in [0, 90] deg, got {others_deg}")
    if soft_limits:
        from .joint_limits import TABLES

        if _table(soft_limits) not in TABLES:
            raise ValueError(f"unknown soft-limit table {soft_limits!r}")
    assert list(cfg.actions.keys()) == ["joint_pos"], list(cfg.actions.keys())
    cfg.events["action_bound_install"] = EventTermCfg(
        mode="reset",
        func=reset_install,
        params=dict(
            margin_rad=math.radians(margin_deg),
            arm_rad=math.radians(arm_deg) if arm_deg else None,
            shoulder_pitch_rad=tuple(math.radians(x) for x in shoulder_pitch_deg) if shoulder_pitch_deg else None,
            soft_limits=soft_limits or False,
            **({} if others_deg is None else dict(others_margin_rad=math.radians(others_deg))),
        ),
    )
    if shoulder_pitch_deg is not None:
        if arm_deg is None:
            raise ValueError("--shoulder-pitch-envelope needs --arm-envelope")
        lo, hi = shoulder_pitch_deg
        if not -180.0 <= lo < 0.0 < hi <= 180.0:
            raise ValueError(f"--shoulder-pitch-envelope needs LO < 0 < HI, got {lo} {hi}")
    if penalty_weight is not None:
        if not penalty_weight < 0.0:
            raise ValueError(f"--bound-penalty must be negative, got {penalty_weight}")
        from mjlab.managers.reward_manager import RewardTermCfg

        cfg.rewards["action_bound_excess"] = RewardTermCfg(func=action_bound_excess, weight=penalty_weight)
    return cfg


def summary(margin_deg, arm_deg=None, shoulder_pitch_deg=None, penalty_weight=None, soft_limits=False, others_deg=None):
    from .joint_limits import TABLES, resolve

    extra = {} if others_deg is None else dict(margin_deg_legs=margin_deg, margin_deg_others=others_deg)
    return dict(
        **extra,
        margin_deg=margin_deg,
        arm_envelope_deg=arm_deg,
        soft_limits_table=resolve(_table(soft_limits)) if soft_limits else None,
        soft_limits_deg=dict(TABLES[resolve(_table(soft_limits))]) if soft_limits else None,
        shoulder_pitch_envelope_deg=list(shoulder_pitch_deg) if shoulder_pitch_deg else None,
        bound_penalty_weight=penalty_weight,
        servo_abs_max_deg=175.0,
        applies_to="raw action at the ActionManager entry (before the action history is stored)",
        effect="servo target within joint limit +- margin; observed last action bounded identically",
        reason="60% stall torque at firmware P 5 needs 30.4 deg error; K11 real runaway via raw last action",
    )
