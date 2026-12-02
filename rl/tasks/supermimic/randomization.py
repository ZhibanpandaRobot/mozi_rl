"""Real-sim domain randomization events for SuperMimic on MOZI V1.0.

Declarative DR ranges & presets live in `configs/randomization_cfg.py`.
This module implements the runtime event callbacks (`randomize_bam_kp_scale`,
`randomize_foot_friction_bimodal`, `randomize_knee_ankle_slop`) and assembles
`env.cfg.events` in exact alignment with `SimContext` (`sim_context.py`).
"""

from __future__ import annotations

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
import torch

from rl.core.actuator import Sts3215Bam, randomize_friction

from . import robot
from .configs.randomization_cfg import FootFrictionDrCfg, PhysicsDrCfg, SlopDrCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_LEG_JOINT_SET = frozenset(robot.LEG_JOINTS)
_DEFAULT_FRIC = FootFrictionDrCfg()
_DEFAULT_SLOP = SlopDrCfg(enabled=True)


def randomize_bam_kp_scale(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    legs_range: tuple[float, float] = (0.55, 1.20),
    others_range: tuple[float, float] = (0.75, 1.20),
    hip_roll_range: tuple[float, float] | None = (0.65, 1.85),
    nominal_prob: float = 0.2,
) -> None:
    """Per-episode, per-joint BAM Kp multiplier around each joint's nominal Kp."""
    idx = slice(None) if env_ids is None else env_ids
    for act in env.scene["robot"].actuators:
        if not isinstance(act, Sts3215Bam):
            continue
        dev = act.kp_scale.device
        n_j = len(act.target_names)
        if act.kp_scale.shape[1] != n_j:
            act.default_kp_scale = act.default_kp_scale.expand(-1, n_j).clone()
            act.kp_scale = act.kp_scale.expand(-1, n_j).clone()
        base = act.default_kp_scale[idx]
        n = base.shape[0]
        lo_vals = []
        hi_vals = []
        for name in act.target_names:
            if hip_roll_range is not None and name.endswith("hip_roll"):
                lo_vals.append(hip_roll_range[0])
                hi_vals.append(hip_roll_range[1])
            elif name in _LEG_JOINT_SET:
                lo_vals.append(legs_range[0])
                hi_vals.append(legs_range[1])
            else:
                lo_vals.append(others_range[0])
                hi_vals.append(others_range[1])
        lo = torch.tensor(lo_vals, device=dev, dtype=base.dtype)
        hi = torch.tensor(hi_vals, device=dev, dtype=base.dtype)
        mult = lo + (hi - lo) * torch.rand((n, n_j), device=dev, dtype=base.dtype)
        if nominal_prob > 0.0:
            nom = torch.rand((n, 1), device=dev) < nominal_prob
            mult = torch.where(nom, torch.ones_like(mult), mult)
        act.kp_scale[idx] = base * mult


def randomize_foot_friction_bimodal(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    ranges: tuple[float, float] = _DEFAULT_FRIC.bimodal_range,
    peak1_mean: float = _DEFAULT_FRIC.peak1_mean,
    peak1_std: float = _DEFAULT_FRIC.peak1_std,
    peak1_clamp: tuple[float, float] = _DEFAULT_FRIC.peak1_clamp,
    peak1_prob: float = _DEFAULT_FRIC.peak1_prob,
    peak2_mean: float = _DEFAULT_FRIC.peak2_mean,
    peak2_std: float = _DEFAULT_FRIC.peak2_std,
    peak2_clamp: tuple[float, float] = _DEFAULT_FRIC.peak2_clamp,
    peak2_prob: float = _DEFAULT_FRIC.peak2_prob,
    torsional_range: tuple[float, float] | None = _DEFAULT_FRIC.torsional_range,
    torsional_nominal: float = _DEFAULT_FRIC.torsional_nominal,
    torsional_nominal_prob: float = _DEFAULT_FRIC.torsional_nominal_prob,
) -> None:
    """Bimodal foot sliding friction (~0.8 & ~1.3) plus optional torsional friction (condim=4)."""
    asset = env.scene[asset_cfg.name]
    geom_ids = asset_cfg.geom_ids
    if isinstance(geom_ids, slice):
        gids = asset.indexing.geom_ids
    else:
        gids = asset.indexing.geom_ids[geom_ids]
    idx = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(device=env.device, dtype=torch.long)
    )
    n = idx.shape[0]
    lo, hi = float(ranges[0]), float(ranges[1])
    out = lo + (hi - lo) * torch.rand((n, 1), device=env.device, dtype=torch.float32)
    u = torch.rand((n, 1), device=env.device)
    p1 = (peak1_mean + peak1_std * torch.randn((n, 1), device=env.device)).clamp(
        peak1_clamp[0], peak1_clamp[1]
    )
    p2 = (peak2_mean + peak2_std * torch.randn((n, 1), device=env.device)).clamp(
        peak2_clamp[0], peak2_clamp[1]
    )
    out = torch.where(u < peak1_prob, p1, torch.where(u < (peak1_prob + peak2_prob), p2, out))
    env.sim.model.geom_friction[idx[:, None], gids[None, :], 0] = out
    if torsional_range is not None:
        t_lo, t_hi = float(torsional_range[0]), float(torsional_range[1])
        t_out = t_lo + (t_hi - t_lo) * torch.rand((n, 1), device=env.device, dtype=torch.float32)
        if torsional_nominal_prob > 0.0:
            nom = torch.rand((n, 1), device=env.device) < torsional_nominal_prob
            t_out = torch.where(nom, torch.full_like(t_out, float(torsional_nominal)), t_out)
        env.sim.model.geom_friction[idx[:, None], gids[None, :], 1] = t_out


def randomize_foot_solref(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    tc_range: tuple[float, float] = (0.005, 0.020),
    dr_range: tuple[float, float] = (0.40, 1.00),
    nominal_solref: tuple[float, float] = robot.CONTACT_SOLREF,
    nominal_prob: float = 0.2,
) -> None:
    """Per-episode sole contact stiffness/damping DR (`geom_solref = [timeconst, dampratio]`)."""
    asset = env.scene[asset_cfg.name]
    geom_ids = asset_cfg.geom_ids
    gids = asset.indexing.geom_ids if isinstance(geom_ids, slice) else asset.indexing.geom_ids[geom_ids]
    idx = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(device=env.device, dtype=torch.long)
    )
    n = idx.shape[0]
    tc = float(tc_range[0]) + (float(tc_range[1]) - float(tc_range[0])) * torch.rand(
        (n, 1), device=env.device, dtype=torch.float32
    )
    dr_v = float(dr_range[0]) + (float(dr_range[1]) - float(dr_range[0])) * torch.rand(
        (n, 1), device=env.device, dtype=torch.float32
    )
    if nominal_prob > 0.0:
        nom = torch.rand((n, 1), device=env.device) < nominal_prob
        tc = torch.where(nom, torch.full_like(tc, float(nominal_solref[0])), tc)
        dr_v = torch.where(nom, torch.full_like(dr_v, float(nominal_solref[1])), dr_v)
    if env.sim.model.geom_solref.shape[0] == 1 and env.num_envs > 1:
        env.sim.expand_model_fields(("geom_solref",))
    env.sim.model.geom_solref[idx[:, None], gids[None, :], 0] = tc
    env.sim.model.geom_solref[idx[:, None], gids[None, :], 1] = dr_v


def randomize_body_inertia(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ranges: tuple[float, float] = (0.75, 2.20),
    nominal_prob: float = 0.2,
) -> None:
    """Startup whole-body principal inertia scaling around nominal MJCF inertia."""
    asset = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    bids = asset.indexing.body_ids if isinstance(body_ids, slice) else asset.indexing.body_ids[body_ids]
    idx = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(device=env.device, dtype=torch.long)
    )
    n = idx.shape[0]
    lo, hi = float(ranges[0]), float(ranges[1])
    scale = lo + (hi - lo) * torch.rand((n, 1, 1), device=env.device, dtype=torch.float32)
    if nominal_prob > 0.0:
        nom = torch.rand((n, 1, 1), device=env.device) < nominal_prob
        scale = torch.where(nom, torch.ones_like(scale), scale)
    if env.sim.model.body_inertia.shape[0] == 1 and env.num_envs > 1:
        env.sim.expand_model_fields(("body_inertia",))
    mj_model = getattr(env.sim, "mj_model", None)
    if mj_model is not None:
        base = torch.as_tensor(
            mj_model.body_inertia[bids.cpu().numpy()], device=env.device, dtype=torch.float32
        ).unsqueeze(0)
    else:
        base = env.sim.model.body_inertia[idx[:, None], bids[None, :], :]
    env.sim.model.body_inertia[idx[:, None], bids[None, :], :] = base * scale


def randomize_knee_ankle_slop(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    bias_range: tuple[float, float] = _DEFAULT_SLOP.knee_ankle_clamp_rad,
    sim_ctx_ranges: list[tuple[float, float]] | None = None,
    nominal_prob: float = _DEFAULT_SLOP.nominal_prob,
    default_bias_half_rad: float = _DEFAULT_SLOP.default_bias_half_rad,
    hip_pitch_shared_range_rad: tuple[float, float] = _DEFAULT_SLOP.hip_pitch_shared_range_rad,
    hip_pitch_side_half_rad: float = _DEFAULT_SLOP.hip_pitch_side_half_rad,
    hip_pitch_clamp_rad: tuple[float, float] = _DEFAULT_SLOP.hip_pitch_clamp_rad,
    hip_yaw_half_rad: float = _DEFAULT_SLOP.hip_yaw_half_rad,
    hip_yaw_symmetric_prob: float = _DEFAULT_SLOP.hip_yaw_symmetric_prob,
    knee_ankle_shared_range_rad: tuple[float, float] = _DEFAULT_SLOP.knee_ankle_shared_range_rad,
    knee_ankle_side_half_rad: float = _DEFAULT_SLOP.knee_ankle_side_half_rad,
    ankle_roll_half_rad: float = _DEFAULT_SLOP.ankle_roll_half_rad,
    hip_roll_half_rad: float = _DEFAULT_SLOP.hip_roll_half_rad,
    hip_roll_symmetric_prob: float = _DEFAULT_SLOP.hip_roll_symmetric_prob,
    nominal_bias_half_rad: float = _DEFAULT_SLOP.nominal_bias_half_rad,
) -> None:
    """Per-episode full-body mechanical zero-offset & clearance DR calibrated to MOZI V1.0."""
    del sim_ctx_ranges
    asset = env.scene[asset_cfg.name]
    idx = slice(None) if env_ids is None else env_ids
    cur = asset.data.encoder_bias[idx]
    n, n_j = cur.shape
    dev, dtype = cur.device, cur.dtype
    names = tuple(asset.joint_names)

    # Upper-body & default zero-offset across all joints (+-0.045 rad ~= +-2.6 deg).
    b = (torch.rand((n, n_j), device=dev, dtype=dtype) * 2.0 - 1.0) * default_bias_half_rad

    # Shared + per-side hip_pitch zero offset (covers pelvis pitch calibration bias).
    hp_cols = [i for i, nm in enumerate(names) if nm.endswith("hip_pitch")]
    if hp_cols:
        hp_lo, hp_hi = hip_pitch_shared_range_rad
        hpc_lo, hpc_hi = hip_pitch_clamp_rad
        hp_shared = hp_lo + (hp_hi - hp_lo) * torch.rand((n, 1), device=dev, dtype=dtype)
        hp_side = (
            torch.rand((n, len(hp_cols)), device=dev, dtype=dtype) * 2.0 - 1.0
        ) * hip_pitch_side_half_rad
        b[:, hp_cols] = (hp_shared + hp_side).clamp(hpc_lo, hpc_hi)

    # Hip yaw zero offset / splay (+-0.075 rad ~= +-4.3 deg; symmetric toe-out/toe-in + independent).
    if hip_yaw_half_rad > 0.0:
        hy_cols = [i for i, nm in enumerate(names) if nm.endswith("hip_yaw")]
        if hy_cols:
            hy_indep = (
                torch.rand((n, len(hy_cols)), device=dev, dtype=dtype) * 2.0 - 1.0
            ) * hip_yaw_half_rad
            if len(hy_cols) == 2 and hip_yaw_symmetric_prob > 0.0:
                hy_splay = (torch.rand((n, 1), device=dev, dtype=dtype) * 2.0 - 1.0) * hip_yaw_half_rad
                hy_jitter = (
                    torch.rand((n, 2), device=dev, dtype=dtype) * 2.0 - 1.0
                ) * (0.25 * hip_yaw_half_rad)
                # right_hip_yaw < 0 & left_hip_yaw > 0 is symmetric outward toe splay in Tree C-order (R first, L second).
                hy_signs = torch.tensor(
                    [[-1.0 if names[c].startswith("right") else 1.0 for c in hy_cols]],
                    device=dev,
                    dtype=dtype,
                )
                hy_sym = (hy_splay * hy_signs + hy_jitter).clamp(-hip_yaw_half_rad, hip_yaw_half_rad)
                use_hy_sym = torch.rand((n, 1), device=dev) < hip_yaw_symmetric_prob
                b[:, hy_cols] = torch.where(use_hy_sym, hy_sym, hy_indep)
            else:
                b[:, hy_cols] = hy_indep

    # Shared + per-side clearance on knees and ankle_pitch (matches real backward/forward lean slop).
    sh_lo, sh_hi = knee_ankle_shared_range_rad
    cl_lo, cl_hi = bias_range
    for suffix in ("knee", "ankle_pitch"):
        cols = [i for i, nm in enumerate(names) if nm.endswith(suffix)]
        if cols:
            shared = sh_lo + (sh_hi - sh_lo) * torch.rand((n, 1), device=dev, dtype=dtype)
            side = (
                torch.rand((n, len(cols)), device=dev, dtype=dtype) * 2.0 - 1.0
            ) * knee_ankle_side_half_rad
            b[:, cols] = (shared + side).clamp(cl_lo, cl_hi)

    # Ankle roll zero offset (+-0.075 rad ~= +-4.3 deg).
    ar_cols = [i for i, nm in enumerate(names) if nm.endswith("ankle_roll")]
    if ar_cols:
        b[:, ar_cols] = (
            torch.rand((n, len(ar_cols)), device=dev, dtype=dtype) * 2.0 - 1.0
        ) * ankle_roll_half_rad

    # Hip roll static splay / clearance (+-0.150 rad ~= +-8.6 deg).
    if hip_roll_half_rad > 0.0:
        hr_cols = [i for i, nm in enumerate(names) if nm.endswith("hip_roll")]
        if hr_cols:
            indep = (
                torch.rand((n, len(hr_cols)), device=dev, dtype=dtype) * 2.0 - 1.0
            ) * hip_roll_half_rad
            if len(hr_cols) == 2 and hip_roll_symmetric_prob > 0.0:
                splay = (torch.rand((n, 1), device=dev, dtype=dtype) * 2.0 - 1.0) * hip_roll_half_rad
                jitter = (
                    torch.rand((n, 2), device=dev, dtype=dtype) * 2.0 - 1.0
                ) * (0.20 * hip_roll_half_rad)
                signs = torch.tensor(
                    [[-1.0 if names[c].startswith("right") else 1.0 for c in hr_cols]],
                    device=dev,
                    dtype=dtype,
                )
                sym = (splay * signs + jitter).clamp(-hip_roll_half_rad, hip_roll_half_rad)
                use_sym = torch.rand((n, 1), device=dev) < hip_roll_symmetric_prob
                b[:, hr_cols] = torch.where(use_sym, sym, indep)
            else:
                b[:, hr_cols] = indep

    if nominal_prob > 0.0:
        nom = torch.rand((n, 1), device=dev) < nominal_prob
        nom_b = (torch.rand((n, n_j), device=dev, dtype=dtype) * 2.0 - 1.0) * nominal_bias_half_rad
        b = torch.where(nom, nom_b, b)

    asset.data.encoder_bias[idx] = b


def build_dr_events(
    physics_dr: PhysicsDrCfg,
    *,
    randomize: bool = True,
    play: bool = False,
    root_body: str = robot.ROOT_BODY,
    tree_joints: tuple[str, ...] = robot.TREE_JOINTS,
) -> dict[str, EventTermCfg]:
    """Assemble real-sim domain randomization events matching `SimContext`."""
    if not randomize or play:
        return {}

    events: dict[str, EventTermCfg] = {}
    ff = physics_dr.foot_friction
    if ff.bimodal:
        events["foot_friction"] = EventTermCfg(
            func=randomize_foot_friction_bimodal,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*sole_collision",)),
                "ranges": ff.bimodal_range,
                "peak1_mean": ff.peak1_mean,
                "peak1_std": ff.peak1_std,
                "peak1_clamp": ff.peak1_clamp,
                "peak1_prob": ff.peak1_prob,
                "peak2_mean": ff.peak2_mean,
                "peak2_std": ff.peak2_std,
                "peak2_clamp": ff.peak2_clamp,
                "peak2_prob": ff.peak2_prob,
                "torsional_range": ff.torsional_range,
                "torsional_nominal": ff.torsional_nominal,
                "torsional_nominal_prob": ff.torsional_nominal_prob,
            },
        )
    else:
        events["foot_friction"] = EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*sole_collision",)),
                "operation": "abs",
                "ranges": ff.uniform_range,
                "shared_random": True,
            },
        )

    if physics_dr.foot_solref_tc_range is not None and physics_dr.foot_solref_dr_range is not None:
        events["foot_solref"] = EventTermCfg(
            func=randomize_foot_solref,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*sole_collision",)),
                "tc_range": physics_dr.foot_solref_tc_range,
                "dr_range": physics_dr.foot_solref_dr_range,
                "nominal_solref": robot.CONTACT_SOLREF,
                "nominal_prob": physics_dr.foot_solref_nominal_prob,
            },
        )

    cx, cy, cz = physics_dr.resolved_base_com_ranges()
    events["base_com"] = EventTermCfg(
        func=dr.body_com_offset,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(root_body,)),
            "operation": "add",
            "ranges": {
                0: (-cx, cx),
                1: (-cy, cy),
                2: (-cz, cz),
            },
        },
    )

    if physics_dr.body_mass_scale_range is not None:
        events["body_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "ranges": physics_dr.body_mass_scale_range,
                "shared_random": True,
            },
        )

    if physics_dr.body_inertia_scale_range is not None:
        events["body_inertia"] = EventTermCfg(
            func=randomize_body_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "ranges": physics_dr.body_inertia_scale_range,
                "nominal_prob": physics_dr.body_inertia_nominal_prob,
            },
        )

    slop = physics_dr.slop
    if slop.enabled:
        events["encoder_bias"] = EventTermCfg(
            func=randomize_knee_ankle_slop,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": slop.knee_ankle_clamp_rad,
                "sim_ctx_ranges": slop.sim_ctx_ranges(tree_joints),
                "nominal_prob": slop.nominal_prob,
                "default_bias_half_rad": slop.default_bias_half_rad,
                "hip_pitch_shared_range_rad": slop.hip_pitch_shared_range_rad,
                "hip_pitch_side_half_rad": slop.hip_pitch_side_half_rad,
                "hip_pitch_clamp_rad": slop.hip_pitch_clamp_rad,
                "hip_yaw_half_rad": slop.hip_yaw_half_rad,
                "hip_yaw_symmetric_prob": slop.hip_yaw_symmetric_prob,
                "knee_ankle_shared_range_rad": slop.knee_ankle_shared_range_rad,
                "knee_ankle_side_half_rad": slop.knee_ankle_side_half_rad,
                "ankle_roll_half_rad": slop.ankle_roll_half_rad,
                "hip_roll_half_rad": slop.hip_roll_half_rad,
                "hip_roll_symmetric_prob": slop.hip_roll_symmetric_prob,
                "nominal_bias_half_rad": slop.nominal_bias_half_rad,
            },
        )
    else:
        events["encoder_bias"] = EventTermCfg(
            func=dr.encoder_bias,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": slop.simple_bias_range_rad,
            },
        )

    events["bam_friction"] = EventTermCfg(
        func=randomize_friction,
        mode="reset",
        params={
            "low": float(physics_dr.bam_friction_range[0]),
            "high": float(physics_dr.bam_friction_range[1]),
        },
    )

    if (
        physics_dr.kp_scale_legs_range is not None
        or physics_dr.kp_scale_others_range is not None
        or physics_dr.kp_scale_hip_roll_range is not None
    ):
        events["bam_kp_scale"] = EventTermCfg(
            func=randomize_bam_kp_scale,
            mode="reset",
            params={
                "legs_range": physics_dr.kp_scale_legs_range or (1.0, 1.0),
                "others_range": physics_dr.kp_scale_others_range or (1.0, 1.0),
                "hip_roll_range": physics_dr.kp_scale_hip_roll_range,
                "nominal_prob": physics_dr.kp_scale_nominal_prob,
            },
        )

    if physics_dr.push_interval_s is not None and physics_dr.push_vel_xy_m_s > 0.0:
        v = float(physics_dr.push_vel_xy_m_s)
        events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=physics_dr.push_interval_s,
            params={
                "velocity_range": {"x": (-v, v), "y": (-v, v)},
            },
        )

    return events
