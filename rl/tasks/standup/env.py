"""Shared moziv2 simulation, actor observations and reset events used by standup."""

import math
from dataclasses import dataclass

import mujoco
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from ...core import sts3215 as motor
from ...core.actuator import Sts3215BamCfg
from ...core.ordered_action import OrderedJointPositionActionCfg
from ..walk.robot import ACTION_NAMES as ACTION_JOINTS
from . import assets, realism

KP_BASE = motor.KP_FW  # 5: BAM kp_fw; per-joint kp = KP_BASE * kp_scale
KP_LEGS = 12.4  # 12.4 = real P12
LEGS = tuple(
    f"{s}_{j}"
    for s in ("right", "left")
    for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
)
FEET = assets.FEET
HANDS = assets.HANDS
FOOT_SITES = ("right_foot", "left_foot")
BAD = (
    r"^trunk$",
    r"^head$",
    r".*_shoulder_pitch$",
    r".*_shoulder_roll$",
    r".*_hip_pitch$",
    r".*_hip_roll$",
    r".*_hip_yaw$",
    r".*_knee$",
)  # touching the floor with any of these ends the episode
SOFT_MARGIN = math.radians(5.0)  # soft limit = hard limit -+ 5 deg (board rule); knee straight end: on the stop
NEAR_LIMIT = math.radians(10.0)  # design margin (morph_opt): penalize joints closer than this to a hard stop
EPISODE_S = 5.0
TILT_OK = math.radians(10.0)
HEIGHT_OK = 0.93
POSE_OK = 0.10  # rad^2, sum over the 18 policy joints (cand v2 reached 0.004; e.g. one joint off by 18 deg)
ASSIST_MAX = 0.15  # x m g (N) at level 1
SERVOS = r"^(?!gap_).*"  # every real joint (excludes the hidden ankle-gap joints)
FRICTION = dict(p_low=0.4, p_high=0.4, low=(0.8, 0.04), high=(1.3, 0.04), uniform=(0.7, 1.4), clip=(0.7, 1.4))


@dataclass
class Settings:
    robot: str = "real"
    arm_kp: float = 8.0  # arm firmware P (user 11-22: P8 tested on the real robot)
    assist: bool = True
    assist_start: float = 1.0
    randomize: bool = True
    friction: float | None = None  # fixed friction (evaluation); None = the bimodal DR
    realism: bool = True  # ankle gap + measured latency + backlash reading (standup/realism.py)
    realism_start: float = 0.0  # realism level at the start (curriculum raises it to 1)
    kp_dr0: tuple = (0.85, 1.15)  # every joint, realism level 0
    leg_kp_dr1: tuple = (0.7, 1.15)  # legs at level 1 (walking training L3a)
    arm_kp_dr1: tuple = (0.8, 1.25)  # arms / head at level 1 (arm BAM not calibrated: wider)
    delay_steps: tuple = (2, 6)  # BAM command delay (physics steps) when realism is off
    vin_range: tuple = (7.2, 8.0)
    start_lib: float = 0.0  # fraction of resets from the settled library (near4, four-point-like states)
    start_lib_mag: float = 15.0  # library near4 perturbation magnitude <= this (deg)
    # 2026-11-25 slow teacher (patch_slow.py): all off by default
    slow_pitch_w: float = 0.0  # (|trunk pitch rate| - free)+^2
    slow_pitch_free: float = 4.0
    slow_qd_w: float = 0.0  # sum_j (|qd_j| - free)+^2
    slow_qd_free: float = 7.0
    slow_back_w: float = 0.0  # backward pitch beyond 2 deg while upright (rad)
    slow_ramp: int = 600  # iterations: the three weights 0 -> full
    rsi_end_frac: float = 0.0  # fraction of resets from the get-up chain arrival states
    rsi_end_k: int = 10
    sag_pitch_deg: float = 2.0  # trunk pitch noise of the ideal four-point start
    sag_joint_deg: float = 2.0  # joint noise of the ideal four-point start
    com_range: float = 0.005  # trunk COM offset range (m)
    slow_walk_dr: bool = False  # add the get-up domain randomization (standup/dr_getup.py)


# ---------------------------------------------------------------- shared per-env state


class _State:
    def __init__(self, env, info):
        self.n = env.num_envs
        self.dev = env.device
        self.info = info
        self.assist = torch.tensor(
            float(env.cfg._su_settings.assist_start if env.cfg._su_settings.assist else 0.0), device=self.dev
        )
        self.success_ema = torch.tensor(0.0, device=self.dev)
        st = env.cfg._su_settings
        self.realism = torch.tensor(float(st.realism_start if st.realism else 0.0), device=self.dev)
        self.resets = 0
        self.stand = torch.zeros(self.n, dtype=torch.bool, device=self.dev)


def state(env):
    s = getattr(env, "_standup_state", None)
    if s is None:
        s = env._standup_state = _State(env, env.cfg._su_info)
    return s


# ---------------------------------------------------------------- helpers


def _robot(env):
    return env.scene["robot"]


def _found(env, name):
    """(N, B) bool contact flags of a contact sensor."""
    f = env.scene.sensors[name].data.found
    if f.dim() == 3:
        f = f.any(-1)
    return f > 0


def _force(env, name):
    """(N, B) contact force norms of a contact sensor (netforce)."""
    f = env.scene.sensors[name].data.force
    return f.norm(dim=-1)


def _tilt(env):
    g = _robot(env).data.projected_gravity_b
    return torch.acos((-g[:, 2]).clamp(-1.0, 1.0))


def _height(env):
    return _robot(env).data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def _com(env):
    """Whole-body COM (world), from body COM positions and (possibly randomized) masses."""
    r = _robot(env)
    ids = r.indexing.body_ids
    m = env.sim.model.body_mass
    m = (m if m.dim() == 2 else m.unsqueeze(0))[:, ids]
    p = r.data.body_com_pos_w
    return (p * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)


def _feet_mid(env):
    r = _robot(env)
    ids = r.find_sites(FOOT_SITES, preserve_order=True)[0]
    return r.data.site_pos_w[:, ids].mean(1)


def _com_to_feet(env):
    return (_com(env) - _feet_mid(env))[:, :2]


def _contact_flags(env):
    feet = _found(env, "feet_contact")
    hands = _found(env, "hands_contact")
    bad = _found(env, "bad_contact")
    return feet, hands, bad


def _home_err(env):
    """sum over the 18 policy joints of (q - HOME)^2 (rad^2)."""
    r = _robot(env)
    ids = r.find_joints(ACTION_JOINTS, preserve_order=True)[0]
    return (r.data.joint_pos[:, ids] - r.data.default_joint_pos[:, ids]).square().sum(-1)


def standing(env):
    s = state(env)
    feet, hands, bad = _contact_flags(env)
    ok = (
        feet.all(-1)
        & ~hands.any(-1)
        & ~bad.any(-1)
        & (_tilt(env) < TILT_OK)
        & (_height(env) > HEIGHT_OK * s.info["stand_height"])
        & (_home_err(env) < POSE_OK)
    )
    s.stand = ok
    return ok


# ---------------------------------------------------------------- observations (critic extras)


def obs_height(env):
    return _height(env).unsqueeze(-1)


def obs_com_to_feet(env):
    return _com_to_feet(env)


def obs_contact_forces(env):
    return torch.cat([_force(env, "feet_contact"), _force(env, "hands_contact")], -1).clamp(max=30.0) / 10.0


def obs_assist(env):
    s = state(env)
    return torch.stack([s.assist, s.realism]).unsqueeze(0).expand(env.num_envs, 2)


# ---------------------------------------------------------------- rewards


def r_height(env):
    """Trunk height progress from the four-point start (0) to the HOME standing height (1)."""
    i = state(env).info
    h0, h1 = i["start_trunk_height"], i["stand_height"]
    return ((_height(env) - h0) / (h1 - h0)).clamp(0.0, 1.0)


def r_upright(env, std=0.5):
    return torch.exp(-(_tilt(env) / std).square())


def r_com_over_feet(env, std=0.05):
    return torch.exp(-(_com_to_feet(env).norm(dim=-1) / std).square())


def r_feet_only(env):
    feet, hands, bad = _contact_flags(env)
    return (feet.all(-1) & ~hands.any(-1) & ~bad.any(-1)).float()


def r_home_pose(env, std=0.5):
    """exp(-|q - HOME|^2 / std^2) over the 18 policy joints, gated by the trunk being near upright (< 20 deg)."""
    e = _home_err(env)
    gate = ((math.radians(20.0) - _tilt(env)) / math.radians(10.0)).clamp(0.0, 1.0)
    return torch.exp(-e / std**2) * gate


class r_near_limit:
    """sum over joints of ((NEAR_LIMIT - distance to a hard stop) / NEAR_LIMIT)^2 inside the margin; the knee's straight end
    (lower stop, 0 deg) is exempt (standing rests on it)."""

    def __init__(self, cfg, env):
        r = _robot(env)
        ids, names = r.find_joints(ACTION_JOINTS, preserve_order=True)
        self.ids = ids
        hard = state(env).info["hard_limits"]
        self.lo = torch.tensor([hard[n][0] for n in names], device=env.device)
        self.hi = torch.tensor([hard[n][1] for n in names], device=env.device)
        self.lo_on = torch.tensor([0.0 if n.endswith("_knee") else 1.0 for n in names], device=env.device)

    def __call__(self, env):
        q = _robot(env).data.joint_pos[:, self.ids]
        lo = ((NEAR_LIMIT - (q - self.lo)) / NEAR_LIMIT).clamp(min=0.0) * self.lo_on
        hi = ((NEAR_LIMIT - (self.hi - q)) / NEAR_LIMIT).clamp(min=0.0)
        return (lo.square() + hi.square()).sum(-1)

    def reset(self, env_ids=None):
        pass


def r_slip(env, sensor, bodies):
    """sum over the bodies in contact of their horizontal speed (m/s)."""
    r = _robot(env)
    ids = r.find_bodies(bodies, preserve_order=True)[0]
    v = r.data.body_link_lin_vel_w[:, ids, :2].norm(dim=-1)
    return (v * _found(env, sensor).float()).sum(-1)


def r_airborne(env):
    feet, hands, bad = _contact_flags(env)
    return (~feet.any(-1) & ~hands.any(-1) & ~bad.any(-1)).float()


def r_torque(env):
    return _robot(env).data.actuator_force.square().sum(-1)


# ---------------------------------------------------------------- slow teacher (patch_slow.py)


def e_reset_four_point(
    env,
    env_ids,
    joint_noise=math.radians(2.0),
    pitch_noise=math.radians(2.0),
    lift=(0.0, 0.002),
    lib_frac=0.0,
    lib_mag=15.0,
):
    """Root + joints from the four-point start (assets info), small perturbations, random yaw, zero velocity.
    lib_frac > 0: that fraction of the resets instead takes a settled near-four-point state from the library
    (standup/fallen.py, category near4 with magnitude <= lib_mag, still four-point-like: trunk x axis down, trunk > 120 mm)
    -- the states the recovery policy hands over."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    r = _robot(env)
    info = state(env).info
    n = len(env_ids)
    dev = env.device
    if not hasattr(env, "_su_q0"):
        names = r.joint_names
        env._su_q0 = torch.tensor([info["joint_pos"].get(j, 0.0) for j in names], device=dev)
        lim = torch.tensor([info["hard_limits"].get(j, [-0.2, 0.2]) for j in names], device=dev)
        env._su_qlo, env._su_qhi = lim[:, 0], lim[:, 1]
        env._su_root = torch.tensor(info["root_pos"] + info["root_quat"], device=dev)
    q = env._su_q0.unsqueeze(0).repeat(n, 1)
    q += (torch.rand_like(q) * 2 - 1) * joint_noise
    q = torch.max(torch.min(q, env._su_qhi), env._su_qlo)
    r.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
    pos = env._su_root[:3].unsqueeze(0).repeat(n, 1) + env.scene.env_origins[env_ids]
    pos[:, 2] += torch.empty(n, device=dev).uniform_(*lift)
    pitch = (torch.rand(n, device=dev) * 2 - 1) * pitch_noise
    yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
    zero = torch.zeros(n, device=dev)
    # yaw about the world z (left-multiply), pitch about the trunk's own y (right-multiply)
    quat = quat_mul(
        quat_from_euler_xyz(zero, zero, yaw),
        quat_mul(env._su_root[3:].unsqueeze(0).repeat(n, 1), quat_from_euler_xyz(zero, pitch, zero)),
    )
    r.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=env_ids)
    r.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
    if lib_frac > 0.0:
        from . import library

        lib = library.get(env, info["robot"])
        if not hasattr(env, "_su_lib_ok"):
            env._su_lib_ok = (lib.cls == 0) & (lib.z > 0.12)
        pick = env_ids[torch.rand(n, device=dev) < lib_frac]
        if len(pick):
            lib.write(env, pick, lib.sample("near4", len(pick), max_mag=lib_mag, filt=env._su_lib_ok))
    st_ = env.cfg._su_settings
    frac = float(getattr(st_, "rsi_end_frac", 0.0))
    if frac > 0.0:  # slow teacher: real arrival states at the end of the get-up chain (sagged, moving)
        from . import getup as gu

        if not hasattr(env, "_slow_rsi"):
            ref = gu.Ref(env)
            rsi = gu.Rsi(env, ref)
            rows = torch.nonzero(rsi.k >= ref.K - int(st_.rsi_end_k)).squeeze(-1)
            env._slow_rsi = (rsi, rows)
            print(
                f"[slow] chain arrival starts: {len(rows)} states (k >= {ref.K - int(st_.rsi_end_k)} of {ref.K})",
                flush=True,
            )
        rsi, rows = env._slow_rsi
        pick = env_ids[torch.rand(n, device=dev) < frac]
        if len(pick):
            rsi.write(env, pick, rows[torch.randint(len(rows), (len(pick),), device=dev)])
    state(env).stand[env_ids] = False


def _bam(env):
    from bam.mjlab import BamActuator

    return next(a for a in _robot(env).actuators if isinstance(a, BamActuator))


def e_kp(env, env_ids, arm_kp=8.0, dr0=(0.85, 1.15), leg_dr1=(0.7, 1.15), arm_dr1=(0.8, 1.25), randomize=True):
    """kp_scale per joint: legs KP_LEGS / KP_BASE, arms arm_kp / KP_BASE, head 1; x U(range) per joint and episode,
    range interpolated from dr0 (realism 0) to leg_dr1 / arm_dr1 (realism 1)."""
    act = _bam(env)
    names = list(act.target_names)
    n_j = len(names)
    if act.kp_scale.shape[1] != n_j:
        act.kp_scale = act.kp_scale.expand(-1, n_j).clone()
        act.default_kp_scale = act.default_kp_scale.expand(-1, n_j).clone()
    if not hasattr(env, "_su_kp_base"):
        base = []
        for nm in names:
            if nm in LEGS:
                base.append(KP_LEGS / KP_BASE)
            elif nm == "head":
                base.append(1.0)
            else:
                base.append(arm_kp / KP_BASE)
        env._su_kp_base = torch.tensor(base, device=env.device)
        act.default_kp_scale[:] = env._su_kp_base
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    s = float(state(env).realism)
    leg = torch.tensor([nm in LEGS for nm in names], device=env.device)
    lo = torch.where(leg, dr0[0] + s * (leg_dr1[0] - dr0[0]), dr0[0] + s * (arm_dr1[0] - dr0[0]))
    hi = torch.where(leg, dr0[1] + s * (leg_dr1[1] - dr0[1]), dr0[1] + s * (arm_dr1[1] - dr0[1]))
    f = lo + (hi - lo) * torch.rand(len(env_ids), n_j, device=env.device)
    if not randomize:
        f = torch.ones_like(f)
    if hasattr(env, "_su_eval_kp"):  # evaluation: one fixed factor per environment
        f = env._su_eval_kp[env_ids].unsqueeze(-1).expand(-1, n_j)
    act.kp_scale[env_ids] = (env._su_kp_base * f).to(act.kp_scale.dtype)


@requires_model_fields("geom_friction")
def e_friction(env, env_ids, fixed=None):
    """Bimodal friction, hands and feet sampled separately (other robot geoms keep 1.0, terrain priority is lower)."""
    r = _robot(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    for pattern in ((r".*foot_collision.*",), (r"^(right|left)_elbow_collision$",)):
        gids = r.indexing.geom_ids[r.find_geoms(pattern)[0]]
        if hasattr(env, "_su_eval_mu"):  # evaluation: one fixed friction per environment
            mu = env._su_eval_mu[env_ids]
        elif fixed is not None:
            mu = torch.full((n,), float(fixed), device=env.device)
        else:
            u = torch.rand(n, device=env.device)
            lo = torch.normal(FRICTION["low"][0], FRICTION["low"][1], (n,), device=env.device)
            hi = torch.normal(FRICTION["high"][0], FRICTION["high"][1], (n,), device=env.device)
            un = torch.empty(n, device=env.device).uniform_(*FRICTION["uniform"])
            mu = torch.where(u < FRICTION["p_low"], lo, torch.where(u < FRICTION["p_low"] + FRICTION["p_high"], hi, un))
            mu = mu.clamp(*FRICTION["clip"])
        e, g = torch.meshgrid(env_ids.to(torch.long), gids.to(torch.long), indexing="ij")
        env.sim.model.geom_friction[e, g, 0] = mu.unsqueeze(-1).expand(-1, len(gids))


def e_realism(env, env_ids):
    """Ankle gap, measured latency and backlash reading at the current realism level (reset)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    s = float(state(env).realism)
    realism.gap_reset(env, env_ids, s)
    realism.latency_reset(env, env_ids, s)
    realism.backlash_reset(env, env_ids, s)


def soft_clip(info):
    out = {}
    for n in ACTION_JOINTS:
        lo, hi = info["hard_limits"][n]
        lo_s = lo if n.endswith("_knee") else lo + SOFT_MARGIN
        out[f"^{n}$"] = (lo_s, hi - SOFT_MARGIN)
    return out


def robot_cfg(xml, info, st):
    home = assets.home()
    if st.realism:
        spec_fn = lambda: realism.add_gap_joints(mujoco.MjSpec.from_file(str(xml)))
        delay = (0, realism.LAT["max_lag"])
        extra = (realism.gap_actuator_cfg()(target_names_expr=realism.GAP["names"]),)
    else:
        spec_fn = lambda: mujoco.MjSpec.from_file(str(xml))
        delay = st.delay_steps
        extra = ()
    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, info["stand_height"]), joint_pos=home, joint_vel={r".*": 0.0}
        ),
        collisions=(
            CollisionCfg(
                geom_names_expr=(r".*_collision.*",),
                condim={r".*_collision.*": 3},
                priority={r".*_collision.*": 1},
                friction={r".*_collision.*": (1.0,)},
            ),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                Sts3215BamCfg(
                    target_names_expr=(SERVOS,),
                    json_path=str(motor.JSON),
                    kp_fw=KP_BASE,
                    vin_range=st.vin_range if st.randomize else (7.7, 7.7),
                    vin_drop_gain_range=motor.SAG_RANGE if st.randomize else (motor.SAG_NOMINAL,) * 2,
                    vin_min=motor.VIN_MIN,
                    delay_min_lag=delay[0],
                    delay_max_lag=delay[1],
                ),
            )
            + extra,
            soft_joint_pos_limit_factor=1.0,
        ),
    )


def environment(st: Settings, num_envs=4096, play=False):
    xml, info = assets.load(st.robot)
    cfg = ManagerBasedRlEnvCfg(
        decimation=4,
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane", terrain_generator=None, max_init_terrain_level=0),
            num_envs=num_envs,
            extent=2.0,
            entities={"robot": robot_cfg(xml, info, st)},
        ),
        sim=SimulationCfg(
            nconmax=80,
            njmax=2000,
            mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=100),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="trunk",
            distance=1.0,
            elevation=-15.0,
            azimuth=90.0,
        ),
        episode_length_s=EPISODE_S,
    )
    cfg._su_info = info
    cfg._su_settings = st
    floor = ContactMatch(mode="body", pattern="terrain")
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="feet_contact",
            primary=ContactMatch(mode="body", pattern=tuple(f"^{b}$" for b in FEET), entity="robot"),
            secondary=floor,
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="hands_contact",
            primary=ContactMatch(mode="body", pattern=tuple(f"^{b}$" for b in HANDS), entity="robot"),
            secondary=floor,
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="bad_contact",
            primary=ContactMatch(mode="body", pattern=BAD, entity="robot"),
            secondary=floor,
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    )
    cfg.actions = {
        "joint_pos": OrderedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=ACTION_JOINTS,
            preserve_order=True,
            scale=1.0,
            use_default_offset=True,
            clip=soft_clip(info),
        )
    }

    joints = SceneEntityCfg("robot", joint_names=ACTION_JOINTS, preserve_order=True)
    actor = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_update_period=64,
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0,
            delay_max_lag=1 if st.realism else 2,
            delay_update_period=64,
        ),
        "joint_pos": ObservationTermCfg(
            func=realism.joint_pos_backlash if st.realism else mdp.joint_pos_rel,
            params={"asset_cfg": joints},
            noise=Unoise(n_min=-0.001, n_max=0.001),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": joints},
            noise=Unoise(n_min=-0.25, n_max=0.25),
            delay_min_lag=0,
            delay_max_lag=1,
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    critic = {
        k: ObservationTermCfg(func=mdp.joint_pos_rel if k == "joint_pos" else v.func, params=v.params)
        for k, v in actor.items()
    }
    critic.update(
        {
            "base_lin_vel": ObservationTermCfg(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
            "height": ObservationTermCfg(func=obs_height),
            "com_to_feet": ObservationTermCfg(func=obs_com_to_feet),
            "contact_forces": ObservationTermCfg(func=obs_contact_forces),
            "assist": ObservationTermCfg(func=obs_assist),
        }
    )
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False),
    }

    ev = {
        "kp": EventTermCfg(
            func=e_kp,
            mode="reset",
            params={
                "arm_kp": st.arm_kp,
                "dr0": st.kp_dr0,
                "leg_dr1": st.leg_kp_dr1,
                "arm_dr1": st.arm_kp_dr1,
                "randomize": st.randomize,
            },
        ),
        "friction": EventTermCfg(func=e_friction, mode="reset", params={"fixed": st.friction}),
    }
    if st.realism:
        ev["realism"] = EventTermCfg(func=e_realism, mode="reset", params={})
    if st.randomize:
        ev.update(
            {
                "encoder_bias": EventTermCfg(
                    mode="startup",
                    func=dr.encoder_bias,
                    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(SERVOS,)), "bias_range": (-0.015, 0.015)},
                ),
                "body_mass": EventTermCfg(
                    mode="startup",
                    func=dr.pseudo_inertia,
                    params={
                        "alpha_range": (math.log(0.95) / 2, math.log(1.05) / 2),
                        "asset_cfg": SceneEntityCfg("robot", body_names=(r".*",)),
                    },
                ),
                "base_com": EventTermCfg(
                    mode="startup",
                    func=dr.body_com_offset,
                    params={
                        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
                        "operation": "add",
                        "ranges": {
                            0: (-st.com_range, st.com_range),
                            1: (-st.com_range, st.com_range),
                            2: (-0.005, 0.005),
                        },
                    },
                ),
                "joint_armature": EventTermCfg(
                    mode="startup",
                    func=dr.joint_armature,
                    params={
                        "asset_cfg": SceneEntityCfg("robot", joint_names=(SERVOS,)),
                        "operation": "scale",
                        "ranges": (0.9, 1.1),
                    },
                ),
                "joint_friction": EventTermCfg(
                    mode="startup",
                    func=dr.joint_friction,
                    params={
                        "asset_cfg": SceneEntityCfg("robot", joint_names=(SERVOS,)),
                        "operation": "scale",
                        "ranges": (0.9, 1.1),
                    },
                ),
            }
        )
    cfg.events = ev
    return cfg
