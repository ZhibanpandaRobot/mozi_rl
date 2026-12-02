"""Get-up reference sampling and recovery environment for the standing teacher."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

from ..walk.robot import ACTION_NAMES as ACTION_JOINTS
from . import assets, library, realism
from . import env as su

EPISODE_S = 18.0
STAND_HOLD_S = 2.0
BACK, AHEAD = 8, 25  # phase search window (reference frames, 20 ms each)
LOOKAHEAD = 4  # BC label = target LOOKAHEAD frames past the nearest (servo lag ~80 ms)
SIG_Q, SIG_G = 0.15, 0.25  # rad (per joint rms), gravity vector distance
D_ON, D_SCALE = 3.0, 2.0
PROGRESS_TOTAL = 20.0  # progress reward summed over the whole reference
IMPACT = dict(
    head=8.0, trunk=40.0, other=40.0
)  # N, ~ the teacher's per-step peaks (gen_ref: p50 head 8, trunk 38, other 40)
# start categories: (name, base weight, curriculum level at which it is fully in; fades in over the 0.2 before)
CATS = (
    ("chain", 0.35, 0.0),
    ("supine0", 0.15, 0.0),
    ("prone0", 0.10, 0.0),
    ("q4", 0.10, 0.0),
    ("near4", 0.05, 0.0),
    ("prone", 0.05, 0.2),
    ("supine", 0.05, 0.4),
    ("side", 0.06, 0.55),
    ("sit", 0.05, 0.7),
    ("fall", 0.05, 0.85),
    ("tuck", 0.0, 0.0),
    ("real", 0.0, 0.0),
)  # dr6: recorded real dead-zone states; weight = settings.real_w                   # 2026-11-25 dr5: real dead zone A (prone, one leg tucked); weight = settings.tuck_w
LIB_CATS = ("near4", "prone", "supine", "side", "sit", "fall", "tuck")
STD_STARTS = ("supine0", "prone0")  # the curriculum level follows the success on these


@dataclass
class GetupSettings(su.Settings):
    assist: bool = False
    level_start: float = 0.0
    realism_ramp: tuple = (300, 3000)  # iterations: realism level realism_start -> 1 linearly
    leg_kp_dr1: tuple = (0.7, 1.6)  # walk training uses 0.85-1.6; keep the stand-up 0.7 low end
    arm_kp_dr1: tuple = (0.6, 1.3)  # real arms stick under load (11-24 capture): weaker low end
    walk_dr: bool = True  # standup/dr_getup.py: offsets, IMU, body friction, pushes, qd noise
    # 2026-11-24 dr4 (real: pitch rocking ~1.1 Hz / +-10 deg for ~3 s after standing up): all off = dr3 behaviour
    stand_push: bool = False  # extra, stronger pushes only while standing (dr_getup.e_push_stand)
    stand_still_w: float = 0.0  # penalty weight on |trunk angular velocity|^2 while standing
    action_rate_w: float = 0.02  # action_rate_l2 weight (dr3: .02)
    # 2026-11-25 dr5
    limit_excess_w: float = 0.0  # penalty weight on sum |raw target - soft-clipped target| (rad)
    tuck_w: float = 0.0  # start weight of the 'tuck' category (0 = dr4 behaviour)
    knee_soft_min_deg: float = 0.0  # dr5b: knee straight-end soft limit (deg) for label clip + limit_excess
    # 2026-11-25 dr6 (real dead zone A)
    real_w: float = 0.0  # start weight of the 'real' category (standup/model/real_dead.npz)
    real_noise_deg: float = 4.0  # joint noise of the 'real' starts (deg, normal)
    offman_w: float = 0.0  # off-manifold potential shaping weight
    # 2026-11-25 dr7: dead-zone escape demonstration + reverse curriculum of the real starts
    dead_bc: bool = False  # teacher obs column 20 = dead-zone flag (label HOME, chain weight 0)
    dead_leg_deg: float = 12.0  # legs farther than this from HOME (max over leg joints) = tucked
    dead_w: float = 1.0  # dr7b: chain-term BC weight of the dead-zone samples (label HOME)
    real_rc: bool = False  # real starts interpolated HOME prone -> recorded pose (alpha_max by success)
    real_rc_start: float = 0.3
    bc_off_floor: float = 0.0  # BC chain weight floor while D_ON <= d < bc_off_max (not stand phase)
    bc_off_max: float = 7.0
    back_tilt_w: float = 0.0  # dr6e: penalty on backward pitch beyond BACK_FREE while latched + upright


# ---------------------------------------------------------------- reference / start libraries


class Ref:
    def __init__(self, env):
        z = np.load(assets.MODEL_DIR / "getup_ref.npz")
        dev = env.device
        names = [str(x) for x in z["names"]]
        assert tuple(names) == tuple(ACTION_JOINTS), (names, ACTION_JOINTS)
        self.K = int(z["K"])
        self.k_prone = int(z["k_prone"])
        self.target = torch.tensor(z["target"], device=dev)
        self.q = torch.tensor(z["q"], device=dev)
        self.g = torch.tensor(z["grav"], device=dev)


class Rsi:
    """Chain states (getup_rsi.npz): qpos / qvel / reference index / last target; written like library rows + velocity."""

    def __init__(self, env, ref):
        z = np.load(assets.MODEL_DIR / "getup_rsi.npz")
        dev = env.device
        r = env.scene["robot"]
        col = {str(n): i for i, n in enumerate(z["names"])}
        n = len(z["q"])
        q = np.zeros((n, len(r.joint_names)), np.float32)
        qd = np.zeros_like(q)
        for j, nm in enumerate(r.joint_names):
            if nm in col:
                q[:, j] = z["q"][:, col[nm]]
                qd[:, j] = z["qvel"][:, col[nm]]
        self.q = torch.tensor(q, device=dev)
        self.qd = torch.tensor(qd, device=dev)
        self.pos = torch.tensor(z["root_pos"], dtype=torch.float32, device=dev)
        self.quat = torch.tensor(z["root_quat"], dtype=torch.float32, device=dev)
        vr = torch.tensor(z["qvel_root"], dtype=torch.float32, device=dev)
        self.lin = vr[:, :3]  # MuJoCo free joint: world linear velocity
        self.ang = quat_apply(self.quat, vr[:, 3:6])  # local angular velocity -> world
        self.k = torch.tensor(z["k"], dtype=torch.long, device=dev)
        home = env.scene["robot"].data.default_joint_pos[0]
        ids = r.find_joints(ACTION_JOINTS, preserve_order=True)[0]
        self.a0 = torch.tensor(z["last"], device=dev) - home[ids]
        self.supine0 = torch.nonzero(self.k == 0).squeeze(-1)
        self.prone0 = torch.nonzero(self.k == ref.k_prone).squeeze(-1)
        self.n = n

    def write(self, env, env_ids, rows):
        r = env.scene["robot"]
        n = len(env_ids)
        dev = env.device
        r.write_joint_state_to_sim(self.q[rows], self.qd[rows], env_ids=env_ids)
        zero = torch.zeros(n, device=dev)
        yaw = quat_from_euler_xyz(zero, zero, (torch.rand(n, device=dev) * 2 - 1) * math.pi)
        pos = env.scene.env_origins[env_ids].clone()
        pos[:, 2] += self.pos[rows, 2]
        r.write_root_link_pose_to_sim(torch.cat([pos, quat_mul(yaw, self.quat[rows])], -1), env_ids=env_ids)
        r.write_root_link_velocity_to_sim(
            torch.cat([quat_apply(yaw, self.lin[rows]), quat_apply(yaw, self.ang[rows])], -1), env_ids=env_ids
        )


# ---------------------------------------------------------------- state


def gstate(env):
    s = su.state(env)
    if not hasattr(s, "ref"):
        st = env.cfg._su_settings
        dev = env.device
        r = su._robot(env)
        s.ref = Ref(env)
        s.rsi = Rsi(env, s.ref)
        s.lib = library.get(env, s.info["robot"])
        s.ids = r.find_joints(ACTION_JOINTS, preserve_order=True)[0]
        s.home = r.data.default_joint_pos[0, s.ids].clone()
        s.q4 = torch.tensor([s.info["joint_pos"][n] for n in ACTION_JOINTS], device=dev)
        s.level = torch.tensor(float(st.level_start), device=dev)
        s.kb = torch.full((s.n,), -1, dtype=torch.long, device=dev)  # best reference frame reached (-1 unknown)
        s.kc = torch.zeros(s.n, dtype=torch.long, device=dev)  # nearest frame now
        s.d = torch.full((s.n,), 1e3, device=dev)  # its distance
        s.prog = torch.zeros(s.n, device=dev)  # progress reward of this step
        s.hold = torch.zeros(s.n, dtype=torch.long, device=dev)
        s.best_hold = torch.zeros(s.n, dtype=torch.long, device=dev)
        s.cat = torch.zeros(s.n, dtype=torch.long, device=dev)
        s.a0 = torch.zeros(s.n, len(ACTION_JOINTS), device=dev)
        s.latch = torch.zeros(s.n, dtype=torch.bool, device=dev)  # stand phase entered (this episode)
        s.dg_prev = torch.full((s.n,), 1e3, device=dev)  # dr6: global phase distance, previous step
        s.off_r = torch.zeros(s.n, device=dev)  # dr6: off-manifold shaping of this step
        s.hold_steps = int(round(STAND_HOLD_S / env.step_dt))
        s.cat_ema = torch.zeros(len(CATS), device=dev)
        s.std_ema = torch.tensor(0.0, device=dev)
        s.step_seen = -1
        s.real_alpha = torch.ones(s.n, device=dev)  # dr7: interpolation of the real start
        s.amax = torch.tensor(
            float(getattr(st, "real_rc_start", 1.0)) if getattr(st, "real_rc", False) else 1.0, device=dev
        )
        s.rc_succ = torch.tensor(0.0, device=dev)
        s.leg_ids = torch.tensor(
            [i for i, n in enumerate(ACTION_JOINTS) if any(x in n for x in ("hip", "knee", "ankle"))], device=dev
        )
        s.hip_ids = torch.tensor(
            [ACTION_JOINTS.index("left_hip_pitch"), ACTION_JOINTS.index("right_hip_pitch")], device=dev
        )
    return s


def _dist(env, s, env_ids=None):
    """(n, K) phase distance of the given environments to every reference frame."""
    r = su._robot(env)
    q = r.data.joint_pos[:, s.ids]
    g = r.data.projected_gravity_b
    if env_ids is not None:
        q, g = q[env_ids], g[env_ids]
    dq = (q.unsqueeze(1) - s.ref.q.unsqueeze(0)).square().mean(-1) / SIG_Q**2
    dg = (g.unsqueeze(1) - s.ref.g.unsqueeze(0)).square().sum(-1) / SIG_G**2
    return dq + dg


def _init_phase(env, s, env_ids):
    d = _dist(env, s, env_ids)
    dmin, k = d.min(-1)
    s.kc[env_ids] = k
    s.d[env_ids] = dmin
    s.kb[env_ids] = torch.where(dmin < D_ON, k, torch.full_like(k, -1))


def update_phase(env):
    """Once per environment step (called from the first reward term).  Nearest frame inside the window around kb when it
    matches (d < D_ON), else the global nearest (e.g. fell back from mid push-up); kb advances only to on-manifold frames
    at most AHEAD past it (no skipping), never backwards; progress = frames gained."""
    s = gstate(env)
    if s.step_seen == env.common_step_counter:
        return s
    s.step_seen = env.common_step_counter
    d = _dist(env, s)
    K = s.ref.K
    ar = torch.arange(K, device=env.device).unsqueeze(0)
    known = s.kb >= 0
    win = (ar >= (s.kb - BACK).unsqueeze(-1)) & (ar <= (s.kb + AHEAD).unsqueeze(-1))
    dmin_w, k_w = torch.where(win, d, torch.full_like(d, 1e3)).min(-1)
    dmin_g, k_g = d.min(-1)
    use_w = known & (dmin_w < D_ON)
    s.kc = torch.where(use_w, k_w, k_g)
    s.d = torch.where(use_w, dmin_w, dmin_g)
    on = s.d < D_ON
    adv = on & (~known | (s.kc <= s.kb + AHEAD))
    new_kb = torch.where(adv, torch.maximum(s.kb, s.kc), s.kb)
    gain = torch.where(known, (new_kb - s.kb).clamp(min=0), torch.zeros_like(new_kb))
    s.prog = gain.float() * (PROGRESS_TOTAL / K)
    s.kb = new_kb
    # dr6: off the manifold (e.g. real dead zone A, d ~ 4.7) there is no progress reward -> reward getting closer.
    # dr6b: true potential difference, phi = -max(d - D_ON, 0): stepping off and back on nets 0 (dr6 gated on
    # d_prev > D_ON only, so leaving was free and returning paid -> the policy wobbled at the manifold edge mid push-up)
    gate = (~s.latch) & (s.dg_prev < 1e2)
    pot = lambda d: (d - D_ON).clamp(min=0.0)
    s.off_r = torch.where(gate, (pot(s.dg_prev) - pot(dmin_g)).clamp(-0.5, 0.5), torch.zeros_like(dmin_g))
    s.dg_prev = dmin_g.clone()
    return s


def r_offman(env):
    return update_phase(env).off_r


BACK_FREE = math.radians(3.0)


def r_back_tilt(env):
    """dr6e: backward overshoot after standing up (real: 12-13 deg, then fell back)."""
    s = gstate(env)
    g = su._robot(env).data.projected_gravity_b
    back = torch.atan2(-g[:, 0], -g[:, 2])
    upright = su._tilt(env) < math.radians(45.0)
    return (s.latch & upright).float() * (back - BACK_FREE).clamp(min=0.0)


def stand_phase(env, s=None):
    """States the stand-up teacher (model_2500) owns, LATCHED per episode (model_2500 moves as soon as it takes over: an
    instantaneous stillness test would flip back to the Q4-hold label).  Entered by: the hand-over region of the recovery
    task (joints within 8 deg of Q4, trunk within 15 deg of the four-point orientation, nearly still), the end of the
    reference (kb >= K - 6) with joints within 12 deg / trunk within 20 deg, or roughly upright.  Left when the trunk is
    again far from both the four-point and the upright orientation (fell back down)."""
    s = s or gstate(env)
    r = su._robot(env)
    q = r.data.joint_pos[:, s.ids]
    g = r.data.projected_gravity_b
    jerr = (q - s.q4).abs().max(-1).values
    gerr = torch.acos((g * s.ref.g[-1]).sum(-1).clamp(-1.0, 1.0))
    still = (r.data.joint_vel[:, s.ids].abs().max(-1).values < 0.6) & (r.data.root_link_ang_vel_b.norm(dim=-1) < 0.6)
    region = (jerr < math.radians(8.0)) & (gerr < math.radians(15.0)) & still
    end = (s.kb >= s.ref.K - 6) & (jerr < math.radians(12.0)) & (gerr < math.radians(20.0))
    tilt = su._tilt(env)
    upright = tilt < math.radians(45.0)
    down = (gerr > math.radians(60.0)) & (tilt > math.radians(60.0))
    s.latch = (s.latch | region | end | upright) & ~down
    return s.latch


# ---------------------------------------------------------------- observations


def obs_last_action(env):
    """last raw action; on the first step of an episode the reset state's own last target (chain starts) or 0."""
    s = gstate(env)
    a = env.action_manager.action
    first = (env.episode_length_buf == 0).unsqueeze(-1)
    return torch.where(first, s.a0, a)


def obs_teacher(env):
    """[a_ref (18), bc weight (1), stand-phase flag (1)] -- BC labels only, never fed to the actor / critic."""
    s = update_phase(env)
    first = torch.nonzero(env.episode_length_buf == 0).squeeze(-1)
    if len(first):  # reset this step: phase from the freshly written state (after env forward())
        _init_phase(env, s, first)
    K = s.ref.K
    nxt = (s.kc + LOOKAHEAD).clamp(max=K - 1)
    a_ref = s.ref.target[nxt] - s.home
    stand = stand_phase(env, s)
    w = torch.exp(-s.d / D_SCALE) * (s.d < 2 * D_ON) * (~stand)
    st = env.cfg._su_settings
    if getattr(st, "bc_off_floor", 0.0) > 0.0:  # dr6: keep pulling off-manifold states back onto the chain
        off = (s.d >= D_ON) & (s.d < st.bc_off_max) & (~stand)
        w = torch.where(off, w.clamp(min=st.bc_off_floor), w)
    if getattr(st, "dead_bc", False):  # dr7 plan 1: dead zone (prone, a leg tucked) -> label HOME
        r = su._robot(env)
        q = r.data.joint_pos[:, s.ids]
        g = r.data.projected_gravity_b
        leg = (q - s.home)[:, s.leg_ids].abs().max(-1).values
        tucked = q[:, s.hip_ids].max(-1).values > math.radians(10.0)
        dead = (~stand) & (s.d >= D_ON) & (g[:, 0] > 0.8) & tucked & (leg > math.radians(st.dead_leg_deg))
        a_ref = torch.where(dead.unsqueeze(-1), torch.zeros_like(a_ref), a_ref)
        w = torch.where(dead, torch.full_like(w, float(getattr(st, "dead_w", 0.0))), w)  # dr7b: in the chain term
        return torch.cat([a_ref, w.unsqueeze(-1), stand.float().unsqueeze(-1), dead.float().unsqueeze(-1)], -1)
    return torch.cat([a_ref, w.unsqueeze(-1), stand.float().unsqueeze(-1)], -1)


def obs_task(env):
    s = gstate(env)
    K = s.ref.K
    return torch.stack(
        [
            s.kb.float() / K,
            s.kc.float() / K,
            s.d.clamp(max=10.0) / 10.0,
            (s.d < D_ON).float(),
            (s.hold.float() / s.hold_steps).clamp(max=1.0),
            s.level.expand(env.num_envs),
        ],
        -1,
    )


def obs_bad_forces(env):
    return su._force(env, "bad_contact").clamp(max=60.0) / 20.0


# ---------------------------------------------------------------- rewards


def r_progress(env):
    return update_phase(env).prog


def r_stand_hold(env):
    """1 while standing (standup/env.py definition); owns the hold counter (one call per step)."""
    s = gstate(env)
    ok = su.standing(env)
    s.hold = torch.where(ok, s.hold + 1, torch.zeros_like(s.hold))
    s.best_hold = torch.maximum(s.best_hold, s.hold)
    return ok.float()


def r_stand_still(env):
    """|trunk angular velocity|^2 while standing (damps the rocking right after standing up)."""
    w = su._robot(env).data.root_link_ang_vel_b
    return su.standing(env).float() * w.square().sum(-1).clamp(max=25.0)


def r_held(env):
    """1 once standing has been held STAND_HOLD_S (the success definition) and is still held."""
    s = gstate(env)
    return (s.hold >= s.hold_steps).float()


class r_impact:
    """sum over body groups of (force - allowance)+ / allowance: head, trunk, every other non-hand/foot body."""

    def __init__(self, cfg, env):
        r = su._robot(env)
        names = r.find_bodies(su.BAD)[1]  # same order as the bad_contact sensor primaries
        allow = [IMPACT["head"] if n == "head" else IMPACT["trunk"] if n == "trunk" else IMPACT["other"] for n in names]
        self.allow = torch.tensor(allow, device=env.device)

    def __call__(self, env):
        f = su._force(env, "bad_contact")
        return ((f - self.allow).clamp(min=0.0) / self.allow).sum(-1)

    def reset(self, env_ids=None):
        pass


class r_fall_speed:
    """sum over the floor-touching non-hand/foot bodies of their downward speed squared (m/s)^2: slamming into the floor."""

    def __init__(self, cfg, env):
        r = su._robot(env)
        self.ids = r.find_bodies(su.BAD)[0]

    def __call__(self, env):
        r = su._robot(env)
        vz = r.data.body_link_lin_vel_w[:, self.ids, 2]
        touch = su._found(env, "bad_contact")
        if touch.shape[1] != vz.shape[1]:
            touch = touch.any(-1, keepdim=True).expand_as(vz)
        return ((-vz).clamp(min=0.0).square() * touch.float()).sum(-1)

    def reset(self, env_ids=None):
        pass


# ---------------------------------------------------------------- events / curriculum


def _cat_weights(level):
    return torch.tensor([w * min(1.0, max(0.0, (float(level) - full) / 0.2 + 1.0)) for _, w, full in CATS])


def soft_bounds(info, device=None, knee_min_deg=0.0):
    """(lo, hi) of the raw action a (target = HOME + a) in ACTION_JOINTS order: soft limits minus HOME."""
    home = assets.home()
    lo, hi = [], []
    for n in ACTION_JOINTS:
        l, h = info["hard_limits"][n]
        l = l + math.radians(knee_min_deg) if n.endswith("_knee") else l + su.SOFT_MARGIN
        lo.append(l - home.get(n, 0.0))
        hi.append(h - su.SOFT_MARGIN - home.get(n, 0.0))
    return torch.tensor(lo, device=device), torch.tensor(hi, device=device)


def r_limit_excess(env):
    """sum over joints of how far the raw target lies beyond the soft limits (it is clipped there: a joint pressed
    onto its stop, e.g. the left knee straight end inherited from model_2500)."""
    s = gstate(env)
    if not hasattr(s, "abounds"):
        s.abounds = soft_bounds(s.info, env.device, getattr(env.cfg._su_settings, "knee_soft_min_deg", 0.0))
    a = env.action_manager.action
    lo, hi = s.abounds
    return (torch.relu(lo - a) + torch.relu(a - hi)).sum(-1)


def _reset_real(env, s, ids):
    """dr6: recorded real dead-zone states (joints + body gravity) with joint noise, small tilt noise and random yaw,
    zero velocity, last action = held pose."""
    dev = env.device
    r = su._robot(env)
    if not hasattr(s, "real_q"):
        z = np.load(assets.MODEL_DIR / "real_dead.npz")
        names = [str(x) for x in z["names"]]
        assert tuple(names) == tuple(ACTION_JOINTS), names
        s.real_q = torch.tensor(z["q"], device=dev)
        s.real_g = torch.tensor(z["grav"], device=dev)
        s.real_z = torch.tensor(z["z"], device=dev)
        lim = s.info["hard_limits"]
        s.real_lo = torch.tensor([lim[n][0] for n in ACTION_JOINTS], device=dev)
        s.real_hi = torch.tensor([lim[n][1] for n in ACTION_JOINTS], device=dev)
    st = env.cfg._su_settings
    n = len(ids)
    k = torch.randint(len(s.real_q), (n,), device=dev)
    q_t, g_t, z_t = s.real_q[k], s.real_g[k], s.real_z[k]
    al = torch.ones(n, device=dev)
    if getattr(st, "real_rc", False):  # dr7 plan 2: reverse curriculum HOME prone -> recorded pose
        am = float(s.amax)
        al = torch.where(
            torch.rand(n, device=dev) < 0.5, torch.full((n,), am, device=dev), torch.rand(n, device=dev) * am
        )
        rows = s.rsi.prone0[torch.randint(len(s.rsi.prone0), (n,), device=dev)]
        q0 = s.rsi.q[rows][:, s.ids]
        g0 = quat_apply_inverse(s.rsi.quat[rows], torch.tensor([[0.0, 0.0, -1.0]], device=dev).repeat(n, 1))
        z0 = s.rsi.pos[rows, 2]
        q_t = q0 + al.unsqueeze(-1) * (q_t - q0)
        g_t = g0 + al.unsqueeze(-1) * (g_t - g0)
        z_t = z0 + al * (z_t - z0)
    s.real_alpha[ids] = al
    qa = q_t + torch.randn(n, len(ACTION_JOINTS), device=dev) * math.radians(st.real_noise_deg)
    qa = torch.max(torch.min(qa, s.real_hi), s.real_lo)
    q = r.data.default_joint_pos[ids].clone() * 0.0
    q[:, s.ids] = qa
    r.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
    gb = g_t + torch.randn(n, 3, device=dev) * 0.04
    gb = gb / gb.norm(dim=-1, keepdim=True)
    tgt = torch.tensor([0.0, 0.0, -1.0], device=dev).expand_as(gb)
    ax = torch.cross(gb, tgt, dim=-1)
    sn = ax.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    ang = torch.atan2(sn, (gb * tgt).sum(-1, keepdim=True))
    qg = torch.cat([torch.cos(ang / 2), ax / sn * torch.sin(ang / 2)], -1)  # body -> world, yaw 0
    zero = torch.zeros(n, device=dev)
    yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
    quat = quat_mul(quat_from_euler_xyz(zero, zero, yaw), qg)
    pos = env.scene.env_origins[ids].clone()
    pos[:, 2] += z_t + 0.005
    r.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=ids)
    r.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
    s.a0[ids] = qa - s.home


def e_reset_getup(env, env_ids, category=None):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    s = gstate(env)
    if category is None:
        w = _cat_weights(s.level)
    else:
        w = torch.tensor([float(name == category) for name, _, _ in CATS])
    cat = torch.multinomial(w / w.sum(), len(env_ids), replacement=True).to(env.device)
    s.a0[env_ids] = 0.0
    for c, (name, _, _) in enumerate(CATS):
        m = cat == c
        if not m.any():
            continue
        ids = env_ids[m]
        n = len(ids)
        if name in ("chain", "supine0", "prone0"):
            pool = {"chain": None, "supine0": s.rsi.supine0, "prone0": s.rsi.prone0}[name]
            rows = (
                torch.randint(s.rsi.n, (n,), device=env.device)
                if pool is None
                else pool[torch.randint(len(pool), (n,), device=env.device)]
            )
            s.rsi.write(env, ids, rows)
            s.a0[ids] = s.rsi.a0[rows]
        elif name == "real":
            _reset_real(env, s, ids)
        elif name == "q4":
            su.e_reset_four_point(env, ids)
            s.a0[ids] = s.q4 - s.home  # the four-point target is being held when the policy starts
        else:
            rows = s.lib.sample(name, n, max_mag=30.0 if name == "near4" else None)
            s.lib.write(env, ids, rows)
    s.cat[env_ids] = cat
    s.hold[env_ids] = 0
    s.best_hold[env_ids] = 0
    s.prog[env_ids] = 0.0
    s.kb[env_ids] = -1
    s.d[env_ids] = 1e3
    s.latch[env_ids] = False
    s.stand[env_ids] = False
    s.dg_prev[env_ids] = 1e3


class c_getup:
    """Level 0 -> 1 fades in the library categories while the success EMA of the standard supine / prone starts is high;
    realism level by iteration (settings.realism_ramp).  Success = standing held STAND_HOLD_S at some point."""

    def __init__(self, cfg, env):
        self.count = 0
        self.rc_n = 0
        self.rc_ok = 0.0

    def __call__(self, env, env_ids, hi=0.7, lo=0.3, up=0.02, down=0.01, period=8192, ema=0.02):
        s = gstate(env)
        st = env.cfg._su_settings
        if st.realism:
            a, b = st.realism_ramp
            it = env.common_step_counter / 24.0
            s.realism = torch.tensor(
                float(st.realism_start + (1.0 - st.realism_start) * min(1.0, max(0.0, (it - a) / (b - a)))),
                device=env.device,
            )
        out = lambda: {
            "level": s.level,
            "realism_level": s.realism,
            "success_ema": s.success_ema,
            "std_ema": s.std_ema,
            "real_amax": s.amax,
            "real_rc_succ": s.rc_succ,
            **{f"success_{n}": s.cat_ema[i] for i, (n, _, _) in enumerate(CATS)},
            **{k: torch.tensor(v) for k, v in {**realism.gap_stats(env), **realism.latency_stats(env)}.items()},
        }
        if env_ids is None or len(env_ids) == 0:
            return out()
        ok = (s.best_hold[env_ids] >= s.hold_steps).float()
        k = min(1.0, ema * len(env_ids) / 64.0)
        s.success_ema = (1 - k) * s.success_ema + k * ok.mean()
        std_m = torch.zeros_like(ok, dtype=torch.bool)
        for i, (n, _, _) in enumerate(CATS):
            m = s.cat[env_ids] == i
            if m.any():
                kc = min(1.0, ema * int(m.sum()) / 64.0)
                s.cat_ema[i] = (1 - kc) * s.cat_ema[i] + kc * ok[m].mean()
            if n in STD_STARTS:
                std_m |= m
        if getattr(st, "real_rc", False):  # dr7 plan 2: move alpha_max with the success of the hard starts
            ri = [i for i, (n, _, _) in enumerate(CATS) if n == "real"][0]
            pi = [i for i, (n, _, _) in enumerate(CATS) if n == "prone0"][0]
            m = (s.cat[env_ids] == ri) & (s.real_alpha[env_ids] >= s.amax - 0.1)
            self.rc_n += int(m.sum())
            self.rc_ok += float(ok[m].sum())
            if self.rc_n >= 1024:
                s.rc_succ = torch.tensor(self.rc_ok / self.rc_n, device=env.device)
                ref = float(s.cat_ema[pi])
                if float(s.rc_succ) >= 0.8 * ref:
                    s.amax = (s.amax + 0.05).clamp(max=1.0)
                elif float(s.rc_succ) < 0.4 * ref:
                    s.amax = (s.amax - 0.02).clamp(min=float(st.real_rc_start))
                self.rc_n = 0
                self.rc_ok = 0.0
        if std_m.any():
            ks = min(1.0, ema * int(std_m.sum()) / 64.0)
            s.std_ema = (1 - ks) * s.std_ema + ks * ok[std_m].mean()
        self.count += len(env_ids)
        if self.count >= period:
            self.count = 0
            if s.std_ema > hi:
                s.level = (s.level + up).clamp(max=1.0)
            elif s.std_ema < lo:
                s.level = (s.level - down).clamp(min=0.0)
        return out()


# ---------------------------------------------------------------- configuration


def environment(st: GetupSettings, num_envs=4096, play=False):
    cfg = su.environment(st, num_envs=num_envs, play=play)
    cfg.episode_length_s = EPISODE_S
    cfg.sim.nconmax = 160
    cfg.sim.njmax = 3000
    joints = SceneEntityCfg("robot", joint_names=ACTION_JOINTS, preserve_order=True)
    cfg.observations["actor"].terms["actions"] = ObservationTermCfg(func=obs_last_action)
    cfg.observations["critic"].terms["actions"] = ObservationTermCfg(func=obs_last_action)
    cfg.observations["critic"].terms["task"] = ObservationTermCfg(func=obs_task)
    cfg.observations["critic"].terms["bad_forces"] = ObservationTermCfg(func=obs_bad_forces)
    cfg.observations["teacher"] = ObservationGroupCfg(
        terms={"teacher": ObservationTermCfg(func=obs_teacher)}, concatenate_terms=True, enable_corruption=False
    )
    trunk = SceneEntityCfg("robot", body_names=("trunk",))
    cfg.rewards = {
        "progress": RewardTermCfg(func=r_progress, weight=1.0),  # first: updates the phase
        "height": RewardTermCfg(func=su.r_height, weight=2.0),
        "upright": RewardTermCfg(func=su.r_upright, weight=1.0),
        "com_over_feet": RewardTermCfg(func=su.r_com_over_feet, weight=1.0),
        "feet_only": RewardTermCfg(func=su.r_feet_only, weight=1.0),
        "home_pose": RewardTermCfg(func=su.r_home_pose, weight=3.0),
        "stand": RewardTermCfg(func=r_stand_hold, weight=5.0),
        "held": RewardTermCfg(func=r_held, weight=3.0),
        "impact": RewardTermCfg(func=r_impact, weight=-0.5),
        "fall_speed": RewardTermCfg(func=r_fall_speed, weight=-2.0),
        "near_limit": RewardTermCfg(func=su.r_near_limit, weight=-0.2),
        "hand_slip": RewardTermCfg(func=su.r_slip, weight=-0.2, params={"sensor": "hands_contact", "bodies": su.HANDS}),
        "foot_slip": RewardTermCfg(func=su.r_slip, weight=-0.5, params={"sensor": "feet_contact", "bodies": su.FEET}),
        "airborne": RewardTermCfg(func=su.r_airborne, weight=-1.0),
        "self_collision": RewardTermCfg(
            func=mdp.self_collision_cost, weight=-0.5, params={"sensor_name": "self_collision"}
        ),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-float(st.action_rate_w)),
        "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": joints}),
        "torque": RewardTermCfg(func=su.r_torque, weight=-1e-3),
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty, weight=-0.005, params={"asset_cfg": trunk}
        ),
    }
    cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
    ev = dict(cfg.events)
    cfg.events = {"reset_getup": EventTermCfg(func=e_reset_getup, mode="reset", params={}), **ev}
    if st.offman_w > 0.0:
        cfg.rewards["offman"] = RewardTermCfg(func=r_offman, weight=float(st.offman_w))
    if getattr(st, "back_tilt_w", 0.0) > 0.0:
        cfg.rewards["back_tilt"] = RewardTermCfg(func=r_back_tilt, weight=-float(st.back_tilt_w))
    if st.limit_excess_w > 0.0:
        cfg.rewards["limit_excess"] = RewardTermCfg(func=r_limit_excess, weight=-float(st.limit_excess_w))
    if st.stand_still_w > 0.0:
        cfg.rewards["stand_still"] = RewardTermCfg(func=r_stand_still, weight=-float(st.stand_still_w))
    if st.randomize and st.walk_dr:
        from . import dr_getup

        dr_getup.configure(cfg, stand_push=st.stand_push)
    cfg.curriculum = {} if play else {"getup": CurriculumTermCfg(func=c_getup, params={})}
    return cfg
