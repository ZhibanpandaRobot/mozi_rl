"""Extra domain randomization for the unified get-up task, aligned with the walk training:

  joint zero offsets  every policy joint, per episode: legs U(-2, 2) deg, arms U(-3, 3) deg; 20 % nominal episodes
                      (+-0.5 deg); drift U(-1, 1) deg every 2-4 s; mjlab encoder_bias semantics (reading = real + b,
                      executed target = target - b) and the ACTOR READS THE BIASED ENCODER (as walking; the stand-up
                      training before 11-24 fed the true angle)
  IMU (actor only)    gyro bias U(-0.03, 0.03) rad/s per axis, mounting error roll / pitch U(-2, 2) deg rotating both the
                      gyro and the projected gravity; 20 % nominal episodes
  body friction       every robot geom other than hands / feet x U(0.4, 1.2) per episode (trunk / head / arm shells
                      slide on the floor while rolling)
  pushes              every U(2, 4) s, every environment: linear velocity +-0.3 m/s (x, y), angular +-0.3 rad/s
All magnitudes scale with the realism level (state.realism, 0.5 -> 1 over the realism ramp).
"""

import math

import torch
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

from ..walk.robot import ACTION_NAMES as ACTION_JOINTS
from . import env as su

OFFSET = dict(
    leg=math.radians(2.0),
    arm=math.radians(3.0),
    drift=math.radians(1.0),
    nominal_p=0.2,
    nominal=math.radians(0.5),
    interval_s=(2.0, 4.0),
)
IMU = dict(gyro_bias=0.03, mount=math.radians(2.0), nominal_p=0.2)
BODY_MU = (0.4, 1.2)
PUSH = dict(lin=0.3, ang=0.3, interval_s=(2.0, 4.0))
STAND_PUSH = dict(lin=0.4, ang=0.8, interval_s=(0.8, 2.0))  # dr4: only environments that are standing


def _level(env):
    return float(su.state(env).realism)


# ---------------------------------------------------------------- joint zero offsets


def _off_ids(env):
    if not hasattr(env, "_gdr_off"):
        r = env.scene["robot"]
        ids = r.find_joints(ACTION_JOINTS, preserve_order=True)[0]
        arm = torch.tensor([("shoulder" in n or "elbow" in n) for n in ACTION_JOINTS], device=env.device)
        env._gdr_off = (torch.tensor(ids, device=env.device), arm)
    return env._gdr_off


def e_offset_reset(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids, arm = _off_ids(env)
    k = _level(env)
    n = len(env_ids)
    lim = torch.where(arm, OFFSET["arm"], OFFSET["leg"]) * k
    b = (torch.rand(n, len(ids), device=env.device) * 2 - 1) * lim
    nom = torch.rand(n, device=env.device) < OFFSET["nominal_p"]
    b[nom] = (torch.rand(int(nom.sum()), len(ids), device=env.device) * 2 - 1) * OFFSET["nominal"]
    eb = env.scene["robot"].data.encoder_bias
    eb[env_ids[:, None], ids[None, :]] = b


def e_offset_drift(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids, arm = _off_ids(env)
    k = _level(env)
    lim = torch.where(arm, OFFSET["arm"], OFFSET["leg"]) * k + OFFSET["nominal"]
    eb = env.scene["robot"].data.encoder_bias
    cur = eb[env_ids[:, None], ids[None, :]]
    new = (cur + OFFSET["drift"] * k * (2 * torch.rand_like(cur) - 1)).clamp(-lim, lim)
    eb[env_ids[:, None], ids[None, :]] = new


# ---------------------------------------------------------------- IMU (actor only)


class _Imu:
    """Shared per-episode IMU error: gyro bias (3) and mounting rotation (quaternion)."""

    def __init__(self, env):
        self.bias = torch.zeros(env.num_envs, 3, device=env.device)
        self.quat = torch.zeros(env.num_envs, 4, device=env.device)
        self.quat[:, 0] = 1.0

    def reset(self, env, env_ids):
        n = len(env_ids)
        k = _level(env)
        nom = (torch.rand(n, device=env.device) < IMU["nominal_p"]).float().unsqueeze(-1)
        self.bias[env_ids] = (torch.rand(n, 3, device=env.device) * 2 - 1) * IMU["gyro_bias"] * k * (1 - nom)
        rp = (torch.rand(n, 2, device=env.device) * 2 - 1) * IMU["mount"] * k * (1 - nom)
        self.quat[env_ids] = quat_from_euler_xyz(rp[:, 0], rp[:, 1], torch.zeros(n, device=env.device))


def _imu(env):
    if not hasattr(env, "_gdr_imu"):
        env._gdr_imu = _Imu(env)
    return env._gdr_imu


def e_imu_reset(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    _imu(env).reset(env, env_ids)


class ImuTerm:
    """Wraps the actor gyro / gravity term: x_sensor = R_mount^T x (+ gyro bias).  Returns a new tensor (critic untouched)."""

    def __init__(self, cfg, env):
        self.gyro = cfg.params["gyro"]

    def reset(self, env_ids=None):
        pass

    def __call__(self, env, source_func, source_params, gyro):
        x = source_func(env, **source_params)
        s = _imu(env)
        y = quat_apply_inverse(s.quat, x)
        return y + s.bias if gyro else y


# ---------------------------------------------------------------- friction / pushes


@requires_model_fields("geom_friction")
def e_body_friction(env, env_ids):
    """Every robot collision geom except the hand (elbow) and foot geoms: friction x U(BODY_MU) per episode."""
    r = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "_gdr_body_geoms"):
        allg = set(r.find_geoms((r".*_collision.*",))[0])
        skip = set(r.find_geoms((r".*foot_collision.*", r"^(right|left)_elbow_collision$"))[0])
        env._gdr_body_geoms = r.indexing.geom_ids[sorted(allg - skip)]
    gids = env._gdr_body_geoms
    if len(gids) == 0:
        return
    k = _level(env)
    lo = 1.0 - (1.0 - BODY_MU[0]) * k
    hi = 1.0 + (BODY_MU[1] - 1.0) * k
    mu = lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)
    e, g = torch.meshgrid(env_ids.to(torch.long), gids.to(torch.long), indexing="ij")
    env.sim.model.geom_friction[e, g, 0] = mu.unsqueeze(-1).expand(-1, len(gids))


def e_push_all(env, env_ids):
    if env_ids is None or len(env_ids) == 0:
        return
    r = env.scene["robot"]
    k = _level(env)
    v = r.data.root_link_vel_w[env_ids].clone()
    n = len(env_ids)
    v[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * PUSH["lin"] * k
    v[:, 3:6] += (torch.rand(n, 3, device=env.device) * 2 - 1) * PUSH["ang"] * k
    r.write_root_link_velocity_to_sim(v, env_ids=env_ids)


def e_push_stand(env, env_ids):
    """Stronger, more frequent pushes on standing environments only (the moment of standing up included)."""
    if env_ids is None or len(env_ids) == 0:
        return
    from . import env as su

    env_ids = env_ids[su.standing(env)[env_ids]]
    if len(env_ids) == 0:
        return
    r = env.scene["robot"]
    k = _level(env)
    v = r.data.root_link_vel_w[env_ids].clone()
    n = len(env_ids)
    v[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * STAND_PUSH["lin"] * k
    v[:, 3:6] += (torch.rand(n, 3, device=env.device) * 2 - 1) * STAND_PUSH["ang"] * k
    r.write_root_link_velocity_to_sim(v, env_ids=env_ids)


# ---------------------------------------------------------------- configuration


def configure(cfg, stand_push=False):
    from mjlab.utils.noise import UniformNoiseCfg as Unoise

    a = cfg.observations["actor"].terms
    a["joint_pos"].params["biased"] = True
    a["joint_vel"].noise = Unoise(n_min=-0.8, n_max=0.8)
    for name, gyro in (("base_ang_vel", True), ("projected_gravity", False)):
        t = a[name]
        t.params = dict(source_func=t.func, source_params=dict(t.params), gyro=gyro)
        t.func = ImuTerm
    ev = cfg.events
    ev.pop("encoder_bias", None)  # replaced by the per-episode offsets below
    ev["joint_offset_reset"] = EventTermCfg(mode="reset", func=e_offset_reset, params={})
    ev["joint_offset_drift"] = EventTermCfg(
        mode="interval", func=e_offset_drift, params={}, interval_range_s=OFFSET["interval_s"]
    )
    ev["imu_reset"] = EventTermCfg(mode="reset", func=e_imu_reset, params={})
    ev["body_friction"] = EventTermCfg(mode="reset", func=e_body_friction, params={})
    ev["push_all"] = EventTermCfg(mode="interval", func=e_push_all, params={}, interval_range_s=PUSH["interval_s"])
    if stand_push:
        ev["push_stand"] = EventTermCfg(
            mode="interval", func=e_push_stand, params={}, interval_range_s=STAND_PUSH["interval_s"]
        )
    if "body_mass" in ev:
        ev["body_mass"].params["alpha_range"] = (math.log(0.92) / 2, math.log(1.08) / 2)
    if "base_com" in ev:
        ev["base_com"].params["ranges"] = {0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.01, 0.01)}
    return cfg
