"""Calibrated ankle compliance, command latency, and encoder backlash for standup."""

import math
import types
from dataclasses import dataclass

import torch

GAP = dict(
    max_deg=6.0,
    k_lo=1.5,
    k_hi=8.0,
    k_start=10.0,
    c=0.02,
    arm=3e-4,
    damp=0.002,
    fric=0.002,
    stop_rad=0.2,
    names=("gap_r", "gap_l"),
)
LAT_Q_V21121 = [
    11.1,
    11.9,
    11.9,
    11.9,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.0,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.1,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.2,
    12.3,
    12.3,
    12.3,
    12.3,
    12.3,
    12.4,
    12.4,
    12.5,
    12.6,
    12.6,
    12.7,
    12.7,
    12.7,
    12.7,
    12.8,
    12.8,
    12.8,
    12.8,
    12.8,
    12.8,
    12.9,
    12.9,
    12.9,
    12.9,
    12.9,
    12.9,
    12.9,
    12.9,
    13.0,
    13.0,
    13.0,
    13.0,
    13.0,
    13.1,
    13.2,
    13.2,
    13.3,
    13.4,
    13.5,
    13.6,
    13.6,
    13.7,
    13.9,
    14.0,
    14.1,
    14.3,
    14.6,
    14.8,
    15.2,
    15.9,
    22.5,
]
LAT = dict(scale=(0.8, 2.0), rho=0.1, drop_max=0.02, ring=8, max_lag=40)
PHYSICS_DT_MS = 5.0
BUFFER_OFFSET_STEPS = 1  # BAM: lag k executes a frame k-1 physics steps later
BACKLASH = dict(deg=(0.0, 1.0), load_scale_deg=0.6)
LEG_KEYS = ("hip", "knee", "ankle")


# ---------------------------------------------------------------- 1. ankle gap


def add_gap_joints(spec):
    import mujoco

    for side, name in zip(("right", "left"), GAP["names"], strict=True):
        body = spec.body(f"{side}_ankle_pitch")
        ref = spec.joint(f"{side}_ankle_pitch")
        j = body.add_joint()
        j.name = name
        j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = list(ref.axis)
        j.pos = list(ref.pos)
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        r = math.degrees(GAP["stop_rad"]) if spec.compiler.degree else GAP["stop_rad"]
        j.range = [-r, r]
    return spec


_GAP_CFG = None


def gap_actuator_cfg():
    """mjlab actuator on the hidden gap joints: tau = -k * dz(q) - c * qd * [outside the dead zone]."""
    global _GAP_CFG
    if _GAP_CFG is not None:
        return _GAP_CFG
    from mjlab.actuator.actuator import Actuator, ActuatorCfg
    from mjlab.utils.spec import create_motor_actuator

    class GapActuator(Actuator):
        def edit_spec(self, spec, target_names):
            for n in target_names:
                self._mjs_actuators.append(
                    create_motor_actuator(
                        spec,
                        n,
                        effort_limit=100.0,
                        armature=GAP["arm"],
                        frictionloss=GAP["fric"],
                        viscous_damping=GAP["damp"],
                    )
                )

        def initialize(self, mj_model, model, data, device):
            super().initialize(mj_model, model, data, device)
            n, m = data.nworld, len(self._target_names)
            self.half = torch.zeros(n, m, device=device)
            self.k = torch.full((n, m), GAP["k_start"], device=device)

        def compute(self, cmd):
            th = cmd.pos
            dz = torch.where(
                th > self.half, th - self.half, torch.where(th < -self.half, th + self.half, torch.zeros_like(th))
            )
            return -self.k * dz - GAP["c"] * cmd.vel * (dz != 0).float()

    @dataclass(kw_only=True)
    class GapActuatorCfg(ActuatorCfg):
        def build(self, entity, target_ids, target_names):
            return GapActuator(self, entity, target_ids, target_names)

    _GAP_CFG = GapActuatorCfg
    return GapActuatorCfg


def _gap_act(env):
    return next((a for a in env.scene["robot"].actuators if type(a).__name__ == "GapActuator"), None)


def gap_reset(env, env_ids, level):
    a = _gap_act(env)
    if a is None:
        return
    shape = (len(env_ids), a.half.shape[1])
    a.half[env_ids] = torch.rand(shape, device=env.device) * math.radians(GAP["max_deg"]) * level / 2.0
    lk = math.log(GAP["k_lo"]) + (math.log(GAP["k_hi"]) - math.log(GAP["k_lo"])) * torch.rand(shape, device=env.device)
    a.k[env_ids] = torch.exp(math.log(GAP["k_start"]) + level * (lk - math.log(GAP["k_start"])))


def gap_stats(env):
    a = _gap_act(env)
    if a is None:
        return {}
    return {"gap_total_deg": float(torch.rad2deg(2 * a.half).mean()), "gap_k": float(a.k.mean())}


# ---------------------------------------------------------------- 2. measured latency


def _bam(env):
    from bam.mjlab import BamActuator

    return next(a for a in env.scene["robot"].actuators if isinstance(a, BamActuator))


def install_latency(env):
    """Wrap the BAM actuator's DelayBuffer once (arrival-time semantics + held frames)."""
    buf = _bam(env)._delay_buffer
    assert buf is not None, "BAM actuator needs delay_max_lag > 0"
    if getattr(buf, "_su_lat", False):
        return buf
    n, dev = buf.batch_size, buf.device
    buf._su_lat = True
    buf._q = torch.tensor(LAT_Q_V21121, device=dev)
    buf._scale = torch.ones(n, device=dev)
    buf._z = torch.zeros(n, device=dev)
    buf._issue = torch.full((n, LAT["ring"]), -1, dtype=torch.long, device=dev)
    buf._arrive = torch.full((n, LAT["ring"]), 1 << 60, dtype=torch.long, device=dev)
    buf._applied = torch.zeros(n, dtype=torch.long, device=dev)
    buf._drop_p = torch.zeros(n, device=dev)
    buf._held = None
    buf._fresh = torch.ones(n, dtype=torch.bool, device=dev)
    buf._ptr = 0
    buf._calls = 0
    buf._decimation = env.cfg.decimation
    buf._ms_sum = 0.0
    buf._ms_n = 0
    rho = LAT["rho"]
    original_append = buf.append

    def append(self, data):
        t = self._calls
        first = t % self._decimation == 0
        if first:  # a new policy command is issued at physics step t
            if self._held is None:
                self._held = data.clone()
            drop = (torch.rand(n, device=dev) < self._drop_p) & ~self._fresh
            self._held = torch.where(drop[:, None], self._held, data)
            self._fresh[:] = False
            self._z = rho * self._z + math.sqrt(1.0 - rho * rho) * torch.randn(n, device=dev)
            u = (0.5 * (1.0 + torch.erf(self._z / math.sqrt(2.0)))).clamp(0.0, 1.0)
            x = u * (len(LAT_Q_V21121) - 1)
            i0 = x.floor().long().clamp(max=len(LAT_Q_V21121) - 2)
            fr = x - i0
            ms = (self._q[i0] * (1.0 - fr) + self._q[i0 + 1] * fr) * self._scale
            k = self._ptr
            self._issue[:, k] = t
            arrive = t + torch.round(ms / PHYSICS_DT_MS).long() + BUFFER_OFFSET_STEPS
            prev = self._arrive[:, (k - 1) % LAT["ring"]]
            self._arrive[:, k] = torch.where(prev < (1 << 59), torch.maximum(arrive, prev), arrive)  # FIFO link
            self._ptr = (k + 1) % LAT["ring"]
            self._ms_sum += float(ms.mean())
            self._ms_n += 1
        self._calls += 1
        original_append(self._held)

    def sample(self, mask):
        now = self._calls - 1
        arrived = self._arrive <= now
        newest = torch.where(arrived, self._issue, torch.full_like(self._issue, -1)).max(dim=1).values
        self._applied = torch.maximum(self._applied, newest)  # never go back to an older command
        return (now - self._applied).clamp(0, self.max_lag)

    buf.append = types.MethodType(append, buf)
    buf._sample_lags = types.MethodType(sample, buf)
    return buf


def latency_reset(env, env_ids, level):
    buf = install_latency(env)
    m = len(env_ids)
    lo = 1.0 + level * (LAT["scale"][0] - 1.0)
    hi = 1.0 + level * (LAT["scale"][1] - 1.0)
    buf._scale[env_ids] = lo + (hi - lo) * torch.rand(m, device=env.device)
    buf._z[env_ids] = torch.randn(m, device=env.device)
    buf._issue[env_ids] = -1
    buf._arrive[env_ids] = 1 << 60
    buf._applied[env_ids] = buf._calls  # until the first command arrives
    buf._drop_p[env_ids] = LAT["drop_max"] * level * torch.rand(m, device=env.device)
    buf._fresh[env_ids] = True
    if buf._held is not None:
        buf._held[env_ids] = 0.0


def latency_stats(env):
    buf = _bam(env)._delay_buffer
    if not getattr(buf, "_su_lat", False) or not buf._ms_n:
        return {}
    out = {"latency_mean_ms": buf._ms_sum / buf._ms_n}
    buf._ms_sum = 0.0
    buf._ms_n = 0
    return out


# ---------------------------------------------------------------- 3. encoder-side backlash reading


def backlash_reset(env, env_ids, level):
    st = getattr(env, "_su_backlash", None)
    if st is None:
        st = env._su_backlash = torch.zeros(env.num_envs, 1, device=env.device)
    lo, hi = (math.radians(x) for x in BACKLASH["deg"])
    st[env_ids] = (lo + (hi - lo) * torch.rand(len(env_ids), 1, device=env.device)) * level


def joint_pos_backlash(env, asset_cfg, biased=False):
    """mdp.joint_pos_rel + delta * tanh((target - q) / 0.6 deg) on the leg joints (servo-side encoder vs loaded link)."""
    from mjlab.tasks.velocity import mdp

    out = mdp.joint_pos_rel(env, biased=biased, asset_cfg=asset_cfg)
    r = env.scene["robot"]
    st = getattr(env, "_su_backlash", None)
    if st is None:
        return out
    if not hasattr(env, "_su_backlash_leg"):
        ids = asset_cfg.joint_ids
        ids = (
            list(range(r.num_joints))
            if isinstance(ids, slice)
            else (ids.tolist() if hasattr(ids, "tolist") else list(ids))
        )
        env._su_backlash_ids = torch.tensor(ids, device=env.device)
        env._su_backlash_leg = torch.tensor(
            [any(k in r.joint_names[i] for k in LEG_KEYS) for i in ids], device=env.device
        ).float()
    ids = env._su_backlash_ids
    e = r.data.joint_pos_target[:, ids] - r.data.joint_pos[:, ids]
    return out + st * torch.tanh(e / math.radians(BACKLASH["load_scale_deg"])) * env._su_backlash_leg
