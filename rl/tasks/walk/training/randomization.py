"""Final walk randomization components; state belongs to one recipe instance."""

import math
from rl.tasks.walk.robot import ACTION_NAMES
from . import curriculum
from .model import servo_actuator


class RandomizationTerms:
    def _st(_recipe, env):
        if not hasattr(env, "_scratch"):
            env._scratch = dict(scale={k: 0.0 for k in _recipe.cfg.scales}, stage="S0")
        return env._scratch

    def _uniform(_recipe, lo, hi, shape, device):
        import torch

        return lo + (hi - lo) * torch.rand(shape, device=device)

    def _offset_ids(_recipe, env, joints):
        import torch

        names = env.scene["robot"].joint_names
        return torch.tensor([names.index(j) for j in joints], device=env.device)

    def reset_offsets(_recipe, env, env_ids, group):
        import torch

        k = _recipe._st(env)["scale"][group]
        if k <= 0.0:
            return
        g = _recipe.cfg.offset_groups[group]
        dev = env.device
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=dev)
        n = len(env_ids)
        ids = _recipe._offset_ids(env, g["joints"])
        shared = _recipe._uniform(g["lo"] * k, g["hi"] * k, (n, 2), dev)[:, list(g["types"])]
        b = shared + _recipe._uniform(-g["side"] * k, g["side"] * k, (n, 4), dev)
        nominal = torch.rand(n, device=dev) < _recipe.cfg.offset_nominal_p
        b[nominal] = _recipe._uniform(
            -_recipe.cfg.offset_nominal, _recipe.cfg.offset_nominal, (int(nominal.sum()), 4), dev
        )
        env.scene["robot"].data.encoder_bias[env_ids[:, None], ids[None, :]] = b

    def drift_offsets(_recipe, env, env_ids, group):
        import torch

        k = _recipe._st(env)["scale"][group]
        if k <= 0.0:
            return
        g = _recipe.cfg.offset_groups[group]
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        ids = _recipe._offset_ids(env, g["joints"])
        eb = env.scene["robot"].data.encoder_bias
        cur = eb[env_ids[:, None], ids[None, :]]
        new = (cur + g["drift"] * k * (2 * torch.rand_like(cur) - 1)).clamp(
            (g["lo"] - g["side"]) * k, (g["hi"] + g["side"]) * k
        )
        eb[env_ids[:, None], ids[None, :]] = new

    def reset_imu(_recipe, env, env_ids):
        import torch

        s = _recipe._st(env)
        dev = env.device
        if "gyro_bias" not in s:
            s["gyro_bias"] = torch.zeros(env.num_envs, 3, device=dev)
            s["imu_rot"] = torch.eye(3, device=dev).repeat(env.num_envs, 1, 1)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=dev)
        n = len(env_ids)
        k = s["scale"]["imu"]
        bias = _recipe._uniform(-_recipe.cfg.imu.gyro_bias * k, _recipe.cfg.imu.gyro_bias * k, (n, 3), dev)
        ang = _recipe._uniform(
            -math.radians(_recipe.cfg.imu.mount_deg) * k, math.radians(_recipe.cfg.imu.mount_deg) * k, (n, 2), dev
        )
        nominal = torch.rand(n, device=dev) < _recipe.cfg.imu.nominal_p
        bias[nominal] = 0.0
        ang[nominal] = 0.0
        r, p = (ang[:, 0], ang[:, 1])
        cr, sr, cp, sp = (r.cos(), r.sin(), p.cos(), p.sin())
        o, z = (torch.ones_like(r), torch.zeros_like(r))
        rx = torch.stack([o, z, z, z, cr, -sr, z, sr, cr], -1).view(n, 3, 3)
        ry = torch.stack([cp, z, sp, z, o, z, -sp, z, cp], -1).view(n, 3, 3)
        s["gyro_bias"][env_ids] = bias
        s["imu_rot"][env_ids] = (ry @ rx).transpose(1, 2)

    def _imu_apply(_recipe, env, v, bias):
        s = getattr(env, "_scratch", None)
        if s is None or "imu_rot" not in s:
            return v
        out = (s["imu_rot"] @ v.unsqueeze(-1)).squeeze(-1)
        return out + s["gyro_bias"] if bias else out

    def imu_gyro(_recipe, env, sensor_name):
        from mjlab.envs.mdp.observations import builtin_sensor

        return _recipe._imu_apply(env, builtin_sensor(env, sensor_name), True)

    def imu_gravity(_recipe, env):
        from mjlab.envs.mdp.observations import projected_gravity

        return _recipe._imu_apply(env, projected_gravity(env), False)

    def reset_kp_p12(_recipe, env, env_ids):
        """BAM kp = base kp_fw (5) x kp_scale per joint: legs 12.4 / 5, others 1.  From the strength stage (S3g) on: every
        leg joint x U(0.85, 1.15) independently, hip / ankle roll x U(0.8, 1.5) instead; NOMINAL_P episodes keep the base."""
        import torch

        act = servo_actuator(env)
        names = list(act.target_names)
        n_j = len(names)
        arm_cols = tuple(("shoulder" in n or "elbow" in n for n in names))
        if act.kp_scale.shape[1] != n_j:
            act.kp_scale = act.kp_scale.expand(-1, n_j).clone()
            act.default_kp_scale = act.default_kp_scale.expand(-1, n_j).clone()
        s = _recipe._st(env)
        if "kp_base" not in s:
            base_kp = float(act._base_kp)
            assert abs(base_kp - _recipe.cfg.strength.others) < 1e-06, base_kp
            s["kp_base"] = torch.tensor(
                [
                    12.4 / base_kp
                    if n in tuple((n for n in ACTION_NAMES if any((k in n for k in ("hip", "knee", "ankle")))))
                    else 10.2 / base_kp
                    if arm
                    else 1.0
                    for n, arm in zip(names, arm_cols, strict=True)
                ],
                device=env.device,
            )
            s["kp_arm_cols"] = torch.tensor(arm_cols, device=env.device)
            s["kp_leg_cols"] = torch.tensor(
                [
                    n in tuple((n for n in ACTION_NAMES if any((k in n for k in ("hip", "knee", "ankle")))))
                    for n in names
                ],
                device=env.device,
            )
            s["kp_roll_cols"] = torch.tensor(
                [
                    n in tuple((n for n in ACTION_NAMES if any((k in n for k in ("hip", "knee", "ankle")))))
                    and n.endswith("_roll")
                    for n in names
                ],
                device=env.device,
            )
            act.kp_scale[:] = s["kp_base"]
            act.default_kp_scale[:] = s["kp_base"]
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        n = len(env_ids)
        f = torch.ones(n, n_j, device=env.device)
        if s["scale"]["strength"] > 0.0:
            from .curriculum import scale

            low, high = _recipe.cfg.strength.leg_dr
            if _recipe.cfg.from_scratch:
                high = 1.15 + (high - 1.15) * scale(env, "C")
            leg = _recipe._uniform(low, high, (n, n_j), env.device)
            roll = _recipe._uniform(*_recipe.cfg.strength.roll_dr, (n, n_j), env.device)
            f = torch.where(s["kp_roll_cols"], roll, torch.where(s["kp_leg_cols"], leg, f))
            f[torch.rand(n, device=env.device) < _recipe.cfg.strength.nominal_p] = 1.0
        arm = _recipe._uniform(0.75, 1.3, (n, n_j), env.device)
        f = torch.where(s["kp_arm_cols"], arm, f)
        act.kp_scale[env_ids] = (s["kp_base"] * f).to(act.kp_scale.dtype)

    def _gap_cfg_cls(_recipe):
        """mjlab actuator on the hidden gap joints: tau = -k * dz(q) - c * qd * [outside the dead zone]."""
        if _recipe.gap_cfg_class is not None:
            return _recipe.gap_cfg_class
        from dataclasses import dataclass
        import torch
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
                            armature=_recipe.cfg.gap.arm,
                            frictionloss=_recipe.cfg.gap.fric,
                            viscous_damping=_recipe.cfg.gap.damp,
                        )
                    )

            def initialize(self, mj_model, model, data, device):
                super().initialize(mj_model, model, data, device)
                n, m = (data.nworld, len(self._target_names))
                self.half = torch.zeros(n, m, device=device)
                self.k = torch.full((n, m), _recipe.cfg.gap.k_start, device=device)
                _recipe.gap_actuator = self

            def compute(self, cmd):
                th = cmd.pos
                dz = torch.where(
                    th > self.half, th - self.half, torch.where(th < -self.half, th + self.half, torch.zeros_like(th))
                )
                return -self.k * dz - _recipe.cfg.gap.c * cmd.vel * (dz != 0).float()

        @dataclass(kw_only=True)
        class GapActuatorCfg(ActuatorCfg):
            def build(self, entity, target_ids, target_names):
                return GapActuator(self, entity, target_ids, target_names)

        _recipe.gap_cfg_class = GapActuatorCfg
        return GapActuatorCfg

    def _add_gap_joints(_recipe, spec):
        import mujoco

        for side, name in zip(("right", "left"), _recipe.cfg.gap.names, strict=True):
            body = spec.body(f"{side}_ankle_pitch")
            ref = spec.joint(f"{side}_ankle_pitch")
            j = body.add_joint()
            j.name = name
            j.type = mujoco.mjtJoint.mjJNT_HINGE
            j.axis = list(ref.axis)
            j.pos = list(ref.pos)
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            r = math.degrees(_recipe.cfg.gap.stop_rad) if spec.compiler.degree else _recipe.cfg.gap.stop_rad
            j.range = [-r, r]
        return spec

    def gap_reset(_recipe, env, env_ids):
        """reset event: per env and side, total gap U(0, GMAX) and k log-uniform [KLO, KHI], both ramped in."""
        import torch

        a = _recipe.gap_actuator
        if a is None:
            return
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        if _recipe.cfg.from_scratch:
            s = curriculum.scale(env, "B")
        else:
            s = _recipe._gait_ramp(env, "gap") if "gap" in env.__dict__.get("_gait_ramp0", {}) else 0.0
        shape = (len(env_ids), a.half.shape[1])
        a.half[env_ids] = torch.rand(shape, device=env.device) * math.radians(_recipe.cfg.gap.max_deg) * s / 2.0
        lk = math.log(_recipe.cfg.gap.k_lo) + (
            math.log(_recipe.cfg.gap.k_hi) - math.log(_recipe.cfg.gap.k_lo)
        ) * torch.rand(shape, device=env.device)
        a.k[env_ids] = torch.exp(math.log(_recipe.cfg.gap.k_start) + s * (lk - math.log(_recipe.cfg.gap.k_start)))

    def gap_log(_recipe, env):
        """weight ~0: logs the gap size / stiffness / hidden angle."""
        import torch

        a = _recipe.gap_actuator
        log = env.extras.setdefault("log", {})
        _recipe._gait_ramp(env, "gap")
        if a is not None:
            r = env.scene["robot"]
            ids = getattr(env, "_gap_ids", None)
            if ids is None:
                ids = env._gap_ids = r.find_joints(list(_recipe.cfg.gap.names), preserve_order=True)[0]
            log["Metrics/gap_total_deg"] = torch.rad2deg(2 * a.half).mean()
            log["Metrics/gap_k"] = a.k.mean()
            log["Metrics/gap_ramp"] = torch.tensor(_recipe._gait_ramp(env, "gap"))
            log["Metrics/gap_abs_deg"] = torch.rad2deg(r.data.joint_pos[:, ids].abs()).mean()
        return torch.zeros(env.num_envs, device=env.device)

    def _exclude_gap(_recipe, cfg):
        """Keep the gap joints out of every joint selector (servo actuator, actions, observations, rewards, events, ...)."""
        import re
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        NEG = "(?!gap_)"
        probe = _recipe.cfg.gap.names[0]
        changed = []

        def fix(pats):
            if pats is None:
                return None
            if isinstance(pats, str):
                pats = (pats,)
            return tuple((NEG + p if isinstance(p, str) and re.fullmatch(p, probe) else p for p in pats))

        def fix_entity(where, e):
            if not isinstance(e, SceneEntityCfg) or e.name != "robot":
                return
            old = e.joint_names
            e.joint_names = (NEG + ".*",) if old is None else fix(old)
            if e.joint_names != (tuple(old) if isinstance(old, (list, tuple)) else old):
                changed.append(where)

        import dataclasses
        import inspect

        def default_entity(func):
            try:
                sig = inspect.signature(func.__call__ if inspect.isclass(func) else func)
            except (TypeError, ValueError):
                return None
            p = sig.parameters.get("asset_cfg")
            d = None if p is None else p.default
            return d if isinstance(d, SceneEntityCfg) and d.name == "robot" else None

        def walk_term(where, t):
            params = getattr(t, "params", None)
            if params is None:
                return
            for k, v in params.items():
                if isinstance(v, SceneEntityCfg):
                    fix_entity(f"{where}.{k}", v)
            if "asset_cfg" not in params:
                d = default_entity(getattr(t, "func", None))
                if d is not None:
                    e = dataclasses.replace(d)
                    params["asset_cfg"] = e
                    fix_entity(f"{where}.asset_cfg(default)", e)

        for g, grp in cfg.observations.items():
            for n, t in grp.terms.items():
                walk_term(f"obs.{g}.{n}", t)
        for sec in ("rewards", "events", "terminations", "curriculum"):
            for n, t in (getattr(cfg, sec, None) or {}).items():
                walk_term(f"{sec}.{n}", t)
        for n, a in cfg.actions.items():
            for attr in ("actuator_names", "joint_names"):
                if getattr(a, attr, None) is not None:
                    new = fix(getattr(a, attr))
                    if new != tuple(getattr(a, attr)):
                        setattr(a, attr, new)
                        changed.append(f"actions.{n}.{attr}")
        art = cfg.scene.entities["robot"].articulation
        for i, act in enumerate(art.actuators):
            new = fix(act.target_names_expr)
            if new != tuple(act.target_names_expr):
                act.target_names_expr = new
                changed.append(f"actuator[{i}]")
        return changed

    def _install_gap(_recipe, cfg):
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.reward_manager import RewardTermCfg

        changed = _recipe._exclude_gap(cfg)
        ent = cfg.scene.entities["robot"]
        if not getattr(ent.spec_fn, "gap_added", False):
            base_fn = ent.spec_fn
            fn = lambda: _recipe._add_gap_joints(base_fn())
            fn.gap_added = True
            for k in ("hls1910_mass", "hls1910_xml"):
                if hasattr(base_fn, k):
                    setattr(fn, k, getattr(base_fn, k))
            ent.spec_fn = fn
        art = ent.articulation
        if not any((type(a).__name__ == "GapActuatorCfg" for a in art.actuators)):
            art.actuators = tuple(art.actuators) + (
                _recipe._gap_cfg_cls()(target_names_expr=tuple(_recipe.cfg.gap.names)),
            )
        cfg.events["gap_reset"] = EventTermCfg(mode="reset", func=_recipe.gap_reset, params={})
        cfg.rewards["gap_log"] = RewardTermCfg(func=_recipe.gap_log, weight=1e-09, params={})

    def torsion_reset(_recipe, env, env_ids):
        """per-episode, per-foot torsional friction U(LO, HI) x ramp on the soles (condim 4); terrain torsion 0 so the
        MuJoCo max-mix uses the sole value."""
        import torch

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        soles, terrain, _ = _recipe.contact_geom_ids(env)
        lo, hi = _recipe.cfg.contact.torsion
        w = _recipe.contact_ramp(env, start=False) if not _recipe.cfg.from_scratch else curriculum.scale(env, "C")
        f = env.sim.model.geom_friction
        for g in terrain:
            f[env_ids, g, 1] = 0.0
        for g in soles:
            f[env_ids, g, 1] = (lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)) * w
        log = env.extras.setdefault("log", {})
        log["Metrics/torsion_mean"] = f[:, soles, 1].mean()

    def _qd_noisy(_recipe, base):

        def joint_vel_noisy(env, **kw):
            import torch

            out = base(env, **kw)
            if _recipe.cfg.from_scratch and curriculum.elapsed(env, "D") < 0:
                return out
            if _recipe.observation_state["step0"] is None:
                _recipe.observation_state["step0"] = env.common_step_counter
            a, n_it = _recipe.cfg.observations.qd_noise
            ramp = (
                curriculum.scale(env, "D", n_it)
                if _recipe.cfg.from_scratch
                else min(1.0, (env.common_step_counter - _recipe.observation_state["step0"]) / 24.0 / max(n_it, 1.0))
            )
            log = env.extras.setdefault("log", {})
            log["Metrics/qd_noise"] = torch.tensor(a * ramp, device=out.device)
            return out + (torch.rand_like(out) * 2.0 - 1.0) * (a * ramp)

        return joint_vel_noisy

    def reset_measured_latency(_recipe, env, env_ids):
        import torch
        from .latency import MeasuredLatencyBuffer

        actuator = servo_actuator(env)
        buffer = actuator._delay_buffer
        if not isinstance(buffer, MeasuredLatencyBuffer):
            buffer = MeasuredLatencyBuffer(
                _recipe.board_us,
                env.cfg.decimation,
                physics_dt_ms=env.cfg.sim.mujoco.timestep * 1000,
                ring_size=_recipe.cfg.lat_ring,
                max_lag=_recipe.cfg.lat_max_lag,
                batch_size=env.num_envs,
                device=env.device,
            )
            actuator._delay_buffer = buffer
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        buffer.randomize_start(env_ids)
        if buffer.mean_ms_count:
            env.extras.setdefault("log", {})["Metrics/latency_mean_ms"] = buffer.mean_ms_sum / buffer.mean_ms_count
            buffer.mean_ms_sum = 0.0
            buffer.mean_ms_count = 0


def configure_mass_randomization(cfg):
    """Randomize mass and trunk center of mass around the calibrated model."""
    import math
    from mjlab.envs.mdp import dr
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    if "base_com" in cfg.events:
        lo, hi = (0.92, 1.08)
        com = cfg.events.pop("base_com")
        cfg.events["body_mass"] = EventTermCfg(
            mode="startup",
            func=dr.pseudo_inertia,
            params={
                "alpha_range": (math.log(lo) / 2, math.log(hi) / 2),
                "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
            },
        )
        com.params["ranges"] = {axis: (-0.01, 0.01) for axis in range(3)}
        cfg.events["base_com"] = com
    return cfg
