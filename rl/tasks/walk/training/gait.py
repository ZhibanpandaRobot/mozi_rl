"""Final walk gait components; state belongs to one recipe instance."""

import math
from . import curriculum, official


class GaitTerms:
    def _heights_in(_recipe, env, sides, height_sensor_name="foot_height_scan"):
        """foot_height_scan heights reordered to the given foot sides (['right', 'left'] ...)."""
        height_sides = [s.split("_")[0] for s in official.FOOT_SITES]
        return env.scene[height_sensor_name].data.heights[:, [height_sides.index(sd) for sd in sides]]

    def _lift_h(_recipe, env, sides, height_sensor_name="foot_height_scan"):
        return _recipe._heights_in(env, sides, height_sensor_name)

    def _contact_sides(_recipe, env):
        _, bodies = env.scene["robot"].find_bodies("^(foot|foot_2)$")
        return ["right" if b == "foot" else "left" for b in bodies]

    def _make_BaseSwingHeight(_recipe):

        class BaseSwingHeight:
            """mjlab feet_swing_height (peak height of each swing, penalized at landing: (peak / target - 1)^2) with the heights
            taken from the SAME foot as the contact (reordered by name).  Logs Metrics/peak_height_mean (now the swing foot)."""

            def __init__(self, cfg, env):
                import torch

                self.peak_heights = torch.zeros((env.num_envs, 2), device=env.device)
                self.step_dt = env.step_dt
                self.sides = None

            def __call__(self, env, sensor_name, height_sensor_name, target_height, command_name, command_threshold):
                import torch

                if self.sides is None:
                    self.sides = _recipe._contact_sides(env)
                cs = env.scene[sensor_name]
                h = _recipe._lift_h(env, self.sides, height_sensor_name)
                in_air = cs.data.found == 0
                self.peak_heights = torch.where(in_air, torch.maximum(self.peak_heights, h), self.peak_heights)
                first = cs.compute_first_contact(dt=self.step_dt)
                cmd = env.command_manager.get_command(command_name)
                active = (torch.norm(cmd[:, :2], dim=1) + cmd[:, 2].abs() > command_threshold).float()
                cost = torch.sum(torch.square(self.peak_heights / target_height - 1.0) * first.float(), dim=1) * active
                n = first.float().sum()
                env.extras.setdefault("log", {})["Metrics/peak_height_mean"] = (
                    self.peak_heights * first.float()
                ).sum() / n.clamp(min=1.0)
                self.peak_heights = torch.where(first, torch.zeros_like(self.peak_heights), self.peak_heights)
                return cost

            def reset(self, env_ids=None):
                if env_ids is None:
                    env_ids = slice(None)
                self.peak_heights[env_ids] = 0.0

        return BaseSwingHeight

    def swing_clearance_base(
        _recipe,
        env,
        sensor_name="feet_ground_contact",
        height_sensor_name="foot_height_scan",
        cap=0.02,
        command_name="twist",
        command_threshold=0.01,
    ):
        """sum over feet in the air while the other foot is in contact of min(h / cap, 1); moving commands only.
        ORDER: the contact sensor lists the feet in body order (foot = right, foot_2 = left) but the height sensor in
        official.FOOT_SITES order (left_foot, right_foot) -- checked 2026-11-19 by lifting one foot (mjlab's own
        foot_swing_height / foot_clearance pair them index by index, i.e. with the wrong foot).  Reorder by name here."""
        import torch

        if _recipe.height_permutation is None:
            r = env.scene["robot"]
            _, bodies = r.find_bodies("^(foot|foot_2)$")
            contact_sides = ["right" if b == "foot" else "left" for b in bodies]
            height_sides = [s.split("_")[0] for s in official.FOOT_SITES]
            _recipe.height_permutation = [height_sides.index(sd) for sd in contact_sides]
        found = env.scene[sensor_name].data.found > 0
        h = env.scene[height_sensor_name].data.heights[:, _recipe.height_permutation]
        assert found.shape == h.shape == (env.num_envs, 2), (found.shape, h.shape)
        swing = ~found & found.flip(1)
        cmd = env.command_manager.get_command(command_name)
        active = (torch.norm(cmd[:, :2], dim=1) + cmd[:, 2].abs() > command_threshold).float()
        r = ((h / cap).clamp(0.0, 1.0) * swing.float()).sum(1) * active
        n = swing.float().sum().clamp(min=1.0)
        env.extras.setdefault("log", {})["Metrics/swing_height_mm"] = (h * swing.float()).sum() / n * 1000.0
        return r

    def stand_still(_recipe, env, sensor_name="feet_ground_contact", command_name="twist"):
        """[strict zero command] * (feet in contact / 2) * exp(-mean(leg qd^2) / sigma^2): graded so a marching start still has a gradient."""
        import torch

        cmd = env.command_manager.get_command(command_name)
        zero = torch.norm(cmd[:, :2], dim=-1) + cmd[:, 2].abs() < 0.01
        both = (env.scene[sensor_name].data.found > 0).float().mean(-1)
        r = env.scene["robot"]
        ids = getattr(env, "_k_leg_ids", None)
        if ids is None:
            ids = env._k_leg_ids = r.find_joints(
                [n for n in r.joint_names if any((k in n for k in ("hip", "knee", "ankle")))], preserve_order=True
            )[0]
        qd2 = r.data.joint_vel[:, ids].square().mean(-1)
        out = zero.float() * both * torch.exp(-qd2 / _recipe.cfg.tracking.stand_qd_sigma**2)
        env.extras.setdefault("log", {})["Metrics/stand_still_on_zero"] = (
            out[zero].mean() if bool(zero.any()) else out.sum() * 0.0
        )
        return out

    def foot_spin_rel(_recipe, env, sensor_name="feet_ground_contact"):
        """N: ramp * sum over feet in contact of (w_z(foot) - cmd_z)^2: straight walking -> no spin, turning -> the foot may
        turn with the body."""
        import torch

        s = _recipe._st(env)
        if "spin_ids" not in s:
            r = env.scene["robot"]
            ids, names = r.find_bodies("^(foot|foot_2)$")
            assert list(names) == ["foot", "foot_2"], names
            s["spin_ids"] = ids
        w = env.scene["robot"].data.body_link_ang_vel_w[:, s["spin_ids"], 2]
        cmd = env.command_manager.get_command("twist")
        found = env.scene[sensor_name].data.found
        if found.dim() == 3:
            found = found.any(-1)
        contact = (found > 0).float()
        e2 = (w - cmd[:, 2:3]).square()
        n = contact.sum().clamp(min=1.0)
        env.extras.setdefault("log", {})["Metrics/foot_spin_rel_rms_deg"] = torch.rad2deg(
            ((e2 * contact).sum() / n).sqrt()
        )
        return (e2 * contact).sum(-1) * _recipe.turn_ramp(env)

    def contact_ramp(_recipe, env, start=True):
        if _recipe.contact_state["step0"] is None:
            if not start:
                return 0.0
            _recipe.contact_state["step0"] = env.common_step_counter
        it = (env.common_step_counter - _recipe.contact_state["step0"]) / 24.0
        return 1.0

    def contact_mask(_recipe, env, sensor_name="feet_ground_contact"):
        found = env.scene[sensor_name].data.found
        if found.dim() == 3:
            found = found.any(-1)
        return found > 0

    def foot_body_ids(_recipe, env):
        s = _recipe._st(env)
        if "o_feet" not in s:
            r = env.scene["robot"]
            ids, names = r.find_bodies("^(foot|foot_2)$")
            assert list(names) == ["foot", "foot_2"], names
            s["o_feet"] = ids
        return s["o_feet"]

    def contact_geom_ids(_recipe, env):
        s = _recipe._st(env)
        if "o_geoms" not in s:
            import mujoco

            m = env.sim.mj_model
            names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
            feet = _recipe.foot_body_ids(env)
            r = env.scene["robot"]
            fb = [int(b) for b in r.indexing.body_ids[feet].tolist()] if hasattr(r.indexing, "body_ids") else []
            soles = [
                next(
                    (
                        g
                        for g, n in enumerate(names)
                        if n.endswith(f"{side}_foot_collision_1") or n.endswith(f"{side}_sole_collision")
                    )
                )
                for side in ("right", "left")
            ]
            terrain = [
                g
                for g in range(m.ngeom)
                if not names[g].startswith("robot/") and (m.geom_contype[g] or m.geom_conaffinity[g])
            ]
            assert terrain, "no terrain geom found"
            s["o_geoms"] = (soles, terrain, names)
        return s["o_geoms"]

    def foot_heading_error(_recipe, env):
        import torch

        s = _recipe._st(env)
        if s.get("fy_step") != env.common_step_counter:
            r = env.scene["robot"]
            ids = _recipe.foot_body_ids(env)
            yaw_of = lambda q: torch.atan2(
                2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2].square() + q[..., 3].square())
            )
            fy = yaw_of(r.data.body_link_quat_w[:, ids])
            by = yaw_of(r.data.root_link_quat_w)
            wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi
            diff = wrap(fy[:, 1] - fy[:, 0])
            mean = wrap(fy[:, 0] + 0.5 * diff - by)
            log = env.extras.setdefault("log", {})
            log["Metrics/feet_yaw_mean_deg"] = torch.rad2deg(mean.abs().mean())
            log["Metrics/feet_yaw_diff_deg"] = torch.rad2deg(diff.abs().mean())
            s["fy"] = (mean, diff)
            s["fy_step"] = env.common_step_counter
        return s["fy"]

    def stance_ramp(_recipe, env):
        if _recipe.cfg.from_scratch:
            return curriculum.scale(env, "D", _recipe.cfg.stance.ramp_iters)
        if _recipe.stance_state["step0"] is None:
            _recipe.stance_state["step0"] = env.common_step_counter
        return min(
            1.0, (env.common_step_counter - _recipe.stance_state["step0"]) / 24.0 / _recipe.cfg.stance.ramp_iters
        )

    def heading_angle(_recipe, q):
        import torch

        return torch.atan2(
            2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2].square() + q[..., 3].square())
        )

    def stance_width(_recipe, env, asset_cfg=None):
        """lateral foot-site distance in the heading frame outside [LO, HI] (m), off while stepping sideways."""
        import torch

        r = env.scene[asset_cfg.name]
        p = r.data.site_pos_w[:, asset_cfg.site_ids, :2]
        d = p[:, 0] - p[:, 1]
        yaw = _recipe.heading_angle(r.data.root_link_quat_w)
        lat = (-torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]).abs()
        _, lo, hi, vy = _recipe.cfg.stance.width
        ex = (lat - hi).clamp(min=0.0) + (lo - lat).clamp(min=0.0)
        cmd = env.command_manager.get_command("twist")
        gate = (cmd[:, 1].abs() < vy).float()
        walk = gate * (cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() > 0.01).float()
        log = env.extras.setdefault("log", {})
        if bool(walk.any()):
            k = walk > 0
            log["Metrics/width_walk_mm"] = 1000.0 * lat[k].mean()
            log["Metrics/width_out_frac"] = (ex[k] > 0).float().mean()
        return ex * gate * _recipe.stance_ramp(env)

    def toe_out(_recipe, env):
        """(left foot yaw - right foot yaw)^2 (toe-out / toe-in), relaxed while turning."""
        diff = _recipe.foot_heading_error(env)[1]
        yaw = env.command_manager.get_command("twist")[:, 2].abs()
        return diff.square() * (1.0 - yaw / 0.5).clamp(0.2, 1.0) * _recipe.stance_ramp(env)

    def air_time_window(_recipe, env, sensor_name, command_name="twist", command_threshold=0.01, **_ignored):
        """mjlab feet_air_time with a speed-dependent window (walk [MIN, MAX], above VRUN [RMIN, RMAX])."""
        import torch

        lo, hi, vrun, rlo, rhi = _recipe.cfg.stance.air
        data = env.scene[sensor_name].data
        t = data.current_air_time
        cmd = env.command_manager.get_command(command_name)
        run = (cmd[:, :2].norm(dim=-1) > vrun).unsqueeze(1)
        tmin = torch.where(run, torch.full_like(t[:, :1], rlo), torch.full_like(t[:, :1], lo))
        tmax = torch.where(run, torch.full_like(t[:, :1], rhi), torch.full_like(t[:, :1], hi))
        rew = ((t > tmin) & (t < tmax)).float().sum(1)
        moving = cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() > command_threshold
        log = env.extras.setdefault("log", {})
        in_air = t > 0
        log["Metrics/air_time_mean"] = (t * in_air).sum() / in_air.sum().clamp(min=1)
        if data.last_air_time is not None and bool(moving.any()):
            la = data.last_air_time[moving]
            ok = la > 0
            if bool(ok.any()):
                log["Metrics/swing_s"] = la[ok].mean()
        return rew * moving.float()

    def flight(_recipe, env, sensor_name, command_threshold=0.01):
        """both feet airborne while walking."""
        t = env.scene[sensor_name].data.current_air_time
        cmd = env.command_manager.get_command("twist")
        moving = (cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() > command_threshold).float()
        both = (t > 0).all(dim=1).float() * moving
        env.extras.setdefault("log", {})["Metrics/flight_frac"] = both.mean()
        return both

    def step_state(_recipe, env):
        """Per-policy-step state: settled time of the xy command and alternating touchdown intervals (NaN = no event)."""
        import torch

        s = env.__dict__.get("_walk_steps")
        if s is None:
            n, dev = (env.num_envs, env.device)
            s = env._walk_steps = dict(
                step=-1,
                cmd=torch.zeros(n, 3, device=dev),
                hold=torch.zeros(n, device=dev),
                td_t=torch.full((n, 2), -1000000000.0, device=dev),
                td_last=torch.full((n,), -1, dtype=torch.long, device=dev),
                ev_dt=torch.full((n, 2), float("nan"), device=dev),
            )
        if env.common_step_counter == s["step"]:
            return s
        s["step"] = env.common_step_counter
        cmd = env.command_manager.get_command("twist")
        tgt = env.command_manager.get_term("twist").vel_command_b
        fresh = env.episode_length_buf <= 1
        same = ((cmd[:, :2] - s["cmd"][:, :2]).abs().max(1).values < 0.0001) & (
            (cmd[:, :2] - tgt[:, :2]).abs().max(1).values < 0.001
        )
        s["hold"] = torch.where(same & ~fresh, s["hold"] + env.step_dt, torch.zeros_like(s["hold"]))
        s["cmd"] = cmd.clone()
        s["td_t"][fresh] = -1000000000.0
        s["td_last"][fresh] = -1
        sen = env.scene[_recipe.cfg.slow_gait.sensor]
        d = sen.data
        first = sen.compute_first_contact(env.step_dt) & (d.last_air_time > _recipe.cfg.slow_gait.debounce_s)
        t_now = env.episode_length_buf.float() * env.step_dt
        s["ev_dt"].fill_(float("nan"))
        for i in (0, 1):
            ev = first[:, i] & ~fresh
            td = t_now - d.current_contact_time[:, i]
            alt = ev & (s["td_last"] == 1 - i)
            s["ev_dt"][:, i] = torch.where(alt, td - s["td_t"][:, 1 - i], s["ev_dt"][:, i])
            s["td_t"][:, i] = torch.where(ev, td, s["td_t"][:, i])
            s["td_last"] = torch.where(ev, torch.full_like(s["td_last"], i), s["td_last"])
        return s

    def straight_forward(_recipe, s, lo, hi):
        c = s["cmd"]
        return (
            (c[:, 0] >= lo)
            & (c[:, 0] <= hi)
            & (c[:, 1].abs() < 0.001)
            & (c[:, 2].abs() < 0.2)
            & (s["hold"] >= _recipe.cfg.slow_gait.settle_s)
        )

    def lateral_ramp(_recipe, env):
        if _recipe.cfg.from_scratch:
            return curriculum.scale(env, "E", _recipe.cfg.lateral.ramp_iters)
        if _recipe.lateral_ramp_state["step0"] is None:
            _recipe.lateral_ramp_state["step0"] = env.common_step_counter
        return min(
            1.0,
            (env.common_step_counter - _recipe.lateral_ramp_state["step0"])
            / 24.0
            / max(_recipe.cfg.lateral.ramp_iters, 0.001),
        )

    def is_lateral_command(_recipe, env):
        """lateral-mode command (no settle requirement): used to relax the two-sided swing-height terms."""
        c = env.command_manager.get_command("twist")
        if _recipe.cfg.from_scratch and curriculum.elapsed(env, "E") < 0:
            return c[:, 1].abs() < 0
        return (
            (c[:, 1].abs() >= _recipe.cfg.lateral.vy_min)
            & (c[:, 0].abs() <= _recipe.cfg.lateral.vx_max)
            & (c[:, 2].abs() < _recipe.cfg.lateral.wz_max)
        )

    def lateral_state(_recipe, env):
        """Per-policy-step lateral state: swing peaks, debounced touchdowns, foot width, trailing-foot mask, lateral mask."""
        import torch

        s = env.__dict__.get("_walk_lateral")
        if s is None:
            n, dev = (env.num_envs, env.device)
            r = env.scene["robot"]
            sides = _recipe._contact_sides(env)
            sids = r.find_sites([f"{sd}_foot" for sd in sides], preserve_order=True)[0]
            s = env._walk_lateral = dict(
                step=-1,
                sides=sides,
                sids=sids,
                peak=torch.zeros(n, 2, device=dev),
                is_right=torch.tensor([sd == "right" for sd in sides], device=dev),
            )
        if env.common_step_counter == s["step"]:
            return s
        s["step"] = env.common_step_counter
        s6 = _recipe.step_state(env)
        sen = env.scene[_recipe.cfg.slow_gait.sensor]
        d = sen.data
        fresh = env.episode_length_buf <= 1
        h = _recipe._heights_in(env, s["sides"])
        s["peak"][fresh] = 0.0
        s["peak"] = torch.where(d.found == 0, torch.maximum(s["peak"], h), s["peak"])
        first = sen.compute_first_contact(env.step_dt)
        s["ev"] = first & (d.last_air_time > _recipe.cfg.slow_gait.debounce_s) & ~fresh.unsqueeze(1)
        s["ev_peak"] = s["peak"].clone()
        s["peak"] = torch.where(first, torch.zeros_like(s["peak"]), s["peak"])
        r = env.scene["robot"]
        p = r.data.site_pos_w[:, s["sids"], :2]
        dd = p[:, 0] - p[:, 1]
        yaw = _recipe.heading_angle(r.data.root_link_quat_w)
        s["width"] = (-torch.sin(yaw) * dd[:, 0] + torch.cos(yaw) * dd[:, 1]).abs()
        c = s6["cmd"]
        right_trails = (c[:, 1] > 0).unsqueeze(1)
        s["trail"] = torch.where(right_trails, s["is_right"].unsqueeze(0), ~s["is_right"].unsqueeze(0))
        s["lat"] = (
            (c[:, 1].abs() >= _recipe.cfg.lateral.vy_min)
            & (c[:, 0].abs() <= _recipe.cfg.lateral.vx_max)
            & (c[:, 2].abs() < _recipe.cfg.lateral.wz_max)
            & (s6["hold"] >= _recipe.cfg.lateral.settle_s)
        )
        return s

    def lat_lift(_recipe, env):
        import torch

        _, hmin, tx = _recipe.cfg.lateral.lift
        s = _recipe.lateral_state(env)
        lat = s["lat"].unsqueeze(1)
        ev = s["ev"] & lat
        x = ((hmin - s["ev_peak"]) / hmin).clamp(0.0, 1.0)
        wgt = torch.where(s["trail"], torch.full_like(x, tx), torch.ones_like(x))
        pen = (x.square() * wgt * ev.float()).sum(1)
        log = env.extras.setdefault("log", {})
        log["Metrics/lateral_frac"] = s["lat"].float().mean()
        log["Metrics/lift_ramp"] = torch.tensor(_recipe.lateral_ramp(env))
        te, le = (ev & s["trail"], ev & ~s["trail"])
        if bool(te.any()):
            log["Metrics/trail_lift_mm"] = 1000.0 * s["ev_peak"][te].mean()
            log["Metrics/trail_under_frac"] = (s["ev_peak"][te] < hmin).float().mean()
        if bool(le.any()):
            log["Metrics/lead_lift_mm"] = 1000.0 * s["ev_peak"][le].mean()
        k = s["lat"]
        if bool(k.any()):
            c = _recipe.step_state(env)["cmd"][:, 1]
            v = _recipe._ema(env)[:, 1]
            log["Metrics/lateral_ratio"] = (v[k] / c[k]).mean()
            e = _recipe.step_state(env)["ev_dt"][k]
            e = e[~torch.isnan(e)]
            if e.numel():
                log["Metrics/lateral_cadence"] = 1.0 / e.mean()
        return pen * _recipe.lateral_ramp(env) / env.step_dt

    def lat_close(_recipe, env):
        import torch

        _, dmax, scale, xmax = _recipe.cfg.lateral.close
        s = _recipe.lateral_state(env)
        ev = s["ev"] & s["lat"].unsqueeze(1)
        tev = (ev & s["trail"]).any(1)
        lev = (ev & ~s["trail"]).any(1)
        x = ((s["width"] - dmax) / scale).clamp(0.0, xmax)
        log = env.extras.setdefault("log", {})
        if bool(tev.any()):
            log["Metrics/close_mm"] = 1000.0 * s["width"][tev].mean()
        if bool(lev.any()):
            log["Metrics/open_mm"] = 1000.0 * s["width"][lev].mean()
        return torch.where(tev, x.square(), torch.zeros_like(x)) * _recipe.lateral_ramp(env) / env.step_dt

    def lat_drag(_recipe, env):
        _, tmax, vmax = _recipe.cfg.lateral.drag
        s = _recipe.lateral_state(env)
        d = env.scene[_recipe.cfg.slow_gait.sensor].data
        r = env.scene["robot"]
        contact = d.found > 0
        v = r.data.site_lin_vel_w[:, s["sids"], :2].norm(dim=-1)
        bad = (contact & (d.current_contact_time > tmax)).float() + (contact & (v > vmax)).float()
        pen = bad.sum(1) * s["lat"].float()
        k = s["lat"]
        if bool(k.any()):
            env.extras.setdefault("log", {})["Metrics/drag_frac"] = (bad[k] > 0).float().mean()
        return pen * _recipe.lateral_ramp(env)

    def lat_early(_recipe, env):
        import torch

        _, f0, kf, fmin, xmax, ramp_it = _recipe.cfg.lateral.early
        if _recipe.lateral_early_state["step0"] is None:
            _recipe.lateral_early_state["step0"] = env.common_step_counter
        ramp = min(1.0, (env.common_step_counter - _recipe.lateral_early_state["step0"]) / 24.0 / max(ramp_it, 0.001))
        s6 = _recipe.step_state(env)
        g = _recipe.lateral_state(env)["lat"]
        tmin = 1.0 / (f0 + kf * s6["cmd"][:, 1].abs()).clamp(min=fmin)
        pen = torch.zeros(env.num_envs, device=env.device)
        hit = n_ev = 0
        for i in (0, 1):
            dt = s6["ev_dt"][:, i]
            ok = g & ~torch.isnan(dt) & (dt > 0)
            x = ((tmin - torch.nan_to_num(dt, nan=1000000000.0)) / tmin).clamp(0.0, xmax)
            pen += torch.where(ok, x.square(), torch.zeros_like(x))
            hit += int((ok & (x > 0)).sum())
            n_ev += int(ok.sum())
        if n_ev:
            env.extras.setdefault("log", {})["Metrics/lateral_early_hit_frac"] = torch.tensor(hit / n_ev)
        return pen * ramp / env.step_dt

    def _make_SwingHeight(_recipe):

        class SwingHeight(_recipe.BaseSwingHeight):
            """BaseSwingHeight, but in lateral mode only a too-low peak is penalized (higher than 20 mm is free)."""

            def __call__(self, env, sensor_name, height_sensor_name, target_height, command_name, command_threshold):
                import torch

                if self.sides is None:
                    self.sides = _recipe._contact_sides(env)
                cs = env.scene[sensor_name]
                h = _recipe._lift_h(env, self.sides, height_sensor_name)
                self.peak_heights = torch.where(
                    cs.data.found == 0, torch.maximum(self.peak_heights, h), self.peak_heights
                )
                first = cs.compute_first_contact(dt=self.step_dt)
                cmd = env.command_manager.get_command(command_name)
                active = (torch.norm(cmd[:, :2], dim=1) + cmd[:, 2].abs() > command_threshold).float()
                ratio = self.peak_heights / target_height
                cost_each = torch.where(
                    _recipe.is_lateral_command(env).unsqueeze(1),
                    (1.0 - ratio).clamp(min=0.0).square(),
                    (ratio - 1.0).square(),
                )
                cost = torch.sum(cost_each * first.float(), dim=1) * active
                n = first.float().sum()
                env.extras.setdefault("log", {})["Metrics/peak_height_mean"] = (
                    self.peak_heights * first.float()
                ).sum() / n.clamp(min=1.0)
                self.peak_heights = torch.where(first, torch.zeros_like(self.peak_heights), self.peak_heights)
                return cost

        return SwingHeight

    def clearance(
        _recipe, env, target_height, height_sensor_name, command_name=None, command_threshold=0.01, asset_cfg=None
    ):
        """feet_clearance_fixed, one-sided ((target - h)+ instead of |h - target|) in lateral mode."""
        import torch

        r = env.scene[asset_cfg.name]
        ids = asset_cfg.site_ids
        sides = [r.site_names[i].split("_")[0] for i in (ids.tolist() if hasattr(ids, "tolist") else list(ids))]
        h = _recipe._lift_h(env, sides, height_sensor_name)
        v = torch.norm(r.data.site_lin_vel_w[:, ids, :2], dim=-1)
        err = torch.where(
            _recipe.is_lateral_command(env).unsqueeze(1),
            (target_height - h).clamp(min=0.0),
            torch.abs(h - target_height),
        )
        cost = torch.sum(err * v, dim=1)
        if command_name is not None:
            cmd = env.command_manager.get_command(command_name)
            cost = cost * (torch.norm(cmd[:, :2], dim=1) + cmd[:, 2].abs() > command_threshold).float()
        return cost

    def swing_clearance(_recipe, env, **kw):
        """foot_swing_clearance with cap HMIN (instead of 20 mm) in lateral mode."""
        import torch

        kw.pop("cap", None)
        a = _recipe.swing_clearance_base(env, cap=_recipe.cfg.lateral.lift[1], **kw)
        b = _recipe.swing_clearance_base(env, **kw)
        return torch.where(_recipe.is_lateral_command(env), a, b)
