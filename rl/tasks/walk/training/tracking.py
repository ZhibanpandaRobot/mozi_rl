"""Final walk tracking components; state belongs to one recipe instance."""


class TrackingTerms:
    def heading_hold(_recipe, env, std2, command_name="twist"):
        """exp(-heading_err^2 / std2) on heading-hold envs (0 elsewhere); logs the mean |error| of those envs."""
        import torch

        cmd = env.command_manager.get_term(command_name)
        err = cmd.hold_error()
        on = (cmd.hold & ~cmd.hold_init).float()
        log = env.extras.setdefault("log", {})
        log["Metrics/heading_hold_frac"] = on.mean()
        log["Metrics/heading_err_deg"] = torch.rad2deg((err.abs() * on).sum() / on.sum().clamp(min=1.0))
        return torch.exp(-err.square() / std2) * on

    def stance_foot_tilt(_recipe, env, sensor_name="feet_ground_contact"):
        """sum over feet in ground contact of |gravity_xy| in the sole-site frame (= sin^2 of the sole tilt).
        Sole sites right_foot / left_foot, same order as the contact sensor (foot, foot_2)."""
        import torch
        from mjlab.utils.lab_api.math import quat_apply_inverse

        s = _recipe._st(env)
        r = env.scene["robot"]
        if "tilt_sites" not in s:
            ids, names = r.find_sites(("right_foot", "left_foot"), preserve_order=True)
            assert list(names) == ["right_foot", "left_foot"], names
            s["tilt_sites"] = ids
        q = r.data.site_quat_w[:, s["tilt_sites"]]
        g = torch.zeros(q.shape[:-1] + (3,), device=q.device)
        g[..., 2] = -1.0
        gl = quat_apply_inverse(q, g)
        contact = (env.scene[sensor_name].data.found > 0).float()
        tilt2 = gl[..., :2].square().sum(-1)
        n = contact.sum().clamp(min=1.0)
        env.extras.setdefault("log", {})["Metrics/stance_tilt_deg"] = torch.rad2deg(
            torch.asin(((tilt2 * contact).sum() / n).sqrt().clamp(max=1.0))
        )
        return (tilt2 * contact).sum(-1)

    def _make_VelocityEMA(_recipe):

        class _VelEMA:
            """(2) gait-averaged body velocity: EMA (tau K['ema_tau_s']) of the root xy velocity and yaw rate, updated once
            per policy step, re-seeded with the current value on the first step of an episode."""

            def __init__(self, env):
                import torch

                self.v = torch.zeros(env.num_envs, 3, device=env.device)
                self.step = -1
                self.a = env.step_dt / _recipe.cfg.tracking.ema_tau_s

            def get(self, env):
                import torch

                if env.common_step_counter != self.step:
                    r = env.scene["robot"].data
                    now = torch.cat((r.root_link_lin_vel_b[:, :2], r.root_link_ang_vel_b[:, 2:3]), 1)
                    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
                    self.v = torch.where(fresh, now, self.v + self.a * (now - self.v))
                    self.step = env.common_step_counter
                return self.v

        return _VelEMA

    def _ema(_recipe, env):
        e = getattr(env, "_vel_ema", None)
        if e is None:
            e = env._vel_ema = _recipe.VelocityEMA(env)
        return e.get(env)

    def track_lin_l1_ema(_recipe, env, command_name="twist"):
        import torch

        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        return torch.norm(cmd[:, :2] - v[:, :2], dim=-1)

    def _hip_yaw_reversal_relaxed(_recipe, base_cls):

        class term(base_cls):
            """(5) hip_yaw_reversal x clamp(1 - |yaw cmd| / relax, 0.2, 1): turning needs the hip yaw to swing."""

            def __call__(self, env):
                cmd = env.command_manager.get_command("twist")
                return super().__call__(env) * (
                    1.0 - cmd[:, 2].abs() / _recipe.cfg.tracking_penalties.hipyaw_relax
                ).clamp(0.2, 1.0)

        return term

    def _tol(_recipe, cmd):
        import torch

        a, b = _recipe.cfg.tracking.track_tol
        return a + b * torch.norm(cmd[:, :2], dim=-1)

    def track_lin_tol(_recipe, env, std=None, command_name="twist", asset_cfg=None):
        """exp(-|cmd_xy - v_ema_xy|^2 / s^2), s = A + B |cmd_xy| (std param of the official term ignored)."""
        import torch

        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        return torch.exp(-(cmd[:, :2] - v[:, :2]).square().sum(-1) / _recipe._tol(cmd).square())

    def track_lin_fine_tol(_recipe, env, std2=None, command_name="twist"):
        import torch

        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        return torch.exp(
            -(cmd[:, :2] - v[:, :2]).square().sum(-1)
            / (_recipe.cfg.tracking.fine_tol_scale * _recipe._tol(cmd)).square()
        )

    def _progress(_recipe, env, command_name="twist"):
        """clamp(v_ema . cmd / |cmd|^2, 0, 1) for linear commands, the same with the yaw rate for pure turns, 0 when standing."""
        import torch

        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        c2 = cmd[:, :2].square().sum(-1)
        lin = ((v[:, :2] * cmd[:, :2]).sum(-1) / c2.clamp(min=1e-06)).clamp(0.0, 1.0)
        yaw = (v[:, 2] * cmd[:, 2] / cmd[:, 2].square().clamp(min=1e-06)).clamp(0.0, 1.0)
        out = torch.where(c2 > 0.0001, lin, torch.where(cmd[:, 2].abs() > 0.01, yaw, torch.zeros_like(lin)))
        env.extras.setdefault("log", {})["Metrics/progress_mean"] = out.mean()
        return out

    def _progress_gated(_recipe, base):

        def gated(env, **kw):
            p = _recipe._progress(env)
            import torch

            cmd = env.command_manager.get_command("twist")
            moving = torch.norm(cmd[:, :2], dim=-1) + cmd[:, 2].abs() > 0.01
            p = torch.where(moving, _recipe.cfg.posture.gate_floor + (1.0 - _recipe.cfg.posture.gate_floor) * p, p)
            return base(env, **kw) * p

        gated.__name__ = getattr(base, "__name__", "gated") + "_progress"
        return gated

    def elapsed_iterations(_recipe, env):
        if _recipe.turn_state["step0"] is None:
            _recipe.turn_state["step0"] = env.common_step_counter
        _recipe.turn_state["it"] = (env.common_step_counter - _recipe.turn_state["step0"]) / 24.0
        return _recipe.turn_state["it"]

    def turn_ramp(_recipe, env):
        return min(1.0, _recipe.elapsed_iterations(env) / max(_recipe.cfg.turning.ramp_iters, 1))

    def track_yaw_tol(_recipe, env, std2=None, command_name="twist"):
        """exp(-(cmd_z - w_ema_z)^2 / s^2), s = A + B |cmd_z| (std2 of the fine term ignored).  Logs pure-turn ratios."""
        import torch

        a, b, _ = _recipe.cfg.turning.yaw_tol
        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        e = cmd[:, 2] - v[:, 2]
        log = env.extras.setdefault("log", {})
        log["Metrics/yaw_err_ema_abs"] = e.abs().mean()
        pure = (cmd[:, :2].norm(dim=-1) < 0.001) & (cmd[:, 2].abs() > 0.03)
        small = pure & (cmd[:, 2].abs() < 0.3)
        if small.any():
            log["Metrics/turn_small_ratio"] = (v[small, 2] / cmd[small, 2]).mean()
        if (pure & ~small).any():
            log["Metrics/turn_large_ratio"] = (v[pure & ~small, 2] / cmd[pure & ~small, 2]).mean()
        walk = cmd[:, :2].norm(dim=-1) > 0.1
        if walk.any():
            log["Metrics/walk_yaw_err_abs"] = e[walk].abs().mean()
        log["Metrics/std_floor"] = torch.tensor(_recipe.std_floor_now(), device=e.device)
        return torch.exp(-e.square() / (a + b * cmd[:, 2].abs()).square())

    def _yaw_kernel(_recipe, env, a, b, command_name="twist"):
        import torch

        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        return torch.exp(-(cmd[:, 2] - v[:, 2]).square() / (a + b * cmd[:, 2].abs()).square())

    def track_yaw_coarse_tol(_recipe, env, std=None, command_name="twist", asset_cfg=None):
        """N: yaw-only coarse kernel on the 0.5 s EMA, s = A + B |cmd_z| (std of the official term ignored)."""
        a, b, _ = _recipe.cfg.tracking_penalties.yaw_coarse
        return _recipe._yaw_kernel(env, a, b, command_name)

    def yaw_l1(_recipe, env, command_name="twist"):
        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        return (cmd[:, 2] - v[:, 2]).abs()

    def small_progress(_recipe, env, command_name="twist"):
        """N: clamp(v_ema . c / |c|^2, 0, 1) for small linear commands (0.01 < |c_xy| < LMAX) and small pure turns
        (|c_xy| < 1e-3, 0.02 < |w| < YMAX); 0 otherwise.  Overshoot is not rewarded (clamped at 1)."""
        import torch

        _, lmax, ymax = _recipe.cfg.tracking_penalties.small_progress
        cmd = env.command_manager.get_command(command_name)
        v = _recipe._ema(env)
        n = cmd[:, :2].norm(dim=-1)
        c2 = n.square().clamp(min=1e-06)
        p_lin = ((v[:, :2] * cmd[:, :2]).sum(-1) / c2).clamp(0.0, 1.0)
        p_yaw = (v[:, 2] * cmd[:, 2] / cmd[:, 2].square().clamp(min=1e-06)).clamp(0.0, 1.0)
        small_lin = (n > 0.01) & (n < lmax)
        small_turn = (n < 0.001) & (cmd[:, 2].abs() > 0.02) & (cmd[:, 2].abs() < ymax)
        log = env.extras.setdefault("log", {})
        if small_lin.any():
            log["Metrics/small_lin_progress"] = p_lin[small_lin].mean()
        if small_turn.any():
            log["Metrics/small_turn_progress"] = p_yaw[small_turn].mean()
        return torch.where(small_lin, p_lin, torch.where(small_turn, p_yaw, torch.zeros_like(p_lin)))
