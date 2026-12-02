"""Final walk posture components; state belongs to one recipe instance."""

import math
from rl.tasks.walk.robot import ACTION_NAMES
from . import curriculum


class PostureTerms:
    def _trunk_gravity(_recipe, env):
        from mjlab.utils.lab_api.math import quat_apply_inverse

        r = env.scene["robot"]
        bid = getattr(env, "_walk_trunk", None)
        if bid is None:
            bid = env._walk_trunk = r.find_bodies(["trunk"], preserve_order=True)[0][0]
        g = quat_apply_inverse(r.data.body_link_quat_w[:, bid], r.data.gravity_vec_w)
        return g / g.norm(dim=-1, keepdim=True).clamp(min=1e-06)

    def _upright_ramped(_recipe, base_cls):

        class term(base_cls):
            """Upright reward with a neutral pitch target for backward commands."""

            def __call__(self, env, std, pitch=0.0, **kw):
                s = std
                env.extras.setdefault("log", {})["Metrics/upright_std"] = s
                out = super().__call__(env, s, pitch, **kw)
                import torch

                back = env.command_manager.get_command("twist")[:, 0] < -0.02
                out = torch.where(back, super().__call__(env, std, 0.0, **kw), out)
                return out

        return term

    def pitch_excess(_recipe, env):
        """(relu(|trunk pitch| - DEG) / 0.1 rad)^2, ramped in (negative pitch-excess weight)."""
        import torch

        pitch = torch.asin(_recipe._trunk_gravity(env)[:, 0].clamp(-1.0, 1.0))
        ex = (pitch.abs() - math.radians(_recipe.cfg.posture.pitch_excess[1])).clamp(min=0.0)
        env.extras.setdefault("log", {})["Metrics/pitch_deg_mean"] = torch.rad2deg(pitch).mean()
        env.extras.setdefault("log", {})["Metrics/pitch_excess_frac"] = (ex > 0).float().mean()
        return (ex / 0.1).square() * _recipe._gait_ramp(env, "pitch")

    def arm_home_penalty(_recipe, env):
        """sum over the 6 arm joints of ((q - HOME) / sigma)^2, with per-joint posture tolerances."""
        import torch

        st = getattr(env, "_armfix", None)
        r = env.scene["robot"]
        if st is None:
            ids = r.find_joints(
                list(tuple((n for n in ACTION_NAMES if "shoulder" in n or "elbow" in n))), preserve_order=True
            )[0]
            sig = [
                math.radians(next((v for k, v in _recipe.cfg.arms.sigma_deg.items() if k in n)))
                for n in tuple((n for n in ACTION_NAMES if "shoulder" in n or "elbow" in n))
            ]
            st = env._armfix = (torch.tensor(ids, device=env.device), torch.tensor(sig, device=env.device))
        ids, sig = st
        dev = r.data.joint_pos[:, ids] - r.data.default_joint_pos[:, ids]
        import torch

        dev = dev * torch.tensor(
            [
                0.0 if "shoulder_pitch" in n else 1.0
                for n in tuple((n for n in ACTION_NAMES if "shoulder" in n or "elbow" in n))
            ],
            device=env.device,
        )
        err = (dev / sig).square().sum(1)
        return err

    def _gait_ramp(_recipe, env, key):
        if _recipe.cfg.from_scratch:
            return curriculum.scale(env, "B")
        st = env.__dict__.setdefault("_gait_ramp0", {})
        if key not in st:
            st[key] = env.common_step_counter
        return min(1.0, (env.common_step_counter - st[key]) / (_recipe.cfg.gait.ramp_iters * 24.0))

    def knee_stance(_recipe, env, sensor_name="feet_ground_contact"):
        """sum over feet in contact of relu(knee - 15 deg)^2 (rad^2), ramped in."""
        st = getattr(env, "_gait_knee_ids", None)
        if st is None:
            sides = _recipe._contact_sides(env)
            st = env._gait_knee_ids = env.scene["robot"].find_joints(
                [f"{sd}_knee" for sd in sides], preserve_order=True
            )[0]
        found = env.scene[sensor_name].data.found > 0
        q = env.scene["robot"].data.joint_pos[:, st]
        ex = (q - math.radians(_recipe.cfg.gait.knee_stance_max_deg)).clamp(min=0.0)
        return (found.float() * ex.square()).sum(1) * _recipe._gait_ramp(env, "knee")

    def arm_swing(_recipe, env):
        """sum over arms of ((q_sh_pitch - HOME - g (q_hip_pitch_contra - EMA)) / sigma)^2, ramped in."""
        import torch

        r = env.scene["robot"]
        st = getattr(env, "_gait_arm", None)
        if st is None:
            sh = r.find_joints(["right_shoulder_pitch", "left_shoulder_pitch"], preserve_order=True)[0]
            hip = r.find_joints(["left_hip_pitch", "right_hip_pitch"], preserve_order=True)[0]
            st = env._gait_arm = dict(sh=sh, hip=hip, ema=None, step=-1)
        hq = r.data.joint_pos[:, st["hip"]]
        if st["ema"] is None:
            st["ema"] = hq.clone()
        if st["step"] != env.common_step_counter:
            a = env.step_dt / _recipe.cfg.gait.arm_ema_s
            fresh = (env.episode_length_buf <= 1).unsqueeze(1)
            st["ema"] = torch.where(fresh, hq, st["ema"] + a * (hq - st["ema"]))
            st["step"] = env.common_step_counter
        target = r.data.default_joint_pos[:, st["sh"]] + _recipe.cfg.gait.arm_gain * (hq - st["ema"])
        err = ((r.data.joint_pos[:, st["sh"]] - target) / math.radians(_recipe.cfg.gait.arm_sigma_deg)).square().sum(1)
        return err * _recipe._gait_ramp(env, "arm")

    def arm_bound_excess(_recipe, env):
        """sum over the 6 arm joints of (raw - bounded action)^2 (raw sampled action, before the clamp)."""
        import torch

        term = env.action_manager.get_term("joint_pos")
        x = getattr(term, "_arm_excess", None)
        return torch.zeros(env.num_envs, device=env.device) if x is None else x

    def contact_clock(_recipe, env):
        """starts / logs the O ramp (weight 1e-9)."""
        import torch

        w = _recipe.contact_ramp(env)
        env.extras.setdefault("log", {})["Metrics/o_ramp"] = torch.tensor(w, device=env.device)
        return torch.zeros(env.num_envs, device=env.device)

    def stance_yaw(_recipe, env, sensor_name="feet_ground_contact", command_name="twist"):
        """sum over feet in contact of relu(|wrap(yaw - yaw_touchdown) - cmd_z (t - t_touchdown)| - TOL)^2, x ramp.
        Logs Metrics/stance_yaw_abs_deg (mean |net turn| of the feet in contact)."""
        import torch

        s = _recipe._st(env)
        r = env.scene["robot"]
        ids = _recipe.foot_body_ids(env)
        q = r.data.body_link_quat_w[:, ids]
        yaw = torch.atan2(
            2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2].square() + q[..., 3].square())
        )
        c = _recipe.contact_mask(env, sensor_name)
        t = env.episode_length_buf.float().unsqueeze(1) * env.step_dt
        if "sy_yaw0" not in s:
            s["sy_yaw0"] = yaw.clone()
            s["sy_t0"] = t.expand_as(yaw).clone()
            s["sy_prev"] = torch.zeros_like(c)
        new = c & ~s["sy_prev"] | (env.episode_length_buf <= 1).unsqueeze(1)
        s["sy_yaw0"] = torch.where(new, yaw, s["sy_yaw0"])
        s["sy_t0"] = torch.where(new, t.expand_as(yaw), s["sy_t0"])
        s["sy_prev"] = c.clone()
        cmd = env.command_manager.get_command(command_name)[:, 2:3]
        turn = torch.remainder(yaw - s["sy_yaw0"] + math.pi, 2 * math.pi) - math.pi - cmd * (t - s["sy_t0"])
        cf = c.float()
        _, tol = _recipe.cfg.contact.stance_yaw
        env.extras.setdefault("log", {})["Metrics/stance_yaw_abs_deg"] = torch.rad2deg(
            (turn.abs() * cf).sum() / cf.sum().clamp(min=1.0)
        )
        return ((turn.abs() - tol).clamp(min=0.0).square() * cf).sum(-1) * _recipe.contact_ramp(env)

    def sole_flat(_recipe, env, sensor_name="feet_ground_contact"):
        """sum over feet in contact of (sin^2 roll + K sin^2 pitch) of the sole site, x ramp (replaces stance_foot_roll)."""
        import torch
        from mjlab.utils.lab_api.math import quat_apply_inverse

        s = _recipe._st(env)
        r = env.scene["robot"]
        if "flat_sites" not in s:
            ids, names = r.find_sites(("right_foot", "left_foot"), preserve_order=True)
            assert list(names) == ["right_foot", "left_foot"], names
            s["flat_sites"] = ids
        q = r.data.site_quat_w[:, s["flat_sites"]]
        g = torch.zeros(q.shape[:-1] + (3,), device=q.device)
        g[..., 2] = -1.0
        gl = quat_apply_inverse(q, g)
        c = _recipe.contact_mask(env, sensor_name).float()
        k = _recipe.cfg.contact.sole_flat[1]
        roll2, pitch2 = (gl[..., 1].square(), gl[..., 0].square())
        n = c.sum().clamp(min=1.0)
        log = env.extras.setdefault("log", {})
        log["Metrics/stance_roll_deg"] = torch.rad2deg(torch.asin(((roll2 * c).sum() / n).sqrt().clamp(max=1.0)))
        log["Metrics/stance_pitch_deg"] = torch.rad2deg(torch.asin(((pitch2 * c).sum() / n).sqrt().clamp(max=1.0)))
        return ((roll2 + k * pitch2) * c).sum(-1) * _recipe.contact_ramp(env)
