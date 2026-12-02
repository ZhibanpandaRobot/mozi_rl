"""Final walk assembly components; state belongs to one recipe instance."""

import math
from . import curriculum, official


class AssemblyTerms:
    def configure_base(_recipe, cfg):
        from dataclasses import replace
        from mjlab.managers.curriculum_manager import CurriculumTermCfg
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from . import regularization
        from rl.tasks.walk.training import foot_contact

        for name in ("hip_yaw_deviation", "hip_yaw_action_rate", *_recipe.cfg.extra, "soft_limit_excess"):
            if name in cfg.rewards:
                raise ValueError(f"{name} already configured; walk reward was already configured")
        regularization.hip_yaw_penalty(cfg)
        cfg.rewards["hip_yaw_deviation"].weight, cfg.rewards["hip_yaw_action_rate"].weight = (-3.0, 0.0)
        for name in _recipe.cfg.extra:
            cfg.rewards[name] = RewardTermCfg(func=regularization.TERMS[name], weight=0.0, params={})
        cfg.rewards["soft_limit_excess"] = RewardTermCfg(
            func=regularization.TERMS["soft_limit_excess"],
            weight=_recipe.cfg.soft_limits.weight,
            params=dict(quad=_recipe.cfg.soft_limits.quad, table=_recipe.cfg.soft_limits.table),
        )
        foot_contact.configure(cfg, _recipe.cfg.friction.start, profile=_recipe.cfg.friction.distribution)
        base = cfg.events.pop("foot_friction")
        for side in ("left", "right"):
            cfg.events[f"foot_friction_{side}"] = EventTermCfg(
                mode="reset",
                func=base.func,
                params=dict(
                    base.params,
                    asset_cfg=SceneEntityCfg("robot", geom_names=(f".*{side}_foot_collision.*",)),
                    ranges=_recipe.cfg.friction.start,
                    operation="abs",
                    shared_random=True,
                ),
            )
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        for group in _recipe.cfg.offset_groups:
            cfg.events[f"offset_{group}_reset"] = EventTermCfg(
                mode="reset", func=_recipe.reset_offsets, params=dict(group=group)
            )
            cfg.events[f"offset_{group}_drift"] = EventTermCfg(
                mode="interval",
                func=_recipe.drift_offsets,
                params=dict(group=group),
                interval_range_s=_recipe.cfg.offset_drift_s,
            )
        actor = cfg.observations["actor"].terms
        assert actor["base_ang_vel"].params.get("sensor_name") == "robot/imu_ang_vel", actor["base_ang_vel"].params
        actor["base_ang_vel"] = replace(actor["base_ang_vel"], func=_recipe.imu_gyro)
        actor["projected_gravity"] = replace(actor["projected_gravity"], func=_recipe.imu_gravity, params={})
        cfg.events["imu_reset"] = EventTermCfg(mode="reset", func=_recipe.reset_imu)
        for name in ("base_ang_vel", "projected_gravity"):
            assert (actor[name].delay_min_lag, actor[name].delay_max_lag) == (0, 3), (name, actor[name].delay_max_lag)
            actor[name] = replace(
                actor[name],
                delay_min_lag=getattr(_recipe.cfg.imu_delay, name)[0],
                delay_max_lag=getattr(_recipe.cfg.imu_delay, name)[1],
                delay_update_period=_recipe.cfg.imu_delay.update_period,
            )
        lin_std2 = _recipe.cfg.initial_gait.fine_lin_std2
        cfg.rewards["track_lin_vel_fine"] = RewardTermCfg(
            func=_recipe.track_lin_fine_tol, weight=_recipe.cfg.fine_tracking.lin_weight, params=dict(std2=lin_std2)
        )
        cfg.rewards["track_yaw_fine"] = RewardTermCfg(
            func=_recipe.track_yaw_tol,
            weight=_recipe.cfg.fine_tracking.yaw_weight,
            params=dict(std2=_recipe.cfg.fine_tracking.yaw_std2),
        )
        from dataclasses import fields
        from .commands import WalkCommandCfg

        base_cmd = cfg.commands["twist"]
        cfg.commands["twist"] = WalkCommandCfg(
            **{f.name: getattr(base_cmd, f.name) for f in fields(base_cmd)}, settings=_recipe.cfg
        )
        r = cfg.rewards
        assert (
            r["foot_swing_height"].params["target_height"] == 0.02
            and r["foot_clearance"].params["target_height"] == 0.02
        )
        assert (
            r["air_time"].params["threshold_min"] == _recipe.cfg.initial_gait.air_time[0]
            and r["air_time"].params["threshold_max"] == _recipe.cfg.initial_gait.air_time[1]
        )
        r["foot_swing_height"].params["target_height"] = _recipe.cfg.initial_gait.swing_target
        r["foot_swing_height"].weight = _recipe.cfg.initial_gait.swing_weight
        r["foot_clearance"].params["target_height"] = _recipe.cfg.initial_gait.clearance_target
        art = cfg.scene.entities["robot"].articulation
        assert len(art.actuators) == 1
        a = art.actuators[0]
        assert (a.delay_min_lag, a.delay_max_lag, a.delay_update_period) == (3, 6, 0), (
            a.delay_min_lag,
            a.delay_max_lag,
        )
        a.delay_min_lag, a.delay_max_lag = 0, _recipe.cfg.lat_max_lag
        cfg.events["latency_reset"] = EventTermCfg(mode="reset", func=_recipe.reset_measured_latency)
        cfg.events["roll_strength_reset"] = EventTermCfg(mode="reset", func=_recipe.reset_kp_p12)
        stages = _recipe.schedule()
        k = _recipe.cfg.iteration_scale
        cfg.curriculum = {
            "staged_curriculum": CurriculumTermCfg(
                func=_recipe.gated_curriculum,
                params={
                    "stages": [dict(gap=s["gap_step"], name=s["name"], apply=s["apply"]) for s in stages],
                    "recover": _recipe.cfg.gate.recover,
                    "max_wait": max(1, round(_recipe.cfg.gate.max_wait_iters * k)) * _recipe.cfg.steps_per_iter,
                    "ema": _recipe.cfg.gate.ema,
                },
            )
        }
        cfg.rewards["foot_yaw_spin"] = RewardTermCfg(
            func=_recipe.foot_spin_rel, weight=0.0, params=dict(sensor_name="feet_ground_contact")
        )
        cfg.rewards["stance_foot_tilt"] = RewardTermCfg(
            func=_recipe.stance_foot_tilt, weight=0.0, params=dict(sensor_name="feet_ground_contact")
        )
        cfg.rewards["heading_hold"] = RewardTermCfg(
            func=_recipe.heading_hold, weight=0.0, params=dict(std2=_recipe.cfg.heading.heading_std2)
        )
        return cfg

    def tune_tracking(_recipe, env):
        rm = env.reward_manager
        t = rm.get_term_cfg("track_linear_velocity")
        t.weight = _recipe.cfg.reward_tuning.lin_weight
        t.params["std"] = math.sqrt(_recipe.cfg.reward_tuning.lin_std2)
        rm.get_term_cfg("track_lin_vel_fine").weight = _recipe.cfg.reward_tuning.fine_lin_weight
        t = rm.get_term_cfg("track_yaw_fine")
        t.weight = _recipe.cfg.reward_tuning.yaw_fine_weight
        t.params["std2"] = _recipe.cfg.reward_tuning.yaw_fine_std2
        rm.get_term_cfg("track_lin_vel_l1").weight = _recipe.cfg.reward_tuning.l1_weight
        rm.get_term_cfg("foot_swing_clearance").weight = _recipe.cfg.swing_w
        for name in ("foot_swing_height", "foot_clearance"):
            rm.get_term_cfg(name).params["target_height"] = _recipe.cfg.foot_target
        for name in _recipe.cfg.reward_tuning.halve:
            t = rm.get_term_cfg(name)
            if name not in _recipe.written_weights or t.weight != _recipe.written_weights[name]:
                t.weight = t.weight * _recipe.cfg.reward_tuning.halve_factor
                _recipe.written_weights[name] = t.weight
        env.command_manager.get_term_cfg("twist").rel_standing_envs = _recipe.cfg.tracking.stand_frac

    def tune_turning(_recipe, env):
        """Restore turning weights after a curriculum stage."""
        rm = env.reward_manager
        cmd = env.command_manager.get_term_cfg("twist")
        rel, lo, hi = _recipe.cfg.turning.rot
        cmd.rel_rotation_envs, cmd.rotation_min_ang_vel, cmd.rotation_env_ang_vel_range = (rel, lo, (-hi, hi))
        rm.get_term_cfg("track_yaw_fine").weight = _recipe.cfg.turning.yaw_tol[2]
        rm.get_term_cfg("foot_yaw_spin").weight = _recipe.cfg.turning.spin
        rm.get_term_cfg("track_angular_velocity").weight = _recipe.cfg.tracking_penalties.yaw_coarse[2]
        rm.get_term_cfg("body_ang_vel").weight = _recipe.cfg.tracking_penalties.body_angvel

    def gait_schedule(_recipe):
        stages = _recipe.gait_stages()

        def with_tune(fn):

            def apply(env):
                fn(env)
                _recipe.tune(env)

            return apply

        if not _recipe.cfg.from_scratch:

            def catch_up(env):
                for n, _, apply in stages:
                    apply(env)
                _recipe.tune(env)

            out = [(f"continue_at_{_recipe.cfg.resume_iteration}", 1, catch_up)]
            return out
        out = [("initialize", 1, _recipe.tune)]
        out.extend(((name, it, with_tune(apply)) for name, it, apply in stages))
        return out

    def std_floor_now(_recipe):
        s0, s1 = _recipe.cfg.turning.std_floor
        return s0 + (s1 - s0) * min(1.0, _recipe.turn_state["it"] / max(_recipe.cfg.iterations, 1))

    def configure_rewards(_recipe, cfg):
        _a = cfg.scene.entities["robot"].articulation.actuators[0]
        _a.delay_max_lag = _recipe.cfg.lat_max_lag
        assert abs(cfg.sim.mujoco.timestep - 0.005) < 1e-09
        qd = cfg.observations["actor"].terms["joint_vel"]
        qd.delay_min_lag = qd.delay_max_lag = 0
        from mjlab.managers.reward_manager import RewardTermCfg

        cfg.rewards["arm_home"] = RewardTermCfg(
            func=_recipe.arm_home_penalty, weight=_recipe.cfg.arms.weight, params={}
        )
        cfg.rewards["arm_bound_excess"] = RewardTermCfg(
            func=_recipe.arm_bound_excess, weight=_recipe.cfg.arms.bound_weight, params={}
        )
        cfg.rewards["upright"].params["pitch"] = math.radians(float(_recipe.cfg.upright_pitch))
        cfg.rewards["knee_stance"] = RewardTermCfg(
            func=_recipe.knee_stance, weight=_recipe.cfg.gait.knee_weight, params={}
        )

        cfg.rewards["arm_swing"] = RewardTermCfg(func=_recipe.arm_swing, weight=_recipe.cfg.gait.arm_weight, params={})
        cfg.rewards["track_lin_vel_l1"] = RewardTermCfg(func=_recipe.track_lin_l1_ema, weight=0.0, params={})
        cfg.rewards["foot_swing_clearance"] = RewardTermCfg(func=_recipe.swing_clearance, weight=0.0, params={})
        r = cfg.rewards
        r["foot_swing_height"].func = _recipe.SwingHeight
        r["foot_clearance"].func = _recipe.clearance
        for name in ("foot_swing_height", "foot_clearance"):
            cfg.rewards[name].params["target_height"] = _recipe.cfg.foot_target
        r = cfg.rewards
        r["track_linear_velocity"].func = _recipe.track_lin_tol
        r["track_lin_vel_fine"].func = _recipe.track_lin_fine_tol
        r["track_lin_vel_l1"].func = _recipe.track_lin_l1_ema
        r = cfg.rewards
        r["air_time"].func = _recipe._progress_gated(r["air_time"].func)
        r["foot_swing_clearance"].func = _recipe._progress_gated(r["foot_swing_clearance"].func)
        cfg.rewards["stand_still"] = RewardTermCfg(
            func=_recipe.stand_still, weight=_recipe.cfg.tracking.stand_reward, params={}
        )
        cfg.rewards["upright"].func = _recipe._upright_ramped(cfg.rewards["upright"].func)
        cfg.rewards["pitch_excess"] = RewardTermCfg(
            func=_recipe.pitch_excess, weight=_recipe.cfg.posture.pitch_excess[0], params={}
        )
        _recipe._install_gap(cfg)
        r = cfg.rewards
        r["track_yaw_fine"].func = _recipe.track_yaw_tol
        r["stance_foot_roll"] = RewardTermCfg(
            func=_recipe.sole_flat,
            weight=_recipe.cfg.contact.sole_flat[0],
            params=dict(sensor_name="feet_ground_contact"),
        )
        assert "foot_yaw_spin" in r, "foot_yaw_spin term missing for this variant"
        r["foot_yaw_spin"].func = _recipe.foot_spin_rel
        r["track_angular_velocity"].func = _recipe.track_yaw_coarse_tol
        r["yaw_l1"] = RewardTermCfg(func=_recipe.yaw_l1, weight=_recipe.cfg.tracking_penalties.yaw_l1, params={})
        r["small_progress"] = RewardTermCfg(
            func=_recipe.small_progress, weight=_recipe.cfg.tracking_penalties.small_progress[0], params={}
        )

        r["foot_yaw_spin"].func = _recipe.foot_spin_rel
        r["hip_yaw_reversal"].func = _recipe._hip_yaw_reversal_relaxed(r["hip_yaw_reversal"].func)
        return cfg

    def configure_contact(_recipe, cfg):
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.reward_manager import RewardTermCfg

        r = cfg.rewards
        cap = r.pop("penalty_cap", None)
        from dataclasses import replace

        ent = cfg.scene.entities["robot"]
        cols = list(ent.collisions)
        done = False
        for i, c in enumerate(cols):
            cd = c.condim if isinstance(c.condim, dict) else {".*": c.condim}
            mine = {"^(left|right)_foot_collision(_\\d+)?$": 4, "^(left|right)_sole_collision$": 4}
            cols[i] = replace(c, condim={**mine, **{k: v for k, v in cd.items() if k not in mine}})
            done = True
        assert done, "no collision cfg on the robot"
        ent.collisions = tuple(cols)
        cfg.events["o_torsion"] = EventTermCfg(mode="reset", func=_recipe.torsion_reset, params={})
        r["stance_yaw"] = RewardTermCfg(func=_recipe.stance_yaw, weight=_recipe.cfg.contact.stance_yaw[0], params={})
        assert "stance_foot_roll" in r, "Walk requires a stance-foot tilt reward"
        r["stance_foot_roll"].func = _recipe.sole_flat
        r["stance_foot_roll"].weight = _recipe.cfg.contact.sole_flat[0]
        r["contact_clock"] = RewardTermCfg(func=_recipe.contact_clock, weight=1e-09, params={})
        if cap is not None:
            r["penalty_cap"] = cap
        return cfg

    def tune_contact(_recipe, env):
        """Restore contact and heading weights after a curriculum stage."""
        _recipe.validate_contacts(env)
        rm = env.reward_manager
        rm.get_term_cfg("stance_foot_roll").weight = _recipe.cfg.contact.sole_flat[0]
        p, w = _recipe.cfg.contact.heading_hold
        cmd = env.command_manager.get_term("twist")
        assert hasattr(cmd, "hold_p"), "WalkCommand must provide heading hold"
        cmd.hold_p = p
        rm.get_term_cfg("heading_hold").weight = w

    def configure_observations(_recipe, cfg):
        cfg.rewards["hip_yaw_deviation"].params["turn_relax"] = _recipe.cfg.observations.hipyaw_dev_relax
        t = cfg.observations["actor"].terms["joint_vel"]
        t.func = _recipe._qd_noisy(t.func)
        from mjlab.envs.mdp.rewards import is_terminated
        from mjlab.managers.reward_manager import RewardTermCfg

        step_dt = cfg.decimation * cfg.sim.mujoco.timestep
        assert abs(step_dt - 0.02) < 1e-09, step_dt
        cfg.rewards["fall"] = RewardTermCfg(
            func=is_terminated, weight=_recipe.cfg.observations.fall_penalty / step_dt, params={}
        )
        return cfg

    def configure_stance(_recipe, cfg):
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        r = cfg.rewards
        r["stance_width"] = RewardTermCfg(
            func=_recipe.stance_width,
            weight=_recipe.cfg.stance.width[0],
            params={"asset_cfg": SceneEntityCfg("robot", site_names=official.FOOT_SITES)},
        )
        r["toe_out"] = RewardTermCfg(func=_recipe.toe_out, weight=_recipe.cfg.stance.toe, params={})
        gated = getattr(r["air_time"].func, "__name__", "").endswith("_progress")
        previous_air_time = r["air_time"].func
        windowed_air_time = _recipe._progress_gated(_recipe.air_time_window) if gated else _recipe.air_time_window

        def staged_air_time(env, **params):
            if _recipe.cfg.from_scratch and curriculum.elapsed(env, "D") < 0:
                return previous_air_time(env, **params)
            return windowed_air_time(env, **params)

        r["air_time"].func = staged_air_time
        r["flight"] = RewardTermCfg(
            func=_recipe.flight,
            weight=_recipe.cfg.stance.flight,
            params={"sensor_name": r["air_time"].params["sensor_name"]},
        )
        return cfg

    def configure_diagnostics(_recipe, cfg):

        r = cfg.rewards
        assert "small_progress" in r and r["small_progress"].weight != 0, (
            "Walk diagnostics require small-command tracking"
        )
        base_sp = r["small_progress"].func

        def progress_with_metrics(env, **kw):
            _recipe.slow_metrics(env)
            return base_sp(env, **kw)

        r["small_progress"].func = progress_with_metrics
        assert r["air_time"].params["sensor_name"] == _recipe.cfg.slow_gait.sensor, r["air_time"].params
        return cfg

    def configure_lateral(_recipe, cfg):
        from mjlab.managers.reward_manager import RewardTermCfg

        r = cfg.rewards
        r["lateral_lift"] = RewardTermCfg(func=_recipe.lat_lift, weight=_recipe.cfg.lateral.lift[0], params={})
        r["lateral_close"] = RewardTermCfg(func=_recipe.lat_close, weight=_recipe.cfg.lateral.close[0], params={})
        r["lateral_drag"] = RewardTermCfg(func=_recipe.lat_drag, weight=_recipe.cfg.lateral.drag[0], params={})
        r["lateral_early"] = RewardTermCfg(func=_recipe.lat_early, weight=_recipe.cfg.lateral.early[0], params={})
        return cfg
