"""Final walk stages components; state belongs to one recipe instance."""

from dataclasses import asdict, dataclass


@dataclass
class CurriculumState:
    current: int = 0
    last_step: int = 0
    ref: float | None = None
    ema: float | None = None

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        for name in ("current", "last_step", "ref", "ema"):
            setattr(self, name, state[name])


class StagesTerms:
    def _make_gated_curriculum(_recipe):

        class GatedCurriculum(CurriculumState):
            """Stage i is applied when (steps since stage i-1) >= gap_i AND EMA(episode length of resetting envs) >= recover x
            (EMA just before stage i-1), or when (steps since stage i-1) >= gap_i + max_wait.  One stage per call."""

            def __init__(self, cfg, env):
                super().__init__()

            def __call__(self, env, env_ids, stages, recover, max_wait, ema):
                import torch

                lengths = env.episode_length_buf[env_ids].float()
                if lengths.numel():
                    m = float(lengths.mean())
                    self.ema = m if self.ema is None else (1.0 - ema) * self.ema + ema * m
                s = _recipe._st(env)
                s["gate_ema_len"] = self.ema
                step = env.common_step_counter
                if self.current < len(stages) and self.ema is not None:
                    st = stages[self.current]
                    since = step - self.last_step
                    if since >= st["gap"]:
                        ok = self.ref is None or self.ema >= recover * self.ref
                        if ok or since >= st["gap"] + max_wait:
                            s.setdefault("gate_log", []).append(
                                dict(
                                    stage=st["name"],
                                    step=int(step),
                                    ema_len=round(self.ema, 1),
                                    ref_len=None if self.ref is None else round(self.ref, 1),
                                    forced=not ok,
                                )
                            )
                            self.ref = self.ema
                            self.last_step = step
                            st["apply"](env)
                            self.current += 1
                return {"stage": torch.tensor(self.current), "ema_len": torch.tensor(self.ema or 0.0)}

        return GatedCurriculum

    def _weights(_recipe, env, table, f):
        for name, (a, b) in table.items():
            env.reward_manager.get_term_cfg(name).weight = a + f * (b - a)

    def gait_stages(_recipe):
        """Callbacks and minimum iterations for the calibrated gait curriculum."""
        from .official import harder_stage

        def recovery_checkpoint(env):
            # Preserve the final recipe's gated recovery checks, even though
            # transport delay is measured from startup and frame drops are disabled.
            pass

        def enable(**scales):

            def apply(env):
                _recipe._st(env)["scale"].update(scales)

            return apply

        def friction(env):
            for side in ("left", "right"):
                cfg = env.event_manager.get_term_cfg(f"foot_friction_{side}")
                cfg.params["ranges"] = _recipe.cfg.friction.wide

        def angular_push(env):
            limit = (-_recipe.cfg.push_angular, _recipe.cfg.push_angular)
            ranges = env.event_manager.get_term_cfg("push_robot").params["velocity_range"]
            ranges.update(roll=limit, yaw=limit)

        def tracking(env):
            harder_stage(env)
            manager = env.reward_manager
            manager.get_term_cfg("hip_yaw_deviation").weight = -10.0
            manager.get_term_cfg("hip_yaw_action_rate").weight = -1.0
            low, high = _recipe.cfg.initial_gait.air_time
            manager.get_term_cfg("air_time").params.update(threshold_min=low, threshold_max=high)

        def weights(*updates):

            def apply(env):
                for table, scale in updates:
                    _recipe._weights(env, table, scale)

            return apply

        return (
            ("recovery_check_1000", 1000, recovery_checkpoint),
            ("recovery_check_2000", 2000, recovery_checkpoint),
            ("tracking", 3000, tracking),
            ("smoothing_half", 4000, weights((_recipe.cfg.smoothing, 0.5))),
            (
                "smoothing_full_reversals_half",
                4500,
                weights((_recipe.cfg.smoothing, 1.0), (_recipe.cfg.reversals, 0.5)),
            ),
            ("reversals_full_momentum_half", 5000, weights((_recipe.cfg.reversals, 1.0), (_recipe.cfg.momentum, 0.5))),
            ("momentum_full", 5500, weights((_recipe.cfg.momentum, 1.0))),
            ("recovery_check_6500", 6500, recovery_checkpoint),
            ("recovery_check_7000", 7000, recovery_checkpoint),
            ("friction", 7500, friction),
            ("pitch_bias_half", 8000, enable(pitch=0.5)),
            ("pitch_bias_full_roll_bias_half", 8500, enable(pitch=1.0, roll=0.5)),
            ("roll_bias_full_imu_half", 9000, enable(roll=1.0, imu=0.5)),
            ("imu_full", 9500, enable(imu=1.0)),
            ("strength", 10000, enable(strength=1.0)),
            ("angular_push", 10500, angular_push),
        )
