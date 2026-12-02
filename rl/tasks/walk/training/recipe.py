"""Build the final walk recipe explicitly, without CLI parsing or module patches."""

from dataclasses import replace
from pathlib import Path

from .assembly import AssemblyTerms
from .diagnostics import DiagnosticsTerms
from .gait import GaitTerms
from .posture import PostureTerms
from .randomization import RandomizationTerms
from .settings import WalkConfig
from .stages import StagesTerms
from .tracking import TrackingTerms


class WalkRecipe(
    AssemblyTerms, TrackingTerms, GaitTerms, PostureTerms, RandomizationTerms, StagesTerms, DiagnosticsTerms
):
    """Configuration and mutable caches owned by one training environment."""

    def __init__(self, cfg: WalkConfig):
        if not cfg.from_scratch:
            cfg = replace(cfg, gait=replace(cfg.gait, ramp_iters=0.001), stance=replace(cfg.stance, ramp_iters=0.001))
        self.cfg = cfg
        self.written_weights = {}
        self.height_permutation = None
        self.sole_corner_cache = None
        self.gap_cfg_class = None
        self.gap_actuator = None
        self.turn_state = dict(step0=None, it=0.0)
        self.contact_state = dict(step0=None, probed=False)
        self.observation_state = dict(step0=None)
        self.stance_state = dict(step0=None)
        self.lateral_ramp_state = dict(step0=None)
        self.lateral_early_state = dict(step0=None)
        self.VelocityEMA = self._make_VelocityEMA()
        self.BaseSwingHeight = self._make_BaseSwingHeight()
        self.SwingHeight = self._make_SwingHeight()
        self.gated_curriculum = self._make_gated_curriculum()
        trace = Path(__file__).with_name("latency_v3_0748_us.txt")
        self.board_us = [int(line) for line in trace.read_text().splitlines()]
        if len(self.board_us) != 2914 or (min(self.board_us), max(self.board_us)) != (9208, 21734):
            raise ValueError("Walk measured-latency trace differs from the calibrated data")

    def __deepcopy__(self, memo):
        # mjlab copies each manager's term configs independently. Their callbacks
        # must share this environment's clocks, caches and initialized gap actuator.
        # configure() creates a new recipe for every environment configuration.
        memo[id(self)] = self
        return self

    def configure(self, cfg):
        """Apply each part exactly once, in the final recipe's construction order."""
        self.configure_base(cfg)
        self.configure_rewards(cfg)
        self.configure_contact(cfg)
        self.configure_observations(cfg)
        self.configure_stance(cfg)
        self.configure_diagnostics(cfg)
        self.configure_lateral(cfg)
        cfg.events["action_bound_install"].func = self.reset_action_bounds
        return cfg

    def tune(self, env):
        """Restore final weights after a curriculum stage changes base terms."""
        self.tune_tracking(env)
        self.tune_turning(env)
        self.tune_contact(env)

    def schedule(self):
        previous = 0
        stages = []
        for name, iteration, callback in self.gait_schedule():
            iteration = max(1, round(iteration * self.cfg.iteration_scale))

            def apply(env, name=name, callback=callback):
                callback(env)
                self._st(env)["stage"] = name

            stages.append(
                dict(
                    name=name,
                    iteration=iteration,
                    step=iteration * self.cfg.steps_per_iter,
                    gap_step=(iteration - previous) * self.cfg.steps_per_iter,
                    apply=apply,
                )
            )
            previous = iteration
        return stages

    def reset_action_bounds(self, env, env_ids, **kwargs):
        self.install(env, **kwargs)
