"""Staged A–E schedule for training the 63-input walk policy from scratch."""

START = {"A": 0, "B": 11000, "C": 14000, "D": 17000, "E": 20000}
REWARD_STAGES = {
    "B": ("pitch_excess",),
    "C": (
        "stance_foot_roll",
        "foot_yaw_spin",
        "stance_yaw",
        "stance_foot_tilt",
        "heading_hold",
        "yaw_l1",
        "small_progress",
        "sole_flat",
    ),
    "D": ("flight",),
    "E": ("lateral_lift", "lateral_close", "lateral_drag", "lateral_early"),
}


def elapsed(env, stage):
    """Elapsed policy steps expressed in PPO iterations, relative to a stage."""
    return env.common_step_counter / 24 - START[stage]


def scale(env, stage, ramp=500):
    return min(1.0, max(0.0, elapsed(env, stage) / ramp))


def install(env):
    """Gate reward groups while letting the gait curriculum update weights."""
    manager = env.reward_manager
    compute = manager.compute
    groups = {
        phase: tuple(manager.get_term_cfg(name) for name in names if name in manager.active_terms)
        for phase, names in REWARD_STAGES.items()
    }

    def staged_compute(dt):
        previous = []
        for phase, terms in groups.items():
            strength = float(elapsed(env, phase) >= 0) if phase == "E" else scale(env, phase)
            for term in terms:
                previous.append((term, term.weight))
                term.weight *= strength
        try:
            return compute(dt)
        finally:
            for term, weight in previous:
                term.weight = weight

    manager.compute = staged_compute
