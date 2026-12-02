from types import SimpleNamespace

from rl.tasks.walk.training.curriculum import START, install, scale


def test_scratch_reward_groups_follow_the_ppo_iteration_boundaries():
    weights = {
        "pitch_excess": -2.0,
        "stance_foot_roll": -20.0,
        "flight": -4.0,
        "lateral_lift": -1.5,
    }
    terms = {name: SimpleNamespace(weight=weight) for name, weight in weights.items()}
    manager = SimpleNamespace(
        active_terms=list(terms),
        get_term_cfg=terms.__getitem__,
        compute=lambda dt: [term.weight for term in terms.values()],
    )
    env = SimpleNamespace(reward_manager=manager, common_step_counter=0)
    install(env)
    for stage, expected in (
        ("A", [0.0, 0.0, 0.0, 0.0]),
        ("B", [-1.0, 0.0, 0.0, 0.0]),
        ("C", [-2.0, -10.0, 0.0, 0.0]),
        ("D", [-2.0, -20.0, -2.0, 0.0]),
        ("E", [-2.0, -20.0, -4.0, -1.5]),
    ):
        env.common_step_counter = (START[stage] + 250) * 24
        assert scale(env, stage) == 0.5
        assert manager.compute(0.02) == expected
        assert [term.weight for term in terms.values()] == list(weights.values())
