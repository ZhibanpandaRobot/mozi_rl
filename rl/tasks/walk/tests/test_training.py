"""CPU regression checks against the final recipe before its structural refactor."""

import copy
import dataclasses
import enum
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import math
import pytest
import torch

from rl.tasks.walk import robot


@pytest.fixture
def configured():
    from rl.tasks.walk.training.train import configure

    args = SimpleNamespace(iterations=25000, num_envs=2, save_interval=250, seed=42)
    return configure(args, 0, True)


def numeric(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: numeric(getattr(value, f.name)) for f in dataclasses.fields(value) if f.name != "settings"}
    if isinstance(value, dict):
        return {str(key): numeric(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [numeric(item) for item in value]
    if callable(value):
        return "<callable>"
    if isinstance(value, str) and "/bam/" in value:
        return "bam/" + value.split("/bam/")[-1]
    if isinstance(value, enum.Enum):
        return value.value
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def test_initial_configuration_matches_recorded_final_recipe(configured):
    cfg, agent, _ = configured
    actual = {"env": numeric(cfg), "agent": numeric(agent)}
    actual["env"].pop("curriculum")
    baseline = json.loads(Path(__file__).with_name("data").joinpath("training_contract.json").read_text())
    assert actual == baseline["initial"]


def test_gait_stages_preserve_recorded_weights_and_randomization(configured):
    cfg, _, recipe = configured
    command = SimpleNamespace(hold_p=0.0)
    env = SimpleNamespace(
        common_step_counter=0,
        command_manager=SimpleNamespace(get_term_cfg=cfg.commands.__getitem__, get_term=lambda _: command),
        reward_manager=SimpleNamespace(get_term_cfg=cfg.rewards.__getitem__, active_terms=list(cfg.rewards)),
        event_manager=SimpleNamespace(get_term_cfg=cfg.events.__getitem__),
    )
    recipe.validate_contacts = lambda _: None  # Contact geometry is checked separately in native replay tests.
    expected = json.loads(Path(__file__).with_name("data").joinpath("training_contract.json").read_text())["stages"]
    stages = cfg.curriculum["staged_curriculum"].params["stages"]
    assert len(stages) == len(expected)
    weights = {name: term.weight for name, term in cfg.rewards.items()}
    commands = numeric(cfg.commands)
    scales = None
    for stage, reference in zip(stages, expected, strict=True):
        env.common_step_counter += stage["gap"]
        stage["apply"](env)
        weights.update(reference["weights"])
        commands = reference.get("commands", commands)
        scales = reference.get("scales", scales)
        assert {name: term.weight for name, term in cfg.rewards.items()} == weights
        assert numeric(cfg.commands) == commands
        assert env._scratch["scale"] == scales


def test_builds_do_not_change_argv_or_share_recipe_state(monkeypatch):
    from rl.tasks.walk.training.train import configure
    from rl.tasks.walk.training.official_symmetry import MirroredGaussianDistribution

    argv = ["host", "--unrelated-option", "keep"]
    monkeypatch.setattr(sys, "argv", argv.copy())
    update = MirroredGaussianDistribution.update
    args = SimpleNamespace(iterations=5, num_envs=2, save_interval=250, seed=42)
    first_cfg, _, first = configure(args, 0, True)
    second_cfg, _, second = configure(args, 41999, False)
    assert sys.argv == argv
    assert MirroredGaussianDistribution.update is update
    first.turn_state["it"] = 100
    assert second.turn_state["it"] == 0
    assert first.cfg.gait.ramp_iters == 500
    assert second.cfg.gait.ramp_iters == 0.001
    assert copy.deepcopy(first_cfg.events)["latency_reset"].func.__self__ is first
    assert copy.deepcopy(second_cfg.events)["latency_reset"].func.__self__ is second


def test_training_bounds_store_bounded_history_and_raw_excess():
    from rl.tasks.walk.training import action_bound

    names = list(robot.ACTION_NAMES)
    offset = torch.tensor(robot.HOME[1:], dtype=torch.float32)
    limits = torch.tensor([robot.SOFT_DEG[name] for name in names]).deg2rad()
    term = SimpleNamespace(_target_ids=torch.arange(18), _offset=offset, _scale=1.0)

    class Manager:
        total_action_dim = 18

        def __init__(self):
            self.action = torch.zeros(2, 18)
            self.prev_action = torch.zeros_like(self.action)

        def get_term(self, _):
            return term

        def process_action(self, action):
            self.prev_action.copy_(self.action)
            self.action.copy_(action)

    manager = Manager()
    env = SimpleNamespace(
        device="cpu",
        num_envs=2,
        action_manager=manager,
        sim=SimpleNamespace(mj_model=None),
        scene={"robot": SimpleNamespace(joint_names=names, data=SimpleNamespace(joint_pos_limits=limits[None]))},
    )
    action_bound._install(
        env, math.radians(14), math.radians(20), (math.radians(-30), math.radians(30)), True, math.radians(30)
    )
    seen = []
    term._action_observer = lambda raw, bounded: seen.append((raw.clone(), bounded.clone()))
    raw = torch.linspace(-9, 9, 36).reshape(2, 18)
    bounded = raw.clamp(*term._bound)
    manager.process_action(raw)
    torch.testing.assert_close(manager.action, bounded)
    torch.testing.assert_close(term._bound_excess, (raw - bounded).square().sum(-1))
    torch.testing.assert_close(term._arm_excess, (raw - bounded)[:, term._arm_cols].square().sum(-1))
    manager.process_action(torch.zeros_like(raw))
    torch.testing.assert_close(manager.prev_action, bounded)
    torch.testing.assert_close(seen[0][0], raw)
    torch.testing.assert_close(seen[0][1], bounded)


@pytest.mark.parametrize("scratch,iteration,zero", [(True, 0, False), (True, 17000, True), (False, 0, True)])
def test_command_deadzone_preserves_translation_and_boundary(monkeypatch, scratch, iteration, zero):
    from rl.core.runtime import load_mjlab

    load_mjlab()
    from rl.tasks.walk.training.commands import HeadingHoldCommand, WalkCommand
    from rl.tasks.walk.training.settings import WalkConfig

    command = object.__new__(WalkCommand)
    command.cfg = SimpleNamespace(settings=WalkConfig(from_scratch=scratch))
    command._env = SimpleNamespace(common_step_counter=iteration * 24, extras={})
    command.vel_command_b = torch.tensor([[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.0, 0.0, 0.2]])
    command.vel_command_w = command.vel_command_b.clone()
    monkeypatch.setattr(HeadingHoldCommand, "_resample_command", lambda *args: None)
    command._resample_command(torch.arange(3))
    assert command.vel_command_b[0, 2] == (0 if zero else 0.1)
    assert command.vel_command_b[1, 2] == 0.1
    assert command.vel_command_b[2, 2] == 0.2
    torch.testing.assert_close(command.vel_command_b, command.vel_command_w)


def test_command_acceleration_limits_each_axis(monkeypatch):
    from rl.core.runtime import load_mjlab

    load_mjlab()
    from rl.tasks.walk.training.commands import HeadingHoldCommand, WalkCommand
    from rl.tasks.walk.training.settings import WalkConfig

    command = object.__new__(WalkCommand)
    command.cfg = SimpleNamespace(settings=WalkConfig())
    command.vel_command_b = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
    command._ramped_command = torch.zeros(2, 3)
    command._linear_acceleration = torch.tensor([0.4, 0.8])
    monkeypatch.setattr(HeadingHoldCommand, "compute", lambda *args: None)
    command.compute(0.02)
    torch.testing.assert_close(command.command, torch.tensor([[0.008, -0.008, 0.04], [-0.016, 0.016, -0.04]]))


def test_measured_latency_arrival_fifo_and_partial_reset():
    from rl.core.runtime import load_mjlab

    load_mjlab()
    from rl.tasks.walk.training.latency import MeasuredLatencyBuffer

    buffer = MeasuredLatencyBuffer([10000], 4, max_lag=40, batch_size=2, device="cpu")
    rows = []
    for tick in range(8):
        buffer.append(torch.full((2, 1), tick // 4, dtype=torch.float32))
        rows.append(buffer.compute().clone())
    assert [row[0].item() for row in rows] == [0, 0, 0, 0, 0, 0, 1, 1]
    buffer.reset(torch.tensor([0]))
    buffer.randomize_start(torch.tensor([0]))
    buffer.append(torch.tensor([[100.0], [2.0]]))
    torch.testing.assert_close(buffer.compute(), torch.tensor([[100.0], [1.0]]))

    # The second command has zero measured delay, but may not overtake the first.
    fifo = MeasuredLatencyBuffer([25000, 0], 4, max_lag=40, batch_size=1, device="cpu")
    values = []
    for tick in range(6):
        fifo.append(torch.tensor([[float(tick // 4)]]))
        values.append(fifo.compute().item())
    assert values == [0, 0, 0, 0, 0, 1]


def test_measured_latency_rounding_preserves_fractional_mean():
    from rl.core.runtime import load_mjlab

    load_mjlab()
    from rl.tasks.walk.training.latency import MeasuredLatencyBuffer

    torch.manual_seed(42)
    buffer = MeasuredLatencyBuffer([12500], 4, max_lag=40, batch_size=8192, device="cpu")
    buffer.append(torch.zeros(8192, 1))
    assert set(buffer.arrive[:, 0].tolist()) == {2, 3}
    assert float(buffer.arrive[:, 0].float().mean()) == pytest.approx(2.5, abs=0.03)
