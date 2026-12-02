"""The active standup entry uses the recorded standup recipe and two distinct evaluation populations."""

import sys
from pathlib import Path

import pytest
import torch

from rl.tasks.standup import recipe
from rl.tasks.standup.student import Student, load_student


@pytest.mark.parametrize("case,envs,seconds,push", [("mixed", 2048, 40, True), ("walk", 1024, 30, False)])
def test_evaluation_populations(monkeypatch, case, envs, seconds, push):
    monkeypatch.setattr(sys, "argv", ["train", "--task", "standup", "--eval", "model.pt", "--eval-case", case])
    args = recipe.parse()
    assert (args.num_envs, args.eval_seconds, not args.no_push) == (envs, seconds, push)
    assert args.starts == (recipe.DEFAULT_STARTS if push else "stand:1")


def test_training_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--task", "standup", "--run-dir", "run"])
    args = recipe.parse()
    assert Path(args.init).name == "standup_init.pt"
    assert (args.num_envs, args.iters, args.steps, args.replay) == (4096, 1500, 24, 4)
    assert (args.lr, args.lr_end, args.handoff_hold) == (0.0001, 0.00002, 0.2)


def test_server_student_checkpoint(tmp_path):
    model = Student()
    with torch.no_grad():
        model.f[-1].bias.fill_(1)
        model.g[-1].bias.fill_(3)
    path = tmp_path / "model.pt"
    torch.save({"iter": 250, "student": model.state_dict(), "args": {"run_dir": tmp_path}}, path)
    restored = load_student(path)
    x = torch.linspace(-2, 2, 63).reshape(1, 63)
    torch.testing.assert_close(restored(x), 0.5 * (model.f(x) + model.g(x)))


def test_replay_handoff_and_contact_model():
    import numpy as np

    from rl.tasks.standup.replay import RecoveryReplay

    env = RecoveryReplay(delay_ticks=2)
    cmd = (0.1, 0.2, 0.3)
    obs = env.reset(cmd, "four-point")
    np.testing.assert_array_equal(env.policy_observation(obs)[-3:], 0.0)
    obs = env.reset(cmd, "home")
    env.recovering = True
    for _ in range(9):
        np.testing.assert_array_equal(env.policy_observation(obs)[-3:], 0.0)
    np.testing.assert_allclose(env.policy_observation(obs)[-3:], cmd)
    for name in ("right_elbow_collision", "left_elbow_collision"):
        geom = env.model.geom(name)
        assert geom.condim.item() == 3
        assert geom.friction[0] == pytest.approx(0.8)
