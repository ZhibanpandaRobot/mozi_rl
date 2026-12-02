"""Regression tests for publishing the precise SuperMimic actor that was evaluated."""

import json
from pathlib import Path

import pytest

from rl.tasks.supermimic.release import (
    MAX_JOINT_MAE_DEG,
    MAX_MAE_RAD,
    REPORT_NAME,
    STRESS_STEPS,
    evaluated_iteration,
    file_sha256,
    proof_path,
    verified_release,
    write_stress_report,
)


def write_candidate(run: Path, weights=b"trained actor", *, legacy=False):
    run.mkdir(parents=True, exist_ok=True)
    model = run / "policy.onnx"
    model.write_bytes(weights)
    (run / "policy_contract.json").write_text("{}")
    status = {"status": "trained_candidate"}
    if legacy:
        (run / "manifest.json").write_text('{"cli_args":{"iterations":5000}}')
        (run / "checkpoints").mkdir()
        (run / "checkpoints/policy_iter5000.onnx").write_bytes(weights)
    else:
        status.update(iteration=5000, onnx_sha256=file_sha256(model))
    (run / "status.json").write_text(json.dumps(status))
    write_gate(run)


NOMINAL = "S1_nominal_p12_24ms"
FAST = "S1b_fast_p12_16ms"
SOFT = "S3b_real_soft_legs_com"


def scenario(name, *, steps=STRESS_STEPS, falls=0, reason=None):
    return {"scenario": name, "steps": steps, "passed": falls == 0 and reason is None,
            "tracking_collapsed": reason is not None, "collapse_reason": reason,
            "falls": falls, "first_fall": steps - falls if falls else None}


def write_gate(run: Path, *, passed=True, steps=STRESS_STEPS, iteration=5000, mae=MAX_MAE_RAD, rows=None):
    if rows is None and passed:
        from rl.tasks.supermimic.stress_scenarios import build_scenarios, resolve_stress_profile
        profile = resolve_stress_profile(run / "policy.onnx")
        rows = [scenario(case.name, steps=steps) for case in build_scenarios(profile)]
    if rows is None:
        rows = [scenario(NOMINAL, steps=steps),
                scenario(SOFT, steps=steps, reason="MAE 0.15>0.138rad")]
    write_stress_report(
        run / REPORT_NAME,
        rows,
        onnx_sha256=file_sha256(run / "policy.onnx"),
        iteration=iteration,
        scenarios=[row["scenario"] for row in rows],
        steps=steps,
        max_mae_rad=mae,
        max_worst_joint_mae_deg=MAX_JOINT_MAE_DEG,
    )


@pytest.mark.parametrize(
    "problem",
    [
        "legacy_report",
        "wrong_weights",
        "old_iteration",
        "edited_rows",
        "short_test",
        "no_tracking_gate",
        "empty",
        "wrong_scenarios",
    ],
)
def test_unproven_or_incomplete_report_rejected(tmp_path, problem):
    write_candidate(tmp_path, legacy=True)
    report = tmp_path / REPORT_NAME
    if problem == "legacy_report":
        proof_path(report).unlink()
    elif problem == "wrong_weights":
        (tmp_path / "policy.onnx").write_bytes(b"intermediate")
        write_gate(tmp_path)  # Even a fresh stress report is insufficient for a mismatched final export.
    elif problem == "old_iteration":
        write_gate(tmp_path, iteration=1000)
    elif problem == "edited_rows":
        report.write_bytes(report.read_bytes() + b" ")
    elif problem == "short_test":
        write_gate(tmp_path, steps=1)
    elif problem == "no_tracking_gate":
        write_gate(tmp_path, mae=None)
    else:
        rows = [] if problem == "empty" else json.loads(report.read_bytes())[:1]
        write_stress_report(
            report,
            rows,
            onnx_sha256=file_sha256(tmp_path / "policy.onnx"),
            iteration=5000,
            scenarios=[NOMINAL, SOFT],
            steps=STRESS_STEPS,
            max_mae_rad=MAX_MAE_RAD,
            max_worst_joint_mae_deg=MAX_JOINT_MAE_DEG,
        )
    for strict in [False, True]:
        with pytest.raises((ValueError, OSError)):
            verified_release(tmp_path, strict=strict)


def test_trial_reports_tracking_and_perturbed_falls(tmp_path):
    write_candidate(tmp_path)
    write_gate(tmp_path, rows=[scenario(NOMINAL, reason="left_knee 24.2>22.0deg"),
                               scenario(FAST), scenario(SOFT, falls=638)])
    trial = verified_release(tmp_path, strict=False)
    assert (trial.passed_scenarios, trial.scenario_count) == (1, 3)
    assert "无跌倒" in trial.warnings[0] and "left_knee 24.2>22.0deg" in trial.warnings[0]
    assert SOFT in trial.warnings[1] and "638 步" in trial.warnings[1] and "step=412" in trial.warnings[1]
    with pytest.raises(ValueError, match="1/3"):
        verified_release(tmp_path, strict=True)


@pytest.mark.parametrize("rows,reason", [
    ([scenario(NOMINAL, falls=2), scenario(SOFT)], "跌倒"),
    ([scenario(NOMINAL), scenario(FAST, falls=2)], "跌倒"),
    ([scenario(NOMINAL, reason="knee"), scenario(SOFT, reason="knee")], "0/2"),
    ([scenario(SOFT)], "缺少标称"),
    ([scenario(NOMINAL), {**scenario(SOFT), "falls": False}], "标记无效"),
    ([scenario(NOMINAL), {**scenario(SOFT), "passed": False}], "标记无效"),
])
def test_trial_rejects_nominal_falls_total_failure_and_invalid_rows(tmp_path, rows, reason):
    write_candidate(tmp_path)
    write_gate(tmp_path, rows=rows)
    with pytest.raises(ValueError, match=reason):
        verified_release(tmp_path, strict=False)


def test_strict_requires_current_stress_scenarios(tmp_path):
    write_candidate(tmp_path)
    write_gate(tmp_path, rows=[scenario(NOMINAL), scenario(SOFT)])
    assert verified_release(tmp_path, strict=False).passed_scenarios == 2
    with pytest.raises(ValueError, match="S3d"):
        verified_release(tmp_path, strict=True)


def test_iteration_and_hash_are_independently_bound(tmp_path):
    write_candidate(tmp_path, legacy=True)
    p = tmp_path / "policy.onnx"
    assert evaluated_iteration(p, file_sha256(p)) == 5000
    p.write_bytes(b"early")
    early = tmp_path / "checkpoints/policy_iter1000.onnx"
    early.write_bytes(p.read_bytes())
    assert evaluated_iteration(early, file_sha256(early)) == 1000
    assert evaluated_iteration(p, file_sha256(p)) == 1000
    with pytest.raises(ValueError, match="5000"):
        verified_release(tmp_path)
