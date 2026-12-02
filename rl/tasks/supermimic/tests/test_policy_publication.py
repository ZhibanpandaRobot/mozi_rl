"""Integration tests for the training release verifier and the host-side runtime publisher."""

from pathlib import Path
import json
import sys
import pytest

from rl.tasks.supermimic.release import REPORT_NAME, file_sha256, proof_path, verified_release
from rl.tasks.supermimic.tests.test_policy_release import write_candidate, write_gate

runtime = Path(__file__).resolve().parents[5] / "mozi_runtime" / "python"
if runtime.is_dir():
    sys.path.insert(0, str(runtime))
try:
    from mozi.policy import publisher as deploy
except ModuleNotFoundError as exc:
    if exc.name != "mozi":
        raise
    deploy = None

requires_publisher = pytest.mark.skipif(deploy is None, reason="install mozi_runtime or check it out alongside mozi_rl")



@requires_publisher
def test_fallback_and_explicit_versions(tmp_path, monkeypatch):
    older = tmp_path / "dance/20261123_000001"
    newer = tmp_path / "dance/20261124_000001"
    write_candidate(older, legacy=True)
    write_candidate(newer, b"newer")
    write_gate(newer, passed=False)
    monkeypatch.setattr(deploy, "RUNS_ROOT", tmp_path)
    assert deploy.discover_all_latest_runs() == [("dance", older)]
    assert deploy.resolve_targets(["dance"]) == [("dance", older)]
    assert deploy.resolve_targets(["dance"], strict=False) == [("dance", newer)]
    for explicit in ("dance/20261124_000001", str(newer)):
        with pytest.raises(SystemExit):
            deploy.resolve_targets([explicit])
    assert deploy.resolve_targets([str(newer)], strict=False) == [("dance", newer)]
    write_gate(newer)
    assert deploy.resolve_targets([]) == [("dance", newer)]
    for state in ["training", "interrupted_candidate", "export_failed", "failed"]:
        (newer / "status.json").write_text(json.dumps({"status": state}))
        assert deploy.resolve_targets(["dance"]) == [("dance", older)]


@requires_publisher
def test_motion_name_prefers_latest_verified_timestamp_over_flat_export(tmp_path, monkeypatch):
    motion = tmp_path / "dance"
    write_candidate(motion)
    first = motion / "20261124_000001_2"
    last = motion / "20261124_000001_10"
    write_candidate(first)
    write_candidate(last)
    monkeypatch.setattr(deploy, "RUNS_ROOT", tmp_path)
    assert deploy.resolve_targets(["dance"]) == [("dance", last)]
    assert deploy.resolve_targets([str(motion)]) == [("dance", motion)]


@requires_publisher
def test_trial_batch_skips_only_unavailable_items(tmp_path, monkeypatch, capsys):
    run = tmp_path / "dance/20261124_000001"
    invalid = tmp_path / "dance/20261124_000002"
    write_candidate(run)
    write_candidate(invalid)
    proof_path(invalid / REPORT_NAME).unlink()
    monkeypatch.setattr(deploy, "RUNS_ROOT", tmp_path)
    items = ["missing", str(invalid), str(run)]
    assert deploy.resolve_targets(items, strict=False) == [("dance", run)]
    errors = capsys.readouterr().err
    assert "跳过请求 missing" in errors and "缺少绑定模型哈希" in errors
    hidden_run = tmp_path / ".hidden/20261124_000001"
    write_candidate(hidden_run)
    for bad_request in (items[:2], [str(invalid)], [str(run), str(hidden_run)]):
        with pytest.raises(SystemExit):
            deploy.resolve_targets(bad_request, strict=False)
    with pytest.raises(SystemExit):
        deploy.resolve_targets(items, strict=True)


@requires_publisher
def test_local_dry_run_and_pinned_staging(tmp_path, monkeypatch, capsys):
    run = tmp_path / "runs/dance/20261124_000001"
    write_candidate(run)
    write_gate(run, passed=False)
    runtime = tmp_path / "rt"
    def fake_import(source, root, *, name, loop):
        bundle = root / name
        bundle.mkdir()
        model = bundle / "policy.onnx"
        model.write_bytes((source / "policy.onnx").read_bytes())
        (bundle / "policy.json").write_text(json.dumps({"onnx": {"sha256": file_sha256(model)}}))
        return bundle

    monkeypatch.setattr(deploy, "import_policy", fake_import)
    monkeypatch.setattr(deploy, "RUNS_ROOT", tmp_path / "runs")

    def no_board(*args, **kwargs):
        pytest.fail("offline release verification contacted the board")

    for name in (
        "ensure_ssh_access",
        "fetch_board_status",
        "upload_bundles_atomically",
        "restart_and_verify",
    ):
        monkeypatch.setattr(deploy, name, no_board)
    monkeypatch.setattr(
        sys, "argv", ["deploy", "dance", "--runtime-dir", str(runtime), "--dry-run"]
    )
    deploy.main()
    assert "[试机候选] stress=1/2" in capsys.readouterr().out
    assert not (runtime / "python/mozi/models").exists()
    monkeypatch.setattr(sys, "argv", ["deploy", "--list", "--dry-run", "dance"])
    deploy.main()
    assert "[试机候选] stress=1/2" in capsys.readouterr().out
    monkeypatch.setattr(deploy, "MOTIONS", ["dance"])
    for args in (["--strict", "dance"], []):
        monkeypatch.setattr(sys, "argv", ["deploy", "--dry-run", *args])
        with pytest.raises(SystemExit):
            deploy.main()
    dest = tmp_path / "staged"
    pins = {"dance": verified_release(run, strict=False)}
    deploy.import_bundles_locally(
        [("dance", run)], dest_root=dest, loop=False, expected=pins, strict=False
    )
    receipt = json.loads((dest / "dance/release.json").read_bytes())
    assert receipt["iteration"] == 5000 and receipt["onnx_sha256"] == pins["dance"].onnx_sha256
    assert receipt["evaluation_mode"] == "trial" and receipt["passed_scenarios"] == 1
    assert receipt["warnings"] == list(pins["dance"].warnings)
    def tampered_import(*args, **kwargs):
        bundle = fake_import(*args, **kwargs)
        (bundle / "policy.onnx").write_bytes(b"changed in staging")
        return bundle

    monkeypatch.setattr(deploy, "import_policy", tampered_import)
    with pytest.raises(SystemExit):
        deploy.import_bundles_locally(
            [("dance", run)], dest_root=dest, loop=False, expected=pins, strict=False
        )
    assert (dest / "dance/policy.onnx").read_bytes() == b"trained actor"

    write_candidate(run, b"replacement")
    with pytest.raises(SystemExit):
        deploy.import_bundles_locally(
            [("dance", run)], dest_root=dest, loop=False, expected=pins, strict=False
        )
    assert (dest / "dance/policy.onnx").read_bytes() == b"trained actor"


@requires_publisher
def test_upload_rejects_changed_bytes_before_any_swap(tmp_path, monkeypatch):
    root = tmp_path / "staged"
    expected = {}
    bundles = []
    for name in ("good", "stale"):
        path = root / name
        write_candidate(path, name.encode())
        (path / "policy.json").write_text("{}")
        expected[name] = verified_release(path)
        bundles.append((name, path))
    from mozi.policy import transport
    monkeypatch.setattr(transport, "_ssh_base", lambda *args, **kwargs: ["/bin/sh", "-c"])
    board = tmp_path / "board"
    deploy.upload_bundles_atomically("local", "local", str(board), root, bundles, expected)
    old = board / "python/mozi/models/good/policy.onnx"
    old.write_bytes(b"prior good")
    (root / "stale/policy.onnx").write_bytes(b"not evaluated")
    with pytest.raises(SystemExit):
        deploy.upload_bundles_atomically("local", "local", str(board), root, bundles, expected)
    assert old.read_bytes() == b"prior good"
    assert (board / "python/mozi/models/stale/policy.onnx").read_bytes() == b"stale"
