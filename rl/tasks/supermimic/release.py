"""Tie SuperMimic deployment to a finished export and its full stress evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

REPORT_NAME = "sim2real_stress_report.json"
STRESS_STEPS = 1050
MAX_MAE_RAD = 0.11
MAX_JOINT_MAE_DEG = 22.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _document(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 格式错误")
    return value


def _final_iteration(directory: Path, digest: str) -> int:
    status = _document(directory / "status.json")
    if status.get("status") != "trained_candidate":
        raise ValueError(f"训练状态 {status.get('status')!r}")
    if "iteration" in status or "onnx_sha256" in status:
        iteration = status.get("iteration")
        if type(iteration) is not int or iteration < 1 or status.get("onnx_sha256") != digest:
            raise ValueError("ONNX 与训练结束时记录的轮数或哈希不一致")
        return iteration

    # Older trainers did not record the final digest. Require the actual last checkpoint.
    args = _document(directory / "manifest.json").get("cli_args")
    iteration = args.get("iterations") if isinstance(args, dict) else None
    if type(iteration) is not int or iteration < 1:
        raise ValueError("旧训练记录缺少可核对的最终轮数")
    checkpoint = directory / "checkpoints" / f"policy_iter{iteration}.onnx"
    if not checkpoint.is_file() or file_sha256(checkpoint) != digest:
        raise ValueError(f"ONNX 与第 {iteration} 轮快照无法核对")
    return iteration


def evaluated_iteration(onnx: Path, digest: str) -> int | None:
    """Exploratory evaluations can still report results for unfinished or standalone actors."""
    match = re.fullmatch(r"policy_iter([1-9][0-9]*)\.onnx", onnx.name)
    if match:
        return int(match[1])
    try:
        return _final_iteration(onnx.parent, digest)
    except (OSError, ValueError):
        pass
    # Periodic exports also update policy.onnx while a run is still training.
    for snapshot in (onnx.parent / "checkpoints").glob("policy_iter*.onnx"):
        match = re.fullmatch(r"policy_iter([1-9][0-9]*)\.onnx", snapshot.name)
        if match and file_sha256(snapshot) == digest:
            return int(match[1])
    return None


def proof_path(report: Path) -> Path:
    return report.with_suffix(".provenance.json")


def write_stress_report(
    report: Path,
    rows: list[dict],
    *,
    onnx_sha256: str,
    iteration: int | None,
    scenarios: list[str],
    steps: int,
    max_mae_rad: float | None,
    max_worst_joint_mae_deg: float | None,
) -> None:
    # Keep the established JSON list for existing plotting and evaluation tools.
    data = (json.dumps(rows, indent=2) + "\n").encode()
    proof = {
        "schema": "mozi.stress/v1",
        "onnx_sha256": onnx_sha256,
        "iteration": iteration,
        "report_sha256": hashlib.sha256(data).hexdigest(),
        "scenarios": scenarios,
        "steps": steps,
        "max_mae_rad": max_mae_rad,
        "max_worst_joint_mae_deg": max_worst_joint_mae_deg,
    }
    atomic_write(report, data)
    atomic_write(proof_path(report), (json.dumps(proof, indent=2) + "\n").encode())


@dataclass(frozen=True)
class Release:
    iteration: int
    onnx_sha256: str
    report_sha256: str
    scenario_count: int
    warnings: tuple[str, ...]

    @property
    def passed_scenarios(self) -> int:
        return self.scenario_count - len(self.warnings)


def _assess_scenarios(rows: list[dict], *, strict: bool) -> tuple[str, ...]:
    if not any(row["scenario"].startswith("S1_nominal_") for row in rows):
        raise ValueError("压测缺少标称场景 S1_nominal")
    warnings = []
    nominal_falls = []
    for row in rows:
        name = row["scenario"]
        falls, tracking, passed = row.get("falls"), row.get("tracking_collapsed"), row.get("passed")
        if (type(falls) is not int or not 0 <= falls <= row["steps"]
                or type(tracking) is not bool or type(passed) is not bool
                or passed != (falls == 0 and not tracking)):
            raise ValueError(f"{name} 的跌倒、跟踪或通过标记无效")
        if passed:
            continue
        detail = "无跌倒"
        if falls:
            detail = f"触发跌倒判据 {falls} 步"
            if row.get("first_fall") is not None:
                detail += f"（首次 step={row['first_fall']}）"
            if name.startswith(("S1_nominal_", "S1b_fast_")):
                nominal_falls.append(name)
        if tracking:
            detail += f"，跟踪误差超限（{row.get('collapse_reason') or '见压测报告'}）"
        warnings.append(f"{name}：{detail}")

    passed_count = len(rows) - len(warnings)
    if strict and warnings:
        raise ValueError(f"压测只通过 {passed_count}/{len(rows)} 个场景")
    if nominal_falls:
        raise ValueError(f"标称或低延迟场景触发跌倒：{', '.join(nominal_falls)}")
    if passed_count == 0:
        raise ValueError(f"压测 0/{len(rows)} 个场景通过")
    return tuple(warnings)


def verified_release(directory: Path, *, strict: bool = True) -> Release:
    """Read a consistent proof. Mixed generations of model, report and proof fail closed."""
    if not any((directory / n).is_file() for n in ("policy_contract.json", "policy.json")):
        raise ValueError("缺少策略描述文件")
    digest = file_sha256(directory / "policy.onnx")
    iteration = _final_iteration(directory, digest)
    report = directory / REPORT_NAME
    if not proof_path(report).is_file():
        raise ValueError("缺少绑定模型哈希的压测记录，请对该版本运行 --stress")
    proof = _document(proof_path(report))
    if (
        proof.get("schema") != "mozi.stress/v1"
        or proof.get("onnx_sha256") != digest
        or type(proof.get("iteration")) is not int
        or proof["iteration"] != iteration
    ):
        raise ValueError("压测记录与待发布 ONNX 的哈希或轮数不一致")
    data = report.read_bytes()
    report_hash = hashlib.sha256(data).hexdigest()
    if proof.get("report_sha256") != report_hash:
        raise ValueError("压测结果已改变，请重新压测")
    rows = json.loads(data)
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("缺少完整的压测场景结果")
    names = [row.get("scenario") for row in rows]
    if (
        not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
        or names != proof.get("scenarios")
    ):
        raise ValueError("压测场景缺失或重复")
    steps = proof.get("steps")
    if type(steps) is not int or steps < STRESS_STEPS or any(row.get("steps") != steps for row in rows):
        raise ValueError(f"发布压测每个场景至少需要 {STRESS_STEPS} 步")
    for key, limit in (("max_mae_rad", MAX_MAE_RAD), ("max_worst_joint_mae_deg", MAX_JOINT_MAE_DEG)):
        value = proof.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= limit:
            raise ValueError("发布压测的跟踪误差门槛已关闭或放宽")
    warnings = _assess_scenarios(rows, strict=strict)
    if strict:
        from .stress_scenarios import build_scenarios, resolve_stress_profile
        profile = resolve_stress_profile(directory / "policy.onnx")
        required = {case.name.split("_", 1)[0] for case in build_scenarios(profile)}
        covered = {name.split("_", 1)[0] for name in names}
        missing = sorted(required - covered)
        if missing:
            raise ValueError(f"压测尚未覆盖当前场景 {', '.join(missing)}，请用 sim2sim.py --stress 重新评估")
    return Release(iteration, digest, report_hash, len(rows), warnings)
