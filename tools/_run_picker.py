"""Shared run & policy.onnx resolver for `rl/runs/<motion_name>/<timestamp>/`.

Used by `tools/sim2sim.py` and `rl/tasks/supermimic/eval_sim2real.py` so every
tool shares the same `--motion_name=`, `--run=`, `--onnx`, and interactive picker UX.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_ROOT = REPO_ROOT / "rl" / "runs"


def _run_brief(run_dir: Path) -> str:
    parts: list[str] = []
    status_file = run_dir / "status.json"
    if status_file.is_file():
        try:
            st = json.loads(status_file.read_text(encoding="utf-8")).get("status")
            if st:
                parts.append(str(st))
        except Exception:
            pass
    stress_file = run_dir / "sim2real_stress_report.json"
    if stress_file.is_file():
        try:
            rows = json.loads(stress_file.read_text(encoding="utf-8"))
            if isinstance(rows, list) and rows:
                passed = sum(1 for r in rows if r.get("passed"))
                parts.append(f"stress {passed}/{len(rows)}")
        except Exception:
            pass
    ckpts_dir = run_dir / "checkpoints"
    if ckpts_dir.is_dir():
        n_ckpts = len(list(ckpts_dir.glob("policy_iter*.onnx")))
        if n_ckpts:
            parts.append(f"+{n_ckpts} ckpts")
    return " | ".join(parts) if parts else "ready"


def discover_policy_runs(runs_root: Path = DEFAULT_RUNS_ROOT) -> list[tuple[str, str, Path]]:
    """Return sorted list of ``(motion_name, run_label, policy_onnx_path)``, newest first per motion."""
    if not runs_root.is_dir():
        return []
    found: list[tuple[str, str, Path]] = []
    for entry in sorted(runs_root.iterdir()):
        if not entry.is_dir():
            continue
        # Layout A (canonical): rl/runs/<motion_name>/<YYYYMMDD_HHMMSS>/policy.onnx
        sub_runs = [
            sub
            for sub in sorted(entry.iterdir(), reverse=True)
            if sub.is_dir() and (sub / "policy.onnx").is_file()
        ]
        if sub_runs:
            for sub in sub_runs:
                found.append((entry.name, sub.name, (sub / "policy.onnx").resolve()))
            continue
        # Layout B (legacy flat): rl/runs/<run_name>/policy.onnx
        if (entry / "policy.onnx").is_file():
            found.append((entry.name, "(direct)", (entry / "policy.onnx").resolve()))
    return found


def resolve_policy_onnx(
    *,
    onnx: str | Path | None = None,
    motion_name: str | None = None,
    run_id: str | None = None,
    runs_root: Path = DEFAULT_RUNS_ROOT,
) -> Path:
    """Resolve a target `policy.onnx` from `--onnx`, `--motion_name` (+ `--run`), or interactive prompt."""
    if onnx:
        cand = Path(onnx).expanduser()
        if not cand.is_absolute() and not cand.exists():
            cand = REPO_ROOT / cand
        if cand.is_dir() and (cand / "policy.onnx").is_file():
            cand = cand / "policy.onnx"
        if not cand.is_file():
            raise FileNotFoundError(f"找不到 ONNX 模型文件: {onnx}")
        return cand.resolve()

    runs = discover_policy_runs(runs_root)
    if motion_name:
        clean = motion_name.strip()
        matched = [r for r in runs if r[0] == clean]
        if not matched:
            avail = sorted({r[0] for r in runs})
            hint = f"已有训练动作: {avail}" if avail else f"{runs_root} 下暂无已导出的 policy.onnx"
            raise FileNotFoundError(f"未找到动作 {clean!r} 的训练模型（{hint}）")
        if run_id:
            by_id = [r for r in matched if r[1] == run_id or r[1].startswith(run_id)]
            if not by_id:
                avail_ids = [r[1] for r in matched]
                raise FileNotFoundError(f"动作 {clean!r} 下未找到时间目录 {run_id!r}（可选: {avail_ids}）")
            return by_id[0][2]
        return matched[0][2]  # newest timestamp

    if not runs:
        raise FileNotFoundError(
            f"{runs_root} 下未找到任何已导出的 policy.onnx；"
            "请先运行 tools/train_supermimic.py 训练，或通过 --onnx 显式指定模型路径。"
        )

    print(f"\n请选择要测试的训练模型（目录: {runs_root}）:")
    for i, (mname, rlabel, onnx_path) in enumerate(runs, start=1):
        print(f"  [{i}] {mname:<24s} / {rlabel:<16s} ({_run_brief(onnx_path.parent)})")

    prompt = f"\n请输入编号 (1-{len(runs)})，或直接输入 policy.onnx 路径 (q 退出): "
    while True:
        try:
            choice = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消。")
            raise SystemExit(130)
        if not choice:
            continue
        if choice.lower() in ("q", "quit", "exit"):
            print("已取消。")
            raise SystemExit(0)
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(runs):
                return runs[idx - 1][2]
            print(f"编号超出范围，请输入 1-{len(runs)}。")
            continue
        try:
            return resolve_policy_onnx(onnx=choice, runs_root=runs_root)
        except FileNotFoundError as exc:
            print(exc)
