"""Self-contained CLI training entry for SuperMimic on MOZI V1.0.

Usage (from repository root):
    python tools/train_supermimic.py --motion_name=popping_c01
    python tools/train_supermimic.py --motion_name=popping_c01 --tmux
    python tools/train_supermimic.py                # interactive motion picker

Outputs are grouped by motion name and separated only by timestamp:
    rl/runs/<motion_name>/<YYYYMMDD_HHMMSS>/
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from . import CONTRACT_VERSION, TASK_NAME, robot
from .release import atomic_write, file_sha256
from .configs.actuator_cfg import min_action_history_len
from .configs.train_cfg import DEFAULT_TRAIN_LAUNCH, RECIPES, get_recipe

MOTION_ROOT: Path = robot.ROOT / "rl" / "tasks" / "supermimic" / "motion_reference"
RUNS_ROOT: Path = robot.ROOT / "rl" / "runs"

# Configure the default recipe and launch parameters in configs/train_cfg.py (DEFAULT_TRAIN_LAUNCH).
TRAIN_RECIPE: str = DEFAULT_TRAIN_LAUNCH.default_recipe


def _validate_motion_name(name: str) -> str:
    clean = name.strip()
    if not clean or "/" in clean or "\\" in clean or clean in (".", "..") or ".." in clean:
        raise ValueError(f"非法的 motion_name: {name!r}（不能包含路径分隔符或 '..'）")
    return clean


def _discover_motions(motion_root: Path) -> list[tuple[str, Path, bool]]:
    """Return sorted list of (motion_name, npz_or_dir_path, has_preview_mp4)."""
    items: list[tuple[str, Path, bool]] = []
    if not motion_root.is_dir():
        return items
    for entry in sorted(motion_root.iterdir()):
        if entry.is_dir():
            npzs = sorted(p for p in entry.glob("*.npz") if p.is_file())
            if not npzs:
                continue
            preferred = entry / f"{entry.name}.npz"
            target = preferred if preferred.is_file() else (npzs[0] if len(npzs) == 1 else entry)
            has_mp4 = any(entry.glob("*.mp4"))
            items.append((entry.name, target, has_mp4))
        elif entry.is_file() and entry.suffix == ".npz":
            items.append((entry.stem, entry, entry.with_suffix(".mp4").is_file()))
    return items


def _probe_npz_brief(path: Path) -> str:
    if path.is_dir():
        cnt = len(list(path.glob("*.npz")))
        return f"{cnt} clips"
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as z:
            frames = int(z["joint_pos"].shape[0]) if "joint_pos" in z.files else 0
            fps = float(np.asarray(z["fps"]).reshape(-1)[0]) if "fps" in z.files else 50.0
        if frames > 0 and fps > 0:
            return f"{frames:4d}f | {frames / fps:5.2f}s @ {fps:.0f}Hz"
    except Exception:
        pass
    return f"{path.stat().st_size / 1024:.0f} KB"


def _select_motion_interactively(motion_root: Path) -> tuple[str, Path]:
    items = _discover_motions(motion_root)
    print(f"\n请选择要训练的目标动作（目录: {motion_root}）:")
    if not items:
        print("  (当前目录下没有可用的 .npz 动作，请先运行 tools/motion_retarget.py 生成)")
        raise SystemExit(2)
    for i, (name, target, has_mp4) in enumerate(items, start=1):
        mp4_tag = "含预览mp4" if has_mp4 else "仅npz"
        print(f"  [{i}] {name:<32s} ({_probe_npz_brief(target)} | {mp4_tag})")

    prompt = f"\n请输入编号 (1-{len(items)})，q 退出: "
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
            if 1 <= idx <= len(items):
                name, target, _ = items[idx - 1]
                return name, target.resolve()
        print(f"请输入有效编号 1-{len(items)}。")


def _resolve_motion_by_name(name: str, motion_root: Path) -> tuple[str, Path]:
    clean = _validate_motion_name(name)
    motion_dir = motion_root / clean
    preferred_npz = motion_dir / f"{clean}.npz"
    if preferred_npz.is_file():
        return clean, preferred_npz.resolve()
    if motion_dir.is_dir():
        npzs = sorted(p for p in motion_dir.glob("*.npz") if p.is_file())
        if len(npzs) == 1:
            return clean, npzs[0].resolve()
        if npzs:
            return clean, motion_dir.resolve()
    direct_npz = motion_root / f"{clean}.npz"
    if direct_npz.is_file():
        return clean, direct_npz.resolve()
    available = [m for m, _, _ in _discover_motions(motion_root)]
    hint = f"可用动作: {available}" if available else "请先运行 tools/motion_retarget.py 生成动作"
    raise FileNotFoundError(f"在 {motion_root} 中未找到动作 {clean!r}（{hint}）")


def _infer_action_group(motion_source: Path) -> str:
    """Derive clean action directory name under rl/runs/<action>/."""
    if motion_source.is_dir():
        return _validate_motion_name(motion_source.name)
    parent = motion_source.parent
    try:
        if parent.parent.resolve() == MOTION_ROOT.resolve():
            return _validate_motion_name(parent.name)
    except Exception:
        pass
    return _validate_motion_name(motion_source.stem)


def _allocate_timestamp_run_dir(action_name: str, runs_root: Path = RUNS_ROOT) -> Path:
    """Allocate `rl/runs/<action_name>/<YYYYMMDD_HHMMSS>` without colliding."""
    action_dir = runs_root / action_name
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = action_dir / stamp
    suffix = 1
    while cand.exists() and any(cand.iterdir()):
        cand = action_dir / f"{stamp}_{suffix}"
        suffix += 1
    return cand.resolve()


def _check_gpu_vram(min_free_gb: float) -> None:
    if min_free_gb <= 0:
        return
    if not shutil.which("nvidia-smi"):
        return
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return
    if not out:
        return
    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return
    gpu_name, used_mib, free_mib, total_mib = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
    free_gb = free_mib / 1024.0
    print(
        f"[GPU] {gpu_name}: used={used_mib / 1024.0:.1f} GiB | "
        f"free={free_gb:.1f} GiB / {total_mib / 1024.0:.1f} GiB"
    )
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"GPU 空闲显存不足: 当前空闲 {free_gb:.1f} GiB < 阈值 {min_free_gb:.1f} GiB。"
            "请先确认 nvidia-smi 显存状态，或用 --min-free-vram-gb 0 跳过检查。"
        )


def _launch_in_tmux(action_name: str, run_dir: Path, raw_argv: list[str], motion_source: Path) -> Path:
    if not shutil.which("tmux"):
        raise RuntimeError("未找到 tmux，请先安装 tmux 或去掉 --tmux 直接前台运行。")

    session = f"train_{action_name}"
    existing = subprocess.run(
        ["tmux", "has-session", "-t", session],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if existing.returncode == 0:
        session = f"train_{action_name}_{run_dir.name}"

    # Rebuild child argv without --tmux and with resolved --motion / --run-dir so child needs no interaction.
    filtered: list[str] = []
    skip_next = False
    drop_flags = {"--tmux", "--motion_name", "--motion-name", "-n", "--motion", "--run-dir"}
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        key = tok.split("=", 1)[0]
        if key in drop_flags:
            if key != "--tmux" and "=" not in tok:
                skip_next = True
            continue
        filtered.append(tok)

    cmd_parts = [
        sys.executable,
        "-u",
        "-m",
        "rl.tasks.supermimic.train",
        "--motion",
        str(motion_source),
        "--run-dir",
        str(run_dir),
        *filtered,
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    shell_cmd = (
        f"cd {shlex.quote(str(robot.ROOT))} && "
        f"{shlex.join(cmd_parts)} 2>&1 | tee -a {shlex.quote(str(log_path))}"
    )
    subprocess.run(["tmux", "new-session", "-d", "-s", session, shell_cmd], check=True)
    print(f"[tmux] 已在后台会话 `{session}` 启动训练")
    print(f"[tmux] 输出目录 : {run_dir}")
    print(f"[tmux] 日志文件 : {log_path}")
    print(f"[tmux] 查看进度 : tmux attach -t {session}")
    return run_dir


def snapshot_supermimic(directory: Path) -> dict[str, str]:
    """Snapshot `rl/tasks/supermimic/`, `model/`, and BAM JSON with SHA256."""
    hashes: dict[str, str] = {}
    root = robot.ROOT
    packages = (
        "rl/tasks/supermimic",
        "model/mjcf",
    )
    for pkg in packages:
        for source in sorted((root / pkg).rglob("*")):
            if (
                not source.is_file()
                or source.suffix not in (".py", ".json", ".xml", ".md")
                or "__pycache__" in source.parts
                or "tests" in source.relative_to(root).parts
            ):
                continue
            rel = source.relative_to(root)
            target = directory / "source" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            hashes[rel.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()

    for rel_str in ("bam/1910_hd1910A_sts3215.json", "rl/policy_manifest.py", "rl/core/actuator.py", "rl/core/sts3215.py"):
        source = root / rel_str
        if source.is_file():
            target = directory / "source" / rel_str
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            hashes[rel_str] = hashlib.sha256(source.read_bytes()).hexdigest()
    return hashes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train SuperMimic on MOZI V1.0（产物按 rl/runs/<motion_name>/<timestamp>/ 组织）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--motion_name",
        "--motion-name",
        "-n",
        dest="motion_name",
        type=str,
        default=None,
        help="motion_reference 下的动作目录名（自动定位 <motion_name>/<motion_name>.npz）",
    )
    p.add_argument(
        "--motion",
        type=str,
        default=None,
        help="可选：直接传 50 Hz .npz / 目录 / JSON 清单路径（也支持传 motion_reference 下的动作短名）",
    )
    p.add_argument(
        "--demo-motion",
        action="store_true",
        help="Generate a 3.0s procedural MOZI V1.0 demo NPZ into run_dir for dry-run / smoke testing",
    )
    p.add_argument("--recipe", choices=tuple(RECIPES), default=TRAIN_RECIPE)
    p.add_argument(
        "--cyclic",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_TRAIN_LAUNCH.cyclic,
        help="Enable seamless cyclic clip looping (use --no-cyclic to disable)",
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="显式指定输出目录；省略则自动生成 rl/runs/<motion_name>/<YYYYMMDD_HHMMSS>",
    )
    p.add_argument("--run-name", type=str, default=None, help="运行名（默认 <motion_name>_<timestamp>）")
    p.add_argument("--num-envs", type=int, default=DEFAULT_TRAIN_LAUNCH.num_envs)
    p.add_argument("--iterations", type=int, default=DEFAULT_TRAIN_LAUNCH.iterations)
    p.add_argument("--save-interval", type=int, default=DEFAULT_TRAIN_LAUNCH.save_interval)
    p.add_argument("--log-interval", type=int, default=DEFAULT_TRAIN_LAUNCH.log_interval)
    p.add_argument("--seed", type=int, default=DEFAULT_TRAIN_LAUNCH.seed)
    p.add_argument("--wm-batch-size", type=int, default=DEFAULT_TRAIN_LAUNCH.wm_batch_size)
    p.add_argument("--wm-num-batches", type=int, default=DEFAULT_TRAIN_LAUNCH.wm_num_batches)
    p.add_argument("--wm-horizon", type=int, default=None)
    p.add_argument("--policy-batch-size", type=int, default=DEFAULT_TRAIN_LAUNCH.policy_batch_size)
    p.add_argument("--policy-horizon", type=int, default=None)
    p.add_argument("--replay-ratio", type=float, default=DEFAULT_TRAIN_LAUNCH.replay_ratio)
    p.add_argument("--buffer-size", type=int, default=DEFAULT_TRAIN_LAUNCH.buffer_size)
    p.add_argument("--action-history-len", type=int, default=None)
    p.add_argument(
        "--delay-min-lag",
        type=int,
        default=DEFAULT_TRAIN_LAUNCH.delay_min_lag,
        help="Override BAM min delay in physics substeps (1 substep = 4 ms)",
    )
    p.add_argument(
        "--delay-max-lag",
        type=int,
        default=DEFAULT_TRAIN_LAUNCH.delay_max_lag,
        help="Override BAM max delay in physics substeps (1 substep = 4 ms)",
    )
    p.add_argument(
        "--delay-nominal-lag",
        type=int,
        default=DEFAULT_TRAIN_LAUNCH.delay_nominal_lag,
        help="Override nominal BAM delay lag pinned with --delay-nominal-prob",
    )
    p.add_argument(
        "--delay-nominal-prob",
        type=float,
        default=DEFAULT_TRAIN_LAUNCH.delay_nominal_prob,
        help="Override fraction of envs pinned to nominal delay [0.0, 1.0]",
    )
    p.add_argument(
        "--wm-action-drop-prob",
        type=float,
        default=None,
        help="Override WorldModelEnv action-drop probability [0.0, 1.0]",
    )
    p.add_argument(
        "--wm-frame-skip-prob",
        type=float,
        default=None,
        help="Override WorldModelEnv frame-skip probability [0.0, 1.0]",
    )
    p.add_argument(
        "--actor-imu-lag-max",
        type=int,
        default=None,
        help="Override Actor max IMU lag in 20 ms policy steps (>= 0)",
    )
    p.add_argument(
        "--actor-jvel-lag-max",
        type=int,
        default=None,
        help="Override Actor max joint_vel (Present Speed) lag in 20 ms policy steps (>= 0)",
    )
    p.add_argument("--kp-legs", type=float, default=None, help="Override BAM nominal Kp for the 12 leg joints")
    p.add_argument("--kp-others", type=float, default=None, help="Override BAM nominal Kp for arms + head")
    p.add_argument("--load-world-model", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--no-randomization", action="store_true")
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument(
        "--tmux",
        action="store_true",
        help="自动查显存后在独立 tmux 后台会话中启动训练（防 SSH 断连）",
    )
    p.add_argument(
        "--min-free-vram-gb",
        type=float,
        default=DEFAULT_TRAIN_LAUNCH.min_free_vram_gb,
        help="开训前最低空闲显存门槛（GiB，设为 0 关闭检查）",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs, motion, and snapshots without allocating a GPU",
    )
    return p


def main(argv: list[str] | None = None) -> Path:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if min(args.num_envs, args.iterations, args.save_interval, args.log_interval) < 1:
        parser.error("num-envs, iterations, save-interval and log-interval must be positive")
    provided_motion_flags = sum(bool(x) for x in (args.motion_name, args.motion, args.demo_motion))
    if provided_motion_flags > 1:
        parser.error("Pass at most one of --motion_name, --motion, or --demo-motion")

    # Resolve the reference motion.
    action_name: str
    motion_source: Path | None = None
    if args.demo_motion:
        action_name = "demo_motion"
    elif args.motion_name:
        action_name, motion_source = _resolve_motion_by_name(args.motion_name, MOTION_ROOT)
    elif args.motion:
        cand = Path(args.motion).expanduser()
        if cand.exists():
            motion_source = cand.resolve()
            action_name = _infer_action_group(motion_source)
        else:
            action_name, motion_source = _resolve_motion_by_name(args.motion, MOTION_ROOT)
    else:
        action_name, motion_source = _select_motion_interactively(MOTION_ROOT)

    # Allocate rl/runs/<motion_name>/<YYYYMMDD_HHMMSS> unless an output directory was supplied.
    if args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty run directory {run_dir}; choose a new --run-dir"
            )
    else:
        run_dir = _allocate_timestamp_run_dir(action_name, RUNS_ROOT)

    # Check free GPU memory and optionally launch under tmux.
    if not args.dry_run:
        _check_gpu_vram(args.min_free_vram_gb)
    if args.tmux:
        if args.dry_run:
            parser.error("--tmux cannot be combined with --dry-run")
        if args.demo_motion or motion_source is None:
            parser.error("--tmux requires a real motion (--motion_name or --motion)")
        return _launch_in_tmux(action_name, run_dir, raw_argv, motion_source)

    rec = get_recipe(args.recipe)
    try:
        rec = rec.with_overrides(
            delay_min_lag=args.delay_min_lag,
            delay_max_lag=args.delay_max_lag,
            delay_nominal_lag=args.delay_nominal_lag,
            delay_nominal_prob=args.delay_nominal_prob,
            kp_fw_legs=args.kp_legs,
            kp_fw_others=args.kp_others,
            action_history_len=args.action_history_len,
            wm_action_drop_prob=args.wm_action_drop_prob,
            wm_frame_skip_prob=args.wm_frame_skip_prob,
            actor_imu_lag_max=args.actor_imu_lag_max,
            actor_jvel_lag_max=args.actor_jvel_lag_max,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.action_history_len is not None:
        min_k = min_action_history_len(rec.delay_max_lag, robot.DECIMATION)
        if args.action_history_len < min_k:
            print(
                f"[WARN] action_history_len={args.action_history_len} < recommended {min_k} "
                f"for delay_max_lag={rec.delay_max_lag} ({rec.delay_max_lag * robot.DT * 1000:.0f} ms)"
            )
    run_dir.mkdir(parents=True, exist_ok=True)

    from .motion import MotionLibrary, save_procedural_demo_motion
    from .runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
    from .tasks.env_cfgs import gencoord_env_cfg

    if args.demo_motion:
        motion_source = save_procedural_demo_motion(
            run_dir / "demo_motion.npz", kind="squat_wave", duration_s=3.0
        )
    assert motion_source is not None

    default_run_name = (
        f"{action_name}_{run_dir.name}" if args.run_dir is None else run_dir.name
    )
    resolved_run_name = args.run_name or default_run_name

    step_ms = robot.DT * 1000.0
    nom_lag = rec.resolved_delay_nominal_lag()
    print(f"[train] 动作名称 : {action_name}")
    print(f"[train] 动作文件 : {motion_source}")
    print(f"[train] 输出目录 : {run_dir}")
    print(
        f"[train] 训练配置 : recipe={args.recipe}, cyclic={args.cyclic}, "
        f"num_envs={args.num_envs}, iterations={args.iterations}, "
        f"buffer={args.buffer_size}, policy_bs={args.policy_batch_size}"
    )
    print(
        f"[train] 延迟/故障: delay={rec.delay_min_lag}..{rec.delay_max_lag} substeps "
        f"({rec.delay_min_lag * step_ms:.0f}..{rec.delay_max_lag * step_ms:.0f} ms, "
        f"nominal={nom_lag}/{nom_lag * step_ms:.0f} ms @ {rec.delay_nominal_prob:.0%}), "
        f"WM K={rec.action_history_len}, drop={rec.wm_action_drop_prob:.2f}, "
        f"skip={rec.wm_frame_skip_prob:.2f}, imu_lag<={rec.actor_imu_lag_max}, "
        f"jvel_lag<={rec.actor_jvel_lag_max}, jvel_scale={rec.actor_jvel_scale_range}, "
        f"yaw_drift=+-{rec.actor_yaw_drift_rad:.2f}rad, vin={rec.vin_range}"
    )

    # Validate motion library on CPU before touching GPU.
    checked_motion = MotionLibrary(motion_source, device="cpu", cyclic=args.cyclic)
    env_cfg = gencoord_env_cfg(
        motion_source,
        num_envs=args.num_envs,
        recipe=rec,
        randomize=not args.no_randomization,
        play=False,
        cyclic=args.cyclic,
    )
    env_cfg.seed = args.seed

    runner_cfg = SuperMimicRunnerCfg.from_recipe(
        rec,
        max_iterations=args.iterations,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        run_dir=str(run_dir),
        run_name=resolved_run_name,
    )
    runner_cfg.use_wandb = args.use_wandb
    runner_cfg.buffer_size = args.buffer_size
    runner_cfg.replay_ratio = args.replay_ratio
    runner_cfg.wm.batch_size = args.wm_batch_size
    runner_cfg.wm.num_batches = args.wm_num_batches
    if args.wm_horizon is not None:
        runner_cfg.wm.horizon = args.wm_horizon
    runner_cfg.policy.batch_size = args.policy_batch_size
    if args.policy_horizon is not None:
        runner_cfg.policy.horizon = args.policy_horizon
    if args.action_history_len is not None:
        runner_cfg.action_history_len = args.action_history_len
    if args.load_world_model is not None:
        runner_cfg.load_world_model = str(args.load_world_model.expanduser().resolve())
    if args.resume is not None:
        runner_cfg.resume_dir = str(args.resume.expanduser().resolve())

    # Persist resolved configs, snapshots, and provenance manifest.
    from mjlab.utils.os import dump_yaml

    dump_yaml(run_dir / "env.yaml", asdict(env_cfg))
    dump_yaml(run_dir / "runner.yaml", asdict(runner_cfg))
    (run_dir / "model_audit.json").write_text(json.dumps(robot.audit(), indent=2) + "\n")

    versions = {}
    for pkg_name in (
        "torch",
        "mujoco",
        "mujoco-warp",
        "warp-lang",
        "mjlab",
        "rsl-rl-lib",
        "better-actuator-models",
        "tensordict",
        "onnxruntime",
    ):
        try:
            versions[pkg_name] = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg_name] = "missing"

    import bam.mjlab
    import bam.mujoco

    bam_hashes = {
        mod.__name__: hashlib.sha256(Path(inspect.getfile(mod)).read_bytes()).hexdigest()
        for mod in (bam.mjlab, bam.mujoco)
    }

    manifest = {
        "task": TASK_NAME,
        "contract_version": CONTRACT_VERSION,
        "recipe": rec.to_dict(),
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "robot": robot.MODEL_ID,
        "motion_name": action_name,
        "motion_source": str(motion_source),
        "motion_clips": list(checked_motion.clip_names),
        "motion_frames": checked_motion.time_step_total,
        "motion_sha256": checked_motion.sha256,
        "versions": versions,
        "bam_source_sha256": bam_hashes,
        "source_sha256": snapshot_supermimic(run_dir),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (run_dir / "motor.json").write_text(
        json.dumps(
            {
                "profile": robot.BAM_JSON.stem,
                "params_sha256": file_sha256(robot.BAM_JSON),
                "params": json.loads(robot.BAM_JSON.read_text()),
                "kp_fw": rec.kp_fw_others,
                "kp_fw_legs": rec.kp_fw_legs,
                "kp_fw_others": rec.kp_fw_others,
                "kp_fw_per_joint": dict(
                    zip(robot.JOINTS, robot.kp_fw_per_policy_joint(act_cfg=rec.actuator))
                ),
                "delay_min_lag": rec.delay_min_lag,
                "delay_max_lag": rec.delay_max_lag,
                "delay_nominal_lag": nom_lag,
                "delay_nominal_ms": nom_lag * step_ms,
                "delay_min_ms": rec.delay_min_lag * step_ms,
                "delay_max_ms": rec.delay_max_lag * step_ms,
                "randomization_enabled": not args.no_randomization,
            },
            indent=2,
        )
        + "\n"
    )

    state: dict = {
        "status": "configured" if args.dry_run else "initializing",
        "task": TASK_NAME,
        "recipe": args.recipe,
        "robot": robot.MODEL_ID,
        "motion_name": action_name,
        "hardware_validated": False,
    }

    def write_status() -> None:
        atomic_write(run_dir / "status.json", (json.dumps(state, indent=2) + "\n").encode())

    write_status()
    if args.dry_run:
        print(f"[INFO] SuperMimic configuration validated (dry-run): {run_dir}")
        return run_dir

    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SuperMimic training")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    env = None
    runner = None
    try:
        env = ManagerBasedRlEnv(env_cfg, device="cuda:0")
        # Required by BamActuator and per-env contact/inertia DR on MuJoCo Warp.
        expand_fields = ["dof_frictionloss", "dof_damping"]
        if not args.no_randomization:
            if rec.foot_friction_bimodal:
                expand_fields.append("geom_friction")
            if rec.foot_solref_tc_range is not None and rec.foot_solref_dr_range is not None:
                expand_fields.append("geom_solref")
            if rec.body_inertia_scale_range is not None:
                expand_fields.append("body_inertia")
        env.sim.expand_model_fields(tuple(expand_fields))
        wrapped = RslRlVecEnvWrapper(env, clip_actions=robot.ACTION_CLIP)
        runner = SuperMimicRunner(wrapped, runner_cfg, log_dir=run_dir, device="cuda:0")
        state["status"] = "training"
        write_status()
        runner.run()
        state["status"] = "trained_candidate"
    except KeyboardInterrupt:
        state["status"] = "interrupted_candidate"
        print("[WARN] Interrupted; saving candidate checkpoints and ONNX policy.")
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        try:
            if runner is not None and state["status"] != "failed":
                runner.save_checkpoint(export_onnx=True)
                onnx = run_dir / "policy.onnx"
                if state["status"] == "trained_candidate" and onnx.is_file():
                    state.update(iteration=args.iterations, onnx_sha256=file_sha256(onnx))
        except Exception as exc:
            state.update(status="export_failed", error=repr(exc))
            raise
        finally:
            write_status()
            if env is not None:
                env.close()

    print(f"[INFO] SuperMimic training finished: {run_dir / 'policy.onnx'}")
    return run_dir


if __name__ == "__main__":
    main()
