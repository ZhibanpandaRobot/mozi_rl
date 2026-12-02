#!/usr/bin/env python3
"""MOZI V1.0 Interactive Motion Retargeting Tool (19 DOF incl. head).

Usage:
    python tools/motion_retarget.py --motion_name=popping_dance --dir=tools/sample_motion
    python tools/motion_retarget.py --motion_name=popping_dance
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent #mozi_rl

# ============================================================================
# Default input motion and retargeting settings. Command-line arguments take precedence.
# ============================================================================
MOTION_PATH: str = str(TOOLS_DIR / "sample_motion")
OUT_ROOT: Path = REPO_ROOT / "rl/tasks/supermimic/motion_reference"
MJCF_PATH: Path = REPO_ROOT / "model/mjcf/robot_moziv1.0.xml"
SCENE_PATH: Path = REPO_ROOT / "model/mjcf/scene_moziv1.0.xml"

HEAD_MODE: str = "track"       # "track" | "zero"
LOOP_MODE: str = "stand"       # "stand" | "cycle" | "none"
PAD_S: float = 0.8
SPEED: float = 0.85
ARM_BOOST: float = 1.00
AUTO_REPAIR: bool = True
START_S: float = 0.0
DURATION_S: float | None = None  # None keeps the entire motion. A positive duration crops the clip in seconds.
SHORT_CLIP_S: float = 3.0      # Loop short source clips below the threshold with seamless transitions.
MIN_DURATION_S: float = 12.8   # Minimum duration after tiling a short clip in seconds. A nonpositive value disables tiling.
TARGET_FPS: float = 50.0
STATIC_CAM: bool = True        # A fixed camera is the default. Set False to enable moving-camera recovery.
DEVICE: str = "auto"           # "auto" | "cuda" | "cpu"

GVHMR_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SUPPORTED_EXTS = GVHMR_EXTS | {".bvh", ".pkl", ".npz"}


def _probe_motion_brief(path: Path) -> str:
    size_bytes = path.stat().st_size
    size_str = f"{size_bytes / (1024 * 1024):5.1f} MB" if size_bytes >= 1024 * 1024 else f"{size_bytes / 1024:5.0f} KB"
    ext = path.suffix.lower()
    if ext in GVHMR_EXTS:
        try:
            import cv2
            cap = cv2.VideoCapture(str(path))
            fps, frames = cap.get(cv2.CAP_PROP_FPS) or 0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            if fps > 0 and frames > 0:
                return f"{size_str} | {frames / fps:5.1f}s | {w}x{h}"
        except Exception:
            pass
    elif ext == ".bvh":
        try:
            head = path.read_text(encoding="utf-8-sig", errors="ignore")
            m = re.search(r"Frames:\s*(\d+)\s*Frame\s+Time:\s*([\d.eE+\-]+)", head)
            if m:
                n_f, dt = int(m.group(1)), float(m.group(2))
                if dt > 0 and n_f > 0:
                    return f"{size_str} | {(n_f - 1) * dt:5.1f}s | BVH {1.0 / dt:.0f}Hz"
        except Exception:
            pass
        return f"{size_str} | BVH"
    elif ext in (".pkl", ".npz"):
        return f"{size_str} | {ext.lstrip('.').upper()}"
    return size_str


def _resolve_input_path(raw: str, fallback_dir: Path | None = None) -> Path:
    cand = Path(raw).expanduser()
    if cand.exists():
        return cand.resolve()
    if fallback_dir is not None and (in_dir := fallback_dir / raw).exists():
        return in_dir.resolve()
    raise FileNotFoundError(f"找不到输入动作/目录: {raw}")


def _select_motion_interactively(motion_dir: Path) -> Path:
    items = sorted(p for p in motion_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS) if motion_dir.is_dir() else []
    print(f"\n请选择目标重定向动作（目录: {motion_dir}）:")
    for i, mp in enumerate(items, start=1):
        print(f"  [{i:2d}] {mp.name:<38s} ({_probe_motion_brief(mp)})")
    if not items:
        print(f"  (当前目录下没有支持的动作文件 {sorted(SUPPORTED_EXTS)}，请直接输入路径)")

    prompt = f"\n请输入编号 (1-{len(items)})，或直接输入文件路径 (q 退出): " if items else "\n请输入动作文件路径 (q 退出): "
    while True:
        choice = input(prompt).strip()
        if not choice:
            continue
        if choice.lower() in ("q", "quit", "exit"):
            raise SystemExit(0)
        if choice.isdigit() and items and 1 <= int(choice) <= len(items):
            return items[int(choice) - 1].resolve()
        picked = _resolve_input_path(choice, motion_dir)
        if picked.is_file() and picked.suffix.lower() in SUPPORTED_EXTS:
            return picked
        print(f"请输入有效文件（支持 {sorted(SUPPORTED_EXTS)}）: {picked}")


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _print_clip_card(clip_name: str, report: dict, npz_path: Path, mp4_path: Path | None) -> None:
    sc, bd, m, fl, s = report["score"], report["score"]["breakdown"], report["metrics"], report["fluidity"], report["summary"]
    dyn, fi, lc = report.get("dynamics", {}), report.get("fidelity", {}), report.get("loop_continuity", {})
    bar = "=" * 76
    print(f"\n{bar}")
    print(f"  动作名称 : {clip_name}  ({s['frames']} 帧 / {s['duration_s']:.2f}s @ {s['fps']:.0f}Hz, {s['num_dof']} DOF, head={s['head_mode']}, loop={lc.get('loop_mode', '-')})")
    print(f"  综合评分 : {sc['total']:.1f} / 100  [{sc['grade']}级]")
    print(f"  训练建议 : {sc['recommendation_cn']}")
    print(f"  四维得分 : 物理 {bd['physics_25']:.1f}/25 | 流畅 {bd['fluidity_25']:.1f}/25 | 稳定 {bd['stability_25']:.1f}/25 | 保真 {bd['fidelity_25']:.1f}/25")
    print(
        f"  关键指标 : max_qd={m['max_joint_speed_rad_s']:.2f}(腿{m['max_leg_speed_rad_s']:.2f}) rad/s | 自碰撞={m['self_collision_frames']} 帧 | "
        f"滑步={m['stance_skating_p98_m_s']:.3f} m/s | 搓地Yaw={m['stance_yaw_scrub_p98_rad_s']:.2f} rad/s(累计{m['stance_yaw_scrub_cum_deg']:.0f}°)"
    )
    print(
        f"             CoM稳态={m['com_inside_support_ratio']*100:.1f}% | 单脚CoM(P90)={m['single_com_offset_p90_m']*100:.1f} cm | "
        f"腿acc(P99)={fl['leg_acc_p99_rad_s2']:.1f} rad/s² | 高频(>6Hz)={fl['body_qd_hf6hz_ratio']*100:.2f}% | 头部=[{s['head_range_deg'][0]:+.1f}°, {s['head_range_deg'][1]:+.1f}°]"
    )
    if m.get("flight_frames", 0) > 0:
        print(
            f"  腾空跳跃 : {m['flight_frames']} 帧 ({m['flight_duration_s']:.2f}s, {m['jump_count']} 次起跳) | "
            f"最大双脚离地={m['max_jump_clearance_m']*100:.1f} cm"
        )
    if dyn:
        print(
            f"  动力学体检 : ZMP稳态={dyn['zmp_inside_support_ratio']*100:.1f}% | 需摩擦μ(P98)={dyn['friction_req_p98']:.2f} | "
            f"峰值力矩={dyn['peak_joint_torque_nm']:.2f}Nm({dyn['peak_torque_joint']}) | 负载P98={dyn['torque_utilization_p98']*100:.0f}% | "
            f"预估最低压={dyn['est_min_vin_v']:.2f}V | 最长单脚={dyn['max_single_stance_s']:.2f}s"
        )
    if lc:
        cyc_tag = "无缝循环就绪 ✓" if lc.get("cyclic_ready") else "首尾未闭环"
        print(
            f"  循环衔接 : {cyc_tag} | 首尾静站={lc.get('stand_hold_start_frames', 0)}/{lc.get('stand_hold_end_frames', 0)} 帧 | "
            f"Δq_max={lc['seam_max_joint_diff_deg']:.2f}° | Δqd_max={lc['seam_max_vel_diff_rad_s']:.3f} rad/s | Δz={lc['seam_root_z_diff_mm']:.2f} mm"
        )
    if fi:
        print(f"  保真误差 : IM_RMSE={fi['interaction_mesh_rmse_m']*1000:.1f} mm | LM_RMSE={fi['landmark_rmse_m']*1000:.1f} mm | Foot_RMSE={fi['foot_rmse_m']*1000:.1f} mm")
    if sc["red_lines"]:
        print("  [红线拦截]")
        for item in sc["red_lines"]:
            print(f"    ! {item}")
    if sc.get("suggestions"):
        print("  [调优建议]")
        for tip in sc["suggestions"]:
            print(f"    - {tip}")
    print(f"  输出目录 : {npz_path.parent}")
    print(f"  目标 NPZ : {npz_path}")
    if mp4_path is not None:
        print(f"  预览 MP4 : {mp4_path}")
    print(f"{bar}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MOZI V1.0 19-DOF 交互式动作重定向工具（输出至 supermimic/motion_reference/<motion_name>/）",
        epilog="安全提示：.pkl 输入通过 Python pickle 加载，视频模式依赖上游 GVHMR 权重；请仅加载可信来源的动作与权重文件（见 docs/zh/安全指南.md）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("motion", nargs="?", default=None, help="可选：覆盖脚本顶部 MOTION_PATH（可传动作文件或目录）")
    p.add_argument("--motion_name", "--motion-name", "-n", dest="motion_name", default=None, help="输出目录名（在 rl/tasks/supermimic/motion_reference/<motion_name>/ 下生成 npz 和 mp4）")
    p.add_argument("--dir", "--motion-path", dest="motion_dir_or_file", type=str, default=None, help="目标动作目录或单个动作文件路径")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT, help="motion_reference 根目录")
    p.add_argument("--start", "-s", type=float, default=START_S, help="裁剪起始时间（秒）")
    p.add_argument("--duration", "-d", type=float, default=DURATION_S if DURATION_S is not None else -1.0, help="裁剪时长（秒）；<= 0 表示保留到结尾")
    p.add_argument("--min-duration", type=float, default=MIN_DURATION_S, help="源片段 <3s 时自动无缝循环拼接到的最小时长（秒）；<=0 关闭")
    p.add_argument("--speed", type=float, default=SPEED, help="动作播放速度倍率")
    p.add_argument("--head-mode", choices=("track", "zero"), default=HEAD_MODE, help="头部自由度模式")
    p.add_argument("--loop-mode", choices=("stand", "cycle", "none"), default=LOOP_MODE, help="首尾闭环模式")
    p.add_argument("--pad-s", type=float, default=PAD_S, help="stand/cycle 过渡时长（秒）")
    p.add_argument("--arm-boost", type=float, default=ARM_BOOST, help="上肢/头部表现力倍率")
    p.add_argument("--fps", type=float, default=TARGET_FPS, help="导出帧率 (Hz)")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default=DEVICE, help="推理设备")
    p.add_argument("--moving-cam", action="store_true", default=not STATIC_CAM, help="GVHMR 启用运镜/跟拍模式（默认关闭）")
    p.add_argument("--no-auto-repair", action="store_true", default=not AUTO_REPAIR, help="关闭自动二遍修复")
    p.add_argument("--no-preview", action="store_true", help="仅导出 NPZ，不渲染预览 MP4")
    p.add_argument("--verbose", action="store_true", help="打印 PyRoki/jaxls 迭代详情")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    default_dir = Path(MOTION_PATH).expanduser()
    fallback_dir = default_dir if default_dir.is_dir() else default_dir.parent
    resolved_target = _resolve_input_path(args.motion_dir_or_file or args.motion or MOTION_PATH, fallback_dir=fallback_dir)

    interactive_pick = resolved_target.is_dir()
    src_path = _select_motion_interactively(resolved_target) if interactive_pick else resolved_target

    if args.motion_name and args.motion_name.strip():
        motion_name = Path(args.motion_name.strip()).name
    elif interactive_pick:
        raw_name = input(f"请输入输出目录名 motion_name [回车默认: {src_path.stem}]: ").strip()
        motion_name = Path(raw_name or src_path.stem).name
    else:
        motion_name = src_path.stem

    target_dir = args.out_root.expanduser().resolve() / motion_name
    npz_path = target_dir / f"{motion_name}.npz"
    mp4_path = None if args.no_preview else target_dir / f"{motion_name}.mp4"

    if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    warnings.filterwarnings("ignore", message=r".*os\.fork\(\).*", category=RuntimeWarning)

    import numpy as np
    from retarget_core.exporter import export_supermimic_npz
    from retarget_core.interaction_mesh import build_retarget_targets
    from retarget_core.loaders import load_any_motion, resample_human_clip
    from retarget_core.preview import render_motion_preview
    from retarget_core.pyroki_solver import MoziPyRokiRetargeter, SolverWeights
    from retarget_core.robot_model import load_moziv1_model
    from retarget_core.scoring import build_repair_plan, evaluate_motion_npz

    device = _resolve_device(args.device)
    duration_s = None if args.duration is None or args.duration <= 0 else float(args.duration)
    target_dir.mkdir(parents=True, exist_ok=True)

    uses_gvhmr = src_path.suffix.lower() in GVHMR_EXTS
    backend_tag = f"gvhmr({'moving_cam' if args.moving_cam else 'static_cam'})" if uses_gvhmr else f"mocap({src_path.suffix.lower().lstrip('.')})"
    print(f"\n[retarget] 源动作   : {src_path}")
    print(f"[retarget] 输出目录 : {target_dir}")
    print(
        f"[retarget] 参数     : backend={backend_tag}, "
        f"head={args.head_mode}, loop={args.loop_mode}, "
        f"speed={args.speed}, start={args.start}s, duration={duration_s or 'all'}s, device={device}"
    )

    max_motion_s = float(args.start + duration_s + 1.5) if (duration_s is not None and uses_gvhmr) else None
    human_raw = load_any_motion(src_path, device=device, max_motion_seconds=max_motion_s, static_cam=not args.moving_cam)

    robot = load_moziv1_model(mjcf_path=MJCF_PATH, scene_path=SCENE_PATH)
    retargeter = MoziPyRokiRetargeter(robot)
    weights = SolverWeights()

    def _is_better(cand: dict, base: dict) -> bool:
        c_red, b_red = len(cand["score"]["red_lines"]), len(base["score"]["red_lines"])
        if c_red != b_red:
            return c_red < b_red
        c_tau, b_tau = cand["dynamics"]["torque_utilization_p98"], base["dynamics"]["torque_utilization_p98"]
        if (b_tau > 0.95) != (c_tau > 0.95):
            return c_tau <= 0.95
        if max(b_tau, c_tau) > 0.95 and abs(c_tau - b_tau) > 0.015:
            return c_tau < b_tau
        return float(cand["score"]["total"]) > float(base["score"]["total"]) + 0.04

    def _build_overlay(clip_obj, tgt_obj):
        ov = clip_obj.motion_overlay
        if ov is not None and tgt_obj.overlay_src_indices is not None:
            return {**ov, "source_frame_indices": tgt_obj.overlay_src_indices}
        return ov

    def _export_and_eval(tgt_obj, sol_obj, clip_obj, repair_tag: str) -> dict:
        meta_d = {
            "clip_name": motion_name,
            "head_mode": args.head_mode,
            "loop_mode": args.loop_mode,
            "pad_s": args.pad_s if args.loop_mode != "none" else 0.0,
            "arm_boost": float(args.arm_boost),
            "cyclic_ready": args.loop_mode in ("stand", "cycle"),
            "solve_time_s": round(sol_obj.solve_time_s, 3),
            "solver_iterations": sol_obj.iterations,
            "provenance": clip_obj.provenance,
            "scale_info": tgt_obj.scale_info,
            "repair_pass": repair_tag,
        }
        export_supermimic_npz(
            npz_path, robot,
            root_pos=sol_obj.root_pos, root_quat_wxyz=sol_obj.root_quat_wxyz,
            joint_pos=sol_obj.joint_pos, contact=tgt_obj.contact, fps=args.fps, metadata=meta_d,
        )
        return evaluate_motion_npz(npz_path, robot, targets=tgt_obj, source_meta=clip_obj.provenance)

    def _refine_skate_boost(npz_p: Path, fb: np.ndarray, *, vel_thr: float = 0.017, peak_add: float = 1.5, radius: int = 3) -> np.ndarray:
        """Boost residual skating frames (> vel_thr m/s) during warm-start Pass-2 polish."""
        from scipy.spatial.transform import Rotation

        d_z = np.load(npz_p, allow_pickle=True)
        fps_z = float(np.asarray(d_z["fps"]).flat[0])
        dt_z = 1.0 / max(fps_z, 1.0)
        bn_z = [str(x) for x in d_z["body_names"]]
        bp_z, bq_z = d_z["body_pos_w"], d_z["body_quat_w"]
        c_z = d_z["contact"] > 0.5
        irf, ilf = bn_z.index("foot"), bn_z.index("foot_2")
        sole_off = np.array([0.021675, 0.0, -0.0275], dtype=np.float64)
        m_rf = Rotation.from_quat(bq_z[:, irf][:, [1, 2, 3, 0]]).as_matrix()
        m_lf = Rotation.from_quat(bq_z[:, ilf][:, [1, 2, 3, 0]]).as_matrix()
        rs = bp_z[:, irf] + np.einsum("tij,j->ti", m_rf, sole_off)
        ls = bp_z[:, ilf] + np.einsum("tij,j->ti", m_lf, sole_off)
        consec = c_z[1:] & c_z[:-1]
        v_r = np.linalg.norm(np.diff(rs, axis=0), axis=-1) / dt_z
        v_l = np.linalg.norm(np.diff(ls, axis=0), axis=-1) / dt_z
        yr = np.unwrap(np.arctan2(m_rf[:, 1, 0], m_rf[:, 0, 0]))
        yl = np.unwrap(np.arctan2(m_lf[:, 1, 0], m_lf[:, 0, 0]))
        wy_r = np.abs(np.diff(yr)) / dt_z
        wy_l = np.abs(np.diff(yl)) / dt_z
        mild = (consec[:, 0] & ((v_r > vel_thr) | (wy_r > 0.14))) | (consec[:, 1] & ((v_l > vel_thr) | (wy_l > 0.14)))
        if not np.any(mild):
            return fb
        mask = np.zeros(len(c_z), dtype=bool)
        mask[1:] |= mild
        mask[:-1] |= mild
        r = max(1, int(radius))
        kern = np.hanning(2 * r + 3)[1:-1].astype(np.float64)
        kern /= max(float(kern.max()), 1e-6)
        raw = np.zeros(len(c_z), dtype=np.float64)
        for idx in np.flatnonzero(mask):
            lo, hi = max(0, idx - r), min(len(c_z), idx + r + 1)
            k0 = lo - (idx - r)
            raw[lo:hi] = np.maximum(raw[lo:hi], kern[k0 : k0 + (hi - lo)])
        out = fb.copy()
        out[:, 1] = np.maximum(out[:, 1], (1.0 + peak_add * raw).astype(np.float32))
        return out

    def _try_boost_pass(tgt_obj, base_sol, clip_obj, base_rep: dict, w_obj: SolverWeights, tag: str):
        plan = build_repair_plan(
            base_rep,
            lead_in_frames=tgt_obj.lead_in_frames,
            lead_out_frames=tgt_obj.lead_out_frames,
            first_cycle_frames=len(clip_obj.positions),
        )
        m_b, d_b = base_rep["metrics"], base_rep["dynamics"]
        needs_bal_coll = bool(
            base_rep["score"]["red_lines"]
            or m_b["self_collision_frames"] > 0
            or d_b["torque_utilization_p98"] > 0.90
            or m_b["com_inside_support_ratio"] < 0.86
        )
        if needs_bal_coll:
            fb = _refine_skate_boost(npz_path, plan["frame_boost"], vel_thr=0.016, peak_add=1.3, radius=3)
        else:
            # Clean surgical skating-only polish: never needlessly inflate bal/coll on already-balanced 0-collision clips!
            fb = _refine_skate_boost(npz_path, np.ones_like(plan["frame_boost"]), vel_thr=0.015, peak_add=1.15, radius=2)
        has_targets = bool((needs_bal_coll and plan["has_boost_targets"]) or float(np.max(fb[:, 1])) > 1.05)
        if not has_targets:
            return base_sol, base_rep, plan
        print(f"[retarget] [{tag}] Warm-start re-solve (coll={plan['coll_count']}f, skate={plan['skate_count']}f, bal={plan['bal_count']}f) ...")
        cand_sol = retargeter.solve(tgt_obj, weights=w_obj, frame_boost=fb, init_solution=base_sol, verbose=args.verbose)
        cand_rep = _export_and_eval(tgt_obj, cand_sol, clip_obj, tag)
        cur_sol, cur_rep = (cand_sol, cand_rep) if _is_better(cand_rep, base_rep) else (base_sol, _export_and_eval(tgt_obj, base_sol, clip_obj, base_rep.get("_tag", "pass1")))
        if cur_rep is cand_rep:
            cur_rep["_tag"] = tag
            print(f"[retarget] [{tag}] Improved: {base_rep['score']['total']:.1f} [{base_rep['score']['grade']}] -> {cand_rep['score']['total']:.1f} [{cand_rep['score']['grade']}]")
        else:
            cur_rep["_tag"] = base_rep.get("_tag", "pass1")
        # Stage-2b & Stage-2c surgical skating/yaw-scrub pin on remaining localized >0.014 / >0.0165 m/s frames (zero extra XLA compile!)
        for pin_thr, pin_add, pin_trig, pin_suf in ((0.014, 1.55, 0.0160, "+pin"), (0.0165, 2.40, 0.0175, "+pin2")):
            if (
                cur_rep["metrics"]["stance_skating_p98_m_s"] <= pin_trig
                and cur_rep["metrics"]["stance_yaw_scrub_p98_rad_s"] <= 0.14
            ) or cur_rep["score"]["red_lines"]:
                break
            cur_tag_keep = cur_rep.get("_tag", "pass1")
            base_fb2 = np.stack([fb[:, 0], np.ones_like(fb[:, 1]), np.ones_like(fb[:, 2])], axis=-1) if cur_rep["metrics"]["self_collision_frames"] > 0 else np.ones_like(fb)
            fb2 = _refine_skate_boost(npz_path, base_fb2, vel_thr=pin_thr, peak_add=pin_add, radius=2)
            if float(np.max(fb2[:, 1])) > 1.05:
                cand2_sol = retargeter.solve(tgt_obj, weights=w_obj, frame_boost=fb2, init_solution=cur_sol, verbose=args.verbose)
                cand2_rep = _export_and_eval(tgt_obj, cand2_sol, clip_obj, f"{tag}{pin_suf}")
                if _is_better(cand2_rep, cur_rep):
                    cand2_rep["_tag"] = f"{tag}{pin_suf}"
                    print(f"[retarget] [{tag}{pin_suf}] Improved: {cur_rep['score']['total']:.1f} -> {cand2_rep['score']['total']:.1f} (skt={cand2_rep['metrics']['stance_skating_p98_m_s']:.4f})")
                    cur_sol, cur_rep = cand2_sol, cand2_rep
                else:
                    cur_rep = _export_and_eval(tgt_obj, cur_sol, clip_obj, cur_tag_keep)
                    cur_rep["_tag"] = cur_tag_keep
        return cur_sol, cur_rep, plan

    def _build_phys_slowdown(npz_p: Path, base_ls: np.ndarray, *, lead_in: int, n_dance: int, rep_obj: dict) -> np.ndarray:
        """Merge Pass-1/Pass-2 slowdown with smooth physical warp on fast-spin / high-skating dance windows (<=1.40x)."""
        from scipy.spatial.transform import Rotation

        ls = np.asarray(base_ls, dtype=np.float64).copy()
        if len(ls) != n_dance or n_dance < 8:
            return ls
        d_z = np.load(npz_p, allow_pickle=True)
        fps_z = float(np.asarray(d_z["fps"]).flat[0])
        dt_z = 1.0 / max(fps_z, 1.0)
        bn_z = [str(x) for x in d_z["body_names"]]
        bp_z, bq_z = d_z["body_pos_w"], d_z["body_quat_w"]
        c_z = d_z["contact"] > 0.5
        irf, ilf = bn_z.index("foot"), bn_z.index("foot_2")
        sole_off = np.array([0.021675, 0.0, -0.0275], dtype=np.float64)
        rs = bp_z[:, irf] + np.einsum("tij,j->ti", Rotation.from_quat(bq_z[:, irf][:, [1, 2, 3, 0]]).as_matrix(), sole_off)
        ls_p = bp_z[:, ilf] + np.einsum("tij,j->ti", Rotation.from_quat(bq_z[:, ilf][:, [1, 2, 3, 0]]).as_matrix(), sole_off)
        consec = c_z[1:] & c_z[:-1]
        v_r = np.linalg.norm(np.diff(rs, axis=0), axis=-1) / dt_z
        v_l = np.linalg.norm(np.diff(ls_p, axis=0), axis=-1) / dt_z
        # Root angular speed, stance yaw scrub, peak joint speed & non-flight high-jerk windows
        r0 = Rotation.from_quat(bq_z[:, 0][:, [1, 2, 3, 0]])
        rw = np.linalg.norm((r0[:-1].inv() * r0[1:]).as_rotvec(), axis=-1) / dt_z
        m_rf = Rotation.from_quat(bq_z[:, irf][:, [1, 2, 3, 0]]).as_matrix()
        m_lf = Rotation.from_quat(bq_z[:, ilf][:, [1, 2, 3, 0]]).as_matrix()
        yr = np.unwrap(np.arctan2(m_rf[:, 1, 0], m_rf[:, 0, 0]))
        yl = np.unwrap(np.arctan2(m_lf[:, 1, 0], m_lf[:, 0, 0]))
        wy_r = np.abs(np.diff(yr)) / dt_z
        wy_l = np.abs(np.diff(yl)) / dt_z
        qd_max = np.max(np.abs(np.diff(d_z["joint_pos"], axis=0)) / dt_z, axis=-1)
        grounded_f = c_z[:, 0] | c_z[:, 1]
        qdd_z = np.gradient(np.gradient(d_z["joint_pos"], dt_z, axis=0), dt_z, axis=0)
        jrk_z = np.max(np.abs(np.gradient(qdd_z[:, 1:], dt_z, axis=0)), axis=-1)
        lo_d = max(0, int(lead_in))
        hi_d = min(len(c_z), lo_d + n_dance)

        def _dilate_dance(m_all: np.ndarray, rad_s: float, peak_v: float) -> np.ndarray:
            m_d = np.zeros(n_dance, dtype=bool)
            m_d[: max(0, hi_d - lo_d)] = m_all[lo_d:hi_d]
            if not np.any(m_d):
                return np.ones(n_dance, dtype=np.float64)
            rad = max(8, int(round(rad_s * fps_z)))
            kern = np.hanning(2 * rad + 3)[1:-1].astype(np.float64)
            kern /= max(float(kern.max()), 1e-6)
            raw = np.zeros(n_dance, dtype=np.float64)
            for idx in np.flatnonzero(m_d):
                a_i, b_i = max(0, idx - rad), min(n_dance, idx + rad + 1)
                k0 = a_i - (idx - rad)
                raw[a_i:b_i] = np.maximum(raw[a_i:b_i], kern[k0 : k0 + (b_i - a_i)])
            return 1.0 + (peak_v - 1.0) * raw

        # Tier 1: General skating / high-jerk grounded frames (gentle 1.24x..1.34x local ease).
        hard_gen = (
            (consec[:, 0] & (v_r > 0.023))
            | (consec[:, 1] & (v_l > 0.023))
            | (qd_max > 3.10)
        )
        m_gen = np.zeros(len(c_z), dtype=bool)
        m_gen[1:] |= hard_gen
        m_gen[:-1] |= hard_gen
        m_gen |= grounded_f & (jrk_z > 980.0)
        skt_cur = float(rep_obj["metrics"]["stance_skating_p98_m_s"])
        gen_peak = 1.32 if skt_cur > 0.030 else 1.24
        ls = np.maximum(ls, _dilate_dance(m_gen, 0.28, gen_peak))

        # Tier 2: Continuous rapid-spin kinematic envelope (omega_torso > 2.25 rad/s or yaw scrub > 0.28 rad/s).
        # STS3215 max leg speed (3.0 rad/s) requires continuous spin rate <= ~1.5 rad/s to alternate steps cleanly
        # without foot yaw scrub! Slowing strictly the brief spin window (up to 1.85x) keeps rest of dance at 1.0x!
        hard_spin = (
            (rw > 2.25)
            | (consec[:, 0] & (wy_r > 0.28))
            | (consec[:, 1] & (wy_l > 0.28))
        )
        m_spin = np.zeros(len(c_z), dtype=bool)
        m_spin[1:] |= hard_spin
        m_spin[:-1] |= hard_spin
        if np.any(m_spin[lo_d:hi_d]):
            rw_cur = float(rep_obj["metrics"]["max_root_ang_vel_rad_s"])
            yaw_cur = float(rep_obj["metrics"]["stance_yaw_scrub_p98_rad_s"])
            spin_peak = min(1.90, max(1.45, rw_cur / 1.65)) if (yaw_cur > 0.16 or rw_cur > 2.70) else 1.40
            ls = np.maximum(ls, _dilate_dance(m_spin, 0.34, spin_peak))
        return np.clip(ls, 1.0, 1.90)

    human_clip, contact, _ = resample_human_clip(human_raw, start_s=args.start, duration_s=duration_s, target_fps=args.fps, speed=args.speed)
    raw_slice_s = float(human_clip.provenance.get("clip_duration_s", human_raw.duration))
    eff_min_dur = float(args.min_duration) if (raw_slice_s < SHORT_CLIP_S and args.min_duration > 0.0) else 0.0
    targets = build_retarget_targets(
        human_clip, contact, robot,
        head_mode=args.head_mode, loop_mode=args.loop_mode, pad_s=args.pad_s,
        arm_boost=args.arm_boost, min_duration_s=eff_min_dur,
        max_single_stance_s=weights.max_single_stance_s,
    )

    print(f"[retarget] Solving PyRoki + Interaction Mesh ({targets.num_frames} frames) ...")
    sol = retargeter.solve(targets, weights=weights, verbose=args.verbose)
    print(f"[retarget] Solved in {sol.solve_time_s:.2f}s ({sol.iterations} LM iters)")

    best_clip, best_targets, best_sol, best_tag = human_clip, targets, sol, "pass1"
    report = _export_and_eval(best_targets, best_sol, best_clip, best_tag)
    report["_tag"] = best_tag

    if not args.no_auto_repair:
        sc1, m1, d1 = report["score"], report["metrics"], report["dynamics"]
        needs_pass2 = bool(
            sc1["red_lines"]
            or d1["torque_utilization_p98"] > 0.90
            or m1["stance_yaw_scrub_p98_rad_s"] > 0.50
            or m1["single_com_offset_p90_m"] > 0.028
            or m1["stance_skating_p98_m_s"] > 0.0155
            or m1["self_collision_frames"] > 0
            or m1["min_foot_clearance_m"] < 0.008
            or m1["com_inside_support_ratio"] < 0.88
        )
        if needs_pass2:
            best_sol, report, plan = _try_boost_pass(targets, best_sol, best_clip, report, weights, "pass2_hard_frames")
            needs_warp = bool(
                report["score"]["grade"] in ("C", "D")
                or report["score"]["red_lines"]
                or report["dynamics"]["torque_utilization_p98"] > 0.88
                or report["metrics"]["stance_yaw_scrub_p98_rad_s"] > 0.70
                or report["metrics"]["stance_skating_p98_m_s"] > 0.032
                or report["fluidity"]["leg_acc_p99_rad_s2"] > 38.0
                or report["score"]["total"] < 91.5
                or (
                    report["score"]["total"] < 97.5
                    and (
                        report["metrics"]["stance_skating_p98_m_s"] > 0.0195
                        or report["fluidity"]["body_jerk_p95_rad_s3"] > 580.0
                        or report["dynamics"]["torque_utilization_p98"] > 0.85
                    )
                )
            )
            if needs_warp:
                plan_w = build_repair_plan(
                    report,
                    lead_in_frames=targets.lead_in_frames,
                    lead_out_frames=targets.lead_out_frames,
                    first_cycle_frames=len(best_clip.positions),
                )
                ls_base = np.maximum(plan["local_slowdown"], plan_w["local_slowdown"]) if len(plan["local_slowdown"]) == len(plan_w["local_slowdown"]) else plan["local_slowdown"]
                ls_phys = _build_phys_slowdown(npz_path, ls_base, lead_in=targets.lead_in_frames, n_dance=len(best_clip.positions), rep_obj=report)
            if needs_warp and float(np.max(ls_phys)) > 1.05:
                print(f"[retarget] [Auto-Repair Warp] Local slowdown (peak={float(np.max(ls_phys)):.2f}x) ...")
                clip_w, contact_w, _ = resample_human_clip(
                    human_raw, start_s=args.start, duration_s=duration_s, target_fps=args.fps, speed=args.speed, local_slowdown=ls_phys
                )
                tgt_w = build_retarget_targets(
                    clip_w, contact_w, robot,
                    head_mode=args.head_mode, loop_mode=args.loop_mode, pad_s=args.pad_s,
                    arm_boost=args.arm_boost, min_duration_s=eff_min_dur,
                    max_single_stance_s=weights.max_single_stance_s,
                )
                sol_w = retargeter.solve(tgt_w, weights=weights, verbose=args.verbose)
                rep_w = _export_and_eval(tgt_w, sol_w, clip_w, "pass3_local_time_warp")
                rep_w["_tag"] = "pass3_local_time_warp"
                if rep_w["score"]["red_lines"] or rep_w["score"]["total"] < 96.5 or rep_w["metrics"]["stance_skating_p98_m_s"] > 0.0175:
                    sol_w, rep_w, _ = _try_boost_pass(tgt_w, sol_w, clip_w, rep_w, weights, "pass3_local_time_warp+boost")
                if _is_better(rep_w, report):
                    best_clip, best_targets, best_sol, report = clip_w, tgt_w, sol_w, rep_w
                else:
                    keep_tag = report.get("_tag", "pass1")
                    report = _export_and_eval(best_targets, best_sol, best_clip, keep_tag)
                    report["_tag"] = keep_tag

            cur_tau = float(report["dynamics"]["torque_utilization_p98"])
            if cur_tau > 0.95:
                import math

                eff_speed = float(args.speed) * (len(human_clip.positions) / max(len(best_clip.positions), 1))
                speed_cal = round(max(0.72, eff_speed * min(0.92, math.sqrt(0.88 / cur_tau))), 3)
                print(f"[retarget] [Auto-Repair Froude] Actuator tempo calibration (tau_p98={cur_tau*100:.1f}% -> speed={speed_cal:.3f}) ...")
                clip_f, contact_f, _ = resample_human_clip(
                    human_raw, start_s=args.start, duration_s=duration_s, target_fps=args.fps, speed=speed_cal
                )
                tgt_f = build_retarget_targets(
                    clip_f, contact_f, robot,
                    head_mode=args.head_mode, loop_mode=args.loop_mode, pad_s=args.pad_s,
                    arm_boost=args.arm_boost, min_duration_s=eff_min_dur,
                    max_single_stance_s=weights.max_single_stance_s,
                )
                sol_f = retargeter.solve(tgt_f, weights=weights, verbose=args.verbose)
                rep_f = _export_and_eval(tgt_f, sol_f, clip_f, f"pass4_froude_speed_{speed_cal:.2f}")
                rep_f["_tag"] = f"pass4_froude_speed_{speed_cal:.2f}"
                if rep_f["score"]["red_lines"] or rep_f["score"]["total"] < 80.0:
                    sol_f, rep_f, _ = _try_boost_pass(tgt_f, sol_f, clip_f, rep_f, weights, f"pass4_froude_speed_{speed_cal:.2f}+boost")
                if _is_better(rep_f, report):
                    best_clip, best_targets, best_sol, report = clip_f, tgt_f, sol_f, rep_f
                else:
                    keep_tag = report.get("_tag", "pass1")
                    report = _export_and_eval(best_targets, best_sol, best_clip, keep_tag)
                    report["_tag"] = keep_tag

    if mp4_path is not None:
        render_motion_preview(npz_path, robot, preview_path=mp4_path, report=report, motion_overlay=_build_overlay(best_clip, best_targets))

    _print_clip_card(motion_name, report, npz_path, mp4_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
