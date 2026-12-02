"""MuJoCo preview MP4 renderer with Score HUD & side-by-side source MP4 comparison."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .robot_model import MoziV1Model

_COCO17_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (5, 6, (80, 220, 255)), (11, 12, (80, 220, 255)), (5, 11, (80, 220, 255)), (6, 12, (80, 220, 255)),
    (5, 7, (110, 255, 140)), (7, 9, (110, 255, 140)), (6, 8, (255, 180, 90)), (8, 10, (255, 180, 90)),
    (11, 13, (110, 255, 140)), (13, 15, (110, 255, 140)), (12, 14, (255, 180, 90)), (14, 16, (255, 180, 90)),
    (0, 3, (255, 110, 140)), (0, 4, (255, 110, 140)),
)
_GRADE_COLORS = {"A": (46, 204, 113), "B": (52, 190, 235), "C": (241, 196, 15), "D": (231, 76, 60)}


def _fit_letterbox_with_skeleton(
    frame_rgb: np.ndarray,
    kpts2d: np.ndarray | None,
    scores2d: np.ndarray | None,
    out_w: int,
    out_h: int,
    label: str,
) -> np.ndarray:
    src_h, src_w = frame_rgb.shape[:2]
    scale = min(out_w / max(src_w, 1), out_h / max(src_h, 1))
    new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
    ox, oy = (out_w - new_w) // 2, (out_h - new_h) // 2

    canvas = Image.new("RGB", (out_w, out_h), (18, 22, 28))
    canvas.paste(Image.fromarray(frame_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR), (ox, oy))
    draw = ImageDraw.Draw(canvas)

    if kpts2d is not None and kpts2d.shape[0] >= 17:
        pts = kpts2d[:17] * scale + np.array([ox, oy])
        sc = scores2d[:17] if scores2d is not None and len(scores2d) >= 17 else np.ones(17)
        for a, b, col in _COCO17_EDGES:
            if sc[a] > 0.25 and sc[b] > 0.25:
                draw.line([(float(pts[a, 0]), float(pts[a, 1])), (float(pts[b, 0]), float(pts[b, 1]))], fill=col, width=3)
        for j in (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
            if sc[j] > 0.25:
                x, y = float(pts[j, 0]), float(pts[j, 1])
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 120), outline=(20, 20, 20))

    draw.rectangle([8, 8, max(224, 18 + len(label) * 7), 30], fill=(16, 20, 28))
    draw.text((14, 13), label, fill=(230, 240, 255))
    return np.asarray(canvas, dtype=np.uint8)


def _compose_hud_frame(
    robot_rgb: np.ndarray,
    *,
    source_panel: np.ndarray | None,
    clip_name: str,
    report: dict | None,
    frame_idx: int,
    t_sec: float,
    total_s: float,
) -> np.ndarray:
    if source_panel is not None:
        r_img = Image.fromarray(robot_rgb)
        rd = ImageDraw.Draw(r_img)
        rd.rectangle([8, 8, 232, 30], fill=(16, 20, 28))
        rd.text((14, 13), "MOZI V1.0 Retarget (19 DOF)", fill=(130, 245, 185))
        body = np.concatenate([source_panel, np.asarray(r_img, dtype=np.uint8)], axis=1)
    else:
        body = robot_rgb

    body_h, body_w = body.shape[:2]
    top_h, bot_h = 44, 28
    total_h = ((top_h + body_h + bot_h + 15) // 16) * 16
    extra_bot = total_h - (top_h + body_h + bot_h)

    canvas = Image.new("RGB", (body_w, total_h), (16, 20, 28))
    canvas.paste(Image.fromarray(body), (0, top_h))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, body_w, top_h], fill=(20, 25, 36))
    draw.line([(0, top_h - 1), (body_w, top_h - 1)], fill=(55, 68, 90), width=1)

    y_bot = top_h + body_h
    if report is not None:
        sc, bd, m, s = report["score"], report["score"]["breakdown"], report["metrics"], report["summary"]
        grade = str(sc["grade"])
        draw.rectangle([10, 8, 126, 36], fill=_GRADE_COLORS.get(grade, (160, 160, 160)))
        draw.text((18, 16), f"{float(sc['total']):5.1f}/100 [{grade}]", fill=(12, 16, 22))
        draw.text((138, 16), f"{clip_name}  |  Train: {sc['recommendation_en']}", fill=(242, 246, 255))

        draw.rectangle([0, y_bot, body_w, total_h], fill=(18, 22, 32))
        draw.line([(0, y_bot), (body_w, y_bot)], fill=(48, 60, 80), width=1)
        foot_line = (
            f"t={t_sec:4.2f}/{total_s:4.2f}s (f={frame_idx:03d})  |  "
            f"Phys {bd['physics_25']:.1f}  Fluid {bd['fluidity_25']:.1f}  Stab {bd['stability_25']:.1f}  Fidel {bd['fidelity_25']:.1f}  |  "
            f"qd={m['max_joint_speed_rad_s']:.2f}  coll={m['self_collision_frames']}  "
            f"skate={m['stance_skating_p98_m_s']:.3f}  head=[{s['head_range_deg'][0]:.0f},{s['head_range_deg'][1]:.0f}]deg"
        )
        draw.text((12, y_bot + 8 + extra_bot // 2), foot_line, fill=(195, 210, 232))
    else:
        draw.text((14, 15), f"MOZI V1.0 Retarget Preview  |  {clip_name}", fill=(242, 246, 255))
        draw.text((12, y_bot + 8), f"t={t_sec:4.2f}/{total_s:4.2f}s  frame={frame_idx:03d}", fill=(195, 210, 232))
    return np.asarray(canvas, dtype=np.uint8)


def render_motion_preview(
    npz_path: str | Path,
    robot: MoziV1Model,
    *,
    preview_path: str | Path,
    report: dict | None = None,
    motion_overlay: dict | None = None,
    width: int = 640,
    height: int = 480,
    azimuth: float = 160.0,
    elevation: float = -14.0,
    distance: float = 0.62,
) -> Path:
    """Render 50fps MuJoCo playback MP4 with HUD & optional side-by-side source MP4."""
    npz_path, preview_path = Path(npz_path).resolve(), Path(preview_path).resolve()
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    with np.load(npz_path, allow_pickle=False) as z:
        fps = float(np.asarray(z["fps"]).reshape(-1)[0])
        q = np.asarray(z["joint_pos"], dtype=np.float64)
        root_pos = np.asarray(z["root_pos_w"], dtype=np.float64)
        root_quat = np.asarray(z["root_quat_w"], dtype=np.float64)
        joint_names = tuple(z["joint_names"].tolist())

    mj_model = mujoco.MjModel.from_xml_path(str(robot.scene_path))
    mj_data = mujoco.MjData(mj_model)
    qids = [mj_model.joint(name).qposadr[0] for name in joint_names]

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance

    n, total_s = q.shape[0], (q.shape[0] - 1) / fps
    has_overlay = bool(motion_overlay and "frames_rgb" in motion_overlay and "source_frame_indices" in motion_overlay)

    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    try:
        with imageio.get_writer(str(preview_path), fps=fps, codec="libx264", quality=7, macro_block_size=16) as writer:
            for t in range(n):
                mj_data.qpos[:] = 0.0
                mj_data.qpos[:3] = root_pos[t]
                mj_data.qpos[3:7] = root_quat[t]
                mj_data.qpos[qids] = q[t]
                mujoco.mj_forward(mj_model, mj_data)

                cam.lookat[:] = [root_pos[t, 0], root_pos[t, 1], 0.17]
                renderer.update_scene(mj_data, camera=cam)
                robot_rgb = renderer.render()

                source_panel = None
                if has_overlay and motion_overlay is not None:
                    src_frames = motion_overlay["frames_rgb"]
                    s_i = int(np.clip(motion_overlay["source_frame_indices"][t], 0, len(src_frames) - 1))
                    k2 = motion_overlay["keypoints_2d"][s_i] if "keypoints_2d" in motion_overlay else None
                    sc2 = motion_overlay["scores_2d"][s_i] if "scores_2d" in motion_overlay else None
                    source_panel = _fit_letterbox_with_skeleton(
                        src_frames[s_i], k2, sc2, width, height, label=str(motion_overlay.get("label", "Source MP4 + 2D Pose"))
                    )

                writer.append_data(
                    _compose_hud_frame(
                        robot_rgb,
                        source_panel=source_panel,
                        clip_name=npz_path.stem,
                        report=report,
                        frame_idx=t,
                        t_sec=t / fps,
                        total_s=total_s,
                    )
                )
    finally:
        renderer.close()
    return preview_path
