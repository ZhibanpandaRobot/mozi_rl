"""Monocular dance clip (.mp4/.mov/.avi/.mkv) -> 3D canonical HumanMotion loader via GVHMR."""

from __future__ import annotations

import contextlib
import gc
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation, Slerp

from .loaders import CANONICAL_NAMES, HumanMotion, _cleanup_contact_runs, zero_phase_lowpass


# ---------------------------------------------------------------------------
# Rotation conversions adapted from PyTorch3D. Copyright (c) Meta Platforms, Inc. and affiliates.
# See docs/licenses/PyTorch3D-BSD.txt. The tensor implementation avoids a separate C++/CUDA build.
# ---------------------------------------------------------------------------

def _standardize_quaternion(q: torch.Tensor) -> torch.Tensor:
    return torch.where(q[..., 0:1] < 0, -q, q)


def _quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1).clamp_min(1e-12)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
            two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
            two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    ret = torch.zeros_like(x)
    pos = x > 0
    if torch.is_grad_enabled():
        ret[pos] = torch.sqrt(x[pos])
    else:
        ret = torch.where(pos, torch.sqrt(x.clamp_min(0.0)), ret)
    return ret


def _matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(matrix.reshape(batch_dim + (9,)), dim=-1)
    q_abs = _sqrt_positive_part(
        torch.stack(
            [1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22],
            dim=-1,
        )
    )
    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )
    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    cands = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    out = cands[F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(batch_dim + (4,))
    return _standardize_quaternion(out)


def _sin_half_over_angle(angles: torch.Tensor) -> torch.Tensor:
    half = angles * 0.5
    small = angles.abs() < 1e-6
    out = torch.empty_like(angles)
    out[~small] = torch.sin(half[~small]) / angles[~small]
    out[small] = 0.5 - (angles[small] * angles[small]) / 48.0
    return out


def _axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    return torch.cat([torch.cos(angles * 0.5), axis_angle * _sin_half_over_angle(angles)], dim=-1)


def _quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    angles = 2.0 * torch.atan2(norms, quaternions[..., :1])
    return quaternions[..., 1:] / _sin_half_over_angle(angles)


def _axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    return _quaternion_to_matrix(_axis_angle_to_quaternion(axis_angle))


def _matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    return _quaternion_to_axis_angle(_matrix_to_quaternion(matrix))


def _rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)


def _matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].clone().reshape(matrix.size()[:-2] + (6,))


def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    rows = {
        "X": (one, zero, zero, zero, c, -s, zero, s, c),
        "Y": (c, zero, s, zero, one, zero, -s, zero, c),
        "Z": (c, -s, zero, s, c, zero, zero, zero, one),
    }[axis]
    return torch.stack(rows, -1).reshape(angle.shape + (3, 3))


def _euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    m0, m1, m2 = [_axis_angle_rotation(ax, e) for ax, e in zip(convention, torch.unbind(euler_angles, -1))]
    return torch.matmul(torch.matmul(m0, m1), m2)


def _knn_points(p1: torch.Tensor, p2: torch.Tensor, K: int = 1, return_nn: bool = False, **kwargs):
    vals, idx = torch.topk(torch.cdist(p1, p2, p=2.0) ** 2, k=K, dim=-1, largest=False)
    nn_pts = None
    if return_nn:
        b, n, k = idx.shape
        d = p2.shape[-1]
        nn_pts = torch.gather(p2[:, None, :, :].expand(b, n, -1, d), 2, idx[..., None].expand(b, n, k, d))
    return vals, idx, nn_pts


def _ensure_gvhmr_shims() -> None:
    """Register pure-PyTorch pytorch3d.transforms and stub unused vis/CLI imports if absent."""
    if "pytorch3d" not in sys.modules:
        try:
            import pytorch3d.transforms  # type: ignore  # noqa: F401
        except ImportError:
            p3d, tf, ops, knn_mod = (
                types.ModuleType("pytorch3d"),
                types.ModuleType("pytorch3d.transforms"),
                types.ModuleType("pytorch3d.ops"),
                types.ModuleType("pytorch3d.ops.knn"),
            )
            p3d.__path__, ops.__path__ = [], []  # type: ignore[attr-defined]
            for name, fn in {
                "quaternion_to_matrix": _quaternion_to_matrix,
                "matrix_to_quaternion": _matrix_to_quaternion,
                "axis_angle_to_quaternion": _axis_angle_to_quaternion,
                "axis_angle_to_matrix": _axis_angle_to_matrix,
                "quaternion_to_axis_angle": _quaternion_to_axis_angle,
                "matrix_to_axis_angle": _matrix_to_axis_angle,
                "rotation_6d_to_matrix": _rotation_6d_to_matrix,
                "matrix_to_rotation_6d": _matrix_to_rotation_6d,
                "euler_angles_to_matrix": _euler_angles_to_matrix,
                "so3_exp_map": lambda r, eps=1e-4: _axis_angle_to_matrix(r),
                "so3_log_map": lambda R, eps=1e-4, cos_bound=1e-4: _matrix_to_axis_angle(R),
                "standardize_quaternion": _standardize_quaternion,
            }.items():
                setattr(tf, name, fn)
            setattr(knn_mod, "knn_points", _knn_points)
            setattr(ops, "knn", knn_mod)
            setattr(p3d, "transforms", tf)
            setattr(p3d, "ops", ops)
            sys.modules.update(
                {"pytorch3d": p3d, "pytorch3d.transforms": tf, "pytorch3d.ops": ops, "pytorch3d.ops.knn": knn_mod}
            )

    for stub_name in ("wis3d", "ffmpeg", "ultralytics", "pycolmap"):
        if stub_name not in sys.modules:
            try:
                __import__(stub_name)
            except ImportError:
                mod = types.ModuleType(stub_name)
                if stub_name == "wis3d":
                    setattr(mod, "Wis3D", lambda *a, **kw: None)
                elif stub_name == "ultralytics":
                    setattr(mod, "YOLO", None)
                sys.modules[stub_name] = mod


@contextlib.contextmanager
def _torch_load_allow_unsafe_weights():
    """Temporarily set ``weights_only=False`` for trusted upstream GVHMR checkpoints.

    Restores ``torch.load`` unconditionally in ``finally`` so unrelated callers
    are unaffected. Only load checkpoints from trusted upstream sources.
    """
    orig_load = torch.load
    torch.load = lambda *a, **kw: orig_load(*a, **{**{"weights_only": False}, **kw})  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.load = orig_load  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Anthropometric 22-joint SMPL-X T-pose skeleton (fallback when SMPLX_NEUTRAL.npz absent)
# ---------------------------------------------------------------------------

_SMPLX22_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
_SMPLX22_TPOSE_OFFSETS = np.array(
    [
        [0.000, 0.000, 0.000],     # 0  pelvis
        [+0.070, -0.095, -0.015],  # 1  left_hip
        [-0.070, -0.095, -0.015],  # 2  right_hip
        [0.000, +0.105, -0.025],   # 3  spine1
        [+0.095, -0.490, -0.020],  # 4  left_knee
        [-0.095, -0.490, -0.020],  # 5  right_knee
        [0.000, +0.235, -0.020],   # 6  spine2
        [+0.095, -0.890, -0.055],  # 7  left_ankle
        [-0.095, -0.890, -0.055],  # 8  right_ankle
        [0.000, +0.305, -0.045],   # 9  spine3 (chest)
        [+0.115, -0.945, +0.075],  # 10 left_foot (toe)
        [-0.115, -0.945, +0.075],  # 11 right_foot (toe)
        [0.000, +0.495, -0.030],   # 12 neck
        [+0.080, +0.415, -0.035],  # 13 left_collar
        [-0.080, +0.415, -0.035],  # 14 right_collar
        [0.000, +0.585, +0.015],   # 15 head
        [+0.180, +0.435, -0.045],  # 16 left_shoulder
        [-0.180, +0.435, -0.045],  # 17 right_shoulder
        [+0.440, +0.425, -0.070],  # 18 left_elbow
        [-0.440, +0.425, -0.070],  # 19 right_elbow
        [+0.695, +0.430, -0.065],  # 20 left_wrist
        [-0.695, +0.430, -0.065],  # 21 right_wrist
    ],
    dtype=np.float32,
)


class _NeutralAnthropometricSMPLX22(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("parents", torch.tensor(_SMPLX22_PARENTS, dtype=torch.long), persistent=False)
        self.register_buffer("j_template", torch.from_numpy(_SMPLX22_TPOSE_OFFSETS), persistent=False)

    def get_skeleton(self, betas: torch.Tensor) -> torch.Tensor:
        lead = betas.shape[:-1]
        return self.j_template.view(*([1] * len(lead)), 22, 3).expand(*lead, 22, 3).clone()


# ---------------------------------------------------------------------------
# GVHMR discovery, dancer tracking, moving-cam VO, and contact detection
# ---------------------------------------------------------------------------

_HF_REPO_ID = "ryanrudes/gvhmr"
_PUBLIC_CKPT_FILES = (
    "gvhmr/gvhmr_siga24_release.ckpt",
    "hmr2/epoch=10-step=25000.ckpt",
    "vitpose/vitpose-h-multi-coco.pth",
)
_YOLOX_HUMAN_DET_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
)
_YOLOX_DET_CACHE: dict[str, object] = {}


def _prepare_onnxruntime(device: str) -> str:
    import onnxruntime as ort

    if device == "cuda":
        if hasattr(ort, "preload_dlls"):
            with contextlib.suppress(Exception):
                ort.preload_dlls(cuda=True, cudnn=True)
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    return "cpu"


def _get_yolox_detector(ort_device: str):
    if ort_device not in _YOLOX_DET_CACHE:
        from rtmlib import YOLOX
        _YOLOX_DET_CACHE[ort_device] = YOLOX(
            _YOLOX_HUMAN_DET_URL, model_input_size=(640, 640), backend="onnxruntime", device=ort_device
        )
    return _YOLOX_DET_CACHE[ort_device]


def _select_main_dancer_bbox(bboxes: np.ndarray | list, prev_bbox: np.ndarray | None, img_w: int, img_h: int) -> np.ndarray | None:
    if bboxes is None or len(bboxes) == 0:
        return None
    arr = np.asarray(bboxes, dtype=np.float64)
    arr = (arr[None, :] if arr.ndim == 1 else arr)[:, :4]
    areas = np.maximum(arr[:, 2] - arr[:, 0], 1.0) * np.maximum(arr[:, 3] - arr[:, 1], 1.0)
    cx, cy = 0.5 * (arr[:, 0] + arr[:, 2]), 0.5 * (arr[:, 1] + arr[:, 3])

    if prev_bbox is None:
        dist = np.hypot((cx - 0.5 * img_w) / max(img_w, 1), (cy - 0.5 * img_h) / max(img_h, 1))
        return arr[int(np.argmax(areas * np.exp(-1.2 * dist)))]

    px1, py1, px2, py2 = prev_bbox
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    p_diag = max(np.hypot(px2 - px1, py2 - py1), 40.0)
    p_area = max((px2 - px1) * (py2 - py1), 1.0)
    inter = np.maximum(np.minimum(arr[:, 2], px2) - np.maximum(arr[:, 0], px1), 0.0) * np.maximum(
        np.minimum(arr[:, 3], py2) - np.maximum(arr[:, 1], py1), 0.0
    )
    iou = inter / np.maximum(areas + p_area - inter, 1.0)
    size_ratio = np.minimum(areas / p_area, p_area / np.maximum(areas, 1.0))
    score = 2.0 * iou + np.exp(-1.5 * np.hypot(cx - pcx, cy - pcy) / p_diag) + 0.4 * size_ratio
    return arr[int(np.argmax(score))]


def _interp_and_smooth_bboxes(bboxes_raw: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = bboxes_raw.copy()
    if not valid.all():
        t_idx, good, bad = np.arange(len(out)), np.flatnonzero(valid), np.flatnonzero(~valid)
        for col in range(4):
            out[bad, col] = np.interp(t_idx[bad], good, out[good, col])
    if len(out) >= 3:
        kern = np.ones(5, dtype=np.float64) / 5.0
        for _ in range(2):
            out = np.column_stack([np.convolve(np.pad(out[:, c], 2, mode="edge"), kern, mode="valid") for c in range(4)])
    return out


def _resolve_gvhmr_paths() -> tuple[Path, Path, Path | None]:
    repo_root = Path(__file__).resolve().parents[2]
    cache_root = Path.home() / ".cache" / "gvhmr"

    gvhmr_cands = [Path(v).expanduser() for k in ("MOZI_GVHMR_DIR", "GVHMR_HOME") if (v := os.environ.get(k))] + [
        repo_root / "third_party" / "GVHMR",
        Path.home() / "GVHMR",
        cache_root / "GVHMR",
    ]
    gvhmr_dir = next((p.resolve() for p in gvhmr_cands if (p / "hmr4d").is_dir()), None)
    if gvhmr_dir is None:
        gvhmr_dir = (cache_root / "GVHMR").resolve()
        gvhmr_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[motion/gvhmr] Cloning zju3dv/GVHMR into {gvhmr_dir} ...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/zju3dv/GVHMR.git", str(gvhmr_dir)], check=True)

    ckpt_cands = ([Path(os.environ["MOZI_GVHMR_CKPT_DIR"]).expanduser()] if "MOZI_GVHMR_CKPT_DIR" in os.environ else []) + [
        gvhmr_dir / "inputs" / "checkpoints",
        cache_root / "checkpoints",
    ]
    ckpt_dir = next((p.resolve() for p in ckpt_cands if (p / "gvhmr/gvhmr_siga24_release.ckpt").is_file()), None)
    if ckpt_dir is None:
        ckpt_dir = (cache_root / "checkpoints").resolve()
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    missing = [rel for rel in _PUBLIC_CKPT_FILES if not (ckpt_dir / rel).is_file()]
    if missing:
        from huggingface_hub import hf_hub_download
        for rel in missing:
            print(f"[motion/gvhmr] Downloading {_HF_REPO_ID}/{rel} -> {ckpt_dir / rel} ...")
            hf_hub_download(repo_id=_HF_REPO_ID, filename=rel, local_dir=str(ckpt_dir))

    link_path = gvhmr_dir / "inputs" / "checkpoints"
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if not link_path.exists():
        with contextlib.suppress(OSError):
            link_path.symlink_to(ckpt_dir, target_is_directory=True)

    smplx_cands = ([Path(os.environ["SMPLX_NEUTRAL_PATH"]).expanduser()] if "SMPLX_NEUTRAL_PATH" in os.environ else []) + [
        ckpt_dir / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz",
        gvhmr_dir / "inputs" / "checkpoints" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz",
        Path.home() / ".cache" / "smplx" / "SMPLX_NEUTRAL.npz",
    ]
    smplx_path = next((p.resolve() for p in smplx_cands if p.is_file()), None)
    return gvhmr_dir, ckpt_dir, smplx_path


def _estimate_moving_cam_R_w2c(frames_rgb: np.ndarray, K_mat: np.ndarray, step: int = 4) -> torch.Tensor:
    n = len(frames_rgb)
    if n < 3:
        return torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    sample_ids = np.unique(np.append(np.arange(0, n, step, dtype=int), n - 1))
    sift = cv2.SIFT_create(nfeatures=1200)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    K_np = np.asarray(K_mat, dtype=np.float64)

    R_samples = [np.eye(3, dtype=np.float64)]
    kp0, des0 = sift.detectAndCompute(cv2.cvtColor(frames_rgb[sample_ids[0]], cv2.COLOR_RGB2GRAY), None)
    for idx in sample_ids[1:]:
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(frames_rgb[idx], cv2.COLOR_RGB2GRAY), None)
        R_rel = np.eye(3, dtype=np.float64)
        if des0 is not None and des1 is not None and len(kp0) >= 12 and len(kp1) >= 12:
            good = [m for pair in bf.knnMatch(des0, des1, k=2) if len(pair) == 2 for m, n_m in [pair] if m.distance < 0.72 * n_m.distance]
            if len(good) >= 12:
                pts0 = np.float64([kp0[m.queryIdx].pt for m in good])
                pts1 = np.float64([kp1[m.trainIdx].pt for m in good])
                E, mask = cv2.findEssentialMat(pts0, pts1, K_np, method=cv2.RANSAC, prob=0.999, threshold=1.5)
                if E is not None and E.shape == (3, 3):
                    inliers, R_est, _, _ = cv2.recoverPose(E, pts0, pts1, K_np, mask=mask)
                    if inliers >= 10 and np.linalg.norm(Rotation.from_matrix(R_est).as_rotvec()) < math.radians(20.0):
                        R_rel = R_est
        R_samples.append(R_rel @ R_samples[-1])
        kp0, des0 = kp1, des1

    slerp = Slerp(sample_ids.astype(np.float64), Rotation.from_matrix(np.stack(R_samples, axis=0)))
    return torch.from_numpy(slerp(np.arange(n, dtype=np.float64)).as_matrix().astype(np.float32))


def _detect_gvhmr_contacts(
    static_conf_6: np.ndarray,
    r_ankle: np.ndarray,
    r_toe: np.ndarray,
    l_ankle: np.ndarray,
    l_toe: np.ndarray,
    fps: float,
) -> np.ndarray:
    n, dt = len(r_ankle), 1.0 / fps
    l_conf = np.maximum(static_conf_6[:, 0], static_conf_6[:, 1])
    r_conf = np.maximum(static_conf_6[:, 2], static_conf_6[:, 3])
    floor_z = float(np.quantile(np.concatenate([r_ankle[:, 2], l_ankle[:, 2], r_toe[:, 2], l_toe[:, 2]]), 0.03))
    r_h = np.minimum(r_ankle[:, 2], r_toe[:, 2]) - floor_z
    l_h = np.minimum(l_ankle[:, 2], l_toe[:, 2]) - floor_z
    r_v = np.minimum(np.linalg.norm(np.gradient(r_ankle, dt, axis=0), axis=-1), np.linalg.norm(np.gradient(r_toe, dt, axis=0), axis=-1))
    l_v = np.minimum(np.linalg.norm(np.gradient(l_ankle, dt, axis=0), axis=-1), np.linalg.norm(np.gradient(l_toe, dt, axis=0), axis=-1))

    min_stance = max(3, int(round(fps * 0.10)))
    min_swing = max(2, int(round(fps * 0.09)))
    contacts = np.zeros((n, 2), dtype=bool)
    for side_i, (conf, h_arr, v_arr) in enumerate(((r_conf, r_h, r_v), (l_conf, l_h, l_v))):
        state = bool((h_arr[0] < 0.08) and (conf[0] > 0.35 or v_arr[0] < 0.35))
        seq = np.empty(n, dtype=bool)
        for t in range(n):
            if state and (
                (h_arr[t] > 0.095)
                or (conf[t] < 0.25 and (h_arr[t] > 0.045 or v_arr[t] > 0.42))
                or (v_arr[t] > 0.65 and h_arr[t] > 0.020)
            ):
                state = False
            elif (not state) and (h_arr[t] < 0.060) and (conf[t] > 0.50 or v_arr[t] < 0.25):
                state = True
            seq[t] = state
        contacts[:, side_i] = _cleanup_contact_runs(seq, min_stance=min_stance, min_swing=min_swing)

    # Preserve genuine airborne jumps/hops (0.07s..0.60s, peak lower-foot height >=5.5cm, non-static),
    # while grounding brief/low stepping-transfer gaps or unrealistically long drift plateaus onto the lower foot.
    min_flight = max(2, int(round(fps * 0.07)))
    max_flight = max(min_flight + 2, int(round(fps * 0.60)))
    both_air = ~(contacts[:, 0] | contacts[:, 1])
    i = 0
    while i < n:
        if not both_air[i]:
            i += 1
            continue
        j = i
        while j < n and both_air[j]:
            j += 1
        min_h_seg = np.minimum(r_h[i:j], l_h[i:j])
        peak_h = float(np.max(min_h_seg))
        min_max_conf = float(np.min(np.maximum(r_conf[i:j], l_conf[i:j])))
        is_real_jump = ((j - i) >= min_flight) and (peak_h >= 0.055) and (min_max_conf < 0.45 or peak_h >= 0.09)
        if not is_real_jump:
            for t in range(i, j):
                contacts[t, 0 if r_h[t] <= l_h[t] else 1] = True
        elif (j - i) > max_flight:
            # Over-long airborne run (>0.60s) indicates drift or low-confidence stance;
            # keep only genuine high-clearance jump peaks (<=max_flight) and ground the rest.
            keep_air = min_h_seg >= 0.065
            k = 0
            seg_len = j - i
            while k < seg_len:
                if not keep_air[k]:
                    k += 1
                    continue
                k2 = k
                while k2 < seg_len and keep_air[k2]:
                    k2 += 1
                if (k2 - k) < min_flight:
                    keep_air[k:k2] = False
                elif (k2 - k) > max_flight:
                    pk = k + int(np.argmax(min_h_seg[k:k2]))
                    lo_k = max(k, pk - max_flight // 2)
                    hi_k = min(k2, lo_k + max_flight)
                    keep_air[k:lo_k] = False
                    keep_air[hi_k:k2] = False
                k = k2
            for t_rel in range(seg_len):
                if not keep_air[t_rel]:
                    t = i + t_rel
                    contacts[t, 0 if r_h[t] <= l_h[t] else 1] = True
        else:
            for t in range(i, j):
                if min(r_h[t], l_h[t]) < 0.025:
                    contacts[t, 0 if r_h[t] <= l_h[t] else 1] = True
        i = j
    return contacts


def _repair_gvhmr_yaw_flips(joints_z: np.ndarray, fk_rot_z: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Repair brief monocular front/back 180-deg skeleton flip glitches (common on dark/faceless figures)
    while preserving genuine smooth 360-deg dance spins (<10 rad/s).
    """
    n = len(joints_z)
    if n < 8:
        return joints_z, fk_rot_z, 0
    # SMPL-X indices: 0=pelvis, 1=left_hip, 2=right_hip, 9=chest
    left_v = joints_z[:, 1] - joints_z[:, 2]
    up_v = joints_z[:, 9] - joints_z[:, 0]
    fwd_v = np.cross(left_v, up_v)
    yaw = np.arctan2(fwd_v[:, 1], fwd_v[:, 0])
    yaw_unw = np.unwrap(yaw)
    dyaw = np.abs(np.diff(yaw_unw)) * fps

    spikes = np.flatnonzero(dyaw > 6.2) + 1
    if len(spikes) < 2:
        return joints_z, fk_rot_z, 0

    max_gap = int(round(1.65 * fps))
    windows: list[tuple[int, int]] = []
    used_until = -1
    for idx_a, s_a in enumerate(spikes):
        if int(s_a) <= used_until:
            continue
        lo = int(s_a) - 1
        while lo > 0 and dyaw[lo - 1] > 3.5:
            lo -= 1
        best_hi: int | None = None
        for s_b in spikes[idx_a + 1 :]:
            if int(s_b) - lo > max_gap:
                break
            hi = int(s_b)
            while hi < n - 1 and dyaw[hi] > 3.5:
                hi += 1
            # Use unwrapped yaw difference so genuine 360-deg spins (|dyaw_net| ~ 2*pi) are NEVER touched,
            # while false out-and-back ~140..180-deg monocular front/back flips (|dyaw_net| < 50 deg) are repaired.
            end_diff_unw = abs(float(yaw_unw[hi] - yaw_unw[lo]))
            mid_dev_unw = float(np.max(np.abs(yaw_unw[lo : hi + 1] - yaw_unw[lo])))
            end_diff_wrap = abs(float(np.arctan2(np.sin(yaw[hi] - yaw[lo]), np.cos(yaw[hi] - yaw[lo]))))
            mid_dev_wrap = float(np.max(np.abs(np.arctan2(np.sin(yaw[lo : hi + 1] - yaw[lo]), np.cos(yaw[lo : hi + 1] - yaw[lo])))))
            is_short_flip = (hi - lo <= int(round(0.85 * fps))) and (end_diff_wrap < math.radians(50.0)) and (mid_dev_wrap > math.radians(55.0))
            is_out_and_back = (end_diff_unw < math.radians(52.0)) and (mid_dev_unw > math.radians(95.0))
            if is_short_flip or is_out_and_back:
                best_hi = hi
        if best_hi is not None:
            windows.append((lo, best_hi))
            used_until = best_hi

    if not windows:
        return joints_z, fk_rot_z, 0

    j_out = joints_z.copy()
    r_out = fk_rot_z.copy()
    total_fixed = 0
    for lo, hi in windows:
        span = hi - lo
        if span <= 1:
            continue
        u = np.linspace(0.0, 1.0, span + 1)[1:-1]
        s = u * u * (3.0 - 2.0 * u)
        interp_j = (1.0 - s[:, None, None]) * joints_z[lo][None] + s[:, None, None] * joints_z[hi][None]
        # Preserve upward jump-apex elevation if glitch occurred mid-jump.
        z_bonus = np.maximum(0.0, joints_z[lo + 1 : hi, 0, 2] - interp_j[:, 0, 2])
        interp_j[:, :, 2] += z_bonus[:, None]
        j_out[lo + 1 : hi] = interp_j
        for j_idx in range(r_out.shape[1]):
            slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([fk_rot_z[lo, j_idx], fk_rot_z[hi, j_idx]], axis=0)))
            r_out[lo + 1 : hi, j_idx] = slerp(s).as_matrix()
        total_fixed += span - 1
    return j_out, r_out, total_fixed


def load_gvhmr_motion(
    path: str | Path,
    *,
    device: str = "cuda",
    max_seconds: float | None = None,
    static_cam: bool = True,
    overlay_max_width: int = 640,
) -> HumanMotion:
    """Extract world-grounded 3D HumanMotion from a monocular clip using GVHMR."""
    p = Path(path).resolve()
    torch_dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    if torch_dev == "cuda" and (torch.cuda.mem_get_info()[0] < 3.5 * (1024**3)):
        print("[motion/gvhmr] GPU 剩余显存 < 3.5 GB，自动切换 CPU 提点以与训练进程共存 ...")
        torch_dev = "cpu"
    ort_device = _prepare_onnxruntime(torch_dev)

    _ensure_gvhmr_shims()
    gvhmr_dir, ckpt_dir, smplx_path = _resolve_gvhmr_paths()
    if str(gvhmr_dir) not in sys.path:
        sys.path.insert(0, str(gvhmr_dir))

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开动作文件: {p}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(src_fps) or src_fps <= 1.0 or src_fps > 240.0:
        src_fps = 30.0
    img_w, img_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_stride = max(1, int(round(src_fps / 30.0))) if src_fps > 40.0 else 1
    eff_fps = src_fps / float(frame_stride)
    max_src_frames = int(round(max_seconds * src_fps)) if max_seconds is not None else None

    ov_scale = min(1.0, overlay_max_width / max(img_w, 1))
    ov_w, ov_h = max(2, int(round(img_w * ov_scale)) // 2 * 2), max(2, int(round(img_h * ov_scale)) // 2 * 2)
    cam_tag = "static_cam" if static_cam else "moving_cam"
    skel_tag = "SMPLX_NEUTRAL.npz" if smplx_path is not None else "neutral_tpose_22"
    print(f"[motion/gvhmr] Decoding {p.name} ({img_w}x{img_h} @ {src_fps:.2f}->{eff_fps:.2f} fps, stride={frame_stride}, {cam_tag}, skeleton={skel_tag}, device={torch_dev}) ...")

    det_model = _get_yolox_detector(ort_device)
    frames_rgb, overlay_frames, bboxes_raw, valid_bbox = [], [], [], []
    prev_bbox = None
    raw_idx = 0
    while max_src_frames is None or raw_idx < max_src_frames:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if raw_idx % frame_stride == 0:
            chosen = _select_main_dancer_bbox(det_model(frame_bgr), prev_bbox, img_w, img_h)
            if chosen is not None:
                prev_bbox = chosen
                bboxes_raw.append(chosen.astype(np.float64))
                valid_bbox.append(True)
            else:
                bboxes_raw.append(np.zeros(4, dtype=np.float64))
                valid_bbox.append(False)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames_rgb.append(rgb)
            overlay_frames.append(cv2.resize(rgb, (ov_w, ov_h), interpolation=cv2.INTER_AREA))
        raw_idx += 1
    cap.release()

    n = len(frames_rgb)
    valid_arr = np.asarray(valid_bbox, dtype=bool)
    valid_ratio = float(np.mean(valid_arr)) if n > 0 else 0.0
    if n < 8 or valid_arr.sum() < max(4, int(0.2 * n)):
        raise RuntimeError(f"动作帧数或有效人体检测不足 (frames={n}, valid={valid_ratio * 100:.1f}%)。")

    bbx_xyxy_t = torch.from_numpy(_interp_and_smooth_bboxes(np.asarray(bboxes_raw, dtype=np.float64), valid_arr).astype(np.float32))

    from hmr4d.model.gvhmr.pipeline.gvhmr_pipeline import Pipeline
    from hmr4d.model.gvhmr.utils import stats_compose
    from hmr4d.model.gvhmr.utils.endecoder import EnDecoder
    from hmr4d.network.gvhmr.relative_transformer import NetworkEncoderRoPE
    from hmr4d.network.hmr2 import load_hmr2
    from hmr4d.utils.geo.flip_utils import flip_heatmap_coco17
    from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy, normalize_kp2d
    from hmr4d.utils.geo_transform import compute_cam_angvel
    from hmr4d.utils.kpts.kp2d_utils import keypoints_from_heatmaps
    from hmr4d.utils.preproc.vitfeat_extractor import get_batch
    from hmr4d.utils.preproc.vitpose_pytorch import build_model as build_vitpose

    bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy_t, base_enlarge=1.2).float()
    frames_np = np.stack(frames_rgb, axis=0)
    imgs_tensor, _ = get_batch(frames_np, bbx_xys, img_ds=1.0, img_dst_size=256, path_type="np")
    del frames_rgb
    batch_size = 32 if torch_dev == "cuda" else 8

    print(f"[motion/gvhmr] Running ViTPose-H on {n} frames ...")
    with _torch_load_allow_unsafe_weights():
        vitpose_model = build_vitpose("ViTPose_huge_coco_256x192", str(ckpt_dir / "vitpose" / "vitpose-h-multi-coco.pth")).to(torch_dev).eval()
    kp2d_chunks = []
    with torch.no_grad():
        for j in range(0, n, batch_size):
            imgs_b = imgs_tensor[j : j + batch_size, :, :, 32:224].to(torch_dev, non_blocking=True)
            hm, hm_flip = vitpose_model(torch.cat([imgs_b, imgs_b.flip(3)], dim=0)).chunk(2)
            hm = 0.5 * (hm + flip_heatmap_coco17(hm_flip))
            bbx_b = bbx_xys[j : j + batch_size]
            scale = (torch.cat((bbx_b[:, [2]] * (24.0 / 32.0), bbx_b[:, [2]]), dim=1) / 200.0).numpy()
            preds, maxvals = keypoints_from_heatmaps(heatmaps=hm.float().cpu().numpy(), center=bbx_b[:, :2].numpy(), scale=scale, use_udp=True)
            kp2d_chunks.append(torch.from_numpy(np.concatenate((preds, maxvals), axis=-1).astype(np.float32)))
    kp2d = torch.cat(kp2d_chunks, dim=0)
    del vitpose_model
    if torch_dev == "cuda":
        torch.cuda.empty_cache()

    print(f"[motion/gvhmr] Extracting HMR2.0a features on {n} frames ...")
    with _torch_load_allow_unsafe_weights():
        hmr2_model = load_hmr2(checkpoint_path=ckpt_dir / "hmr2" / "epoch=10-step=25000.ckpt").to(torch_dev).eval()
    with torch.no_grad():
        f_imgseq = torch.cat(
            [hmr2_model({"img": imgs_tensor[j : j + batch_size].to(torch_dev, non_blocking=True)}).detach().cpu() for j in range(0, n, batch_size)],
            dim=0,
        )
    del hmr2_model, imgs_tensor
    if torch_dev == "cuda":
        torch.cuda.empty_cache()

    K_single = estimate_K(img_w, img_h)
    K_fullimg = K_single.repeat(n, 1, 1)
    R_w2c = torch.eye(3, dtype=torch.float32).repeat(n, 1, 1) if static_cam else _estimate_moving_cam_R_w2c(frames_np, K_single.numpy(), step=4)
    del frames_np
    cam_angvel = compute_cam_angvel(R_w2c)

    print(f"[motion/gvhmr] Running GVHMR temporal recovery ({n} frames, {cam_tag}) ...")

    class _FlexibleEnDecoder(EnDecoder):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            stats = stats_compose.MM_V1_AMASS_LOCAL_BEDLAM_CAM
            self.register_buffer("mean", torch.tensor(stats["mean"]).float(), False)
            self.register_buffer("std", torch.tensor(stats["std"]).float(), False)
            self.noise_pose_k = 10
            if smplx_path is not None:
                from hmr4d.utils.body_model.smplx_lite import SmplxLiteV437Coco17
                with _torch_load_allow_unsafe_weights():
                    self.smplx_model = SmplxLiteV437Coco17(model_path=smplx_path)
            else:
                self.smplx_model = _NeutralAnthropometricSMPLX22()
            parents = self.smplx_model.parents[:22]
            self.register_buffer("parents_tensor", parents, False)
            self.parents = parents.tolist()

    class _InferencePipeline(Pipeline):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.args = SimpleNamespace(normalize_cam_angvel=True, weights=None, static_conf=None)
            self.weights = None
            self.denoiser3d = NetworkEncoderRoPE()
            self.endecoder = _FlexibleEnDecoder()
            cam_stats = stats_compose.cam_angvel["manual"]
            self.register_buffer("cam_angvel_mean", torch.tensor(cam_stats["mean"]), persistent=False)
            self.register_buffer("cam_angvel_std", torch.tensor(cam_stats["std"]), persistent=False)

    pipeline = _InferencePipeline()
    with _torch_load_allow_unsafe_weights():
        raw_sd = torch.load(ckpt_dir / "gvhmr" / "gvhmr_siga24_release.ckpt", map_location="cpu")["state_dict"]
    pipeline.load_state_dict({k[9:]: v for k, v in raw_sd.items() if k.startswith("pipeline.")}, strict=False)
    pipeline = pipeline.to(torch_dev).eval()

    batch = {
        "length": torch.tensor([n], dtype=torch.long, device=torch_dev),
        "obs": normalize_kp2d(kp2d, bbx_xys)[None].to(torch_dev),
        "bbx_xys": bbx_xys[None].to(torch_dev),
        "K_fullimg": K_fullimg[None].to(torch_dev),
        "cam_angvel": cam_angvel[None].to(torch_dev),
        "f_imgseq": f_imgseq[None].to(torch_dev),
    }
    with torch.no_grad():
        outputs = pipeline.forward(batch, train=False, postproc=True, static_cam=static_cam)
        joints_y, local_mat, fk_mat = pipeline.endecoder.fk_v2(**outputs["pred_smpl_params_global"], get_intermediate=True)
        static_conf_6 = outputs["static_conf_logits"][0].sigmoid().float().cpu().numpy()
        joints_y_np = joints_y[0].float().cpu().numpy().astype(np.float64)
        local_rot_np = local_mat[0, :, :, :3, :3].float().cpu().numpy().astype(np.float64)
        fk_rot_np = fk_mat[0, :, :, :3, :3].float().cpu().numpy().astype(np.float64)

    del pipeline, outputs, batch, joints_y, local_mat, fk_mat
    gc.collect()
    if torch_dev == "cuda":
        torch.cuda.empty_cache()

    # Convert SMPL-X Gravity-View Y-up (+X=left, +Y=up, +Z=fwd) -> canonical Z-up (+X=fwd, +Y=left, +Z=up).
    R_y2z = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    joints_z_raw = np.einsum("ij,tlj->tli", R_y2z, joints_y_np)
    fk_rot_z = np.einsum("ab,tlbc,dc->tlad", R_y2z, fk_rot_np, R_y2z)
    joints_z_raw, fk_rot_z, n_flip_fixed = _repair_gvhmr_yaw_flips(joints_z_raw, fk_rot_z, eff_fps)
    if n_flip_fixed > 0:
        print(f"[motion/gvhmr] Repaired {n_flip_fixed} frames of monocular 180-deg yaw-flip glitches.")
    joints_z = zero_phase_lowpass(joints_z_raw, fps=eff_fps, cutoff_hz=6.0, order=3)

    smplx_map = {
        "pelvis": 0, "chest": 9, "neck": 12, "head": 15,
        "right_hip": 2, "right_knee": 5, "right_foot": 8, "right_toe": 11,
        "right_shoulder": 17, "right_elbow": 19, "right_wrist": 21,
        "left_hip": 1, "left_knee": 4, "left_foot": 7, "left_toe": 10,
        "left_shoulder": 16, "left_elbow": 18, "left_wrist": 20,
    }
    positions = np.stack([joints_z[:, smplx_map[name]] for name in CANONICAL_NAMES], axis=1)
    foot_ids = [CANONICAL_NAMES.index(k) for k in ("right_foot", "left_foot", "right_toe", "left_toe")]
    # Remove slow monocular GVHMR vertical floor drift over long clips via a smooth rolling lower envelope
    # (~1.8s window >> human jump hang time <=0.6s), preserving sharp jump arcs while keeping stance at z=0.
    both_min_z = np.min(positions[:, foot_ids, 2], axis=1)
    if n >= max(15, int(round(eff_fps * 2.5))):
        from scipy.ndimage import percentile_filter

        win = max(9, int(round(eff_fps * 1.8)))
        if win % 2 == 0:
            win += 1
        raw_floor = percentile_filter(both_min_z, percentile=8, size=min(win, n), mode="nearest")
        floor_curve = zero_phase_lowpass(raw_floor, fps=eff_fps, cutoff_hz=0.45, order=2)
        positions[:, :, 2] -= floor_curve[:, None]
    else:
        positions[:, :, 2] -= float(np.quantile(both_min_z, 0.02))

    rotations = np.empty((n, len(CANONICAL_NAMES), 4), dtype=np.float64)
    for idx_c, name in enumerate(CANONICAL_NAMES):
        q_wxyz = Rotation.from_matrix(fk_rot_z[:, smplx_map[name]]).as_quat()[:, [3, 0, 1, 2]]
        for t in range(1, n):
            if np.dot(q_wxyz[t], q_wxyz[t - 1]) < 0.0:
                q_wxyz[t] *= -1.0
        rotations[:, idx_c] = q_wxyz

    R_head_rel = np.einsum("tij,tjk->tik", local_rot_np[:, 12], local_rot_np[:, 15])
    rel_head_yaw_ccw = np.clip(
        zero_phase_lowpass(np.arctan2(R_head_rel[:, 0, 2], R_head_rel[:, 2, 2]), fps=eff_fps, cutoff_hz=2.2, order=3),
        -1.0,
        1.0,
    )
    contacts = _detect_gvhmr_contacts(
        static_conf_6,
        r_ankle=positions[:, CANONICAL_NAMES.index("right_foot")],
        r_toe=positions[:, CANONICAL_NAMES.index("right_toe")],
        l_ankle=positions[:, CANONICAL_NAMES.index("left_foot")],
        l_toe=positions[:, CANONICAL_NAMES.index("left_toe")],
        fps=eff_fps,
    )

    kp2d_np = kp2d.numpy()
    ov_k2d = kp2d_np[:, :, :2].copy()
    ov_k2d[:, :, 0] *= ov_w / max(img_w, 1)
    ov_k2d[:, :, 1] *= ov_h / max(img_h, 1)
    scores_2d = kp2d_np[:, :, 2].astype(np.float32)
    mean_conf = float(np.mean(scores_2d[:, 5:17]))

    prov = {
        "source_file": p.name,
        "motion_backend": "gvhmr",
        "static_cam": bool(static_cam),
        "source_fps": float(src_fps),
        "effective_fps": float(eff_fps),
        "frames_decoded": int(n),
        "valid_frame_ratio": round(valid_ratio, 4),
        "mean_keypoint_confidence": round(mean_conf, 4),
    }
    motion_overlay = {
        "frames_rgb": overlay_frames,
        "keypoints_2d": ov_k2d.astype(np.float32),
        "scores_2d": scores_2d,
        "label": "Source MP4 + GVHMR (ViTPose 2D)",
    }
    flight_n = int((~(contacts[:, 0] | contacts[:, 1])).sum())
    print(
        f"[motion/gvhmr] Done: {n} frames @ {eff_fps:.2f} fps, valid={valid_ratio*100:.1f}%, "
        f"mean_2d_conf={mean_conf:.2f}, stance(R/L)={contacts[:,0].mean()*100:.0f}%/{contacts[:,1].mean()*100:.0f}%, flight={flight_n}f"
    )
    return HumanMotion(
        fps=eff_fps,
        positions=positions,
        rotations=rotations,
        provenance=prov,
        head_yaw_ccw=rel_head_yaw_ccw,
        motion_overlay=motion_overlay,
        precomputed_contacts=contacts,
    )
