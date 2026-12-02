"""Unified motion loaders (.mp4/.bvh/.pkl/.npz) & 50 Hz resampler in z-up meters."""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp

CANONICAL_NAMES: tuple[str, ...] = (
    "pelvis",
    "chest",
    "neck",
    "head",
    "right_hip",
    "right_knee",
    "right_foot",
    "right_toe",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_hip",
    "left_knee",
    "left_foot",
    "left_toe",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
)


def unit_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def zero_phase_lowpass(x: np.ndarray, fps: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fps
    if cutoff_hz <= 0.0 or cutoff_hz >= nyq * 0.95 or x.shape[0] <= 3 * (order + 1):
        return x
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return filtfilt(b, a, x, axis=0)


def axis_rotation(up_axis: str) -> Rotation:
    if up_axis == "y":
        return Rotation.from_matrix([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    return Rotation.identity()


@dataclass
class HumanMotion:
    """Canonical 18-landmark human sequence in right-handed z-up metres."""

    fps: float
    positions: np.ndarray  # (T, 18, 3)
    rotations: np.ndarray  # (T, 18, 4) wxyz
    provenance: dict
    head_yaw_ccw: np.ndarray | None = None
    motion_overlay: dict | None = None
    precomputed_contacts: np.ndarray | None = None
    arm_vis: np.ndarray | None = None  # (T, 4) visibility in [0, 1] for [R_el, R_wr, L_el, L_wr]

    def point(self, name: str) -> np.ndarray:
        return self.positions[:, CANONICAL_NAMES.index(name)]

    def quat(self, name: str) -> np.ndarray:
        return self.rotations[:, CANONICAL_NAMES.index(name)]

    @property
    def num_frames(self) -> int:
        return int(self.positions.shape[0])

    @property
    def duration(self) -> float:
        return (self.num_frames - 1) / self.fps

    def sample(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        times = np.asarray(times, dtype=np.float64)
        old = np.arange(self.num_frames, dtype=np.float64) / self.fps
        t_c = np.clip(times, 0.0, self.duration)
        n_j = len(CANONICAL_NAMES)
        pos = np.empty((len(times), n_j, 3), dtype=np.float64)
        quat = np.empty((len(times), n_j, 4), dtype=np.float64)
        for j in range(n_j):
            for k in range(3):
                pos[:, j, k] = np.interp(t_c, old, self.positions[:, j, k])
            slerp = Slerp(old, Rotation.from_quat(self.rotations[:, j, [1, 2, 3, 0]]))
            quat[:, j] = slerp(t_c).as_quat()[:, [3, 0, 1, 2]]
        hy = np.interp(t_c, old, self.head_yaw_ccw) if self.head_yaw_ccw is not None else None
        return pos, quat, hy


def compute_body_frames(human: HumanMotion) -> np.ndarray:
    left_hip = human.point("left_hip") - human.point("right_hip")
    left_sh = human.point("left_shoulder") - human.point("right_shoulder")
    spine_up = unit_vec(human.point("chest") - human.point("pelvis"))
    fwd0 = unit_vec(np.cross(unit_vec(0.5 * left_hip + 0.5 * left_sh), spine_up))
    lat_ax0 = unit_vec(np.cross(spine_up, fwd0))
    sh_up = unit_vec(np.cross(fwd0, unit_vec(left_sh)))
    sh_tilt = np.sum(sh_up * lat_ax0, axis=-1)
    sh_tilt_dyn = np.clip(sh_tilt - float(np.median(sh_tilt)), -0.32, 0.32)
    up = unit_vec(spine_up + 0.65 * sh_tilt_dyn[:, None] * lat_ax0)
    fwd = unit_vec(np.cross(unit_vec(0.55 * left_hip + 0.45 * left_sh), up))
    return np.stack([fwd, unit_vec(np.cross(up, fwd)), up], axis=-1)


def compute_head_yaw_relative(human: HumanMotion, body_frames: np.ndarray) -> np.ndarray:
    if human.head_yaw_ccw is not None:
        return np.clip(human.head_yaw_ccw, -1.1, 1.1)
    r_chest = Rotation.from_quat(human.quat("chest")[:, [1, 2, 3, 0]])
    r_head = Rotation.from_quat(human.quat("head")[:, [1, 2, 3, 0]])
    r_rel = r_head * r_chest.inv()
    rotvec = (r_rel * r_rel.mean().inv()).as_rotvec()
    return np.clip(np.sum(rotvec * body_frames[:, :, 2], axis=-1), -1.1, 1.1)


def _cleanup_contact_runs(raw: np.ndarray, min_stance: int, min_swing: int) -> np.ndarray:
    """Remove brief jittery contact/swing glitches shorter than physical step durations."""
    out = np.asarray(raw, dtype=bool).copy()
    n = len(out)
    if n < 4:
        return out
    for target_val, min_len in ((False, min_swing), (True, min_stance)):
        i = 0
        while i < n:
            if out[i] != target_val:
                i += 1
                continue
            j = i
            while j < n and out[j] == target_val:
                j += 1
            if (j - i) < min_len and (i > 0 or j < n):
                out[i:j] = not target_val
            i = j
    return out


def detect_foot_contacts(
    human: HumanMotion,
    *,
    height_thresh_m: float = 0.058,
    speed_thresh_m_s: float = 0.19,
    min_run_frames: int = 3,
) -> np.ndarray:
    """Detect right/left foot stance contacts with dual-threshold hysteresis + min-run filtering."""
    if human.precomputed_contacts is not None and human.precomputed_contacts.shape == (human.num_frames, 2):
        return human.precomputed_contacts.astype(bool).copy()

    dt = 1.0 / human.fps
    r_foot, l_foot = human.point("right_foot"), human.point("left_foot")
    r_toe, l_toe = human.point("right_toe"), human.point("left_toe")
    floor_z = float(np.quantile(np.concatenate([r_foot[:, 2], l_foot[:, 2], r_toe[:, 2], l_toe[:, 2]]), 0.02))
    contacts = np.zeros((human.num_frames, 2), dtype=bool)
    min_stance = max(2, int(round(human.fps * 0.06)))
    min_swing = max(min_run_frames, int(round(human.fps * 0.09)))

    h_lift, h_land = height_thresh_m * 1.15, height_thresh_m * 0.85
    v_lift, v_land = speed_thresh_m_s * 1.35, speed_thresh_m_s * 0.85

    for idx, (foot, toe) in enumerate(((r_foot, r_toe), (l_foot, l_toe))):
        h_min = np.minimum(foot[:, 2], toe[:, 2]) - floor_z
        v_min = np.minimum(
            np.linalg.norm(np.gradient(foot, dt, axis=0), axis=-1),
            np.linalg.norm(np.gradient(toe, dt, axis=0), axis=-1),
        )
        state = bool((h_min[0] < height_thresh_m) and (v_min[0] < speed_thresh_m_s * 1.2))
        seq = np.empty(human.num_frames, dtype=bool)
        for t in range(human.num_frames):
            if state and ((h_min[t] > h_lift) or (v_min[t] > v_lift)):
                state = False
            elif (not state) and (h_min[t] < h_land) and (v_min[t] < v_land):
                state = True
            seq[t] = state
        contacts[:, idx] = _cleanup_contact_runs(seq, min_stance=min_stance, min_swing=min_swing)
    return contacts


def _auto_bvh_joint_map(bvh_names: list[str]) -> dict[str, str]:
    lower_map = {n.lower(): n for n in bvh_names}

    def pick(candidates: tuple[str, ...]) -> str:
        for c in candidates:
            if c in lower_map:
                return lower_map[c]
            for k, orig in lower_map.items():
                if k.endswith(c):
                    return orig
        raise ValueError(f"Cannot auto-map BVH joint candidates {candidates} in {bvh_names[:16]}")

    rules = {
        "pelvis": ("hips", "pelvis", "root"),
        "chest": ("spine3", "spine2", "chest", "spine1", "spine"),
        "neck": ("neck", "neck1"),
        "head": ("head",),
        "right_hip": ("rightupleg", "upperleg_r", "r_thigh", "righthip", "rhip"),
        "right_knee": ("rightleg", "lowerleg_r", "r_shin", "rightknee", "rknee"),
        "right_foot": ("rightfoot", "foot_r", "r_foot", "rightankle"),
        "right_toe": ("righttoe", "righttoebase", "toes_r", "rightfoot", "foot_r"),
        "right_shoulder": ("rightarm", "upperarm_r", "r_upperarm", "rightshoulder"),
        "right_elbow": ("rightforearm", "lowerarm_r", "r_forearm", "rightelbow"),
        "right_wrist": ("righthand", "hand_r", "r_hand", "rightwrist"),
        "left_hip": ("leftupleg", "upperleg_l", "l_thigh", "lefthip", "lhip"),
        "left_knee": ("leftleg", "lowerleg_l", "l_shin", "leftknee", "lknee"),
        "left_foot": ("leftfoot", "foot_l", "l_foot", "leftankle"),
        "left_toe": ("lefttoe", "lefttoebase", "toes_l", "leftfoot", "foot_l"),
        "left_shoulder": ("leftarm", "upperarm_l", "l_upperarm", "leftshoulder"),
        "left_elbow": ("leftforearm", "lowerarm_l", "l_forearm", "leftelbow"),
        "left_wrist": ("lefthand", "hand_l", "l_hand", "leftwrist"),
    }
    return {k: pick(v) for k, v in rules.items()}


def load_bvh(path: str | Path, *, up_axis: str = "y") -> HumanMotion:
    path = Path(path).resolve()
    hierarchy, motion = path.read_text(encoding="utf-8-sig").split("MOTION", 1)
    tokens = re.findall(r"[{}]|[^\s{}]+", hierarchy)
    cursor = 0
    joints: list[tuple[str, int, np.ndarray, list[str], int]] = []
    channel_count = 0

    def take() -> str:
        nonlocal cursor
        tok = tokens[cursor]
        cursor += 1
        return tok

    def parse_joint(parent: int) -> None:
        nonlocal channel_count
        name = take()
        take()  # "{"
        take()  # "OFFSET"
        offset = np.array([float(take()) for _ in range(3)], dtype=np.float64)
        take()  # "CHANNELS"
        count = int(take())
        channels = [take() for _ in range(count)]
        idx = len(joints)
        joints.append((name, parent, offset, channels, channel_count))
        channel_count += count
        while (kind := take()) != "}":
            if kind == "JOINT":
                parse_joint(idx)
            elif kind == "End":
                for _ in range(7):  # Site { OFFSET x y z }
                    take()

    take()  # HIERARCHY
    take()  # ROOT
    parse_joint(-1)
    match = re.fullmatch(r"\s*Frames:\s*(\d+)\s*Frame\s+Time:\s*([\d.eE+\-]+)\s*(.*)", motion, re.S)
    assert match is not None
    n_frames, dt = int(match[1]), float(match[2])
    values = np.fromstring(match[3], sep=" ", dtype=np.float64).reshape(n_frames, channel_count)

    names = [j[0] for j in joints]
    mapping = _auto_bvh_joint_map(names)
    positions: list[np.ndarray] = []
    rotations: list[Rotation] = []
    for _, parent, offset, channels, start in joints:
        local_pos = np.broadcast_to(offset, (n_frames, 3)).copy()
        for k, ch in enumerate(channels):
            if ch.endswith("position"):
                local_pos[:, "XYZ".index(ch[0])] = values[:, start + k]
        rc = [(k, ch) for k, ch in enumerate(channels) if ch.endswith("rotation")]
        local_rot = Rotation.from_euler("".join(ch[0] for _, ch in rc), values[:, [start + k for k, _ in rc]], degrees=True)
        positions.append(local_pos if parent < 0 else positions[parent] + rotations[parent].apply(local_pos))
        rotations.append(local_rot if parent < 0 else rotations[parent] * local_rot)

    world = axis_rotation(up_axis)
    p_raw = np.stack([world.apply(positions[names.index(mapping[k])]) for k in CANONICAL_NAMES], axis=1)
    h_est = float(np.median(p_raw[:, CANONICAL_NAMES.index("head"), 2] - p_raw[:, CANONICAL_NAMES.index("right_foot"), 2]))
    factor = 0.001 if abs(h_est) > 400.0 else (0.01 if abs(h_est) > 10.0 else 1.0)
    p = p_raw * factor
    if h_est < 0:
        flip = Rotation.from_euler("x", np.pi)
        p = flip.apply(p.reshape(-1, 3)).reshape(p.shape)
        world = flip * world

    q = np.stack([(world * rotations[names.index(mapping[k])]).as_quat()[:, [3, 0, 1, 2]] for k in CANONICAL_NAMES], axis=1)
    for t in range(1, n_frames):
        q[t, np.sum(q[t] * q[t - 1], axis=-1) < 0] *= -1.0
    return HumanMotion(fps=1.0 / dt, positions=p, rotations=q, provenance={"source_file": path.name, "source_format": "bvh"})


def _coco17_to_human_motion(kpts: np.ndarray, *, fps: float, provenance: dict) -> HumanMotion:
    """Convert (T, 17, 3) COCO-17 3D keypoints into denoised HumanMotion."""
    kpts = np.asarray(kpts, dtype=np.float64).copy()
    n = kpts.shape[0]
    t_idx = np.arange(n)
    for j in range(17):
        for c in range(3):
            col = kpts[:, j, c]
            bad = ~np.isfinite(col)
            if bad.any() and (~bad).any():
                kpts[bad, j, c] = np.interp(t_idx[bad], t_idx[~bad], col[~bad])

    y_span = float(np.median(kpts[:, 0, 1] - 0.5 * (kpts[:, 15, 1] + kpts[:, 16, 1])))
    z_span = float(np.median(kpts[:, 0, 2] - 0.5 * (kpts[:, 15, 2] + kpts[:, 16, 2])))
    up_axis = "y" if abs(y_span) >= abs(z_span) else "z"
    height_raw = max(abs(y_span), abs(z_span))
    scale = 0.001 if height_raw > 400.0 else (0.01 if height_raw > 10.0 else 1.0)

    p_w = axis_rotation(up_axis).apply((kpts * scale).reshape(-1, 3)).reshape(n, 17, 3)
    if float(np.median(p_w[:, 0, 2] - 0.5 * (p_w[:, 15, 2] + p_w[:, 16, 2]))) < 0.0:
        p_w = Rotation.from_euler("x", np.pi).apply(p_w.reshape(-1, 3)).reshape(n, 17, 3)
    p_w = zero_phase_lowpass(p_w, fps=fps, cutoff_hz=4.0, order=4)

    nose, l_ear, r_ear = p_w[:, 0], p_w[:, 3], p_w[:, 4]
    l_sh, r_sh, l_el, r_el, l_wr, r_wr = p_w[:, 5], p_w[:, 6], p_w[:, 7], p_w[:, 8], p_w[:, 9], p_w[:, 10]
    l_hip, r_hip, l_kn, r_kn, l_an, r_an = p_w[:, 11], p_w[:, 12], p_w[:, 13], p_w[:, 14], p_w[:, 15], p_w[:, 16]

    pelvis, chest, head = 0.5 * (l_hip + r_hip), 0.5 * (l_sh + r_sh), 0.5 * (l_ear + r_ear)
    neck = 0.65 * chest + 0.35 * head
    left_v = unit_vec(0.55 * (l_hip - r_hip) + 0.45 * (l_sh - r_sh))
    up_v = unit_vec(chest - pelvis)
    fwd_v = unit_vec(np.cross(left_v, up_v))
    torso_mat = np.stack([fwd_v, unit_vec(np.cross(up_v, fwd_v)), up_v], axis=-1)
    fwd_xy = unit_vec(np.column_stack([fwd_v[:, 0], fwd_v[:, 1], np.zeros(n)]))

    hf_t = np.einsum("tji,ti->tj", torso_mat, unit_vec(nose - head))
    hl_t = np.einsum("tji,ti->tj", torso_mat, unit_vec(l_ear - r_ear))
    rel_head_yaw = 0.5 * (np.arctan2(hf_t[:, 1], hf_t[:, 0]) + np.arctan2(-hl_t[:, 0], hl_t[:, 1]))
    rel_head_yaw = np.clip(zero_phase_lowpass(rel_head_yaw, fps=fps, cutoff_hz=1.8, order=4), -1.0, 1.0)

    pts_map = {
        "pelvis": pelvis, "chest": chest, "neck": neck, "head": head,
        "right_hip": r_hip, "right_knee": r_kn, "right_foot": r_an, "right_toe": r_an + 0.14 * fwd_xy,
        "right_shoulder": r_sh, "right_elbow": r_el, "right_wrist": r_wr,
        "left_hip": l_hip, "left_knee": l_kn, "left_foot": l_an, "left_toe": l_an + 0.14 * fwd_xy,
        "left_shoulder": l_sh, "left_elbow": l_el, "left_wrist": l_wr,
    }
    positions = np.stack([pts_map[k] for k in CANONICAL_NAMES], axis=1)
    torso_q = Rotation.from_matrix(torso_mat).as_quat()[:, [3, 0, 1, 2]]
    rotations = np.broadcast_to(torso_q[:, None, :], (n, len(CANONICAL_NAMES), 4)).copy()
    head_rot = Rotation.from_matrix(torso_mat) * Rotation.from_euler("z", rel_head_yaw[:, None])
    rotations[:, CANONICAL_NAMES.index("head")] = head_rot.as_quat()[:, [3, 0, 1, 2]]
    return HumanMotion(fps=fps, positions=positions, rotations=rotations, provenance=provenance, head_yaw_ccw=rel_head_yaw)


def load_aist_pkl(path: str | Path, *, fps: float = 60.0) -> HumanMotion:
    """Load COCO-17 3D keypoints from an AIST++-style `.pkl` file.

    Security note: uses `pickle.load`, which can execute arbitrary code on
    malicious inputs. Only pass `.pkl` files from trusted sources; prefer `.npz`
    (`allow_pickle=False`) or `.bvh` when exchanging untrusted motion files.
    """
    path = Path(path).resolve()
    with path.open("rb") as fh:
        raw = pickle.load(fh)
    kpts = raw.get("keypoints3d_optim")
    if kpts is None:
        kpts = raw["keypoints3d"]
    return _coco17_to_human_motion(kpts, fps=fps, provenance={"source_file": path.name, "source_format": "aist_pkl"})


def load_keypoints_npz(path: str | Path, *, default_fps: float = 30.0) -> HumanMotion:
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as z:
        fps = float(np.asarray(z["fps"]).reshape(-1)[0]) if "fps" in z.files else default_fps
        for key in ("keypoints3d_optim", "keypoints3d", "joints3d", "positions"):
            if key in z.files:
                arr = np.asarray(z[key], dtype=np.float64)
                prov = {"source_file": path.name, "source_format": f"npz_{key}"}
                if arr.shape[1:] == (17, 3):
                    return _coco17_to_human_motion(arr, fps=fps, provenance=prov)
                rot = np.zeros((len(arr), 18, 4), dtype=np.float64)
                rot[:, :, 0] = 1.0
                return HumanMotion(fps=fps, positions=arr, rotations=rot, provenance=prov)
    raise ValueError(f"Unsupported .npz motion file: {path.name}")


def resample_human_clip(
    human: HumanMotion,
    *,
    start_s: float = 0.0,
    duration_s: float | None = None,
    target_fps: float = 50.0,
    speed: float = 0.90,
    ease_s: float = 0.25,
    local_slowdown: np.ndarray | None = None,
) -> tuple[HumanMotion, np.ndarray, np.ndarray]:
    """Slice, time-scale with smooth endpoint ease-in/out (+ optional local slowdown), and resample to 50 Hz."""
    start_s = max(0.0, float(start_s))
    avail_s = max(0.5, human.duration - start_s)
    duration_s = avail_s if duration_s is None else min(max(0.5, float(duration_s)), avail_s)

    orig_contacts = detect_foot_contacts(human)
    if local_slowdown is not None and len(local_slowdown) >= 4:
        slow_arr = np.clip(np.asarray(local_slowdown, dtype=np.float64), 1.0, 1.75)
        out_duration = (duration_s / speed) * float(np.mean(slow_arr))
    else:
        slow_arr = None
        out_duration = duration_s / speed

    count = int(round(out_duration * target_fps)) + 1
    t_out = np.arange(count, dtype=np.float64) / target_fps
    if t_out[-1] < 2.0 * ease_s:
        ease_s = 0.20 * t_out[-1]

    rate = np.ones(count, dtype=np.float64)
    m_start = t_out < ease_s
    rate[m_start] = 0.5 - 0.5 * np.cos(np.pi * t_out[m_start] / ease_s)
    m_end = t_out > (t_out[-1] - ease_s)
    rate[m_end] = 0.5 - 0.5 * np.cos(np.pi * (t_out[-1] - t_out[m_end]) / ease_s)
    if slow_arr is not None:
        rate = rate / np.interp(np.linspace(0.0, 1.0, count), np.linspace(0.0, 1.0, len(slow_arr)), slow_arr)

    phase = np.concatenate([[0.0], np.cumsum(0.5 * (rate[:-1] + rate[1:]))])
    source_times = start_s + duration_s * (phase / phase[-1])

    pos, rot, hy = human.sample(source_times)
    src_ids = np.clip(np.rint(source_times * human.fps).astype(int), 0, human.num_frames - 1)
    contact = orig_contacts[src_ids].copy()

    rf_i, rt_i = CANONICAL_NAMES.index("right_foot"), CANONICAL_NAMES.index("right_toe")
    lf_i, lt_i = CANONICAL_NAMES.index("left_foot"), CANONICAL_NAMES.index("left_toe")
    floor_z = float(np.quantile(np.concatenate([pos[:, rf_i, 2], pos[:, lf_i, 2], pos[:, rt_i, 2], pos[:, lt_i, 2]]), 0.03))
    r_h = np.minimum(pos[:, rf_i, 2], pos[:, rt_i, 2]) - floor_z
    l_h = np.minimum(pos[:, lf_i, 2], pos[:, lt_i, 2]) - floor_z
    r_ank_h = pos[:, rf_i, 2] - float(np.quantile(np.concatenate([pos[:, rf_i, 2], pos[:, lf_i, 2]]), 0.03))
    l_ank_h = pos[:, lf_i, 2] - float(np.quantile(np.concatenate([pos[:, rf_i, 2], pos[:, lf_i, 2]]), 0.03))
    dt_out = 1.0 / max(target_fps, 1.0)
    r_vxy = np.linalg.norm(np.gradient(pos[:, rf_i, :2], dt_out, axis=0), axis=-1)
    l_vxy = np.linalg.norm(np.gradient(pos[:, lf_i, :2], dt_out, axis=0), axis=-1)
    min_flight_out = max(8, int(round(target_fps * 0.16)))
    both_air = ~contact.any(axis=1)
    i_air, n_out = 0, len(contact)
    while i_air < n_out:
        if not both_air[i_air]:
            i_air += 1
            continue
        j_air = i_air
        while j_air < n_out and both_air[j_air]:
            j_air += 1
        seg_h = np.minimum(r_h[i_air:j_air], l_h[i_air:j_air])
        seg_ank_h = np.minimum(r_ank_h[i_air:j_air], l_ank_h[i_air:j_air])
        if (j_air - i_air) < min_flight_out or (float(np.max(seg_h)) < 0.095 and float(np.max(seg_ank_h)) < 0.130):
            for t in range(i_air, j_air):
                # Keep the fast-stepping foot in swing (False) and ground the slower supporting foot!
                contact[t, 0 if r_vxy[t] <= l_vxy[t] else 1] = True
        i_air = j_air

    motion_ov = {**human.motion_overlay, "source_frame_indices": src_ids} if human.motion_overlay is not None else None
    arm_vis = None
    if human.motion_overlay is not None and "scores_2d" in human.motion_overlay:
        sc2d = np.asarray(human.motion_overlay["scores_2d"], dtype=np.float64)
        if sc2d.ndim == 2 and sc2d.shape[1] >= 11:
            old_t = np.arange(len(sc2d), dtype=np.float64) / human.fps
            t_c = np.clip(source_times, 0.0, human.duration)
            # COCO-17 indices: 8=R_elbow, 10=R_wrist, 7=L_elbow, 9=L_wrist
            raw_c = np.column_stack([np.interp(t_c, old_t, sc2d[:, k]) for k in (8, 10, 7, 9)])
            sm_c = zero_phase_lowpass(raw_c, fps=target_fps, cutoff_hz=1.8, order=3)
            u = np.clip((sm_c - 0.50) / (0.76 - 0.50), 0.0, 1.0)
            arm_vis = u * u * (3.0 - 2.0 * u)

    prov = {
        **human.provenance,
        "clip_start_s": start_s,
        "clip_duration_s": duration_s,
        "playback_speed": float(speed),
        "target_fps": float(target_fps),
    }
    return HumanMotion(fps=target_fps, positions=pos, rotations=rot, provenance=prov, head_yaw_ccw=hy, motion_overlay=motion_ov, arm_vis=arm_vis), contact, source_times


def load_any_motion(
    path: str | Path,
    *,
    device: str = "cuda",
    max_motion_seconds: float | None = None,
    static_cam: bool = True,
) -> HumanMotion:
    """Auto-dispatch .mp4(.mov/.avi/.mkv/.webm) / .bvh / .pkl / .npz into canonical HumanMotion."""
    p = Path(path).resolve()
    ext = p.suffix.lower()
    if ext == ".bvh":
        return load_bvh(p)
    if ext == ".pkl":
        return load_aist_pkl(p)
    if ext == ".npz":
        return load_keypoints_npz(p)
    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        from .motion_loader import load_gvhmr_motion
        return load_gvhmr_motion(p, device=device, max_seconds=max_motion_seconds, static_cam=static_cam)
    raise ValueError(f"Unsupported input format '{ext}'")
