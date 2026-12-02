"""OmniRetarget Interaction Mesh & segment-proportional target builder for MOZI V1.0."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation, Slerp

from .loaders import CANONICAL_NAMES, HumanMotion, compute_body_frames, compute_head_yaw_relative, unit_vec
from .robot_model import ROBOT_LANDMARK_LINKS, MoziV1Model

MESH_NODE_NAMES: tuple[str, ...] = ROBOT_LANDMARK_LINKS + ("ground_right_anchor", "ground_left_anchor")
_R_SOLE_IDX = ROBOT_LANDMARK_LINKS.index("right_foot_sole")
_L_SOLE_IDX = ROBOT_LANDMARK_LINKS.index("left_foot_sole")
_SEMANTIC_EDGES: tuple[tuple[int, int], ...] = tuple(
    (MESH_NODE_NAMES.index(a), MESH_NODE_NAMES.index(b))
    for a, b in (
        ("right_wrist_tip", "left_wrist_tip"),
        ("right_wrist_tip", "chest_anchor"),
        ("left_wrist_tip", "chest_anchor"),
        ("right_wrist_tip", "head_tip"),
        ("left_wrist_tip", "head_tip"),
        ("right_wrist_tip", "right_hip_roll"),
        ("left_wrist_tip", "left_hip_roll"),
        ("right_elbow", "trunk"),
        ("left_elbow", "trunk"),
        ("right_foot_sole", "left_foot_sole"),
        ("right_foot_sole", "ground_right_anchor"),
        ("left_foot_sole", "ground_left_anchor"),
        ("trunk", "ground_right_anchor"),
        ("trunk", "ground_left_anchor"),
        ("right_knee", "left_knee"),
    )
)

HeadMode = Literal["track", "zero"]
LoopMode = Literal["stand", "cycle", "none"]


@dataclass
class RetargetTargets:
    fps: float
    num_frames: int
    landmark_names: tuple[str, ...]
    target_landmarks: np.ndarray  # (T, 15, 3)
    target_root_pos: np.ndarray  # (T, 3)
    target_root_quat_wxyz: np.ndarray  # (T, 4)
    target_right_foot_quat_wxyz: np.ndarray  # (T, 4)
    target_left_foot_quat_wxyz: np.ndarray  # (T, 4)
    target_head_joint_rad: np.ndarray  # (T,)
    contact: np.ndarray  # (T, 2) bool [right, left]
    ground_anchors: np.ndarray  # (T, 2, 3)
    laplacian_matrices: np.ndarray  # (T, 17, 17)
    target_laplacian_coords: np.ndarray  # (T, 17, 3)
    head_mode: HeadMode
    loop_mode: LoopMode
    lead_in_frames: int
    lead_out_frames: int
    stand_hold_frames: int
    cycle_yaw_delta_rad: float
    arm_conf: np.ndarray  # (T, 4) visibility in [0, 1] for [R_el, R_wr, L_el, L_wr]
    overlay_src_indices: np.ndarray | None
    scale_info: dict
    target_arm_q: np.ndarray | None = None  # (T, 6) [r_sp, r_sr, r_el, l_sp, l_sr, l_el] on MOZI 3-DOF manifold


def _quintic(u: np.ndarray | float) -> np.ndarray | float:
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _quat_yaw(q_wxyz: np.ndarray) -> float:
    return float(Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_euler("ZYX")[0])


def _slerp_two(q_a_wxyz: np.ndarray, q_b_wxyz: np.ndarray, s: np.ndarray) -> np.ndarray:
    qa = np.asarray(q_a_wxyz, dtype=np.float64)
    qb = -np.asarray(q_b_wxyz, dtype=np.float64) if np.dot(qa, q_b_wxyz) < 0.0 else np.asarray(q_b_wxyz, dtype=np.float64)
    rots = Rotation.from_quat(np.stack([[qa[1], qa[2], qa[3], qa[0]], [qb[1], qb[2], qb[3], qb[0]]], axis=0))
    return Slerp([0.0, 1.0], rots)(np.clip(s, 0.0, 1.0)).as_quat()[:, [3, 0, 1, 2]]


def _continuous_quat(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0.0:
            out[t] *= -1.0
    return out


def _make_stand_pose(robot: MoziV1Model, foot_mid_xy: np.ndarray, yaw: float) -> dict:
    stand = robot.stand_landmarks
    r_mid_local = 0.5 * (stand["right_foot_sole"][:2] + stand["left_foot_sole"][:2])
    rmat = Rotation.from_euler("z", float(yaw)).as_matrix()
    root_xy = np.asarray(foot_mid_xy, dtype=np.float64) - (rmat[:2, :2] @ r_mid_local)
    root_pos = np.array([root_xy[0], root_xy[1], robot.stand_root_z], dtype=np.float64)
    q_xyzw = Rotation.from_euler("z", float(yaw)).as_quat()
    root_q = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

    lms = np.array([root_pos + rmat @ (stand[name] - stand["trunk"]) for name in ROBOT_LANDMARK_LINKS], dtype=np.float64)
    lms[_R_SOLE_IDX, 2] = 0.0
    lms[_L_SOLE_IDX, 2] = 0.0
    return {"lms": lms, "root_pos": root_pos, "root_quat": root_q, "rf_quat": root_q.copy(), "lf_quat": root_q.copy(), "head_q": 0.0}


def _transform_pose_xy_yaw(pose: dict, target_foot_mid_xy: np.ndarray, target_yaw: float) -> dict:
    src_mid_xy = 0.5 * (pose["lms"][_R_SOLE_IDX, :2] + pose["lms"][_L_SOLE_IDX, :2])
    drot = Rotation.from_euler("z", float(target_yaw - _quat_yaw(pose["root_quat"])))
    dmat = drot.as_matrix()
    pivot = np.array([src_mid_xy[0], src_mid_xy[1], 0.0])
    dst_pivot = np.array([target_foot_mid_xy[0], target_foot_mid_xy[1], 0.0])

    def _rot_q(q_wxyz: np.ndarray) -> np.ndarray:
        q = (drot * Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])).as_quat()
        return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

    return {
        "lms": (pose["lms"] - pivot) @ dmat.T + dst_pivot,
        "root_pos": (pose["root_pos"] - pivot) @ dmat.T + dst_pivot,
        "root_quat": _rot_q(pose["root_quat"]),
        "rf_quat": _rot_q(pose["rf_quat"]),
        "lf_quat": _rot_q(pose["lf_quat"]),
        "head_q": float(pose["head_q"]),
    }


def _build_pose_transition(
    pose_a: dict,
    pose_b: dict,
    n_frames: int,
    *,
    hold_start: int = 0,
    hold_end: int = 0,
    exclude_first: bool = False,
    exclude_last: bool = False,
) -> dict:
    """Build a C2 minimum-jerk transition with physical alternating foot steps (zero skating)."""
    n_full = n_frames + int(exclude_first) + int(exclude_last)
    n_move = max(2, n_full - hold_start - hold_end)
    u_full = np.concatenate([np.zeros(hold_start), np.linspace(0.0, 1.0, n_move), np.ones(hold_end)])
    s_full = _quintic(u_full)

    lms = (1.0 - s_full[:, None, None]) * pose_a["lms"][None] + s_full[:, None, None] * pose_b["lms"][None]
    root_pos = (1.0 - s_full[:, None]) * pose_a["root_pos"][None] + s_full[:, None] * pose_b["root_pos"][None]
    root_quat = _slerp_two(pose_a["root_quat"], pose_b["root_quat"], s_full)
    rf_quat = _slerp_two(pose_a["rf_quat"], pose_b["rf_quat"], s_full)
    lf_quat = _slerp_two(pose_a["lf_quat"], pose_b["lf_quat"], s_full)
    head_q = (1.0 - s_full) * pose_a["head_q"] + s_full * pose_b["head_q"]

    contact = np.ones((n_full, 2), dtype=bool)
    rf_a, rf_b = pose_a["lms"][_R_SOLE_IDX], pose_b["lms"][_R_SOLE_IDX]
    lf_a, lf_b = pose_a["lms"][_L_SOLE_IDX], pose_b["lms"][_L_SOLE_IDX]
    d_r, d_l = float(np.linalg.norm(rf_b[:2] - rf_a[:2])), float(np.linalg.norm(lf_b[:2] - lf_a[:2]))
    dyaw_r = abs(math.atan2(math.sin(_quat_yaw(pose_b["rf_quat"]) - _quat_yaw(pose_a["rf_quat"])), math.cos(_quat_yaw(pose_b["rf_quat"]) - _quat_yaw(pose_a["rf_quat"]))))
    dyaw_l = abs(math.atan2(math.sin(_quat_yaw(pose_b["lf_quat"]) - _quat_yaw(pose_a["lf_quat"])), math.cos(_quat_yaw(pose_b["lf_quat"]) - _quat_yaw(pose_a["lf_quat"]))))
    r_steps = (d_r > 0.0025) or (dyaw_r > math.radians(3.0))
    l_steps = (d_l > 0.0025) or (dyaw_l > math.radians(3.0))
    if r_steps and l_steps:
        # Never plant a foot in mid-air: if one endpoint is airborne (>5mm), land it FIRST (if pose_a airborne)
        # or lift it LAST (if pose_b airborne); otherwise pick whichever foot stepping first maximizes clearance!
        r_air_b, l_air_b = (float(rf_b[2]) > 0.005), (float(lf_b[2]) > 0.005)
        r_air_a, l_air_a = (float(rf_a[2]) > 0.005), (float(lf_a[2]) > 0.005)
        if (r_air_b and not l_air_b) or (l_air_a and not r_air_a):
            left_leads = True
        elif (l_air_b and not r_air_b) or (r_air_a and not l_air_a):
            left_leads = False
        else:
            d_l_first = float(np.linalg.norm(lf_b[:2] - rf_a[:2]))
            d_r_first = float(np.linalg.norm(rf_b[:2] - lf_a[:2]))
            left_leads = d_l_first >= d_r_first
        # Leave a clean 18% (~7-frame / 140ms) double-stance weight-transfer cushion between the two transition steps!
        r_win, l_win = (((0.59, 0.96), (0.04, 0.41)) if left_leads else ((0.04, 0.41), (0.59, 0.96)))
    elif r_steps:
        r_win, l_win = (0.12, 0.88), None
    elif l_steps:
        r_win, l_win = None, (0.12, 0.88)
    else:
        r_win, l_win = None, None

    for side_idx, f_idx, fa, fb, d_xy, win, fq_a, fq_b, fq_arr in (
        (0, _R_SOLE_IDX, rf_a, rf_b, d_r, r_win, pose_a["rf_quat"], pose_b["rf_quat"], rf_quat),
        (1, _L_SOLE_IDX, lf_a, lf_b, d_l, l_win, pose_a["lf_quat"], pose_b["lf_quat"], lf_quat),
    ):
        if win is None:
            # Pin non-stepping planted foot to a stationary XY/yaw anchor (zero floor drag during contact=True).
            pin_xy = fb[:2] if (exclude_last and not exclude_first) else fa[:2]
            pin_q = fq_b if (exclude_last and not exclude_first) else fq_a
            lms[:, f_idx, :2] = pin_xy[None, :]
            lms[:, f_idx, 2] = 0.0
            fq_arr[:] = pin_q[None, :]
            continue
        u0, u1 = win
        v = np.clip((u_full - u0) / max(u1 - u0, 1e-4), 0.0, 1.0)
        sv = _quintic(v)
        lms[:, f_idx, :2] = (1.0 - sv[:, None]) * fa[None, :2] + sv[:, None] * fb[None, :2]
        lms[:, f_idx, 2] = (1.0 - sv) * max(fa[2], 0.0) + sv * max(fb[2], 0.0) + min(0.020, 0.010 + 0.14 * d_xy) * (np.sin(np.pi * v) ** 2)
        fq_arr[:] = _slerp_two(fq_a, fq_b, sv)
        contact[(u_full > u0 + 1e-4) & (u_full < u1 - 1e-4), side_idx] = False

        opp_idx = _L_SOLE_IDX if side_idx == 0 else _R_SOLE_IDX
        shift_xy = (lms[:, opp_idx, :2] - root_pos[:, :2]) * (0.28 * (np.sin(np.pi * v) ** 2))[:, None]
        root_pos[:, :2] += shift_xy
        for lm_i in range(lms.shape[1]):
            if lm_i not in (_R_SOLE_IDX, _L_SOLE_IDX):
                lms[:, lm_i, :2] += shift_xy

    sl = slice(1 if exclude_first else 0, -1 if exclude_last else None)
    return {"lms": lms[sl], "root_pos": root_pos[sl], "root_quat": root_quat[sl], "rf_quat": rf_quat[sl], "lf_quat": lf_quat[sl], "head_q": head_q[sl], "contact": contact[sl]}


def _anchor_stances(
    values: np.ndarray,
    contact: np.ndarray,
    *,
    fix_z: float | None = None,
    flatten_pitch: bool = False,
) -> np.ndarray:
    """Lock stance intervals to a stationary anchor and blend smoothly across swings."""
    orig = np.array(values, copy=True, dtype=np.float64)
    out = orig.copy()
    n = len(out)
    i = 0
    while i < n:
        if not contact[i]:
            i += 1
            continue
        start = i
        while i < n and contact[i]:
            i += 1
        anchor = np.median(orig[start:i], axis=0)
        if fix_z is not None:
            anchor[2] = fix_z
        if flatten_pitch:
            anchor[1] = 0.0
        out[start:i] = anchor

    corr = out - orig
    i = 0
    while i < n:
        if contact[i]:
            i += 1
            continue
        start = i
        while i < n and not contact[i]:
            i += 1
        u = np.linspace(0.0, 1.0, i - start + 2)[1:-1]
        q_u = _quintic(u)
        if fix_z is not None and start > 0 and i < n and float(np.max(orig[start:i, 2])) < 0.078:
            # For regular steps (excluding >=7.8cm high kicks), replace noisy monocular mid-swing XY/Z
            # with a monotonic C2 minimum-jerk curve + smooth zero-impact sin^2 bell arch bounded by swing duration!
            sw_len = i - start
            p0_xy = out[start - 1, :2]
            p1_xy = out[i, :2]
            step_d = float(np.linalg.norm(p1_xy - p0_xy))
            out[start:i, :2] = p0_xy[None, :] + q_u[:, None] * (p1_xy - p0_xy)[None, :]
            raw_pk_z = float(np.max(orig[start:i, 2])) if sw_len > 0 else 0.0
            h_phys_cap = min(0.042, 0.0038 * sw_len)
            h_arch = max(raw_pk_z, float(np.clip(0.32 * step_d, 0.022, h_phys_cap))) if step_d >= 0.012 else min(raw_pk_z, h_phys_cap)
            out[start:i, 2] = h_arch * (np.sin(np.pi * u) ** 2.0)
        else:
            left_c = corr[start - 1] if start > 0 else corr[i] if i < n else np.zeros(orig.shape[1])
            right_c = corr[i] if i < n else corr[start - 1] if start > 0 else np.zeros(orig.shape[1])
            blend = q_u[:, None]
            out[start:i] += (1.0 - blend) * left_c + blend * right_c
    return out


def _get_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i, n = 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        s = i
        while i < n and mask[i]:
            i += 1
        runs.append((s, i))
    return runs


def _deconflict_stance_anchors(
    r_pts: np.ndarray,
    l_pts: np.ndarray,
    contact: np.ndarray,
    rf_quat: np.ndarray,
    lf_quat: np.ndarray,
    torso_rot: np.ndarray | None = None,
    *,
    min_box_x: float = 0.114,
    min_box_y: float = 0.098,
    max_stance_sep: float = 0.141,
    max_anchor_shift: float = 0.030,
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded zero-drift de-confliction of overlapping stance anchors & single-stance swing bypass."""
    r_orig, l_orig = r_pts.copy(), l_pts.copy()
    r_runs = _get_true_runs(contact[:, 0])
    l_runs = _get_true_runs(contact[:, 1])
    fwd_r = Rotation.from_quat(rf_quat[:, [1, 2, 3, 0]]).as_matrix()[:, :2, 0]
    fwd_l = Rotation.from_quat(lf_quat[:, [1, 2, 3, 0]]).as_matrix()[:, :2, 0]

    if r_runs and l_runs:
        r_base = [r_orig[s, :2].copy() for s, _ in r_runs]
        l_base = [l_orig[s, :2].copy() for s, _ in l_runs]
        r_anc = [a.copy() for a in r_base]
        l_anc = [a.copy() for a in l_base]

        # Alternating projection (8 iters) guarantees EVERY overlapping double-stance pair stays strictly inside
        # MOZI's kinematic comfort corridor [min_box_y=9.8cm, max_stance_sep=14.1cm] — both laterally AND radially
        # during 360-deg spins (never letting feet cross to 6.1cm or re-inflate to 16.5cm!).
        for _iter in range(8):
            # Step A: Enforce minimum box & spin-invariant radial clearance on overlapping & <=2f adjacent stances.
            for ri, (rs0, rs1) in enumerate(r_runs):
                for li, (ls0, ls1) in enumerate(l_runs):
                    ov0, ov1 = max(rs0 - 2, ls0), min(rs1 + 2, ls1)
                    if ov0 >= ov1:
                        continue
                    ov0_c = max(0, min(len(fwd_r) - 1, ov0))
                    ov1_c = max(ov0_c + 1, min(len(fwd_r), ov1))
                    fm = np.mean(0.5 * (fwd_r[ov0_c:ov1_c] + fwd_l[ov0_c:ov1_c]), axis=0)
                    fn = float(np.linalg.norm(fm))
                    x_hat = fm / fn if fn > 1e-6 else np.array([1.0, 0.0])
                    y_hat = np.array([-x_hat[1], x_hat[0]])
                    d = l_anc[li] - r_anc[ri]
                    dx, dy = float(np.dot(d, x_hat)), float(np.dot(d, y_hat))
                    dist_anc = float(np.linalg.norm(d))
                    half_push = None
                    eff_cap = max_anchor_shift
                    if abs(dx) < min_box_x and dy < min_box_y:
                        half_push = 0.5 * (min_box_y - dy) * y_hat
                        if dist_anc < min_box_y - 0.004:
                            eff_cap = max(max_anchor_shift, 0.048)
                    elif dist_anc < min_box_y:
                        u_rad = (d / dist_anc) if dist_anc > 1e-5 else y_hat
                        half_push = 0.5 * (min_box_y - dist_anc) * u_rad
                        eff_cap = max(max_anchor_shift, 0.048)
                    if half_push is not None:
                        l_cand = l_anc[li] + half_push
                        r_cand = r_anc[ri] - half_push
                        dl = l_cand - l_base[li]
                        dr = r_cand - r_base[ri]
                        nl, nr = float(np.linalg.norm(dl)), float(np.linalg.norm(dr))
                        l_anc[li] = l_base[li] + dl * min(1.0, eff_cap / max(nl, 1e-8))
                        r_anc[ri] = r_base[ri] + dr * min(1.0, eff_cap / max(nr, 1e-8))
            # Step B: Pull any over-wide overlapping double-stance pair cleanly inside max_stance_sep!
            for ri, (rs0, rs1) in enumerate(r_runs):
                for li, (ls0, ls1) in enumerate(l_runs):
                    ov0, ov1 = max(rs0, ls0), min(rs1, ls1)
                    if ov0 >= ov1:
                        continue
                    d = l_anc[li] - r_anc[ri]
                    dist_anc = float(np.linalg.norm(d))
                    if dist_anc > max_stance_sep and dist_anc > 1e-6:
                        rs_len = max(1, rs1 - rs0)
                        ls_len = max(1, ls1 - ls0)
                        tot_len = float(rs_len + ls_len)
                        pull_vec = (dist_anc - max_stance_sep) * (d / dist_anc)
                        r_anc[ri] = r_anc[ri] + (ls_len / tot_len) * pull_vec
                        l_anc[li] = l_anc[li] - (rs_len / tot_len) * pull_vec

        def _apply_runs(orig: np.ndarray, mask: np.ndarray, runs: list[tuple[int, int]], ancs: list[np.ndarray]) -> np.ndarray:
            out = orig.copy()
            for (s0, s1), anc in zip(runs, ancs):
                out[s0:s1, :2] = anc[None, :]
            corr = out[:, :2] - orig[:, :2]
            n = len(orig)
            i = 0
            while i < n:
                if mask[i]:
                    i += 1
                    continue
                st = i
                while i < n and not mask[i]:
                    i += 1
                lc = corr[st - 1] if st > 0 else corr[i] if i < n else np.zeros(2)
                rc = corr[i] if i < n else corr[st - 1] if st > 0 else np.zeros(2)
                u = np.linspace(0.0, 1.0, i - st + 2)[1:-1]
                bl = (u * u * (3.0 - 2.0 * u))[:, None]
                out[st:i, :2] += (1.0 - bl) * lc + bl * rc
            return out

        r_out = _apply_runs(r_orig, contact[:, 0], r_runs, r_anc)
        l_out = _apply_runs(l_orig, contact[:, 1], l_runs, l_anc)
    else:
        r_out, l_out = r_orig, l_orig

    r_sw_off = np.zeros((len(r_out), 2), dtype=np.float64)
    l_sw_off = np.zeros((len(l_out), 2), dtype=np.float64)
    for t in range(len(r_out)):
        cr, cl = bool(contact[t, 0]), bool(contact[t, 1])
        if cr == cl:
            continue
        # Use live torso heading when available so swinging foot ALWAYS bypasses on its anatomical side
        # even during large >90-deg spins where the planted foot lags behind torso yaw!
        fm = torso_rot[t, :2, 0] if torso_rot is not None else (fwd_r[t] if cr else fwd_l[t])
        fn = float(np.linalg.norm(fm))
        x_hat = fm / fn if fn > 1e-6 else np.array([1.0, 0.0])
        y_hat = np.array([-x_hat[1], x_hat[0]])
        d = l_out[t, :2] - r_out[t, :2]
        dx, dy = float(np.dot(d, x_hat)), float(np.dot(d, y_hat))
        dist_xy = float(np.linalg.norm(d))
        if abs(dx) < min_box_x and dy < min_box_y:
            push = min(0.160, min_box_y - dy) * y_hat
            if cr:
                l_sw_off[t] = push
            else:
                r_sw_off[t] = -push
        elif dist_xy < min_box_y and dist_xy > 1e-5:
            # Spin-invariant radial clearance guard: prevents swing foot clipping stance foot when rotated ~90 deg.
            push_r = (min_box_y - dist_xy) * (d / dist_xy)
            if cr:
                l_sw_off[t] = push_r
            else:
                r_sw_off[t] = -push_r
    kern = np.array([0.15, 0.25, 0.20, 0.25, 0.15], dtype=np.float64)
    kern /= kern.sum()
    for c_idx in range(2):
        r_sw_off[:, c_idx] = np.convolve(np.pad(r_sw_off[:, c_idx], 2, mode="edge"), kern, mode="valid")
        l_sw_off[:, c_idx] = np.convolve(np.pad(l_sw_off[:, c_idx], 2, mode="edge"), kern, mode="valid")
    r_out[~contact[:, 0], :2] += r_sw_off[~contact[:, 0]]
    l_out[~contact[:, 1], :2] += l_sw_off[~contact[:, 1]]
    return r_out, l_out


def _replan_ballistic_jumps(
    lm_pos: dict[str, np.ndarray],
    contact: np.ndarray,
    fps: float,
    home_root_z: float,
    torso_rot: np.ndarray | None = None,
) -> np.ndarray:
    """Beat-preserving ballistic jump synthesis (z_dd = -9.81 m/s^2, xy_dd = 0, pre-crouch, landing cushion & Capture Point)."""
    c = contact.astype(bool).copy()
    n = len(c)
    dt = 1.0 / fps
    g = 9.81
    upper_keys = (
        "trunk", "chest_anchor", "head_tip",
        "right_hip_roll", "left_hip_roll",
        "right_shoulder_roll", "left_shoulder_roll",
        "right_elbow", "left_elbow",
        "right_wrist_tip", "left_wrist_tip",
    )
    omega0 = math.sqrt(g / max(home_root_z, 0.16))

    i = 0
    while i < n:
        if c[i, 0] or c[i, 1]:
            i += 1
            continue
        a0 = i
        while i < n and (not c[i, 0]) and (not c[i, 1]):
            i += 1
        a1 = i
        r_z = lm_pos["right_foot_sole"][a0:a1, 2]
        l_z = lm_pos["left_foot_sole"][a0:a1, 2]
        clr = np.minimum(r_z, l_z)
        h_raw = float(np.max(clr)) if clr.size else 0.0
        if (a1 - a0) < 3 or h_raw < 0.011:
            dt_jb = 1.0 / max(fps, 1.0)
            rv = np.linalg.norm(np.gradient(lm_pos["right_foot_sole"][a0:a1, :2], dt_jb, axis=0), axis=-1) if (a1 - a0) >= 2 else np.zeros(a1 - a0)
            lv = np.linalg.norm(np.gradient(lm_pos["left_foot_sole"][a0:a1, :2], dt_jb, axis=0), axis=-1) if (a1 - a0) >= 2 else np.zeros(a1 - a0)
            for idx_loc, t in enumerate(range(a0, a1)):
                sw = 0 if rv[idx_loc] <= lv[idx_loc] else 1
                c[t, sw] = True
                lm_pos["right_foot_sole" if sw == 0 else "left_foot_sole"][t, 2] = 0.0
            continue

        # 1. Exact Froude/Newton flight window around apex beat (1.59 kg MOZI STS3215 hop: 1.8~4.5 cm, 0.12~0.19 s).
        h_r = float(np.clip(h_raw, 0.018, 0.045))
        n_phys = int(np.clip(round(math.sqrt(8.0 * h_r / g) * fps), 5, max(6, int(round(0.20 * fps)))))
        t_pk = a0 + int(np.argmax(clr))
        if (a1 - a0) > n_phys:
            f0 = max(a0, min(a1 - n_phys, t_pk - n_phys // 2))
            f1 = f0 + n_phys
            c[a0:f0, :] = True
            c[f1:a1, :] = True
            lm_pos["right_foot_sole"][a0:f0, 2] = 0.0
            lm_pos["left_foot_sole"][a0:f0, 2] = 0.0
            lm_pos["right_foot_sole"][f1:a1, 2] = 0.0
            lm_pos["left_foot_sole"][f1:a1, 2] = 0.0
        else:
            f0, f1 = a0, a1
        # Synchronize clean two-foot takeoff [f0-3:f0] & landing [f1:f1+5]:
        # Check height RIGHT AT takeoff/touchdown edge (not +6f later where a follow-up kick may rise!),
        # and if a skip/hop truly lands on ONE foot, guide the flight CoM directly over that landing sole!
        pre_s = max(0, f0 - 3)
        post_e = min(n, f1 + 5)
        for side_j, fk in ((0, "right_foot_sole"), (1, "left_foot_sole")):
            if pre_s < f0 and float(np.min(lm_pos[fk][pre_s:f0, 2])) <= 0.032 and float(np.max(lm_pos[fk][pre_s:f0, 2])) <= 0.048:
                c[pre_s:f0, side_j] = True
                lm_pos[fk][pre_s:f0, 2] = 0.0
            if f1 < post_e and float(lm_pos[fk][f1, 2]) <= 0.045 and float(np.min(lm_pos[fk][f1:post_e, 2])) <= 0.035:
                c[f1:post_e, side_j] = True
                lm_pos[fk][f1:post_e, 2] = 0.0
        t_air = max((f1 - f0) * dt, 2.0 * dt)
        h_r = 0.125 * g * (t_air**2)
        vz0 = 0.5 * g * t_air

        # 2. Scale airborne foot clearance cleanly to physical hop apex h_r with C1 smooth takeoff & landing:
        #    ONLY taper to z=0 at boundaries where that foot is actually grounded (for running skips where one foot
        #    enters/exits flight already airborne, preserve its continuous boundary height to avoid 1700 rad/s^3 Z-slams!).
        u_air = (np.arange(f1 - f0, dtype=np.float64) + 0.5) / max(f1 - f0, 1)
        arch = np.sin(np.pi * u_air) ** 1.5
        for side_j, fk in ((0, "right_foot_sole"), (1, "left_foot_sole")):
            z0_b = 0.0 if (f0 == 0 or bool(c[f0 - 1, side_j])) else float(np.clip(lm_pos[fk][f0 - 1, 2], 0.0, h_r + 0.025))
            z1_b = 0.0 if (f1 >= n or bool(c[f1, side_j])) else float(np.clip(lm_pos[fk][f1, 2], 0.0, h_r + 0.025))
            base_z = (1.0 - _quintic(u_air)) * z0_b + _quintic(u_air) * z1_b
            cur_pk = max(float(np.max(lm_pos[fk][f0:f1, 2])), 1e-4)
            z_scaled = np.clip(lm_pos[fk][f0:f1, 2] * (h_r / cur_pk), 0.004, h_r + 0.020)
            lm_pos[fk][f0:f1, 2] = base_z + np.maximum(0.0, z_scaled - base_z) * arch

        # 3. C1-continuous trunk Z: pre-jump crouch [c0..f0] -> Newton parabola [f0..f1] -> landing cushion [f1..c1].
        n_pre = min(f0, max(5, int(round(0.14 * fps))))
        n_post = min(n - 1 - f1, max(6, int(round(0.16 * fps))))
        c0, c1 = f0 - n_pre, f1 + n_post
        z_start = float(lm_pos["trunk"][c0, 2])
        z_end = float(lm_pos["trunk"][c1, 2])
        z_to = min(z_start, home_root_z - 0.006)
        z_td = min(z_end, home_root_z - 0.008)
        vz_to = (z_td - z_to) / t_air + 0.5 * g * t_air
        vz_td = vz_to - g * t_air  # negative downward velocity at touchdown

        def _cubic_hermite(n_seg: int, p0: float, v0: float, p1: float, v1: float) -> np.ndarray:
            if n_seg <= 0:
                return np.empty(0, dtype=np.float64)
            T_s = n_seg * dt
            s = np.arange(n_seg, dtype=np.float64) / n_seg
            h00 = 2 * s**3 - 3 * s**2 + 1
            h10 = s**3 - 2 * s**2 + s
            h01 = -2 * s**3 + 3 * s**2
            h11 = s**3 - s**2
            return h00 * p0 + h10 * (T_s * v0) + h01 * p1 + h11 * (T_s * v1)

        # Pre-crouch dips down before pushing up to (z_to, +vz_to) at f0
        if n_pre >= 4:
            n_dip = n_pre // 2
            n_push = n_pre - n_dip
            z_crouch = max(0.155, min(z_start, z_to) - min(0.026, 0.25 * vz0 * (n_pre * dt)))
            z_pre = np.concatenate([
                _cubic_hermite(n_dip, z_start, 0.0, z_crouch, 0.0),
                _cubic_hermite(n_push, z_crouch, 0.0, z_to, vz_to),
            ])
        else:
            z_pre = _cubic_hermite(n_pre, z_start, 0.0, z_to, vz_to)

        tau_f = np.arange(f1 - f0, dtype=np.float64) * dt
        z_fly = z_to + vz_to * tau_f - 0.5 * g * (tau_f**2)

        if n_post >= 4:
            n_abs = max(2, int(round(0.45 * n_post)))
            n_rec = n_post - n_abs
            z_cush = max(0.152, z_td - min(0.030, 0.28 * abs(vz_td) * (n_post * dt)))
            z_post = np.concatenate([
                _cubic_hermite(n_abs, z_td, vz_td, z_cush, 0.0),
                _cubic_hermite(n_rec, z_cush, 0.0, z_end, 0.0),
            ])
        else:
            z_post = _cubic_hermite(n_post, z_td, vz_td, z_end, 0.0)

        z_new = np.concatenate([z_pre, z_fly, z_post])
        dz_all = z_new - lm_pos["trunk"][c0:c1, 2]
        for uk in upper_keys:
            lm_pos[uk][c0:c1, 2] += dz_all
        for kk in ("right_knee", "left_knee"):
            lm_pos[kk][c0:c1, 2] += 0.5 * dz_all

        # 4. Bounded Froude horizontal flight speed (<=0.36 m/s) + gentle landing lead + zero mid-air yaw whip
        #    while preserving full split-step foot separation!
        if f1 > f0 + 1 and f1 < n:
            xy_to = lm_pos["trunk"][f0, :2].copy()
            xy_td_orig = lm_pos["trunk"][f1, :2].copy()
            d_fly = xy_td_orig - xy_to
            dist_fly = float(np.linalg.norm(d_fly))
            max_fly_disp = 0.36 * t_air
            if dist_fly > max_fly_disp and dist_fly > 1e-6:
                xy_td = xy_to + d_fly * (max_fly_disp / dist_fly)
                post_shift = xy_td - xy_td_orig
                for arr in lm_pos.values():
                    arr[f1:, :2] += post_shift[None, :]
                for fk in ("right_foot_sole", "left_foot_sole", "right_knee", "left_knee"):
                    u_fk = np.linspace(0.0, 1.0, f1 - f0 + 1)[:-1, None]
                    lm_pos[fk][f0:f1, :2] += u_fk * post_shift[None, :]
            else:
                xy_td = xy_td_orig
            u_lin = np.linspace(0.0, 1.0, f1 - f0 + 1)[:-1, None]
            dxy_fly = (xy_to[None, :] + u_lin * (xy_td - xy_to)[None, :]) - lm_pos["trunk"][f0:f1, :2]
            for uk in upper_keys:
                lm_pos[uk][f0:f1, :2] += dxy_fly
            v_xy = (xy_td - xy_to) / t_air
            # If landing on ONE foot (running skip/hop), pull flight CoM landing smoothly toward that sole
            # so Capture Point at touchdown stays inside the 2.55 cm sole edge instead of +4.4 cm outside!
            if f1 < n and (bool(c[f1, 0]) ^ bool(c[f1, 1])):
                land_fk = "right_foot_sole" if c[f1, 0] else "left_foot_sole"
                land_xy = lm_pos[land_fk][f1, :2].copy()
                if torso_rot is not None:
                    fwd_td = torso_rot[f1, :2, 0]
                    fwd_td = fwd_td / max(float(np.linalg.norm(fwd_td)), 1e-6)
                    inward_td = np.array([-fwd_td[1], fwd_td[0]]) * (1.0 if c[f1, 0] else -1.0)
                    tgt_tr_td = land_xy - 0.026 * fwd_td + 0.005 * inward_td
                else:
                    tgt_tr_td = land_xy
                err_td = tgt_tr_td - lm_pos["trunk"][f1, :2]
                err_n = float(np.linalg.norm(err_td))
                if err_n > 0.010:
                    corr_td = err_td * min(1.0, 0.058 / err_n)
                    # Blend in smoothly starting 4 frames pre-takeoff [f0-4:f1] and fade across [f1:f1+12]
                    # so single-foot skip landings arrive centered over the stance sole with low root_acc!
                    w_start = max(0, f0 - 4)
                    w_end = min(n, f1 + 12)
                    u_in = _quintic(np.linspace(0.0, 1.0, f1 - w_start + 1)[:-1])
                    u_out = _quintic(np.linspace(1.0, 0.0, w_end - f1 + 1)[:-1])
                    for uk in upper_keys:
                        lm_pos[uk][w_start:f1, :2] += u_in[:, None] * corr_td[None, :]
                        lm_pos[uk][f1:w_end, :2] += u_out[:, None] * corr_td[None, :]
            if float(np.linalg.norm(v_xy)) > 0.10:
                cp_lead = np.clip(0.18 * v_xy / omega0, -0.008, 0.008)
                end_st = min(n, f1 + max(8, int(round(0.28 * fps))))
                fade = np.linspace(1.0, 0.0, end_st - f1)[:, None]
                for side_j, fk in enumerate(("right_foot_sole", "left_foot_sole")):
                    if c[f1, side_j]:
                        lm_pos[fk][f1:end_st, :2] += cp_lead[None, :] * fade
            if torso_rot is not None:
                w0_y, w1_y = max(0, f0 - 3), min(n - 1, f1 + 5)
                if w1_y > w0_y + 2:
                    eul_seg = Rotation.from_matrix(torso_rot[w0_y : w1_y + 1]).as_euler("ZYX")
                    eul_seg[:, 0] = np.unwrap(eul_seg[:, 0])
                    eul_seg[:, 0] = np.linspace(eul_seg[0, 0], eul_seg[-1, 0], w1_y - w0_y + 1)
                    torso_rot[w0_y : w1_y + 1] = Rotation.from_euler("ZYX", eul_seg).as_matrix()

    return c


def _cap_single_stance_and_split_turns(
    lm_pos: dict[str, np.ndarray],
    contact: np.ndarray,
    foot_yaws: np.ndarray,
    fps: float,
    max_single_s: float,
    torso_yaw: np.ndarray | None = None,
) -> np.ndarray:
    """1) Ground noisy <18mm monocular hover immediately; keep real kicks intact up to max_single_s (~1.30s).
       2) Split >32-deg true planted foot yaw pivots into weight-shifted micro-steps.
    """
    c = contact.astype(bool).copy()
    n = len(c)
    hover_run = max(10, int(round(0.42 * fps)))
    max_run = max(25, int(round(max_single_s * fps)))
    tap_len = max(10, int(round(0.24 * fps)))
    ramp = max(4, int(round(0.10 * fps)))
    keys = ("right_foot_sole", "left_foot_sole")
    upper_keys = ("trunk", "chest_anchor", "head_tip", "right_hip_roll", "left_hip_roll", "right_shoulder_roll", "left_shoulder_roll", "right_elbow", "left_elbow", "right_wrist_tip", "left_wrist_tip")

    # 1a. Ground noisy monocular ground-hover (<25 mm peak), while keeping genuine kicks/juggles
    # (peak >= 25 mm) 100% continuous in the air without punching midway floor-tap holes!
    for _ in range(4):
        single = c[:, 0] ^ c[:, 1]
        i = 0
        changed = False
        while i < n:
            if not single[i]:
                i += 1
                continue
            s0 = i
            while i < n and single[i] and (c[i, 0] == c[s0, 0]):
                i += 1
            seg_len = i - s0
            sw = 1 if c[s0, 0] else 0
            z_sw = lm_pos[keys[sw]][s0:i, 2]
            xy_sw = lm_pos[keys[sw]][s0:i, :2]
            xy_travel = float(np.max(np.linalg.norm(xy_sw - xy_sw[0:1], axis=-1))) if seg_len > 1 else 0.0
            net_step = float(np.linalg.norm(lm_pos[keys[sw]][min(n - 1, i), :2] - lm_pos[keys[sw]][max(0, s0 - 1), :2]))
            peak_sw = float(np.max(z_sw)) if seg_len > 0 else 0.0
            if peak_sw < 0.018 and net_step < 0.028:
                # Stationary horse-stance foot hover (e.g. tieshankao pelvis shift with <1.8cm sole lift & <2.8cm net step):
                c[s0:i, sw] = True
                lm_pos[keys[sw]][s0:i, 2] = 0.0
                changed = True
            elif xy_travel >= 0.022 and net_step >= 0.024 and seg_len >= 4:
                # Genuine horizontal step (including low-skimming martial-arts dodge steps!):
                # NEVER ground it back to z=0; ensure a crisp 3.0-4.2 cm step-arch foot clearance matching human lift.
                u_st = (np.arange(seg_len, dtype=np.float64) + 0.5) / seg_len
                arch_pk = float(np.clip(0.26 * xy_travel, 0.030, 0.042))
                lm_pos[keys[sw]][s0:i, 2] = np.maximum(z_sw, arch_pk * (np.sin(np.pi * u_st) ** 2.0))
            elif peak_sw < 0.025:
                low_m = z_sw < 0.018
                if seg_len > hover_run and float(np.quantile(z_sw, 0.85)) < 0.022:
                    c[s0:i, sw] = True
                    lm_pos[keys[sw]][s0:i, 2] = 0.0
                    changed = True
                elif seg_len > hover_run and np.any(low_m):
                    c[s0:i, sw][low_m] = True
                    lm_pos[keys[sw]][s0:i, 2][low_m] = 0.0
                    changed = True
            else:
                # Genuine elevated kick/juggle: only trim <=8mm contiguous liftoff/landing fringes;
                # enforce >=22mm airborne valley clearance in the interior so midway dips never touch ground!
                p_trim = 0
                while p_trim < seg_len and z_sw[p_trim] < 0.008:
                    p_trim += 1
                s_trim = 0
                while s_trim < (seg_len - p_trim) and z_sw[seg_len - 1 - s_trim] < 0.008:
                    s_trim += 1
                if p_trim > 0:
                    c[s0 : s0 + p_trim, sw] = True
                    lm_pos[keys[sw]][s0 : s0 + p_trim, 2] = 0.0
                    changed = True
                if s_trim > 0:
                    c[i - s_trim : i, sw] = True
                    lm_pos[keys[sw]][i - s_trim : i, 2] = 0.0
                    changed = True
                a_in, b_in = s0 + p_trim, i - s_trim
                in_len = b_in - a_in
                is_high_kick = (peak_sw >= 0.065) and (float(np.median(z_sw)) >= 0.032)
                if is_high_kick and in_len >= 8 and not changed:
                    er = min(6, in_len // 4)
                    u_ramp = np.ones(in_len, dtype=np.float64)
                    if er > 0:
                        r_up = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, er + 1) / (er + 1))
                        u_ramp[:er] = r_up
                        u_ramp[-er:] = r_up[::-1]
                    min_air_z = 0.022 * u_ramp
                    lm_pos[keys[sw]][a_in:b_in, 2] = np.maximum(lm_pos[keys[sw]][a_in:b_in, 2], min_air_z)

                eff_max_run = max_run if is_high_kick else max(25, int(round(1.20 * fps)))
                if not changed and seg_len > eff_max_run:
                    # Ultra-long (>3.50s) single-leg stand fallback.
                    m_lo = s0 + seg_len // 3
                    m_hi = max(m_lo + 1, i - seg_len // 3)
                    mid = m_lo + int(np.argmin(z_sw[m_lo - s0 : m_hi - s0]))
                    t0 = max(s0 + 5, mid - tap_len // 2)
                    t1 = min(i - 5, t0 + tap_len)
                    if t1 > t0 + 3:
                        c[t0:t1, sw] = True
                        w0, w1 = max(s0, t0 - ramp), min(i, t1 + ramp)
                        env = np.zeros(w1 - w0, dtype=np.float64)
                        env[(t0 - w0) : (t1 - w0)] = 1.0
                        if t0 > w0:
                            env[: (t0 - w0)] = _quintic(np.linspace(0.0, 1.0, t0 - w0 + 2)[1:-1])
                        if w1 > t1:
                            env[(t1 - w0) :] = _quintic(np.linspace(1.0, 0.0, w1 - t1 + 2)[1:-1])
                        lm_pos[keys[sw]][w0:w1, 2] *= 1.0 - env
                        opp = 1 - sw
                        mid_xy = 0.5 * (lm_pos[keys[sw]][w0:w1, :2] + lm_pos[keys[opp]][w0:w1, :2])
                        shift = (mid_xy - lm_pos["trunk"][w0:w1, :2]) * (0.22 * env)[:, None]
                        for uk in upper_keys:
                            lm_pos[uk][w0:w1, :2] += shift
                        changed = True
        if not changed:
            break

    # 2. Split monotonic spins that exceed MOZI's +-85 deg hip_yaw range into alternating micro-step lifts:
    #    - Run 3 outer R<->L passes so once one foot splits/plants, the opposite foot sees the new support window!
    #    - In a continuous multi-step spin (>125 deg net rotation within +-0.7s), split stances down to ~45 deg net steps.
    #    - Outside a continuous spin, only split if a single stance has >88 deg net monotonic rotation (never disrupting
    #      planted oscillatory hip-twist grooves on jazz/popping/hiphop/waacking that +-85 deg hip_yaw handles cleanly!).
    step_half = max(4, int(round(0.09 * fps)))
    spin_win = max(20, int(round(0.70 * fps)))
    for _outer in range(3):
        outer_changed = False
        for side_i in (0, 1):
            opp_i = 1 - side_i
            for _ in range(12):
                i = 0
                split_done = False
                while i < n:
                    if not c[i, side_i]:
                        i += 1
                        continue
                    s0 = i
                    while i < n and c[i, side_i]:
                        i += 1
                    if (i - s0) < 2 * max(3, step_half - 1) + 8:
                        continue
                    y_seg = foot_yaws[s0:i, side_i]
                    y_net = abs(float(y_seg[-1] - y_seg[0]))
                    t_net = abs(float(torso_yaw[i - 1] - torso_yaw[s0])) if torso_yaw is not None else 0.0
                    t_ptp = float(np.ptp(torso_yaw[s0:i])) if torso_yaw is not None else 0.0
                    w0_s, w1_s = max(0, s0 - spin_win), min(n - 1, i - 1 + spin_win)
                    ctx_net = max(
                        abs(float(foot_yaws[w1_s, side_i] - foot_yaws[w0_s, side_i])),
                        abs(float(torso_yaw[w1_s] - torso_yaw[w0_s])) if torso_yaw is not None else 0.0,
                    )
                    in_big_spin = ctx_net > math.radians(125.0)
                    sh_eff = step_half
                    if (i - s0) < 2 * sh_eff + (8 if in_big_spin else 10):
                        continue
                    y_thr = math.radians(38.0) if in_big_spin else math.radians(88.0)
                    t_thr = math.radians(42.0) if in_big_spin else math.radians(92.0)
                    if y_net <= y_thr and t_net <= t_thr:
                        continue
                    use_torso = (torso_yaw is not None) and (t_net >= y_net)
                    ref_series = torso_yaw if use_torso else foot_yaws[:, side_i]
                    y_mid = 0.5 * (float(ref_series[s0]) + float(ref_series[i - 1]))
                    cands = [t for t in range(s0 + sh_eff + 2, i - sh_eff - 2) if np.all(c[t - sh_eff - 2 : t + sh_eff + 3, opp_i])]
                    planted_opp = False
                    if not cands:
                        opp_in_step = np.zeros(n, dtype=bool)
                        for osw0, osw1 in _get_true_runs(~c[:, opp_i]):
                            d_osw = float(np.linalg.norm(lm_pos[keys[opp_i]][min(n - 1, osw1), :2] - lm_pos[keys[opp_i]][max(0, osw0 - 1), :2]))
                            if d_osw >= 0.025:
                                opp_in_step[osw0:osw1] = True
                        extreme_spin = in_big_spin and (t_ptp > math.radians(55.0) or y_net > math.radians(50.0))
                        z_lim_low = 0.110 if extreme_spin else 0.055

                        def _opp_gap_ok(tc: int) -> bool:
                            p0c, p1c = max(0, tc - sh_eff - 2), min(n, tc + sh_eff + 3)
                            # Never trap a physically impossible 1..7 frame opposite-foot swing gap between planted runs!
                            pre_ok = (p0c == 0) or bool(c[p0c - 1, opp_i]) or (p0c >= 8 and not np.any(c[p0c - 8 : p0c, opp_i]))
                            post_ok = (p1c >= n) or bool(c[p1c, opp_i]) or (p1c + 8 <= n and not np.any(c[p1c : p1c + 8, opp_i]))
                            return pre_ok and post_ok

                        low_cands = [
                            t for t in range(s0 + sh_eff + 2, i - sh_eff - 2)
                            if (extreme_spin or (not opp_in_step[t]))
                            and float(lm_pos[keys[opp_i]][t, 2]) <= z_lim_low
                            and (t_net > t_thr or y_net > y_thr)
                        ]
                        spaced_cands = [t for t in low_cands if _opp_gap_ok(t)]
                        if spaced_cands:
                            low_cands = spaced_cands
                        if not low_cands:
                            continue
                        t_piv = min(low_cands, key=lambda t: abs(float(ref_series[t]) - y_mid) + 4.0 * float(lm_pos[keys[opp_i]][t, 2]))
                        p0, p1 = max(0, t_piv - sh_eff - 2), min(n, t_piv + sh_eff + 3)
                        c[p0:p1, opp_i] = True
                        pw0, pw1 = max(0, p0 - ramp), min(n, p1 + ramp)
                        env_p = np.zeros(pw1 - pw0, dtype=np.float64)
                        env_p[(p0 - pw0) : (p1 - pw0)] = 1.0
                        if p0 > pw0:
                            env_p[: (p0 - pw0)] = _quintic(np.linspace(0.0, 1.0, p0 - pw0 + 2)[1:-1])
                        if pw1 > p1:
                            env_p[(p1 - pw0) :] = _quintic(np.linspace(1.0, 0.0, pw1 - p1 + 2)[1:-1])
                        lm_pos[keys[opp_i]][pw0:pw1, 2] *= 1.0 - env_p
                        planted_opp = True
                    else:
                        t_piv = min(cands, key=lambda t: abs(float(ref_series[t]) - y_mid))
                    a, b = t_piv - sh_eff, t_piv + sh_eff + 1
                    c[a:b, side_i] = False
                    u = np.linspace(0.0, 1.0, b - a + 2)[1:-1]
                    lm_pos[keys[side_i]][a:b, 2] = np.maximum(lm_pos[keys[side_i]][a:b, 2], (0.024 if planted_opp else 0.022) * (np.sin(np.pi * u) ** 2))
                    w0, w1 = max(0, a - ramp), min(n, b + ramp)
                    bell = np.sin(np.pi * np.linspace(0.0, 1.0, w1 - w0 + 2)[1:-1]) ** 2
                    shift = (lm_pos[keys[opp_i]][w0:w1, :2] - lm_pos["trunk"][w0:w1, :2]) * (0.45 * bell)[:, None]
                    for uk in upper_keys:
                        lm_pos[uk][w0:w1, :2] += shift
                    split_done = True
                    outer_changed = True
                    break
                if not split_done:
                    break
        if not outer_changed:
            break
    return c


def _build_interaction_mesh_laplacian(points: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Build OmniRetarget-style inverse-distance normalized Laplacian for one frame (V, 3)."""
    v = points.shape[0]
    pts_jitter = points + np.random.default_rng(42).normal(0.0, 1e-5, size=points.shape)
    adj = np.zeros((v, v), dtype=bool)
    try:
        for s in Delaunay(pts_jitter).simplices:
            for a in range(4):
                for b in range(a + 1, 4):
                    ia, ib = int(s[a]), int(s[b])
                    adj[ia, ib] = adj[ib, ia] = True
    except Exception:
        dists = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        for i in range(v):
            nbrs = np.argsort(dists[i])[1:7]
            adj[i, nbrs] = adj[nbrs, i] = True

    for ia, ib in _SEMANTIC_EDGES:
        adj[ia, ib] = adj[ib, ia] = True

    dists = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    weights = np.where(adj, 1.0 / (dists + eps), 0.0)
    return np.eye(v, dtype=np.float64) - (weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8))


def _project_arm_yxx_manifold(
    t_el: np.ndarray,
    t_wr: np.ndarray,
    v_up0: np.ndarray,
    v_fo0: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    fps: float,
    sh_in_trunk: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Temporally continuous projection of human (elbow, wrist) onto MOZI V1.0's exact 3-DOF Y-X-X arm manifold."""
    n = len(t_el)
    if n == 0:
        return t_el.copy(), t_wr.copy()
    dt = 1.0 / max(fps, 1.0)
    ux, uy, uz = float(v_up0[0]), float(v_up0[1]), float(v_up0[2])
    fx, fy, fz = float(v_fo0[0]), float(v_fo0[1]), float(v_fo0[2])
    w_el, w_wr = 1.0, 0.90

    def _fk_one(q3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sp, sr, el = float(q3[0]), float(q3[1]), float(q3[2])
        csp, ssp = math.cos(sp), math.sin(sp)
        csr, ssr = math.cos(sr), math.sin(sr)
        cse, sse = math.cos(sr + el), math.sin(sr + el)
        ay, az = csr * uy - ssr * uz, ssr * uy + csr * uz
        p_el = np.array([csp * ux + ssp * az, ay, -ssp * ux + csp * az], dtype=np.float64)
        by, bz = cse * fy - sse * fz, sse * fy + cse * fz
        p_fo = np.array([csp * fx + ssp * bz, by, -ssp * fx + csp * bz], dtype=np.float64)
        return p_el, p_el + p_fo

    def _fk_batch(q_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sp, sr, el = q_arr[:, 0], q_arr[:, 1], q_arr[:, 2]
        csp, ssp = np.cos(sp), np.sin(sp)
        csr, ssr = np.cos(sr), np.sin(sr)
        cse, sse = np.cos(sr + el), np.sin(sr + el)
        ay, az = csr * uy - ssr * uz, ssr * uy + csr * uz
        p_el = np.column_stack([csp * ux + ssp * az, ay, -ssp * ux + csp * az])
        by, bz = cse * fy - sse * fz, sse * fy + cse * fz
        p_fo = np.column_stack([csp * fx + ssp * bz, by, -ssp * fx + csp * bz])
        return p_el, p_el + p_fo

    def _trunk_clear_res(p_wr_loc: np.ndarray) -> np.ndarray:
        if sh_in_trunk is None:
            return np.zeros(1, dtype=np.float64)
        p_t = sh_in_trunk + p_wr_loc
        # Keep wrist tip cleanly outside trunk + forearm radius envelope (cx=0.0245, hx=0.039, hy=0.0605, hz=0.074, r=0.022)
        d = np.abs(p_t - np.array([0.0245, 0.0, -0.0262])) - np.array([0.0390, 0.0605, 0.0740])
        sdf = math.sqrt(float(np.sum(np.maximum(d, 0.0) ** 2)) + 1e-12) + float(min(np.max(d), 0.0))
        return np.array([max(0.0, 0.023 - sdf) * 2.5], dtype=np.float64)

    def _solve_frame(q_init: np.ndarray, te: np.ndarray, tw: np.ndarray, q_prev: np.ndarray | None, n_it: int) -> np.ndarray:
        q_cur = np.clip(q_init.copy(), q_lo, q_hi)
        w_vel = 0.015 if q_prev is not None else 0.0
        eps = 1e-4
        for _ in range(n_it):
            pe, pw = _fk_one(q_cur)
            # Gentle shoulder_roll regularization prevents gimbal-lock drift into upside-down |sr|>110deg branch
            r_reg = np.array([0.014 * q_cur[1], 0.0012 * q_cur[0]], dtype=np.float64)
            r_list = [(pe - te) * w_el, (pw - tw) * w_wr, _trunk_clear_res(pw), r_reg]
            if q_prev is not None:
                r_list.append((q_cur - q_prev) * w_vel)
            r0 = np.concatenate(r_list)
            J = np.empty((len(r0), 3), dtype=np.float64)
            for j in range(3):
                qj = q_cur.copy()
                qj[j] += eps
                pe_j, pw_j = _fk_one(qj)
                rj_reg = np.array([0.014 * qj[1], 0.0012 * qj[0]], dtype=np.float64)
                rj_list = [(pe_j - te) * w_el, (pw_j - tw) * w_wr, _trunk_clear_res(pw_j), rj_reg]
                if q_prev is not None:
                    rj_list.append((qj - q_prev) * w_vel)
                J[:, j] = (np.concatenate(rj_list) - r0) / eps
            dq = np.linalg.solve(J.T @ J + 1e-5 * np.eye(3), -(J.T @ r0))
            q_cur = np.clip(q_cur + np.clip(dq, -0.35, 0.35), q_lo, q_hi)
        return q_cur

    # Frame 0: always start from natural Branch 1 (|sr| <= 90 deg) so shoulder_pitch drives overhead raises naturally!
    u0 = t_el[0] / max(float(np.linalg.norm(t_el[0])), 1e-6)
    as0 = math.asin(max(-0.9999, min(0.9999, float(u0[1]))))
    q_b1 = np.clip(np.array([math.atan2(-u0[0], -u0[2]), as0, 0.0]), q_lo, q_hi)
    best_q0 = _solve_frame(q_b1, t_el[0], t_wr[0], None, n_it=10)

    # Sequential warm-started pass (guaranteed zero 180-deg branch flips, brisk <= 3.2 rad/s arm agility!)
    q = np.empty((n, 3), dtype=np.float64)
    q[0] = best_q0
    max_dq = 3.20 * dt
    for t in range(1, n):
        qt = _solve_frame(q[t - 1], t_el[t], t_wr[t], q[t - 1], n_it=5)
        q[t] = np.clip(q[t - 1] + np.clip(qt - q[t - 1], -max_dq, max_dq), q_lo, q_hi)

    # Zero-phase C2 smoothing on continuous joint trajectory (zero wrapping jumps because trajectory is continuous!)
    if n > 16 and fps > 12.0:
        b_a, a_a = butter(3, min(5.0 / (0.5 * fps), 0.9), btype="low")
        q = filtfilt(b_a, a_a, q, axis=0)
        q = np.clip(q, q_lo[None, :], q_hi[None, :])

    pe_out, pw_out = _fk_batch(q)
    return pe_out, pw_out, q


def _boost_arm_direction(direction: np.ndarray, torso_up: np.ndarray, boost: float | np.ndarray) -> np.ndarray:
    b_arr = np.asarray(boost, dtype=np.float64)
    if np.all(np.abs(b_arr - 1.0) < 1e-4):
        return direction
    down = -torso_up
    cos_th = np.clip(np.sum(direction * down, axis=-1), -1.0, 1.0)
    new_theta = np.minimum(np.arccos(cos_th) * b_arr, math.pi * 0.95)
    perp = direction - cos_th[:, None] * down
    perp_n = np.linalg.norm(perp, axis=-1, keepdims=True)
    perp_u = np.where(perp_n > 1e-5, perp / np.maximum(perp_n, 1e-5), 0.0)
    boosted = np.cos(new_theta)[:, None] * down + np.sin(new_theta)[:, None] * perp_u
    return np.where(perp_n > 1e-5, unit_vec(boosted), direction)


def _build_apa_single_stance_weights(contact: np.ndarray, fps: float) -> np.ndarray:
    """Anticipatory Postural Adjustment (APA) single-stance envelope (T, 2) for [right_stance, left_stance].

    Shifts CoM onto the supporting foot BEFORE liftoff (~0.32s lead for sustained kicks, proportional for quick steps)
    while both feet are still planted, and holds briefly (~0.18s) after touchdown, preventing premature liftoff falls.
    """
    c = np.asarray(contact, dtype=bool)
    n = len(c)
    raw_r = c[:, 0] & (~c[:, 1])
    raw_l = c[:, 1] & (~c[:, 0])
    out = np.column_stack([raw_r, raw_l]).astype(np.float64)
    if n < 6:
        return out

    for side_i, s_mask, opp_mask in ((0, raw_r, raw_l), (1, raw_l, raw_r)):
        for s0, s1 in _get_true_runs(s_mask):
            seg_len = s1 - s0
            is_sustained = seg_len >= max(8, int(round(0.18 * fps)))
            max_pre = max(6, int(round((0.26 if is_sustained else 0.14) * fps)))
            plateau_pre = max(2, int(round((0.04 if is_sustained else 0.02) * fps)))
            max_post = max(2, int(round((0.08 if is_sustained else 0.04) * fps)))

            # Walk backward only across true double-stance frames, leaving >=0.16s (8 frames) two-foot
            # stabilization cushion after any airborne jump landing before initiating single-leg CoM shift.
            land_cushion = max(4, int(round(0.16 * fps)))
            pre_avail = 0
            while (s0 - 1 - pre_avail) >= 0 and c[s0 - 1 - pre_avail, 0] and c[s0 - 1 - pre_avail, 1] and (not opp_mask[s0 - 1 - pre_avail]):
                idx_back = s0 - 1 - pre_avail
                lo_air = max(0, idx_back - land_cushion)
                if np.any((~c[lo_air : idx_back + 1, 0]) & (~c[lo_air : idx_back + 1, 1])):
                    break
                pre_avail += 1
                if pre_avail >= max_pre:
                    break
            if pre_avail >= 2:
                plat = min(plateau_pre, pre_avail - 1)
                ramp_n = pre_avail - plat
                if plat > 0:
                    out[s0 - plat : s0, side_i] = 1.0
                if ramp_n > 0:
                    u_pre = np.linspace(0.0, 1.0, ramp_n + 2)[1:-1]
                    out[s0 - pre_avail : s0 - plat, side_i] = np.maximum(
                        out[s0 - pre_avail : s0 - plat, side_i],
                        _quintic(u_pre),
                    )

            post_avail = 0
            while (s1 + post_avail) < n and c[s1 + post_avail, 0] and c[s1 + post_avail, 1] and (not opp_mask[s1 + post_avail]):
                post_avail += 1
                if post_avail >= max_post:
                    break
            if post_avail >= 2:
                u_post = np.linspace(1.0, 0.0, post_avail + 2)[1:-1]
                out[s1 : s1 + post_avail, side_i] = np.maximum(out[s1 : s1 + post_avail, side_i], _quintic(u_post))

    # Guarantee sum(out[t]) <= 1.0 on overlapping double-stance transitions.
    tot = out[:, 0] + out[:, 1]
    over = tot > 1.0
    if np.any(over):
        out[over] /= tot[over, None]
    return out


def _regularize_torso_sagittal_pitch(
    torso_rot: np.ndarray,
    contact: np.ndarray,
    is_gvhmr: bool,
) -> np.ndarray:
    """De-bias SMPL-X spine3-pelvis backward slant (-8.4 deg) & bound pitch to MOZI's asymmetric sole.

    MOZI V1.0 ankle sits only 2.81 cm ahead of the heel vs 7.16 cm behind the toe. Removing SMPL's anatomical
    backward slant and soft-clamping pitch to [-4.5, +14.5] deg keeps dynamic grooves expressive without heel-tipping.
    """
    n = len(torso_rot)
    yaws = np.arctan2(torso_rot[:, 1, 0], torso_rot[:, 0, 0])
    Rz_inv = Rotation.from_euler("z", (-yaws)[:, None]).as_matrix()
    R_loc = np.einsum("tij,tjk->tik", Rz_inv, torso_rot)
    # Local ZYX Euler with yaw=0: pitch (+forward nose-down) and roll (+right-shoulder-down).
    pitch = np.arctan2(-R_loc[:, 2, 0], np.hypot(R_loc[:, 2, 1], R_loc[:, 2, 2]))
    roll = np.arctan2(R_loc[:, 2, 1], R_loc[:, 2, 2])

    # 1. Partially remove SMPL-X T-pose slant while keeping ~-3.5 deg gentle counterbalance against
    #    real MOZI V1.0's +15mm forward chest/battery CoM (matches proven popping_dance & gouxiong_duosuomao).
    if is_gvhmr:
        pitch = pitch + math.radians(4.20)

    dbl = contact[:, 0] & contact[:, 1]
    ref_med = float(np.median(pitch[dbl])) if np.any(dbl) else float(np.median(pitch))
    if ref_med < math.radians(-3.8):
        pitch = pitch + min(math.radians(6.0), math.radians(-1.8) - ref_med)
    elif ref_med > math.radians(0.5):
        pitch = pitch - min(math.radians(6.0), ref_med - math.radians(-1.0))

    # 2. Stance-aware C-infinity sagittal & coronal envelope:
    #    - Single-leg stance: tight [-7.5, +7.5] deg pitch and +-4.2 deg roll so CoM stays inside +-2.5cm sole.
    #    - Double-leg stance (e.g. tieshankao wide horse strikes): opens smoothly to +16.5 deg forward bow
    #      and +-15.0 deg shoulder-pop/drop roll across the wide two-foot support polygon!
    dbl_w = (contact[:, 0] & contact[:, 1]).astype(np.float64)
    if n > 12:
        b_dw, a_dw = butter(2, 0.24, btype="low")
        dbl_w = np.clip(filtfilt(b_dw, a_dw, dbl_w), 0.0, 1.0)
    p_lo_knee = math.radians(-4.5)
    p_lo_span = math.radians(3.0)   # asymptote at -7.5 deg
    p_hi_knee = np.radians(3.5 + 6.5 * dbl_w)
    p_hi_span = np.radians(4.0 + 2.5 * dbl_w)   # +7.5 deg single -> +16.5 deg double
    pitch_reg = np.where(
        pitch < p_lo_knee,
        p_lo_knee - p_lo_span * np.tanh((p_lo_knee - pitch) / math.radians(5.5)),
        np.where(
            pitch > p_hi_knee,
            p_hi_knee + p_hi_span * np.tanh((pitch - p_hi_knee) / math.radians(6.5)),
            pitch,
        ),
    )
    r_knee = np.radians(2.5 + 8.0 * dbl_w)
    r_span = np.radians(1.7 + 2.8 * dbl_w)      # +-4.2 deg single -> +-15.0 deg double
    roll_reg = np.where(
        np.abs(roll) > r_knee,
        np.sign(roll) * (r_knee + r_span * np.tanh((np.abs(roll) - r_knee) / math.radians(6.0))),
        roll,
    )
    return Rotation.from_euler("ZYX", np.column_stack([yaws, pitch_reg, roll_reg])).as_matrix()


def build_retarget_targets(
    human: HumanMotion,
    contact: np.ndarray,
    robot: MoziV1Model,
    *,
    head_mode: HeadMode = "track",
    loop_mode: LoopMode = "stand",
    pad_s: float = 0.8,
    head_yaw_scale: float = 0.90,
    arm_boost: float = 1.10,
    min_duration_s: float = 0.0,
    max_single_stance_s: float = 1.05,
    stand_hold_s: float = 0.96,
) -> RetargetTargets:
    """Reconstruct MOZI V1.0-proportioned targets, loop closure, and Interaction Meshes."""
    t_dance = human.num_frames
    frames = compute_body_frames(human)
    rel_head_yaw_ccw = compute_head_yaw_relative(human, frames)

    heading0 = float(np.arctan2(frames[0, 1, 0], frames[0, 0, 0]))
    rot0 = Rotation.from_euler("z", -heading0)
    pelvis0_xy = np.array([human.point("pelvis")[0, 0], human.point("pelvis")[0, 1], 0.0])
    p_norm = rot0.apply((human.positions - pelvis0_xy).reshape(-1, 3)).reshape(human.positions.shape)
    is_gvhmr = human.provenance.get("motion_backend") == "gvhmr"
    torso_rot = _regularize_torso_sagittal_pitch(rot0.as_matrix()[None] @ frames, contact, is_gvhmr=is_gvhmr)
    pts = {name: p_norm[:, i] for i, name in enumerate(CANONICAL_NAMES)}

    human_leg = float(
        np.mean(
            [
                np.median(np.linalg.norm(pts[f"{s}_hip"] - pts[f"{s}_knee"], axis=-1) + np.linalg.norm(pts[f"{s}_knee"] - pts[f"{s}_foot"], axis=-1))
                for s in ("right", "left")
            ]
        )
    )
    home = robot.home_landmarks
    robot_leg = float(
        np.mean([np.linalg.norm(home[f"{s}_hip_roll"] - home[f"{s}_knee"]) + np.linalg.norm(home[f"{s}_knee"] - home[f"{s}_foot_sole"]) for s in ("right", "left")])
    )
    leg_scale = robot_leg / max(human_leg, 0.2)

    root_pos = pts["pelvis"] * leg_scale
    lm_pos: dict[str, np.ndarray] = {"trunk": root_pos.copy()}
    for anchor_name in ("chest_anchor", "head_tip", "right_hip_roll", "left_hip_roll", "right_shoulder_roll", "left_shoulder_roll"):
        lm_pos[anchor_name] = root_pos + np.einsum("tij,j->ti", torso_rot, home[anchor_name] - home["trunk"])

    arm_vis = (
        np.asarray(human.arm_vis, dtype=np.float64).copy()
        if (human.arm_vis is not None and human.arm_vis.shape == (t_dance, 4))
        else np.ones((t_dance, 4), dtype=np.float64)
    )
    # Natural low relaxed-side arm directions in torso frame (+fwd, +left, +up) when wrist is occluded (<0.76 2D conf),
    # avoiding chicken-wing shoulder_roll abduction on MOZI V1.0's Y-X-X arms.
    guard_dirs_local = {
        "right_elbow": unit_vec(np.array([0.32, -0.14, -0.94])),
        "right_wrist_tip": unit_vec(np.array([0.28, 0.16, -0.95])),
        "left_elbow": unit_vec(np.array([0.32, 0.14, -0.94])),
        "left_wrist_tip": unit_vec(np.array([0.28, -0.16, -0.95])),
    }
    arm_vis_col = {
        "right_elbow": np.minimum(arm_vis[:, 0], 0.35 + 0.65 * arm_vis[:, 1]),
        "right_wrist_tip": arm_vis[:, 1],
        "left_elbow": np.minimum(arm_vis[:, 2], 0.35 + 0.65 * arm_vis[:, 3]),
        "left_wrist_tip": arm_vis[:, 3],
    }

    chain_specs = (
        ("right_hip_roll", "right_knee", "right_hip", "right_knee"),
        ("right_knee", "right_foot_sole", "right_knee", "right_foot"),
        ("left_hip_roll", "left_knee", "left_hip", "left_knee"),
        ("left_knee", "left_foot_sole", "left_knee", "left_foot"),
        ("right_shoulder_roll", "right_elbow", "right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist_tip", "right_elbow", "right_wrist"),
        ("left_shoulder_roll", "left_elbow", "left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist_tip", "left_elbow", "left_wrist"),
    )
    torso_up = torso_rot[:, :, 2]
    for r_parent, r_child, h_parent, h_child in chain_specs:
        seg_len = float(np.linalg.norm(home[r_child] - home[r_parent]))
        direction = unit_vec(pts[h_child] - pts[h_parent])
        if r_child in arm_vis_col:
            vis_w = arm_vis_col[r_child]
            eff_boost = 1.0 + (float(arm_boost) - 1.0) * vis_w
            direction = _boost_arm_direction(direction, torso_up, eff_boost)
            if np.any(vis_w < 0.999):
                guard_w = np.einsum("tij,j->ti", torso_rot, guard_dirs_local[r_child])
                direction = unit_vec(vis_w[:, None] * direction + (1.0 - vis_w)[:, None] * guard_w)
        lm_pos[r_child] = lm_pos[r_parent] + direction * seg_len

    # MOZI V1.0 Y-X-X Arm Kinematic Manifold Projection:
    # 1) De-bias SMPL-X's ~20 deg anatomical glenohumeral-to-ribcage lateral offset when idle/hanging.
    # 2) Project every frame's (elbow, wrist_tip) onto MOZI V1.0's exact 3-DOF Y-X-X arm FK manifold within
    #    hardware soft limits so arms remain maximally expressive while eliminating 50-95mm unreachable null-space error!
    stand_lm = robot.stand_landmarks
    jn_list = list(robot.joint_names)
    target_arm_q = np.zeros((t_dance, 6), dtype=np.float64)
    for sgn_out, side_s, sh_k, el_k, wr_k in (
        (-1.0, "right", "right_shoulder_roll", "right_elbow", "right_wrist_tip"),
        (1.0, "left", "left_shoulder_roll", "left_elbow", "left_wrist_tip"),
    ):
        v_up0 = stand_lm[el_k] - stand_lm[sh_k]
        v_fo0 = stand_lm[wr_k] - stand_lm[el_k]
        l_up = float(np.linalg.norm(v_up0))
        l_fo = float(np.linalg.norm(v_fo0))
        u_up_w = unit_vec(lm_pos[el_k] - lm_pos[sh_k])
        u_fo_w = unit_vec(lm_pos[wr_k] - lm_pos[el_k])
        u_sw_w = unit_vec(lm_pos[wr_k] - lm_pos[sh_k])
        u_up_b = np.einsum("tji,tj->ti", torso_rot, u_up_w)
        u_fo_b = np.einsum("tji,tj->ti", torso_rot, u_fo_w)
        u_sw_b = np.einsum("tji,tj->ti", torso_rot, u_sw_w)

        lat_out = sgn_out * u_up_b[:, 1]
        high_lift = np.clip((0.5 * (u_up_b[:, 2] + u_sw_b[:, 2]) + 0.25) / 0.60, 0.0, 1.0)
        wide_abd = np.clip((lat_out - 0.32) / 0.24, 0.0, 1.0)
        sag_swing = np.clip((np.abs(u_up_b[:, 0]) - 0.24) / 0.26, 0.0, 1.0)
        cross_whip = np.clip((np.abs(u_fo_b[:, 1]) - 0.20) / 0.25, 0.0, 1.0)
        expr = np.maximum(np.maximum(high_lift, wide_abd), np.maximum(sag_swing, cross_whip))
        if t_dance > 16 and human.fps > 12.0:
            b_ex, a_ex = butter(3, min(3.2 / (0.5 * human.fps), 0.9), btype="low")
            expr = np.clip(filtfilt(b_ex, a_ex, expr), 0.0, 1.0)

        # De-bias casual SMPL-X ribcage abduction (0.22 -> ~0.08..0.16) ONLY when idle/hanging (expr == 0).
        lat_casual = np.where(
            lat_out > 0.08,
            0.08 + 0.38 * np.maximum(0.0, lat_out - 0.22),
            lat_out,
        )
        lat_target = (1.0 - expr) * lat_casual + expr * lat_out

        xz_blend = 0.55 * u_up_b[:, [0, 2]] + 0.45 * u_sw_b[:, [0, 2]]
        xz_up_casual = xz_blend / np.maximum(np.linalg.norm(xz_blend, axis=-1, keepdims=True), 1e-6)
        rem_up = np.sqrt(np.maximum(1.0 - np.clip(lat_target, -0.98, 0.98) ** 2, 1e-6))
        u_up_casual = np.column_stack([xz_up_casual[:, 0] * rem_up, sgn_out * lat_target, xz_up_casual[:, 1] * rem_up])
        u_up_new_b = unit_vec((1.0 - expr)[:, None] * u_up_casual + expr[:, None] * u_up_b)

        fo_lat = np.clip(u_fo_b[:, 1], -0.45, 0.45)
        xz_fo_mix = 0.80 * u_up_new_b[:, [0, 2]] + 0.20 * u_fo_b[:, [0, 2]]
        xz_fo_casual = xz_fo_mix / np.maximum(np.linalg.norm(xz_fo_mix, axis=-1, keepdims=True), 1e-6)
        rem_fo = np.sqrt(np.maximum(1.0 - fo_lat**2, 1e-6))
        u_fo_casual = np.column_stack([xz_fo_casual[:, 0] * rem_fo, fo_lat, xz_fo_casual[:, 1] * rem_fo])
        u_fo_new_b = unit_vec((1.0 - expr)[:, None] * u_fo_casual + expr[:, None] * u_fo_b)

        t_el_b = u_up_new_b * l_up
        t_wr_b = t_el_b + u_fo_new_b * l_fo
        j_ids = [jn_list.index(f"{side_s}_shoulder_pitch"), jn_list.index(f"{side_s}_shoulder_roll"), jn_list.index(f"{side_s}_elbow")]
        arm_lo = robot.soft_limits[j_ids, 0] + 0.025
        arm_hi = robot.soft_limits[j_ids, 1] - 0.025
        # Keep right_shoulder_roll in [-115deg, 0] and left_shoulder_roll in [0, +115deg] so shoulder_pitch
        # drives overhead raises naturally without gimbal-flipping into upside-down |sr|>140deg chicken-wing poses!
        if side_s == "right":
            arm_lo[1] = max(arm_lo[1], -math.radians(115.0))
            arm_hi[1] = min(arm_hi[1], -0.005)
        else:
            arm_lo[1] = max(arm_lo[1], 0.005)
            arm_hi[1] = min(arm_hi[1], math.radians(115.0))
        sh_in_tr = stand_lm[sh_k] - stand_lm["trunk"]
        p_el_proj, p_wr_proj, q_arm_side = _project_arm_yxx_manifold(t_el_b, t_wr_b, v_up0, v_fo0, arm_lo, arm_hi, human.fps, sh_in_trunk=sh_in_tr)
        if side_s == "right":
            target_arm_q[:, :3] = q_arm_side
        else:
            target_arm_q[:, 3:] = q_arm_side
        lm_pos[el_k] = lm_pos[sh_k] + np.einsum("tij,tj->ti", torso_rot, p_el_proj)
        lm_pos[wr_k] = lm_pos[sh_k] + np.einsum("tij,tj->ti", torso_rot, p_wr_proj)

    foot_z_all = np.stack([lm_pos["right_foot_sole"][:, 2], lm_pos["left_foot_sole"][:, 2]], axis=1)
    stance_z = foot_z_all[contact]
    ground_offset = float(np.quantile(stance_z, 0.15)) if stance_z.size > 0 else float(foot_z_all.min())
    for arr in lm_pos.values():
        arr[:, 2] -= ground_offset

    torso_yaw = np.unwrap(Rotation.from_matrix(torso_rot).as_euler("ZYX")[:, 0])
    true_foot_yaws = np.empty((t_dance, 2), dtype=np.float64)
    raw_foot_yaws = np.empty((t_dance, 2), dtype=np.float64)
    raw_foot_pitches = np.empty((t_dance, 2), dtype=np.float64)
    dbl_ref = contact[:, 0] & contact[:, 1]
    for side_idx, side in enumerate(("right", "left")):
        fwd = unit_vec(pts[f"{side}_toe"] - pts[f"{side}_foot"])
        raw_yaw_wrapped = np.arctan2(fwd[:, 1], fwd[:, 0])
        rel_yaw = ((raw_yaw_wrapped - torso_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        # De-bias anatomical SMPL/mocap neutral toe-out ("外八字") on double-stance frames so parallel standing = 0 deg,
        # and smoothly compress residual outward splay (<= ~8.6 deg) while keeping crisp inward/turn Expression (<= ~12 deg).
        ref_mask = dbl_ref if np.any(dbl_ref) else (contact[:, side_idx] if np.any(contact[:, side_idx]) else np.ones(t_dance, dtype=bool))
        med_rel = float(np.median(rel_yaw[ref_mask]))
        bias = float(np.clip(med_rel, -0.48, 0.16)) if side_idx == 0 else float(np.clip(med_rel, -0.16, 0.48))
        rel_deb = ((rel_yaw - bias + np.pi) % (2.0 * np.pi)) - np.pi
        true_foot_yaws[:, side_idx] = np.unwrap(torso_yaw + rel_deb)
        if side_idx == 0:
            # Right foot: rel_deb < 0 is outward splay ("外撇"), rel_deb > 0 is inward turn.
            rel_reg = np.where(
                rel_deb < 0.0,
                -0.15 * np.tanh((-0.52 * rel_deb) / 0.15),
                0.21 * np.tanh((0.70 * rel_deb) / 0.21),
            )
        else:
            # Left foot: rel_deb > 0 is outward splay ("外撇"), rel_deb < 0 is inward turn.
            rel_reg = np.where(
                rel_deb > 0.0,
                0.15 * np.tanh((0.52 * rel_deb) / 0.15),
                -0.21 * np.tanh((-0.70 * rel_deb) / 0.21),
            )
        raw_foot_yaws[:, side_idx] = torso_yaw + rel_reg
        raw_foot_pitches[:, side_idx] = np.arctan2(-fwd[:, 2], np.linalg.norm(fwd[:, :2], axis=-1))

    # Preserve dynamic wide martial-arts side-lunges (e.g. shanshenbu >13.2cm raw foot spread where a lunge foot
    # touches and recoils): plant a calm ~22-frame two-foot lunge hold [p0:p1] for smooth weight transfer!
    dxy_raw_all = np.linalg.norm(lm_pos["left_foot_sole"][:, :2] - lm_pos["right_foot_sole"][:, :2], axis=-1)
    for w_a0, w_a1 in _get_true_runs(dxy_raw_all > 0.132):
        t_pk = w_a0 + int(np.argmax(dxy_raw_all[w_a0:w_a1]))
        if max(float(lm_pos["right_foot_sole"][t_pk, 2]), float(lm_pos["left_foot_sole"][t_pk, 2])) > 0.052:
            continue
        p0 = max(w_a0, t_pk - 5)
        p1 = min(t_dance, t_pk + 7)
        if (p1 - p0) >= 5:
            contact[p0:p1, :] = True
            lm_pos["right_foot_sole"][p0:p1, 2] = 0.0
            lm_pos["left_foot_sole"][p0:p1, 2] = 0.0

    # Trim stationary monocular pre-hover & post-hover tails from bloated horizontal steps BEFORE
    # _cap_single_stance_and_split_turns builds the clean step-arch sin(pi*u) profile:
    # eliminates awkward 0.5-0.8s flamingo balancing before liftoff / after draw-in while preserving crisp 0.24-0.36s steps!
    fks_clean = ("right_foot_sole", "left_foot_sole")
    min_trim_sw = max(11, int(round(0.24 * human.fps)))
    for s_c, fk_c in enumerate(fks_clean):
        v_fxy = np.linalg.norm(np.gradient(lm_pos[fk_c][:, :2], 1.0 / max(human.fps, 1.0), axis=0), axis=-1)
        for sw0, sw1 in _get_true_runs(~contact[:, s_c]):
            if sw0 <= 0 or sw1 >= t_dance or (sw1 - sw0) <= min_trim_sw + 2:
                continue
            if float(np.max(lm_pos[fk_c][sw0:sw1, 2])) >= 0.075:
                continue
            p_start = lm_pos[fk_c][sw0 - 1, :2].copy()
            p_end = lm_pos[fk_c][sw1, :2].copy()
            if float(np.linalg.norm(p_end - p_start)) < 0.025:
                continue
            a = sw0
            while (
                a < sw1 - min_trim_sw
                and float(np.linalg.norm(lm_pos[fk_c][a, :2] - p_start)) < 0.014
                and float(lm_pos[fk_c][a, 2]) < 0.022
                and float(v_fxy[a]) < 0.20
            ):
                contact[a, s_c] = True
                lm_pos[fk_c][a, 2] = 0.0
                a += 1
            b = sw1
            while (
                b > a + min_trim_sw
                and float(np.linalg.norm(lm_pos[fk_c][b - 1, :2] - p_end)) < 0.018
                and float(lm_pos[fk_c][b - 1, 2]) < 0.024
                and float(v_fxy[b - 1]) < 0.22
            ):
                b -= 1
                contact[b, s_c] = True
                lm_pos[fk_c][b, 2] = 0.0

    contact = _replan_ballistic_jumps(lm_pos, contact, human.fps, robot.home_root_z, torso_rot=torso_rot)
    torso_yaw = np.unwrap(Rotation.from_matrix(torso_rot).as_euler("ZYX")[:, 0])
    contact = _cap_single_stance_and_split_turns(lm_pos, contact, true_foot_yaws, human.fps, max_single_stance_s, torso_yaw=torso_yaw)

    # Consolidate footwork so every step is ONE fluid stroke (step out -> motionless stance -> step in)
    # without micro-swings (<2.2cm) or stuttered double-hops separated by brief 2-7 frame stance islands!
    max_micro_sw = max(6, int(round(0.24 * human.fps)))
    for _ in range(3):
        # 1) Absorb stationary micro-swings (<2.2cm net anchor shift and <2.0cm lift) into stance.
        #    (Real >68-deg spin turn-splits from _cap_single_stance_and_split_turns have 2.2-2.4cm arch so they survive cleanly!)
        for s_c, fk_c in enumerate(fks_clean):
            for sw0, sw1 in _get_true_runs(~contact[:, s_c]):
                if (sw1 - sw0) <= max_micro_sw:
                    pre_i = max(0, sw0 - 3)
                    post_i = min(t_dance - 1, sw1 + 2)
                    net_d = float(np.linalg.norm(lm_pos[fk_c][post_i, :2] - lm_pos[fk_c][pre_i, :2]))
                    pk_z = float(np.max(lm_pos[fk_c][sw0:sw1, 2])) if sw1 > sw0 else 0.0
                    if net_d < 0.022 and pk_z < 0.020:
                        contact[sw0:sw1, s_c] = True
                        lm_pos[fk_c][sw0:sw1, 2] = 0.0
        # 2) Merge stuttered double-swings separated by <=7-frame micro-stance islands!
        for s_c, fk_c in enumerate(fks_clean):
            opp_c = 1 - s_c
            for st0, st1 in _get_true_runs(contact[:, s_c]):
                if st0 == 0 or st1 == t_dance or (st1 - st0) > 7:
                    continue
                if np.all(contact[st0:st1, opp_c]):
                    contact[st0:st1, s_c] = False
                else:
                    # Opposite foot is airborne adjacent to [st0:st1]: absorb the smaller micro-swing into stance.
                    sw_prev0 = st0 - 1
                    while sw_prev0 > 0 and not contact[sw_prev0 - 1, s_c]:
                        sw_prev0 -= 1
                    sw_next1 = st1
                    while sw_next1 < t_dance and not contact[sw_next1, s_c]:
                        sw_next1 += 1
                    d_prev = float(np.linalg.norm(lm_pos[fk_c][st0, :2] - lm_pos[fk_c][max(0, sw_prev0 - 1), :2]))
                    d_next = float(np.linalg.norm(lm_pos[fk_c][min(t_dance - 1, sw_next1), :2] - lm_pos[fk_c][st1 - 1, :2]))
                    if d_prev <= d_next and np.any(contact[sw_prev0:st0, opp_c]):
                        contact[sw_prev0:st0, s_c] = True
                        lm_pos[fk_c][sw_prev0:st0, 2] = 0.0
                    elif d_next < d_prev and np.any(contact[st1:sw_next1, opp_c]):
                        contact[st1:sw_next1, s_c] = True
                        lm_pos[fk_c][st1:sw_next1, 2] = 0.0

    # Insert/widen clean double-stance weight-transfer bridges on sharp L<->R switches (both 0-frame instant switches
    # AND overly-short 1..5 frame double-stance handoffs where CoM cannot shift 12cm in 40-80ms!):
    # Gives a physical 120-160ms (6-8f) two-foot transfer cushion when adjacent single-stance runs have room.
    for t_sw in range(4, t_dance - 4):
        prev_r, prev_l = bool(contact[t_sw - 1, 0]), bool(contact[t_sw - 1, 1])
        cur_r, cur_l = bool(contact[t_sw, 0]), bool(contact[t_sw, 1])
        if (prev_r and not prev_l) and (cur_l and not cur_r):
            if t_sw >= 10 and t_sw + 10 <= t_dance and np.all(~contact[t_sw - 10 : t_sw, 1]) and np.all(~contact[t_sw : t_sw + 10, 0]):
                hb = 4
            elif t_sw >= 8 and t_sw + 8 <= t_dance and np.all(~contact[t_sw - 8 : t_sw, 1]) and np.all(~contact[t_sw : t_sw + 8, 0]):
                hb = 3
            elif np.all(~contact[max(0, t_sw - 5) : t_sw, 1]) and np.all(~contact[t_sw : min(t_dance, t_sw + 5), 0]):
                hb = 2
            else:
                hb = 0
            if hb > 0:
                contact[max(0, t_sw - hb) : min(t_dance, t_sw + hb), :] = True
                lm_pos["right_foot_sole"][max(0, t_sw - hb) : min(t_dance, t_sw + hb), 2] = 0.0
                lm_pos["left_foot_sole"][max(0, t_sw - hb) : min(t_dance, t_sw + hb), 2] = 0.0
        elif (prev_l and not prev_r) and (cur_r and not cur_l):
            if t_sw >= 10 and t_sw + 10 <= t_dance and np.all(~contact[t_sw - 10 : t_sw, 0]) and np.all(~contact[t_sw : t_sw + 10, 1]):
                hb = 4
            elif t_sw >= 8 and t_sw + 8 <= t_dance and np.all(~contact[t_sw - 8 : t_sw, 0]) and np.all(~contact[t_sw : t_sw + 8, 1]):
                hb = 3
            elif np.all(~contact[max(0, t_sw - 5) : t_sw, 0]) and np.all(~contact[t_sw : min(t_dance, t_sw + 5), 1]):
                hb = 2
            else:
                hb = 0
            if hb > 0:
                contact[max(0, t_sw - hb) : min(t_dance, t_sw + hb), :] = True
                lm_pos["right_foot_sole"][max(0, t_sw - hb) : min(t_dance, t_sw + hb), 2] = 0.0
                lm_pos["left_foot_sole"][max(0, t_sw - hb) : min(t_dance, t_sw + hb), 2] = 0.0

    # 1) First eliminate physically impossible <=4-frame (<=80ms) teleport swings (e.g. hiphop 2f flick / tiktok 4f pop):
    #    either widen short real steps into adjacent double-stance (leaving >=4f double-stance margin!) or absorb tiny flicks.
    min_phys_sw = max(8, int(round(0.16 * human.fps)))
    for s_c, fk_c in enumerate(fks_clean):
        opp_c = 1 - s_c
        for sw0, sw1 in _get_true_runs(~contact[:, s_c]):
            sw_len = sw1 - sw0
            if sw_len >= min_phys_sw:
                continue
            pre_i = max(0, sw0 - 1)
            post_i = min(t_dance - 1, sw1)
            step_d = float(np.linalg.norm(lm_pos[fk_c][post_i, :2] - lm_pos[fk_c][pre_i, :2]))
            pk_z = float(np.max(lm_pos[fk_c][sw0:sw1, 2])) if sw_len > 0 else 0.0
            if sw_len <= 4 and step_d < 0.045 and pk_z < 0.055:
                # Tiny <=80ms contact glitch: absorb into stance cleanly.
                contact[sw0:sw1, s_c] = True
                lm_pos[fk_c][sw0:sw1, 2] = 0.0
            else:
                # Genuine step that is too short to lift & land smoothly: borrow adjacent double-stance frames
                # (leaving >=2 double-stance frames before opposite foot lifts so 5f turn swings widen cleanly to 8f!).
                a, b = sw0, sw1
                while (b - a) < min_phys_sw:
                    grew = False
                    if a >= 3 and contact[a - 1, s_c] and contact[a - 1, opp_c] and contact[a - 2, opp_c] and contact[a - 3, opp_c]:
                        a -= 1
                        contact[a, s_c] = False
                        grew = True
                    if (b - a) < min_phys_sw and b + 2 < t_dance and contact[b, s_c] and contact[b, opp_c] and contact[b + 1, opp_c] and contact[b + 2, opp_c]:
                        contact[b, s_c] = False
                        b += 1
                        grew = True
                    if not grew:
                        break
                if (b - a) <= 4 and step_d < 0.065:
                    contact[a:b, s_c] = True
                    lm_pos[fk_c][a:b, 2] = 0.0

    # 2) Then widen existing ultra-brief 1..5 frame double-stance handoffs strictly between opposite single-stance runs
    #    (e.g. R-only -> 2f dbl -> L-only on tieshankao/yaotou/popping) to 7 frames (140ms) by borrowing <=2 low-height
    #    fringe frames from each side (leaving >=7f in each adjacent swing; skipped during rapid >22 deg spins!).
    min_handoff_dbl = max(7, int(round(0.14 * human.fps)))
    for d0, d1 in _get_true_runs(contact[:, 0] & contact[:, 1]):
        d_len = d1 - d0
        if d0 <= 8 or d1 >= t_dance - 8 or d_len >= min_handoff_dbl:
            continue
        if abs(float(torso_yaw[min(t_dance - 1, d1 + 4)] - torso_yaw[max(0, d0 - 4)])) > math.radians(22.0):
            continue
        prev_r_only = bool(contact[d0 - 1, 0]) and (not bool(contact[d0 - 1, 1]))
        prev_l_only = bool(contact[d0 - 1, 1]) and (not bool(contact[d0 - 1, 0]))
        next_r_only = bool(contact[d1, 0]) and (not bool(contact[d1, 1]))
        next_l_only = bool(contact[d1, 1]) and (not bool(contact[d1, 0]))
        if not ((prev_r_only and next_l_only) or (prev_l_only and next_r_only)):
            continue
        pre_sw_side = 1 if prev_r_only else 0
        nxt_sw_side = 0 if prev_r_only else 1
        pre_fk, nxt_fk = fks_clean[pre_sw_side], fks_clean[nxt_sw_side]
        a_len = 0
        while (d0 - 1 - a_len) >= 0 and (not contact[d0 - 1 - a_len, pre_sw_side]) and contact[d0 - 1 - a_len, 1 - pre_sw_side]:
            a_len += 1
        b_len = 0
        while (d1 + b_len) < t_dance and (not contact[d1 + b_len, nxt_sw_side]) and contact[d1 + b_len, 1 - nxt_sw_side]:
            b_len += 1
        cur0, cur1 = d0, d1
        pre_pk = float(np.max(lm_pos[pre_fk][max(0, d0 - a_len) : d0, 2])) if a_len > 0 else 1.0
        nxt_pk = float(np.max(lm_pos[nxt_fk][d1 : min(t_dance, d1 + b_len), 2])) if b_len > 0 else 1.0
        while (cur1 - cur0) < min_handoff_dbl:
            grew = False
            if a_len - (d0 - cur0) >= 7 and (d0 - cur0) < 2 and pre_pk < 0.068:
                cur0 -= 1
                contact[cur0, pre_sw_side] = True
                lm_pos[pre_fk][cur0, 2] = 0.0
                grew = True
            if (cur1 - cur0) < min_handoff_dbl and b_len - (cur1 - d1) >= 7 and (cur1 - d1) < 2 and nxt_pk < 0.068:
                contact[cur1, nxt_sw_side] = True
                lm_pos[nxt_fk][cur1, 2] = 0.0
                cur1 += 1
                grew = True
            if not grew:
                break

    min_sep = 0.098
    for t in range(t_dance):
        cr_t, cl_t = bool(contact[t, 0]), bool(contact[t, 1])
        high_swing = (not cr_t and lm_pos["right_foot_sole"][t, 2] > 0.025) or (not cl_t and lm_pos["left_foot_sole"][t, 2] > 0.025)
        soft_max_sep, hard_max_sep = (0.142, 0.150) if high_swing else (0.135, 0.141)
        old_r = lm_pos["right_foot_sole"][t, :2].copy()
        old_l = lm_pos["left_foot_sole"][t, :2].copy()
        diff_xy = old_l - old_r
        dist_xy = float(np.linalg.norm(diff_xy))
        new_dist = (
            min_sep if dist_xy < min_sep
            else soft_max_sep + (hard_max_sep - soft_max_sep) * math.tanh((dist_xy - soft_max_sep) / (hard_max_sep - soft_max_sep))
            if dist_xy > soft_max_sep
            else None
        )
        if new_dist is not None:
            sep_dir = diff_xy / dist_xy if dist_xy > 1e-4 else torso_rot[t, :2, 1]
            sep_dir = sep_dir / max(float(np.linalg.norm(sep_dir)), 1e-6)
            if cr_t and not cl_t:
                lm_pos["left_foot_sole"][t, :2] = old_r + new_dist * sep_dir
            elif cl_t and not cr_t:
                lm_pos["right_foot_sole"][t, :2] = old_l - new_dist * sep_dir
            else:
                mid_xy = 0.5 * (old_l + old_r)
                lm_pos["left_foot_sole"][t, :2] = mid_xy + 0.5 * new_dist * sep_dir
                lm_pos["right_foot_sole"][t, :2] = mid_xy - 0.5 * new_dist * sep_dir
            lm_pos["right_knee"][t, :2] += 0.55 * (lm_pos["right_foot_sole"][t, :2] - old_r)
            lm_pos["left_knee"][t, :2] += 0.55 * (lm_pos["left_foot_sole"][t, :2] - old_l)
        # Align bowed-out knees ("O型外撇") gently toward the hip->ankle coronal plane when grounded or low-stepping.
        if not high_swing:
            y_lat = torso_rot[t, :2, 1]
            y_lat = y_lat / max(float(np.linalg.norm(y_lat)), 1e-6)
            for sgn, hip_k, knee_k, foot_k in ((-1.0, "right_hip_roll", "right_knee", "right_foot_sole"), (1.0, "left_hip_roll", "left_knee", "left_foot_sole")):
                line_mid = 0.5 * (lm_pos[hip_k][t, :2] + lm_pos[foot_k][t, :2])
                lat_flare = float(np.dot(lm_pos[knee_k][t, :2] - line_mid, sgn * y_lat))
                if lat_flare > 0.008:
                    lm_pos[knee_k][t, :2] -= (0.65 * (lat_flare - 0.008)) * (sgn * y_lat)

    foot_quats: dict[str, np.ndarray] = {}
    foot_angles_by_side: dict[str, np.ndarray] = {}
    for side_idx, side in enumerate(("right", "left")):
        key = f"{side}_foot_sole"
        stance = contact[:, side_idx]
        lm_pos[key] = _anchor_stances(lm_pos[key], stance, fix_z=0.0)
        lm_pos[key][:, 2] = np.maximum(lm_pos[key][:, 2], 0.0)
        pitch = raw_foot_pitches[:, side_idx].copy()
        if stance.any():
            pitch -= float(np.median(pitch[stance]))
        angles = _anchor_stances(
            np.stack([raw_foot_yaws[:, side_idx], np.clip(pitch, -0.45, 0.45), np.zeros(t_dance)], axis=-1),
            stance,
            flatten_pitch=True,
        )
        foot_angles_by_side[side] = angles

    # Asymmetric Inter-Foot & Torso-Foot Stance-Yaw Feasibility Guard (12 alternating iters):
    # MOZI V1.0's toes extend +7.16cm ahead of the ankle (heels only -2.81cm). Thus outward toe splay (ly - ry > 0)
    # is collision-free up to +36 deg, whereas inward pigeon-toe (ly - ry < 0) crashes the toes past -12 deg!
    r_y_runs = _get_true_runs(contact[:, 0])
    l_y_runs = _get_true_runs(contact[:, 1])
    if r_y_runs and l_y_runs:
        ry_anc = [float(foot_angles_by_side["right"][s, 0]) for s, _ in r_y_runs]
        ly_anc = [float(foot_angles_by_side["left"][s, 0]) for s, _ in l_y_runs]
        max_out_yaw = math.radians(36.0)
        max_in_yaw = math.radians(12.0)
        max_torso_yaw_gap = math.radians(44.0)
        max_peak_hip_yaw = math.radians(62.0)
        for _y_it in range(12):
            # 1) Keep every stance run's yaw within +-44 deg of torso yaw AND strictly inside +-62 deg
            #    of the run's full [min, max] torso-yaw sweep (minimax midrange prevents 85+ deg spin twist!).
            for runs_s, ancs_s in ((r_y_runs, ry_anc), (l_y_runs, ly_anc)):
                for idx_s, (s0, s1) in enumerate(runs_s):
                    ty_seg = torso_yaw[s0:s1]
                    ty_min, ty_max = float(np.min(ty_seg)), float(np.max(ty_seg))
                    ty_mid = 0.5 * (ty_min + ty_max)
                    lo_feas = max(ty_mid - max_torso_yaw_gap, ty_max - max_peak_hip_yaw)
                    hi_feas = min(ty_mid + max_torso_yaw_gap, ty_min + max_peak_hip_yaw)
                    d_t = math.atan2(math.sin(ancs_s[idx_s] - ty_mid), math.cos(ancs_s[idx_s] - ty_mid))
                    cand_y = ty_mid + d_t
                    if lo_feas <= hi_feas:
                        ancs_s[idx_s] = float(np.clip(cand_y, lo_feas, hi_feas))
                    else:
                        ancs_s[idx_s] = ty_mid
            # 2) Ensure overlapping double-stance (R, L) foot yaws satisfy -12 deg <= (ly - ry) <= +36 deg!
            for ri, (rs0, rs1) in enumerate(r_y_runs):
                for li, (ls0, ls1) in enumerate(l_y_runs):
                    if max(rs0, ls0) >= min(rs1, ls1):
                        continue
                    diff_y = math.atan2(math.sin(ly_anc[li] - ry_anc[ri]), math.cos(ly_anc[li] - ry_anc[ri]))
                    if diff_y > max_out_yaw:
                        excess = diff_y - max_out_yaw
                        w_r = max(1, ls1 - ls0) / float(max(1, (rs1 - rs0) + (ls1 - ls0)))
                        ry_anc[ri] += w_r * excess
                        ly_anc[li] -= (1.0 - w_r) * excess
                    elif diff_y < -max_in_yaw:
                        excess = (-max_in_yaw) - diff_y
                        w_r = max(1, ls1 - ls0) / float(max(1, (rs1 - rs0) + (ls1 - ls0)))
                        ry_anc[ri] -= w_r * excess
                        ly_anc[li] += (1.0 - w_r) * excess
        for side_idx, side, runs_y, ancs_y in ((0, "right", r_y_runs, ry_anc), (1, "left", l_y_runs, ly_anc)):
            ang_orig = foot_angles_by_side[side]
            yaw_new = ang_orig[:, 0].copy()
            for (s0, s1), yv in zip(runs_y, ancs_y):
                yaw_new[s0:s1] = yv
            # Smoothly re-interpolate swing yaws along shortest angular arc between updated stance anchors!
            for sw0, sw1 in _get_true_runs(~contact[:, side_idx]):
                y0 = yaw_new[sw0 - 1] if sw0 > 0 else (yaw_new[sw1] if sw1 < t_dance else yaw_new[sw0])
                y1_raw = yaw_new[sw1] if sw1 < t_dance else y0
                dy_arc = math.atan2(math.sin(y1_raw - y0), math.cos(y1_raw - y0))
                u_y = np.linspace(0.0, 1.0, sw1 - sw0 + 2)[1:-1]
                yaw_new[sw0:sw1] = y0 + _quintic(u_y) * dy_arc
            ang_orig[:, 0] = yaw_new

    for side in ("right", "left"):
        foot_quats[side] = Rotation.from_euler("ZYX", foot_angles_by_side[side]).as_quat()[:, [3, 0, 1, 2]]
    lm_pos["right_foot_sole"], lm_pos["left_foot_sole"] = _deconflict_stance_anchors(
        lm_pos["right_foot_sole"], lm_pos["left_foot_sole"], contact, foot_quats["right"], foot_quats["left"], torso_rot=torso_rot
    )

    # Wide-Stance Pelvis Crouch ("沉胯蹲马步") & APA Wide-Lunge Reach Harmony:
    # When feet step wide apart (>10.8 cm up to 17.8 cm), smoothly lower pelvis/upper-body Z (up to ~2.2 cm)
    # matching human horse/bow lunges so both legs bend comfortably without straight-knee lockup or sole liftoff;
    # also gate pre-liftoff APA while both feet are wide apart so CoM stays inside two-foot kinematic reach!
    sep_anchored = np.linalg.norm(lm_pos["left_foot_sole"][:, :2] - lm_pos["right_foot_sole"][:, :2], axis=-1)
    both_planted = contact[:, 0] & contact[:, 1]
    # Only lower overly-tall pelvis frames that exceed wide-step kinematic ceiling; preserve genuine deep
    # squats AND upward leg-extension pops ("铁山靠往上顶再往下顶") up to true centered leg reach (~24.0cm)!
    kin_wide_ceil = robot.home_root_z + 0.002 - 0.42 * np.maximum(0.0, sep_anchored - 0.104)
    wide_crouch_dz = np.maximum(0.0, lm_pos["trunk"][:, 2] - kin_wide_ceil)
    if t_dance > 12 and human.fps > 12.0 and float(wide_crouch_dz.max()) > 1e-4:
        b_wc, a_wc = butter(3, min(3.2 / (0.5 * human.fps), 0.9), btype="low")
        wide_crouch_dz = np.clip(filtfilt(b_wc, a_wc, wide_crouch_dz), 0.0, 0.032)
    if float(wide_crouch_dz.max()) > 1e-4:
        for k in (
            "trunk", "chest_anchor", "head_tip",
            "right_hip_roll", "left_hip_roll",
            "right_shoulder_roll", "left_shoulder_roll",
            "right_elbow", "left_elbow",
            "right_wrist_tip", "left_wrist_tip",
        ):
            lm_pos[k][:, 2] -= wide_crouch_dz
        for kk in ("right_knee", "left_knee"):
            lm_pos[kk][:, 2] -= 0.5 * wide_crouch_dz

    # Whole-Body CoM Support-Hull Alignment (both Single-Stance APA and Double-Stance Hull):
    # Measured exact MuJoCo whole-body CoM-to-trunk sagittal offset is +26.0mm standing -> +30.5mm crouching
    # (as knees bend forward, thigh/shank CoM shifts forward!). Using exact posture-dependent com_fwd_off
    # aligns target landmarks to < 1mm with pyroki_solver's sole-centered CoM boxes!
    sw_env = _build_apa_single_stance_weights(contact, human.fps)
    s_tot = sw_env[:, 0] + sw_env[:, 1]
    torso_left_xy = unit_vec(torso_rot[:, :2, 1])
    fwd_xy_st = unit_vec(torso_rot[:, :2, 0])
    com_fwd_off = 0.0260 + 0.14 * np.clip(0.245 - lm_pos["trunk"][:, 2], 0.0, 0.05)
    est_com_xy = lm_pos["trunk"][:, :2] + com_fwd_off[:, None] * fwd_xy_st
    pull_total = np.zeros((t_dance, 2), dtype=np.float64)

    # 1) Single-stance APA: glide estimated CoM over supporting sole (-3.5mm sagittal, +5.5mm inward lateral)
    #    gated smoothly on wide two-foot stances (>11.5cm) so wide lunges never over-pull out of leg reach!
    wide_apa_gate = 1.0 - both_planted.astype(np.float64) * np.clip((sep_anchored - 0.115) / 0.026, 0.0, 0.72)
    eff_s_tot = s_tot * wide_apa_gate
    if np.any(eff_s_tot > 0.02):
        inward_lat_sgn = (sw_env[:, 0:1] - sw_env[:, 1:2]) / np.maximum(s_tot[:, None], 1e-4)
        stance_off = -0.0035 * fwd_xy_st + 0.0055 * inward_lat_sgn * torso_left_xy
        planted_xy = sw_env[:, 0:1] * lm_pos["right_foot_sole"][:, :2] + sw_env[:, 1:2] * lm_pos["left_foot_sole"][:, :2]
        target_com_xy = np.where(s_tot[:, None] > 1e-4, planted_xy / np.maximum(s_tot[:, None], 1e-4) + stance_off, est_com_xy)
        delta_xy = target_com_xy - est_com_xy
        d_norm = np.linalg.norm(delta_xy, axis=-1, keepdims=True)
        pull_single = np.where(d_norm > 0.003, delta_xy * ((d_norm - 0.003) / np.maximum(d_norm, 1e-6)), 0.0) * (0.92 * eff_s_tot[:, None])
        pull_total += pull_single

    # 2) Double-stance hull + hip_roll adduction guard:
    #    Keep CoM inside two-foot support box (lx=16mm, ly=12mm) AND keep trunk lateral offset from the two-foot
    #    midpoint within MOZI V1.0's physical +-25 deg hip_roll inward adduction corridor (<= max(0.024, 0.5*sep - 0.028))
    #    so double-stance grooves (e.g. jazz_dance) never place target trunk 65mm past the hip_roll hardware wall!
    dbl_w = both_planted.astype(np.float64) * (1.0 - eff_s_tot)
    if np.any(dbl_w > 0.02):
        r_s = lm_pos["right_foot_sole"][:, :2]
        l_s = lm_pos["left_foot_sole"][:, :2]
        seg = l_s - r_s
        p_rel = est_com_xy - r_s
        alpha = np.clip(np.sum(p_rel * seg, axis=-1) / np.maximum(np.sum(seg * seg, axis=-1), 1e-8), 0.0, 1.0)
        closest = r_s + alpha[:, None] * seg
        d_dbl = est_com_xy - closest
        dx_d = np.sum(d_dbl * fwd_xy_st, axis=-1) - (-0.0035)
        dy_d = np.sum(d_dbl * torso_left_xy, axis=-1)
        ex_d = np.maximum(0.0, dx_d - 0.016) - np.maximum(0.0, -dx_d - 0.016)
        ey_d = np.maximum(0.0, dy_d - 0.012) - np.maximum(0.0, -dy_d - 0.012)
        pull_dbl = -(ex_d[:, None] * fwd_xy_st + ey_d[:, None] * torso_left_xy) * (0.90 * dbl_w[:, None])
        # Physical hip_roll (+25 deg inward) + ankle_roll (+-25 deg) corridor relative to two-foot midpoint:
        # At sep=12.2cm, max lateral trunk shift before hitting +25 deg R_hip_roll or -25 deg L_hip_roll is ~2.8cm!
        mid_rl = 0.5 * (r_s + l_s)
        tr_after = lm_pos["trunk"][:, :2] + pull_dbl
        lat_from_mid = np.sum((tr_after - mid_rl) * torso_left_xy, axis=-1)
        max_lat_adduct = np.maximum(0.016, 0.095 - 0.50 * sep_anchored)
        ex_lat = np.maximum(0.0, lat_from_mid - max_lat_adduct) - np.maximum(0.0, -lat_from_mid - max_lat_adduct)
        pull_dbl -= (ex_lat[:, None] * torso_left_xy) * (0.85 * dbl_w[:, None])
        pull_total += pull_dbl

    if np.any(np.abs(pull_total) > 1e-5):
        if t_dance > 16 and human.fps > 12.0:
            b_p, a_p = butter(3, min(2.6 / (0.5 * human.fps), 0.9), btype="low")
            pull_total = filtfilt(b_p, a_p, pull_total, axis=0)
        # Translate the entire upper body uniformly as a rigid unit so weight transfer never induces trunk pitch seesawing.
        for k in (
            "trunk", "chest_anchor", "head_tip",
            "right_hip_roll", "left_hip_roll",
            "right_shoulder_roll", "left_shoulder_roll",
            "right_elbow", "left_elbow",
            "right_wrist_tip", "left_wrist_tip",
        ):
            lm_pos[k][:, :2] += pull_total
        for kk in ("right_knee", "left_knee"):
            lm_pos[kk][:, :2] += 0.45 * pull_total

    # Prevent deep single-leg squats from stalling the real STS3215 supporting knee (0.955 Nm net stall @ 8.1V):
    # keep single-stance trunk height >= home_root_z - 1.2 cm (relaxed smoothly during wide-step transitions).
    single_now = (contact[:, 0] ^ contact[:, 1]).astype(np.float64)
    if np.any(single_now > 0.5):
        st_foot_z = np.where(contact[:, 0], lm_pos["right_foot_sole"][:, 2], lm_pos["left_foot_sole"][:, 2])
        min_single_z = st_foot_z + (robot.home_root_z - 0.015 - 0.5 * wide_crouch_dz)
        z_deficit = np.maximum(0.0, min_single_z - lm_pos["trunk"][:, 2]) * single_now
        if float(z_deficit.max()) > 1e-5:
            if t_dance > 12 and human.fps > 12.0:
                b_z, a_z = butter(3, min(5.0 / (0.5 * human.fps), 0.9), btype="low")
                z_deficit = np.maximum(0.0, filtfilt(b_z, a_z, z_deficit))
            for k in (
                "trunk", "chest_anchor", "head_tip",
                "right_hip_roll", "left_hip_roll",
                "right_shoulder_roll", "left_shoulder_roll",
                "right_elbow", "left_elbow",
                "right_wrist_tip", "left_wrist_tip",
            ):
                lm_pos[k][:, 2] += z_deficit

    # Generous swing-foot ceiling (untouched up to 9.5cm, smooth ceiling 13.0cm):
    # preserves motion-faithful high kicks and knee lifts while preventing kinematic over-reach.
    z_skim_start, z_skim_span = 0.095, 0.035
    for sw_mask, foot_k, knee_k in (
        (contact[:, 0] & (~contact[:, 1]), "left_foot_sole", "left_knee"),
        (contact[:, 1] & (~contact[:, 0]), "right_foot_sole", "right_knee"),
    ):
        if np.any(sw_mask):
            fz = lm_pos[foot_k][:, 2]
            ex = np.where(sw_mask & (fz > z_skim_start), fz - z_skim_start, 0.0)
            if float(ex.max()) > 0.0:
                dz = ex - z_skim_span * np.tanh(ex / z_skim_span)
                lm_pos[foot_k][:, 2] -= dz
                lm_pos[knee_k][:, 2] -= 0.5 * dz

    both_or_air = contact.all(axis=1) | (~contact.any(axis=1))
    stance_mid_z = np.where(
        both_or_air,
        0.5 * (lm_pos["right_foot_sole"][:, 2] + lm_pos["left_foot_sole"][:, 2]),
        np.where(contact[:, 0], lm_pos["right_foot_sole"][:, 2], lm_pos["left_foot_sole"][:, 2]),
    )
    z_ceil = robot.home_root_z + 0.006 - 0.22 * np.maximum(0.0, sep_anchored - 0.115)
    z_excess = np.where(~(~contact.any(axis=1)), np.maximum(lm_pos["trunk"][:, 2] - stance_mid_z - z_ceil, 0.0), 0.0)
    if float(z_excess.max()) > 0.0:
        for k in (
            "trunk", "chest_anchor", "head_tip",
            "right_hip_roll", "left_hip_roll",
            "right_shoulder_roll", "left_shoulder_roll",
            "right_elbow", "left_elbow",
            "right_wrist_tip", "left_wrist_tip",
        ):
            lm_pos[k][:, 2] -= z_excess
        for kk in ("right_knee", "left_knee"):
            lm_pos[kk][:, 2] -= 0.5 * z_excess

    # Kinematic Leg-Reach Guard: keep pelvis/hips inside the reachable sphere (0.201m) of every planted
    # stance foot so over-extended legs never act like a taut rope dragging stance feet across the floor.
    max_leg_reach = float(np.linalg.norm(home["right_hip_roll"] - home["right_foot_sole"])) * 0.99
    reach_corr = np.zeros((t_dance, 3), dtype=np.float64)
    for t in range(t_dance):
        for side_j, hip_k, foot_k in ((0, "right_hip_roll", "right_foot_sole"), (1, "left_hip_roll", "left_foot_sole")):
            if not contact[t, side_j]:
                continue
            v_hf = (lm_pos[hip_k][t] + reach_corr[t]) - lm_pos[foot_k][t]
            d_hf = float(np.linalg.norm(v_hf))
            if d_hf > max_leg_reach:
                reach_corr[t] -= v_hf * ((d_hf - max_leg_reach) / d_hf)
    if np.any(np.abs(reach_corr) > 1e-5):
        if t_dance > 12 and human.fps > 12.0:
            b_r, a_r = butter(3, min(6.0 / (0.5 * human.fps), 0.9), btype="low")
            reach_corr = filtfilt(b_r, a_r, reach_corr, axis=0)
        for k in (
            "trunk", "chest_anchor", "head_tip",
            "right_hip_roll", "left_hip_roll",
            "right_shoulder_roll", "left_shoulder_roll",
            "right_elbow", "left_elbow",
            "right_wrist_tip", "left_wrist_tip",
        ):
            lm_pos[k] += reach_corr
        for kk in ("right_knee", "left_knee"):
            lm_pos[kk] += 0.5 * reach_corr

    # 1) Calm Narrow Standing Return ("闪完就变成站立"): when both feet draw together (<11.4cm) into a calm
    #    stationary pause (>=0.45s, low pelvis & arm velocity, non-squatting), smoothly settle the upper body
    #    into true symmetric upright STAND_POSE centered squarely between the two soles with 0-deg relaxed arms!
    raw_pel_vxy = np.linalg.norm(np.gradient(root_pos[:, :2], 1.0 / max(human.fps, 1.0), axis=0), axis=-1)
    min_calm_len = max(18, int(round(0.42 * human.fps)))
    ramp_calm = max(7, int(round(0.18 * human.fps)))
    calm_stand_w = np.zeros(t_dance, dtype=np.float64)
    for st0, st1 in _get_true_runs(contact[:, 0] & contact[:, 1]):
        if (st1 - st0) < min_calm_len:
            continue
        if float(np.median(sep_anchored[st0:st1])) >= 0.114:
            continue
        if float(np.median(raw_pel_vxy[st0:st1])) > 0.09 or float(np.median(lm_pos["trunk"][st0:st1, 2])) < (robot.home_root_z - 0.014):
            continue
        r_in = min(ramp_calm, (st1 - st0) // 2)
        r_out = min(ramp_calm, (st1 - st0) - r_in)
        n_mid = (st1 - st0) - r_in - r_out
        w_st = np.concatenate([
            _quintic(np.linspace(0.0, 1.0, r_in + 2)[1:-1]) if r_in > 0 else np.empty(0),
            np.ones(max(0, n_mid)),
            _quintic(np.linspace(1.0, 0.0, r_out + 2)[1:-1]) if r_out > 0 else np.empty(0),
        ])
        for k_off, w_t in enumerate(w_st):
            if w_t <= 1e-4:
                continue
            t_i = st0 + k_off
            calm_stand_w[t_i] = max(calm_stand_w[t_i], float(w_t))
            mid_f = 0.5 * (lm_pos["right_foot_sole"][t_i, :2] + lm_pos["left_foot_sole"][t_i, :2])
            yaw_i = float(np.arctan2(torso_rot[t_i, 1, 0], torso_rot[t_i, 0, 0]))
            sp = _make_stand_pose(robot, mid_f, yaw_i)
            q_cur = Rotation.from_matrix(torso_rot[t_i]).as_quat()
            q_cur_wxyz = np.array([q_cur[3], q_cur[0], q_cur[1], q_cur[2]])
            q_bl = _slerp_two(q_cur_wxyz, sp["root_quat"], np.array([w_t]))[0]
            torso_rot[t_i] = Rotation.from_quat([q_bl[1], q_bl[2], q_bl[3], q_bl[0]]).as_matrix()
            for idx_lm, name_lm in enumerate(ROBOT_LANDMARK_LINKS):
                if name_lm in ("right_foot_sole", "left_foot_sole"):
                    continue
                lm_pos[name_lm][t_i] = (1.0 - w_t) * lm_pos[name_lm][t_i] + w_t * sp["lms"][idx_lm]

    # 2) Exact Law-of-Cosines Sagittal Knee Reconstruction: MOZI V1.0's knee axis is sagittal Y (+X forward bend),
    #    calibrated to d_home_hf (14.94cm at q_knee=0, NOT the 15.30cm 3D bracket-offset sum) so straight upright
    #    standing keeps exact 0-deg knees while wide lunges & horse squats drive smooth 35-85 deg knee bend!
    l_thigh = float(np.linalg.norm(home["right_hip_roll"] - home["right_knee"]))
    l_shank = float(np.linalg.norm(home["right_knee"] - home["right_foot_sole"]))
    d_home_hf = float(np.linalg.norm(home["right_hip_roll"] - home["right_foot_sole"]))
    r_leg_scale = d_home_hf / max(l_thigh + l_shank, 1e-6)
    l_th_eff = l_thigh * r_leg_scale
    l_sh_eff = l_shank * r_leg_scale
    for side_j, hip_k, knee_k, foot_k, fq_k in (
        (0, "right_hip_roll", "right_knee", "right_foot_sole", "right"),
        (1, "left_hip_roll", "left_knee", "left_foot_sole", "left"),
    ):
        f_mats = Rotation.from_quat(foot_quats[fq_k][:, [1, 2, 3, 0]]).as_matrix()
        for t in range(t_dance):
            if not contact[t, side_j] or calm_stand_w[t] >= 0.99:
                continue
            p_h = lm_pos[hip_k][t]
            p_f = lm_pos[foot_k][t]
            v_hf = p_f - p_h
            d_hf = float(np.linalg.norm(v_hf))
            if 1e-4 < d_hf < d_home_hf * 0.990:
                u_hf = v_hf / d_hf
                a_len = (l_th_eff * l_th_eff - l_sh_eff * l_sh_eff + d_hf * d_hf) / (2.0 * d_hf)
                h_len = math.sqrt(max(0.0, l_th_eff * l_th_eff - a_len * a_len))
                fwd_ref = 0.65 * f_mats[t, :, 0] + 0.35 * torso_rot[t, :, 0]
                n_fwd = fwd_ref - float(np.dot(fwd_ref, u_hf)) * u_hf
                n_norm = float(np.linalg.norm(n_fwd))
                if n_norm > 1e-5:
                    p_knee_loc = p_h + a_len * u_hf + h_len * (n_fwd / n_norm)
                    blend_k = min(1.0, (d_home_hf * 0.990 - d_hf) / max(d_home_hf * 0.025, 1e-5)) * (1.0 - calm_stand_w[t])
                    lm_pos[knee_k][t] = (1.0 - blend_k) * lm_pos[knee_k][t] + blend_k * p_knee_loc

    target_landmarks = np.stack([lm_pos[name] for name in ROBOT_LANDMARK_LINKS], axis=1)
    target_root_pos = lm_pos["trunk"].copy()
    root_quat = Rotation.from_matrix(torso_rot).as_quat()[:, [3, 0, 1, 2]]
    rf_quat, lf_quat = foot_quats["right"].copy(), foot_quats["left"].copy()
    contact_out = contact.astype(bool).copy()

    if head_mode == "zero":
        target_head_joint = np.zeros(t_dance, dtype=np.float64)
    else:
        if t_dance > 20 and human.fps > 6.0:
            b_h, a_h = butter(4, min(2.0 / (0.5 * human.fps), 0.9), btype="low")
            rel_head_yaw_ccw = filtfilt(b_h, a_h, rel_head_yaw_ccw)
        soft_lo, soft_hi = robot.soft_limits[0]
        eff_head_scale = head_yaw_scale * (1.0 + 0.5 * max(0.0, float(arm_boost) - 1.0))
        target_head_joint = np.clip(-rel_head_yaw_ccw * eff_head_scale, soft_lo + 0.035, soft_hi - 0.035)

    lead_in_frames = lead_out_frames = stand_hold_frames = 0
    cycle_yaw_delta_rad = 0.0
    n_move_pad = max(12, int(round(max(pad_s, 0.3) * human.fps))) if loop_mode != "none" else 0
    n_hold = max(46, int(round(max(stand_hold_s, 0.92) * human.fps))) if loop_mode == "stand" else 0
    n_pad = n_hold + n_move_pad if loop_mode == "stand" else n_move_pad
    src_ids = (
        np.asarray(human.motion_overlay["source_frame_indices"]).copy()
        if (human.motion_overlay is not None and "source_frame_indices" in human.motion_overlay)
        else None
    )

    def _pose_at(i: int) -> dict:
        return {
            "lms": target_landmarks[i].copy(),
            "root_pos": target_root_pos[i].copy(),
            "root_quat": root_quat[i].copy(),
            "rf_quat": rf_quat[i].copy(),
            "lf_quat": lf_quat[i].copy(),
            "head_q": float(target_head_joint[i]),
        }

    # Auto-stitch short clips (e.g. <3s) into continuous multi-cycle grooves (>10s) without returning to stand.
    total_repeats = 1
    pad_extra = (2 * n_pad) if loop_mode == "stand" else (n_pad if loop_mode == "cycle" else 0)
    est_active_s = (t_dance + 2 * n_move_pad - 1) / human.fps
    if min_duration_s > 0.0 and est_active_s < min_duration_s and t_dance >= 16:
        rel_lms = target_landmarks - target_root_pos[:, None, :]
        rel_feet = target_landmarks[:, [_R_SOLE_IDX, _L_SOLE_IDX], :2] - target_root_pos[:, None, :2]
        max_k = max(1, int(0.42 * t_dance))
        seam_costs = [
            float(np.sqrt(np.mean(np.sum((rel_lms[k] - rel_lms[-1]) ** 2, axis=-1))))
            + 0.5 * float(np.linalg.norm(rel_feet[k] - rel_feet[-1]))
            + 0.04 * float(np.sum(contact_out[k] != contact_out[-1]))
            for k in range(max_k)
        ]
        k_loop = int(np.argmin(seam_costs))

        base_lms, base_rp, base_rq = target_landmarks.copy(), target_root_pos.copy(), root_quat.copy()
        base_rfq, base_lfq, base_hq = rf_quat.copy(), lf_quat.copy(), target_head_joint.copy()
        base_c, base_av, base_aq = contact_out.copy(), arm_vis.copy(), target_arm_q.copy()
        base_src = src_ids.copy() if src_ids is not None else None

        mid_k = 0.5 * (base_lms[k_loop, _R_SOLE_IDX, :2] + base_lms[k_loop, _L_SOLE_IDX, :2])
        mid_e = 0.5 * (base_lms[-1, _R_SOLE_IDX, :2] + base_lms[-1, _L_SOLE_IDX, :2])
        yaw_k, yaw_e = _quat_yaw(base_rq[k_loop]), _quat_yaw(base_rq[-1])
        dyaw_seg = math.atan2(math.sin(yaw_e - yaw_k), math.cos(yaw_e - yaw_k))
        traveling = (float(np.linalg.norm(mid_e - mid_k)) > 0.28) or (abs(dyaw_seg) > math.radians(35.0))
        d_ret_r = float(np.linalg.norm(base_lms[k_loop, _R_SOLE_IDX, :2] - base_lms[-1, _R_SOLE_IDX, :2]))
        d_ret_l = float(np.linalg.norm(base_lms[k_loop, _L_SOLE_IDX, :2] - base_lms[-1, _L_SOLE_IDX, :2]))
        d_ret_max = 0.04 if traveling else max(d_ret_r, d_ret_l)
        n_stages_br = 2 if (not traveling and d_ret_max > 0.095) else 1
        n_stage_frames = max(16, int(round((0.46 if d_ret_max > 0.055 else 0.34) * human.fps)))
        n_bridge = n_stages_br * n_stage_frames
        n_step = n_bridge + (t_dance - k_loop)
        extra_reps = max(1, math.ceil((min_duration_s * human.fps + 1 - (t_dance + 2 * n_move_pad)) / max(n_step, 1)))
        total_repeats = 1 + extra_reps

        for _ in range(extra_reps):
            p_tail = _pose_at(-1)
            if traveling:
                tail_mid = 0.5 * (p_tail["lms"][_R_SOLE_IDX, :2] + p_tail["lms"][_L_SOLE_IDX, :2])
                tail_yaw = _quat_yaw(p_tail["root_quat"])
                seg_poses = [
                    _transform_pose_xy_yaw(
                        {"lms": base_lms[i], "root_pos": base_rp[i], "root_quat": base_rq[i], "rf_quat": base_rfq[i], "lf_quat": base_lfq[i], "head_q": base_hq[i]},
                        tail_mid + Rotation.from_euler("z", tail_yaw - yaw_k).as_matrix()[:2, :2] @ (0.5 * (base_lms[i, _R_SOLE_IDX, :2] + base_lms[i, _L_SOLE_IDX, :2]) - mid_k),
                        tail_yaw + (_quat_yaw(base_rq[i]) - yaw_k),
                    )
                    for i in range(k_loop, t_dance)
                ]
                seg_lms = np.stack([sp["lms"] for sp in seg_poses], axis=0)
                seg_rp = np.stack([sp["root_pos"] for sp in seg_poses], axis=0)
                seg_rq = np.stack([sp["root_quat"] for sp in seg_poses], axis=0)
                seg_rfq = np.stack([sp["rf_quat"] for sp in seg_poses], axis=0)
                seg_lfq = np.stack([sp["lf_quat"] for sp in seg_poses], axis=0)
                seg_hq = base_hq[k_loop:]
                p_next0 = seg_poses[0]
            else:
                seg_lms, seg_rp, seg_rq = base_lms[k_loop:], base_rp[k_loop:], base_rq[k_loop:]
                seg_rfq, seg_lfq, seg_hq = base_rfq[k_loop:], base_lfq[k_loop:], base_hq[k_loop:]
                p_next0 = {"lms": seg_lms[0], "root_pos": seg_rp[0], "root_quat": seg_rq[0], "rf_quat": seg_rfq[0], "lf_quat": seg_lfq[0], "head_q": float(seg_hq[0])}

            if n_stages_br == 2:
                mid_ab = 0.25 * (p_tail["lms"][_R_SOLE_IDX, :2] + p_tail["lms"][_L_SOLE_IDX, :2] + p_next0["lms"][_R_SOLE_IDX, :2] + p_next0["lms"][_L_SOLE_IDX, :2])
                yaw_ab = 0.5 * (_quat_yaw(p_tail["root_quat"]) + _quat_yaw(p_next0["root_quat"]))
                p_mid = _make_stand_pose(robot, mid_ab, yaw_ab)
                p_mid["head_q"] = 0.5 * (p_tail["head_q"] + p_next0["head_q"])
                br1 = _build_pose_transition(p_tail, p_mid, n_stage_frames, exclude_first=True, exclude_last=False)
                br2 = _build_pose_transition(p_mid, p_next0, n_stage_frames, exclude_first=True, exclude_last=True)
                br = {k: np.concatenate([br1[k], br2[k]], axis=0) for k in br1}
            else:
                br = _build_pose_transition(p_tail, p_next0, n_bridge, exclude_first=True, exclude_last=True)
            target_landmarks = np.concatenate([target_landmarks, br["lms"], seg_lms], axis=0)
            target_root_pos = np.concatenate([target_root_pos, br["root_pos"], seg_rp], axis=0)
            root_quat = np.concatenate([root_quat, br["root_quat"], seg_rq], axis=0)
            rf_quat = np.concatenate([rf_quat, br["rf_quat"], seg_rfq], axis=0)
            lf_quat = np.concatenate([lf_quat, br["lf_quat"], seg_lfq], axis=0)
            target_head_joint = np.concatenate([target_head_joint, br["head_q"], seg_hq], axis=0)
            contact_out = np.concatenate([contact_out, br["contact"], base_c[k_loop:]], axis=0)
            br_av = np.linspace(arm_vis[-1], base_av[k_loop], n_bridge + 2)[1:-1]
            arm_vis = np.concatenate([arm_vis, br_av, base_av[k_loop:]], axis=0)
            s_br = _quintic(np.linspace(0.0, 1.0, n_bridge + 2)[1:-1])[:, None]
            br_aq = (1.0 - s_br) * target_arm_q[-1:] + s_br * base_aq[k_loop : k_loop + 1]
            target_arm_q = np.concatenate([target_arm_q, br_aq, base_aq[k_loop:]], axis=0)
            if src_ids is not None and base_src is not None:
                br_src = np.rint(np.linspace(float(src_ids[-1]), float(base_src[k_loop]), n_bridge + 2)[1:-1]).astype(src_ids.dtype)
                src_ids = np.concatenate([src_ids, br_src, base_src[k_loop:]], axis=0)

        # Unify planted foot stance anchors (position & yaw) across seam bridges so continuous stance feet stay 100% motionless.
        for side_i, f_idx, q_arr in ((0, _R_SOLE_IDX, rf_quat), (1, _L_SOLE_IDX, lf_quat)):
            target_landmarks[:, f_idx] = _anchor_stances(target_landmarks[:, f_idx], contact_out[:, side_i], fix_z=0.0)
            target_landmarks[:, f_idx, 2] = np.maximum(target_landmarks[:, f_idx, 2], 0.0)
            eul = Rotation.from_quat(q_arr[:, [1, 2, 3, 0]]).as_euler("ZYX")
            eul[:, 0] = np.unwrap(eul[:, 0])
            eul = _anchor_stances(eul, contact_out[:, side_i], flatten_pitch=True)
            q_arr[:] = Rotation.from_euler("ZYX", eul).as_quat()[:, [3, 0, 1, 2]]
        target_landmarks[:, _R_SOLE_IDX], target_landmarks[:, _L_SOLE_IDX] = _deconflict_stance_anchors(
            target_landmarks[:, _R_SOLE_IDX], target_landmarks[:, _L_SOLE_IDX], contact_out, rf_quat, lf_quat
        )
        print(
            f"[retarget] 短视频自动无缝拼接: {total_repeats} 轮连贯循环 "
            f"(衔接点={k_loop / human.fps:.2f}s -> 总时长 {(len(target_landmarks) + pad_extra - 1) / human.fps:.2f}s)"
        )

    if loop_mode == "stand":
        stand_hold_frames = n_hold
        p_first, p_last = _pose_at(0), _pose_at(-1)
        mid0_xy = 0.5 * (p_first["lms"][_R_SOLE_IDX, :2] + p_first["lms"][_L_SOLE_IDX, :2])
        mid1_xy = 0.5 * (p_last["lms"][_R_SOLE_IDX, :2] + p_last["lms"][_L_SOLE_IDX, :2])
        trans_in = _build_pose_transition(_make_stand_pose(robot, mid0_xy, _quat_yaw(p_first["root_quat"])), p_first, n_pad, hold_start=stand_hold_frames, exclude_last=True)
        trans_out = _build_pose_transition(p_last, _make_stand_pose(robot, mid1_xy, _quat_yaw(p_last["root_quat"])), n_pad, hold_end=stand_hold_frames, exclude_first=True)

        target_landmarks = np.concatenate([trans_in["lms"], target_landmarks, trans_out["lms"]], axis=0)
        target_root_pos = np.concatenate([trans_in["root_pos"], target_root_pos, trans_out["root_pos"]], axis=0)
        root_quat = np.concatenate([trans_in["root_quat"], root_quat, trans_out["root_quat"]], axis=0)
        rf_quat = np.concatenate([trans_in["rf_quat"], rf_quat, trans_out["rf_quat"]], axis=0)
        lf_quat = np.concatenate([trans_in["lf_quat"], lf_quat, trans_out["lf_quat"]], axis=0)
        target_head_joint = np.concatenate([trans_in["head_q"], target_head_joint, trans_out["head_q"]], axis=0)
        contact_out = np.concatenate([trans_in["contact"], contact_out, trans_out["contact"]], axis=0)
        arm_vis = np.concatenate([np.ones((n_pad, 4)), arm_vis, np.ones((n_pad, 4))], axis=0)
        stand_arm_q = np.array([robot.stand_q[jn_list.index(k)] for k in ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow", "left_shoulder_pitch", "left_shoulder_roll", "left_elbow")], dtype=np.float64)
        u_in = np.concatenate([np.zeros(stand_hold_frames), np.linspace(0.0, 1.0, max(2, n_pad - stand_hold_frames + 1))[:-1]])
        s_in = _quintic(u_in)[:, None]
        aq_in = (1.0 - s_in) * stand_arm_q[None, :] + s_in * target_arm_q[0:1]
        u_out = np.concatenate([np.linspace(0.0, 1.0, max(2, n_pad - stand_hold_frames + 1))[1:], np.ones(stand_hold_frames)])
        s_out = _quintic(u_out)[:, None]
        aq_out = (1.0 - s_out) * target_arm_q[-1:] + s_out * stand_arm_q[None, :]
        target_arm_q = np.concatenate([aq_in, target_arm_q, aq_out], axis=0)
        if src_ids is not None:
            src_ids = np.concatenate([np.full(n_pad, src_ids[0], dtype=src_ids.dtype), src_ids, np.full(n_pad, src_ids[-1], dtype=src_ids.dtype)])
        lead_in_frames = lead_out_frames = n_pad

        xy_shift = np.array([target_root_pos[0, 0], target_root_pos[0, 1], 0.0])
        target_landmarks -= xy_shift[None, None, :]
        target_root_pos -= xy_shift[None, :]

    elif loop_mode == "cycle":
        p_first, p_last = _pose_at(0), _pose_at(-1)
        mid0_xy = 0.5 * (p_first["lms"][_R_SOLE_IDX, :2] + p_first["lms"][_L_SOLE_IDX, :2])
        mid1_xy = 0.5 * (p_last["lms"][_R_SOLE_IDX, :2] + p_last["lms"][_L_SOLE_IDX, :2])
        yaw0, yaw1 = _quat_yaw(p_first["root_quat"]), _quat_yaw(p_last["root_quat"])
        dyaw_short = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
        if float(np.linalg.norm(mid1_xy - mid0_xy)) <= 0.16 and abs(dyaw_short) <= math.radians(25.0):
            p_close, cycle_yaw_delta_rad = p_first, 0.0
        else:
            p_close, cycle_yaw_delta_rad = _transform_pose_xy_yaw(p_first, mid1_xy, yaw1), dyaw_short

        trans_close = _build_pose_transition(p_last, p_close, n_pad, exclude_first=True)
        target_landmarks = np.concatenate([target_landmarks, trans_close["lms"]], axis=0)
        target_root_pos = np.concatenate([target_root_pos, trans_close["root_pos"]], axis=0)
        root_quat = np.concatenate([root_quat, trans_close["root_quat"]], axis=0)
        rf_quat = np.concatenate([rf_quat, trans_close["rf_quat"]], axis=0)
        lf_quat = np.concatenate([lf_quat, trans_close["lf_quat"]], axis=0)
        target_head_joint = np.concatenate([target_head_joint, trans_close["head_q"]], axis=0)
        contact_out = np.concatenate([contact_out, trans_close["contact"]], axis=0)
        arm_vis = np.concatenate([arm_vis, np.ones((n_pad, 4))], axis=0)
        s_cl = _quintic(np.linspace(0.0, 1.0, n_pad + 1)[1:])[:, None]
        aq_cl = (1.0 - s_cl) * target_arm_q[-1:] + s_cl * target_arm_q[0:1]
        target_arm_q = np.concatenate([target_arm_q, aq_cl], axis=0)
        if src_ids is not None:
            src_ids = np.concatenate([src_ids, np.full(n_pad, src_ids[-1], dtype=src_ids.dtype)])
        lead_out_frames = n_pad

    t_len = int(target_landmarks.shape[0])
    root_quat, rf_quat, lf_quat = _continuous_quat(root_quat), _continuous_quat(rf_quat), _continuous_quat(lf_quat)

    ground_anchors = np.stack(
        [
            np.column_stack([target_landmarks[:, _R_SOLE_IDX, :2], np.zeros(t_len)]),
            np.column_stack([target_landmarks[:, _L_SOLE_IDX, :2], np.zeros(t_len)]),
        ],
        axis=1,
    )
    full_mesh_pts = np.concatenate([target_landmarks, ground_anchors], axis=1)
    laplacians = np.empty((t_len, len(MESH_NODE_NAMES), len(MESH_NODE_NAMES)), dtype=np.float64)
    delta_targets = np.empty_like(full_mesh_pts)
    for t in range(t_len):
        L_t = _build_interaction_mesh_laplacian(full_mesh_pts[t])
        laplacians[t] = L_t
        delta_targets[t] = L_t @ full_mesh_pts[t]

    return RetargetTargets(
        fps=human.fps,
        num_frames=t_len,
        landmark_names=ROBOT_LANDMARK_LINKS,
        target_landmarks=target_landmarks,
        target_root_pos=target_root_pos,
        target_root_quat_wxyz=root_quat,
        target_right_foot_quat_wxyz=rf_quat,
        target_left_foot_quat_wxyz=lf_quat,
        target_head_joint_rad=target_head_joint,
        contact=contact_out.astype(bool),
        ground_anchors=ground_anchors,
        laplacian_matrices=laplacians,
        target_laplacian_coords=delta_targets,
        head_mode=head_mode,
        loop_mode=loop_mode,
        lead_in_frames=lead_in_frames,
        lead_out_frames=lead_out_frames,
        stand_hold_frames=stand_hold_frames,
        cycle_yaw_delta_rad=cycle_yaw_delta_rad,
        arm_conf=arm_vis.astype(np.float32),
        overlay_src_indices=src_ids,
        scale_info={"leg_scale_ratio": round(leg_scale, 4), "repeats": total_repeats, "lead_in_frames": int(lead_in_frames), "lead_out_frames": int(lead_out_frames)},
        target_arm_q=target_arm_q.astype(np.float32),
    )
