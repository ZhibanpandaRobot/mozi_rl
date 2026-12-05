"""Independent MuJoCo real-mesh & inverse-dynamics audit + 0-100 quality scoring."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .interaction_mesh import RetargetTargets
from .robot_model import (
    ROBOT_LANDMARK_LINKS,
    SOLE_X_MAX,
    SOLE_X_MIN,
    SOLE_Y_HALF,
    SOLE_Z,
    VIRTUAL_LANDMARKS,
    MoziV1Model,
)

_AUDIT_MODEL_CACHE: dict[Path, tuple[mujoco.MjModel, mujoco.MjModel]] = {}


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _score_low_good(val: float, ideal: float, zero_at: float, max_pts: float) -> float:
    if val <= ideal:
        return max_pts
    if val >= zero_at:
        return 0.0
    return max_pts * _clamp01((zero_at - val) / (zero_at - ideal))


def _score_high_good(val: float, zero_at: float, ideal: float, max_pts: float) -> float:
    if val >= ideal:
        return max_pts
    if val <= zero_at:
        return 0.0
    return max_pts * _clamp01((val - zero_at) / (ideal - zero_at))


def _get_audit_models(robot: MoziV1Model) -> tuple[mujoco.MjModel, mujoco.MjModel]:
    """Compile and cache real-mesh collision model + contact-free inverse-dynamics model."""
    key = robot.mjcf_path.resolve()
    if key in _AUDIT_MODEL_CACHE:
        return _AUDIT_MODEL_CACHE[key]

    spec = mujoco.MjSpec.from_file(str(key))
    body_map = {b.name: b for b in spec.bodies}
    existing = {(e.bodyname1, e.bodyname2) for e in spec.excludes} | {(e.bodyname2, e.bodyname1) for e in spec.excludes}
    for b in spec.bodies:
        if b.name == "world":
            continue
        p = b.parent
        for _ in range(2):
            if p is None or p.name == "world" or p.name not in body_map:
                break
            if (b.name, p.name) not in existing:
                spec.add_exclude(bodyname1=b.name, bodyname2=p.name)
                existing.update({(b.name, p.name), (p.name, b.name)})
            p = p.parent
    audit_model = spec.compile()

    inv_model = mujoco.MjModel.from_xml_path(str(key))
    inv_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    _AUDIT_MODEL_CACHE[key] = (audit_model, inv_model)
    return audit_model, inv_model


def _hf_power_ratio(x: np.ndarray, dt: float, cutoff_hz: float = 6.0) -> float:
    fft = np.fft.rfft(x - np.mean(x, axis=0, keepdims=True), axis=0)
    freqs = np.fft.rfftfreq(x.shape[0], d=dt)
    pwr = np.sum(np.abs(fft) ** 2, axis=tuple(range(1, fft.ndim)))
    return float(np.sum(pwr[freqs >= cutoff_hz])) / (float(np.sum(pwr[1:])) + 1e-12)


def evaluate_motion_npz(
    npz_path: str | Path,
    robot: MoziV1Model,
    *,
    targets: RetargetTargets | None = None,
    source_meta: dict | None = None,
    self_penetration_tol_m: float = -0.002,
) -> dict:
    """Audit an exported .npz with real MuJoCo meshes & HD1910M BAM inverse dynamics."""
    npz_path = Path(npz_path).resolve()
    with np.load(npz_path, allow_pickle=False) as z:
        fps = float(np.asarray(z["fps"]).reshape(-1)[0])
        q = np.asarray(z["joint_pos"], dtype=np.float64)
        qd = np.asarray(z["joint_vel"], dtype=np.float64)
        root_pos = np.asarray(z["root_pos_w"], dtype=np.float64)
        root_quat = np.asarray(z["root_quat_w"], dtype=np.float64)
        root_lv = np.asarray(z["root_lin_vel_w"], dtype=np.float64)
        root_av = np.asarray(z["root_ang_vel_w"], dtype=np.float64)
        contact = np.asarray(z["contact"], dtype=bool)

    dt, n = 1.0 / fps, q.shape[0]
    joint_names = robot.joint_names

    lo, hi = robot.joint_limits[:, 0], robot.joint_limits[:, 1]
    hard_viol_rad = float(max(0.0, np.max(lo - q), np.max(q - hi)))
    slo, shi = robot.soft_limits[:, 0], robot.soft_limits[:, 1]
    soft_over = np.maximum(0.0, np.maximum(slo - q.min(axis=0), q.max(axis=0) - shi))
    soft_viol_deg = float(np.degrees(np.max(soft_over)))
    soft_viol_joints = {joint_names[i]: round(float(np.degrees(soft_over[i])), 2) for i in range(len(joint_names)) if soft_over[i] > math.radians(0.25)}

    rom_deg = np.degrees(q.max(axis=0) - q.min(axis=0))
    max_joint_rom_deg = float(np.max(rom_deg))
    active_joints_count = int(np.sum(rom_deg >= 8.0))
    arm_ids = [joint_names.index(j) for j in ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow", "left_shoulder_pitch", "left_shoulder_roll", "left_elbow")]
    leg_ids = [i for i, jn in enumerate(joint_names) if ("hip" in jn or "knee" in jn or "ankle" in jn)]
    arm_rom_deg = float(np.mean(rom_deg[arm_ids]))
    head_range_deg = [round(float(np.degrees(q[:, 0].min())), 2), round(float(np.degrees(q[:, 0].max())), 2)]

    # 1. Real-mesh collision, foot clearance, CoM support, foot yaw scrub, and landmark FK audit.
    audit_model, inv_model = _get_audit_models(robot)
    audit_data = mujoco.MjData(audit_model)
    qids = [audit_model.joint(name).qposadr[0] for name in joint_names]
    site_ids = [audit_model.site("right_foot").id, audit_model.site("left_foot").id]
    foot_bids = [audit_model.body("foot").id, audit_model.body("foot_2").id]
    sole_corners_local = np.array([[x, y, SOLE_Z] for x, y in product((SOLE_X_MIN, SOLE_X_MAX), (-SOLE_Y_HALF, SOLE_Y_HALF))], dtype=np.float64)
    foot_r_geoms = [g for g in range(audit_model.ngeom) if audit_model.geom_bodyid[g] == foot_bids[0] and (audit_model.geom_contype[g] or audit_model.geom_conaffinity[g])]
    foot_l_geoms = [g for g in range(audit_model.ngeom) if audit_model.geom_bodyid[g] == foot_bids[1] and (audit_model.geom_contype[g] or audit_model.geom_conaffinity[g])]

    sole_pos = np.empty((n, 2, 3), dtype=np.float64)
    sole_corner_min_z = np.empty((n, 2), dtype=np.float64)
    foot_yaws = np.empty((n, 2), dtype=np.float64)
    coms = np.empty((n, 3), dtype=np.float64)
    actual_landmarks = np.empty((n, len(ROBOT_LANDMARK_LINKS), 3), dtype=np.float64)
    foot_clearances = np.full(n, 0.25, dtype=np.float64)
    coll_mask = np.zeros(n, dtype=bool)
    bal_mask = np.zeros(n, dtype=bool)

    support_margins: list[float] = []
    frame_hulls: list[ConvexHull | None] = [None] * n
    collision_frames = 0
    deepest_penetration = 0.0
    collision_pairs: set[str] = set()
    _fromto = np.zeros(6, dtype=np.float64)

    for t in range(n):
        audit_data.qpos[:] = 0.0
        audit_data.qpos[:3] = root_pos[t]
        audit_data.qpos[3:7] = root_quat[t]
        audit_data.qpos[qids] = q[t]
        mujoco.mj_forward(audit_model, audit_data)

        sole_pos[t] = audit_data.site_xpos[site_ids]
        coms[t] = audit_data.subtree_com[audit_model.body("trunk").id]

        hull_pts = []
        for s_idx, bid in enumerate(foot_bids):
            rmat = audit_data.xmat[bid].reshape(3, 3)
            foot_yaws[t, s_idx] = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
            corners_w = sole_corners_local @ rmat.T + audit_data.xpos[bid]
            sole_corner_min_z[t, s_idx] = float(corners_w[:, 2].min())
            if contact[t, s_idx]:
                hull_pts.append(corners_w[:, :2])

        if hull_pts:
            hull = ConvexHull(np.vstack(hull_pts))
            frame_hulls[t] = hull
            margin = float(-(hull.equations[:, :2] @ coms[t, :2] + hull.equations[:, 2]).max())
            support_margins.append(margin)
            if margin < -0.008:
                bal_mask[t] = True

        frame_pen = False
        for c_idx in range(audit_data.ncon):
            c = audit_data.contact[c_idx]
            if c.dist < self_penetration_tol_m:
                frame_pen = True
                deepest_penetration = min(deepest_penetration, float(c.dist))
                b1 = mujoco.mj_id2name(audit_model, mujoco.mjtObj.mjOBJ_BODY, audit_model.geom_bodyid[c.geom1])
                b2 = mujoco.mj_id2name(audit_model, mujoco.mjtObj.mjOBJ_BODY, audit_model.geom_bodyid[c.geom2])
                collision_pairs.add(f"{b1}<->{b2}")
        if frame_pen:
            collision_frames += 1

        if foot_r_geoms and foot_l_geoms:
            md = 0.25
            for g1 in foot_r_geoms:
                for g2 in foot_l_geoms:
                    _fromto[:] = 0.0
                    d_ff = float(mujoco.mj_geomDistance(audit_model, audit_data, g1, g2, 0.25, _fromto))
                    if d_ff == 0.0 and (ft_gap := float(np.linalg.norm(_fromto[3:] - _fromto[:3]))) > 1e-4:
                        d_ff = ft_gap
                    md = min(md, d_ff)
            foot_clearances[t] = md
        coll_mask[t] = frame_pen or (foot_clearances[t] < 0.008)

        for l_idx, lm_name in enumerate(ROBOT_LANDMARK_LINKS):
            if lm_name in VIRTUAL_LANDMARKS:
                parent_name, local_off = VIRTUAL_LANDMARKS[lm_name]
                bid = audit_model.body(parent_name).id
                actual_landmarks[t, l_idx] = audit_data.xpos[bid] + audit_data.xmat[bid].reshape(3, 3) @ np.asarray(local_off)
            else:
                actual_landmarks[t, l_idx] = audit_data.xpos[audit_model.body(lm_name).id]

    sole_step_vel = np.linalg.norm(np.diff(sole_pos, axis=0), axis=-1) / dt
    foot_yaw_step = np.abs(np.diff(np.unwrap(foot_yaws, axis=0), axis=0))
    foot_yaw_vel = foot_yaw_step / dt
    consec_stance = contact[1:] & contact[:-1]
    stance_speeds = sole_step_vel[consec_stance]
    skating_p98 = float(np.quantile(stance_speeds, 0.98)) if stance_speeds.size else 0.0
    stance_yaw_vels = foot_yaw_vel[consec_stance]
    yaw_scrub_p98 = float(np.quantile(stance_yaw_vels, 0.98)) if stance_yaw_vels.size else 0.0
    yaw_scrub_cum_deg = float(np.degrees(np.sum(foot_yaw_step[consec_stance]))) if consec_stance.any() else 0.0
    min_sole_center_z = float(sole_pos[:, :, 2].min())
    min_sole_corner_z = float(sole_corner_min_z.min())

    skate_mask = np.zeros(n, dtype=bool)
    bad_step = np.any(consec_stance & ((sole_step_vel > 0.032) | (foot_yaw_vel > 0.80)), axis=1)
    skate_mask[1:] |= bad_step
    skate_mask[:-1] |= bad_step

    max_joint_speed = float(np.abs(qd).max())
    max_leg_speed = float(np.abs(qd[:, leg_ids]).max())
    p99_joint_speed = float(np.quantile(np.abs(qd), 0.99))
    max_root_lin_vel = float(np.linalg.norm(root_lv, axis=-1).max())
    max_root_ang_vel = float(np.linalg.norm(root_av, axis=-1).max())

    qdd = np.gradient(qd, dt, axis=0)
    qddd = np.gradient(qdd, dt, axis=0)
    rla = np.gradient(root_lv, dt, axis=0)
    raa = np.gradient(root_av, dt, axis=0)

    body_acc_p99 = float(np.quantile(np.abs(qdd[:, 1:]), 0.99))
    leg_acc_p99 = float(np.quantile(np.abs(qdd[:, leg_ids]), 0.99))
    body_jerk_p95 = float(np.quantile(np.abs(qddd[:, 1:]), 0.95))
    head_acc_p99 = float(np.quantile(np.abs(qdd[:, 0]), 0.99))
    body_qd_hf6 = _hf_power_ratio(qd[:, 1:], dt, 6.0)
    root_lin_acc_p99 = float(np.quantile(np.linalg.norm(rla, axis=-1), 0.99))

    # Single-stance balance audit (>=0.14s, excluding 0.04s edge ramp) catches both sustained kicks and brief rapid steps.
    s_edge = max(1, int(round(0.04 * fps)))
    s_min_len = max(5, int(round(0.14 * fps)))
    sustained_dists: list[np.ndarray] = []
    for side_idx, s_col in enumerate((contact[:, 0] & (~contact[:, 1]), contact[:, 1] & (~contact[:, 0]))):
        i = 0
        while i < n:
            if not s_col[i]:
                i += 1
                continue
            s0 = i
            while i < n and s_col[i]:
                i += 1
            if (i - s0) >= s_min_len and (i - s_edge) > (s0 + s_edge):
                d_seg = np.linalg.norm(coms[s0 + s_edge : i - s_edge, :2] - sole_pos[s0 + s_edge : i - s_edge, side_idx, :2], axis=-1)
                sustained_dists.append(d_seg)
                bal_mask[s0 + s_edge : i - s_edge] |= d_seg > 0.024
    single_com_p90 = float(np.quantile(np.concatenate(sustained_dists), 0.90)) if sustained_dists else 0.0

    com_inside_ratio = float(np.mean([m >= -0.005 for m in support_margins])) if support_margins else 0.0
    min_com_margin = float(min(support_margins)) if support_margins else 0.0
    min_foot_clearance = float(foot_clearances.min()) if foot_clearances.size else 0.0

    # 2. MuJoCo inverse-dynamics + HD1910M BAM M6 actuator ceiling & voltage droop audit.
    inv_data = mujoco.MjData(inv_model)
    inv_qids = [inv_model.joint(name).qposadr[0] for name in joint_names]
    inv_dids = [inv_model.joint(name).dofadr[0] for name in joint_names]
    inv_sids = [inv_model.site("right_foot").id, inv_model.site("left_foot").id]
    total_mg = float(inv_model.body_subtreemass[1]) * 9.81
    jacp_r, jacr_r = np.zeros((3, inv_model.nv)), np.zeros((3, inv_model.nv))
    jacp_l, jacr_l = np.zeros((3, inv_model.nv)), np.zeros((3, inv_model.nv))

    zmp_margins: list[float] = []
    friction_reqs: list[float] = []
    tau_joints = np.zeros((n, len(joint_names)), dtype=np.float64)

    for t in range(n):
        inv_data.qpos[:] = 0.0
        inv_data.qpos[:3] = root_pos[t]
        inv_data.qpos[3:7] = root_quat[t]
        inv_data.qpos[inv_qids] = q[t]
        mujoco.mj_kinematics(inv_model, inv_data)
        r_trunk = inv_data.xmat[1].reshape(3, 3)

        inv_data.qvel[0:3] = root_lv[t]
        inv_data.qvel[3:6] = r_trunk.T @ root_av[t]
        inv_data.qvel[inv_dids] = qd[t]
        mujoco.mj_forward(inv_model, inv_data)

        inv_data.qacc[0:3] = rla[t]
        inv_data.qacc[3:6] = r_trunk.T @ raa[t]
        inv_data.qacc[inv_dids] = qdd[t]
        mujoco.mj_inverse(inv_model, inv_data)

        f_w = inv_data.qfrc_inverse[0:3].copy()
        tau_0_w = r_trunk @ inv_data.qfrc_inverse[3:6] + np.cross(inv_data.xpos[1], f_w)

        c_r, c_l = bool(contact[t, 0]), bool(contact[t, 1])
        if (c_r or c_l) and f_w[2] > 0.25 * total_mg:
            zmp_xy = np.array([-tau_0_w[1] / f_w[2], tau_0_w[0] / f_w[2]], dtype=np.float64)
            friction_reqs.append(float(math.hypot(f_w[0], f_w[1]) / f_w[2]))
            if (hull := frame_hulls[t]) is not None:
                zmp_margins.append(float(-(hull.equations[:, :2] @ zmp_xy + hull.equations[:, 2]).max()))
        else:
            zmp_xy = coms[t, :2]

        p_rf, p_lf = inv_data.site_xpos[inv_sids[0]].copy(), inv_data.site_xpos[inv_sids[1]].copy()
        mujoco.mj_jacSite(inv_model, inv_data, jacp_r, jacr_r, inv_sids[0])
        mujoco.mj_jacSite(inv_model, inv_data, jacp_l, jacr_l, inv_sids[1])
        j_r = np.vstack([jacp_r[:, inv_dids], jacr_r[:, inv_dids]])
        j_l = np.vstack([jacp_l[:, inv_dids], jacr_l[:, inv_dids]])

        if not c_r and not c_l:
            # Airborne flight phase: zero ground reaction wrench on either foot.
            tau_joints[t] = inv_data.qfrc_inverse[inv_dids]
        elif c_r and not c_l:
            tau_joints[t] = inv_data.qfrc_inverse[inv_dids] - j_r.T @ np.concatenate([f_w, tau_0_w - np.cross(p_rf, f_w)])
        elif c_l and not c_r:
            tau_joints[t] = inv_data.qfrc_inverse[inv_dids] - j_l.T @ np.concatenate([f_w, tau_0_w - np.cross(p_lf, f_w)])
        else:
            seg = p_lf[:2] - p_rf[:2]
            alpha = float(np.clip(np.dot(zmp_xy - p_rf[:2], seg) / max(float(np.dot(seg, seg)), 1e-8), 0.0, 1.0))
            f_r, f_l = (1.0 - alpha) * f_w, alpha * f_w
            tau_rem = tau_0_w - np.cross(p_rf, f_r) - np.cross(p_lf, f_l)
            w_r = np.concatenate([f_r, (1.0 - alpha) * tau_rem])
            w_l = np.concatenate([f_l, alpha * tau_rem])
            tau_joints[t] = inv_data.qfrc_inverse[inv_dids] - (j_r.T @ w_r + j_l.T @ w_l)

    _kt, _r_ohm, _load_m, _fric_b = 0.5644993, 2.9664762, 0.3534653, 0.0119507
    tau_motor_max = np.maximum(0.05, (_kt * 7.7 * 0.97 - (_kt**2) * np.abs(qd)) / _r_ohm)
    tau_net_max = np.maximum(0.10, (1.0 - _load_m) * tau_motor_max - _fric_b)
    tau_util = np.abs(tau_joints) / tau_net_max
    est_vin_curve = np.maximum(7.0, 7.7 - 0.12 * np.sum((np.abs(tau_joints) + _fric_b) / (1.0 - _load_m), axis=-1))

    peak_idx = np.unravel_index(int(np.argmax(np.abs(tau_joints))), tau_joints.shape)
    peak_joint_torque_nm = float(np.abs(tau_joints[peak_idx]))
    peak_torque_joint = joint_names[int(peak_idx[1])]
    torque_util_p98 = float(np.quantile(np.max(tau_util, axis=-1), 0.98))
    torque_sat_ratio = float(np.mean(np.max(tau_util, axis=-1) > 1.0))
    est_min_vin_v = float(np.min(est_vin_curve))

    zmp_inside_ratio = float(np.mean([m >= -0.005 for m in zmp_margins])) if zmp_margins else com_inside_ratio
    zmp_margin_p05 = float(np.quantile(zmp_margins, 0.05)) if zmp_margins else min_com_margin
    friction_req_p98 = float(np.quantile(friction_reqs, 0.98)) if friction_reqs else 0.0
    friction_req_max = float(max(friction_reqs)) if friction_reqs else 0.0

    max_single_run = 0
    for s_col in (contact[:, 0] & (~contact[:, 1]), contact[:, 1] & (~contact[:, 0])):
        cur_run = 0
        for s_flag in s_col:
            cur_run = cur_run + 1 if s_flag else 0
            max_single_run = max(max_single_run, cur_run)
    max_single_stance_s = float(max_single_run * dt)

    stand_mask = np.max(np.degrees(np.abs(q - robot.stand_q[None, :])), axis=1) < 3.0
    stand_start_f = int(np.argmax(~stand_mask)) if not np.all(stand_mask) else int(n)
    stand_end_f = int(np.argmax(~stand_mask[::-1])) if not np.all(stand_mask) else int(n)

    seam_max_dq_deg = float(np.max(np.degrees(np.abs(q[-1] - q[0]))))
    seam_max_dqd = float(np.max(np.abs(qd[-1] - qd[0])))
    seam_root_z_mm = float(abs(root_pos[-1, 2] - root_pos[0, 2]) * 1000.0)
    eul0 = Rotation.from_quat([root_quat[0, 1], root_quat[0, 2], root_quat[0, 3], root_quat[0, 0]]).as_euler("ZYX", degrees=True)
    eul1 = Rotation.from_quat([root_quat[-1, 1], root_quat[-1, 2], root_quat[-1, 3], root_quat[-1, 0]]).as_euler("ZYX", degrees=True)
    seam_tilt_deg = float(math.hypot(eul1[1] - eul0[1], eul1[2] - eul0[2]))
    loop_continuity = {
        "loop_mode": targets.loop_mode if targets else "unknown",
        "cyclic_ready": bool(seam_max_dq_deg <= 2.0 and seam_max_dqd <= 0.15 and seam_root_z_mm <= 3.0 and seam_tilt_deg <= 2.0),
        "seam_max_joint_diff_deg": round(seam_max_dq_deg, 3),
        "seam_max_vel_diff_rad_s": round(seam_max_dqd, 4),
        "seam_root_z_diff_mm": round(seam_root_z_mm, 3),
        "seam_root_tilt_diff_deg": round(seam_tilt_deg, 3),
        "stand_hold_start_frames": stand_start_f,
        "stand_hold_end_frames": stand_end_f,
    }

    fidelity: dict = {}
    im_rmse, lm_rmse, foot_rmse = 0.02, 0.03, 0.01
    if targets is not None:
        errs = np.linalg.norm(actual_landmarks - targets.target_landmarks, axis=-1)
        foot_ids = [ROBOT_LANDMARK_LINKS.index("right_foot_sole"), ROBOT_LANDMARK_LINKS.index("left_foot_sole")]
        actual_delta = np.einsum("tij,tjk->tik", targets.laplacian_matrices, np.concatenate([actual_landmarks, targets.ground_anchors], axis=1))
        im_rmse = float(np.sqrt(np.mean(np.linalg.norm(actual_delta - targets.target_laplacian_coords, axis=-1) ** 2)))
        lm_rmse = float(np.sqrt(np.mean(errs**2)))
        foot_rmse = float(np.sqrt(np.mean(errs[:, foot_ids] ** 2)))
        fidelity = {
            "landmark_rmse_m": round(lm_rmse, 5),
            "foot_rmse_m": round(foot_rmse, 5),
            "interaction_mesh_rmse_m": round(im_rmse, 5),
        }

    # 3. Four-dimensional 0-100 scoring (Physics / Fluidity / Stability / Fidelity).
    coll_pen_mm = max(0.0, -deepest_penetration * 1000.0)
    score_physics = round(
        max(0.0, 7.5 - 1.5 * collision_frames - max(0.0, coll_pen_mm - 2.0) * 3.0)
        + _score_high_good(min_sole_center_z, zero_at=-0.010, ideal=-0.002, max_pts=5.0)
        + _score_low_good(max_joint_speed, ideal=3.8, zero_at=5.8, max_pts=3.5)
        + _score_low_good(p99_joint_speed, ideal=2.8, zero_at=4.4, max_pts=1.5)
        + _score_low_good(torque_util_p98, ideal=0.82, zero_at=1.20, max_pts=4.0)
        + _score_low_good(soft_viol_deg, ideal=0.2, zero_at=4.0, max_pts=3.5),
        2,
    )
    score_fluidity = round(
        _score_low_good(body_acc_p99, ideal=36.0, zero_at=100.0, max_pts=7.0)
        + _score_low_good(body_jerk_p95, ideal=420.0, zero_at=1450.0, max_pts=6.0)
        + _score_low_good(body_qd_hf6, ideal=0.015, zero_at=0.085, max_pts=6.0)
        + (3.0 if (targets and targets.head_mode == "zero") else _score_low_good(head_acc_p99, ideal=20.0, zero_at=65.0, max_pts=3.0))
        + _score_low_good(root_lin_acc_p99, ideal=6.0, zero_at=14.0, max_pts=3.0),
        2,
    )
    score_stability = round(
        _score_low_good(skating_p98, ideal=0.015, zero_at=0.060, max_pts=5.5)
        + _score_low_good(yaw_scrub_p98, ideal=0.35, zero_at=1.60, max_pts=3.5)
        + _score_high_good(com_inside_ratio, zero_at=0.45, ideal=0.92, max_pts=3.5)
        + _score_high_good(zmp_inside_ratio, zero_at=0.45, ideal=0.90, max_pts=3.5)
        + _score_low_good(single_com_p90, ideal=0.024, zero_at=0.055, max_pts=2.0)
        + _score_low_good(
            max_single_stance_s,
            ideal=2.60 if single_com_p90 <= 0.028 else 1.15,
            zero_at=4.50 if single_com_p90 <= 0.028 else 2.40,
            max_pts=1.5,
        )
        + _score_high_good(min_com_margin, zero_at=-0.055, ideal=-0.012, max_pts=1.0)
        + _score_high_good(zmp_margin_p05, zero_at=-0.060, ideal=-0.010, max_pts=1.0)
        + _score_low_good(friction_req_p98, ideal=0.35, zero_at=0.78, max_pts=2.0)
        + _score_low_good(max_root_ang_vel, ideal=2.6, zero_at=6.0, max_pts=1.5),
        2,
    )
    score_fidelity = round(
        _score_low_good(im_rmse, ideal=0.016, zero_at=0.048, max_pts=8.0)
        + _score_low_good(lm_rmse, ideal=0.026, zero_at=0.078, max_pts=7.0)
        + _score_low_good(foot_rmse, ideal=0.008, zero_at=0.032, max_pts=5.0)
        + _score_high_good(arm_rom_deg, zero_at=8.0, ideal=28.0, max_pts=3.0)
        + _score_high_good(float(active_joints_count), zero_at=2.0, ideal=8.0, max_pts=2.0),
        2,
    )

    motion_valid_ratio = float(source_meta["valid_frame_ratio"]) if (source_meta and "valid_frame_ratio" in source_meta) else None
    if motion_valid_ratio is not None and motion_valid_ratio < 0.90:
        score_fidelity = round(max(0.0, score_fidelity - _clamp01((0.90 - motion_valid_ratio) / 0.40) * 12.0), 2)

    total_score = round(score_physics + score_fluidity + score_stability + score_fidelity, 1)

    red_lines: list[str] = []
    if hard_viol_rad > 1e-4:
        red_lines.append(f"超出 MJCF 硬件关节限位 ({math.degrees(hard_viol_rad):.2f}°)")
    if collision_frames > 0 and deepest_penetration < -0.003:
        red_lines.append(f"严重实网格自碰撞 ({collision_frames} 帧, 最深 {deepest_penetration * 1000:.1f} mm: {sorted(collision_pairs)})")
    if min_sole_center_z < -0.006:
        red_lines.append(f"严重足底穿地 ({min_sole_center_z * 1000:.1f} mm)")
    if yaw_scrub_p98 > 1.0:
        red_lines.append(f"支撑脚原地搓地旋转超限 (P98={yaw_scrub_p98:.2f} rad/s > 1.0, 累计 {yaw_scrub_cum_deg:.0f}°)")
    if torque_util_p98 > 0.95:
        red_lines.append(f"HD1910M 逆动力学负载超限 (P98={torque_util_p98 * 100:.0f}% > 95%, 峰值 {peak_joint_torque_nm:.2f} Nm @ {peak_torque_joint})")
    if single_com_p90 > 0.035 or max_single_stance_s > 3.80 or (max_single_stance_s > 1.60 and single_com_p90 > 0.028):
        red_lines.append(
            f"单脚支撑倾覆风险过高 (单脚 CoM P90={single_com_p90 * 100:.1f} cm [上限 2.8/3.5cm], 最长连续单脚={max_single_stance_s:.2f}s)"
        )
    if max_joint_speed > 6.5:
        red_lines.append(f"关节速度尖峰超限 ({max_joint_speed:.2f} rad/s > 6.5)")
    if max_root_ang_vel > 12.0:
        red_lines.append(f"根部旋转角速度尖峰过大 ({max_root_ang_vel:.1f} rad/s > 12.0，真机易打滑摔倒)")
    if max_joint_rom_deg < 8.0:
        red_lines.append(f"动作几乎静止 (最大关节活动幅度仅 {max_joint_rom_deg:.1f}°)")
    if motion_valid_ratio is not None and motion_valid_ratio < 0.55:
        red_lines.append(f"源动作人体检测有效率过低 ({motion_valid_ratio * 100:.0f}% < 55%)")

    if red_lines or total_score < 55.0:
        grade, rec_cn, rec_en = "D", "不建议训练 (D级 · 存在明显物理风险或质量不足)", "NO (Grade D - Not Recommended)"
    elif total_score >= 85.0:
        grade, rec_cn, rec_en = "A", "强烈建议训练 (A级 · 高质量，可直接用于 SuperMimic)", "YES (Grade A - Strongly Recommended)"
    elif total_score >= 70.0:
        grade, rec_cn, rec_en = "B", "建议训练 (B级 · 质量良好，可用于 SuperMimic 训练)", "YES (Grade B - Recommended)"
    else:
        grade, rec_cn, rec_en = "C", "谨慎尝试 · 建议调参或重选片段后再训 (C级)", "CAUTION (Grade C - Tune Before Training)"

    suggestions: list[str] = []
    if (targets is None or targets.loop_mode == "stand") and min(stand_start_f, stand_end_f) < 45:
        suggestions.append(
            f"首尾静态站立段偏短 (首 {stand_start_f} 帧 / 尾 {stand_end_f} 帧 < 45 帧)，"
            "不足以覆盖 SuperMimic 0.9s 前瞻窗，真机起手/收尾易发飘，建议用 loop=stand 重新生成。"
        )
    if collision_frames > 0:
        suggestions.append("存在实网格自碰撞，建议降低速度 (--speed 0.75) 或裁剪双臂大幅交叉的片段。")
    if max_joint_speed > 4.0 or leg_acc_p99 > 45.0:
        suggestions.append(f"关节速度/下肢加速度偏高 (下肢 acc P99={leg_acc_p99:.1f} rad/s²)，建议调慢 --speed (如 0.75~0.85)。")
    if body_qd_hf6 > 0.04 or body_jerk_p95 > 800.0:
        suggestions.append("存在一定高频抖动（单目提点常见），建议调慢 --speed 或选用光照/全身入镜更清晰的片段。")
    if skating_p98 > 0.045 or yaw_scrub_p98 > 0.70:
        suggestions.append(f"支撑脚存在轻微滑步或搓转 (平移 {skating_p98:.3f} m/s, 拧转 {yaw_scrub_p98:.2f} rad/s)，建议调慢 --speed。")
    if com_inside_ratio < 0.78 or single_com_p90 > 0.032:
        suggestions.append(f"单脚/倾身重心偏离脚心偏大 (单脚 CoM P90={single_com_p90 * 100:.1f} cm)，真机训练可关注踝关节负载。")
    if zmp_inside_ratio < 0.75:
        suggestions.append(f"动态 ZMP 稳态率偏低 ({zmp_inside_ratio * 100:.1f}%)，惯性甩动易致真机倾覆，建议适当调慢 --speed。")
    if friction_req_p98 > 0.62:
        suggestions.append(f"所需地面摩擦系数偏高 (P98 μ={friction_req_p98:.2f} vs 地板 0.80)，真机存在打滑风险，建议适当降速。")
    if torque_util_p98 > 0.88 or torque_sat_ratio > 0.03:
        suggestions.append(f"HD1910M 舵机负载偏高 (P98={torque_util_p98 * 100:.0f}%, 峰值 {peak_joint_torque_nm:.2f} Nm @ {peak_torque_joint})，建议放缓动作 (--speed 0.75~0.85)。")
    if max_root_ang_vel > 5.0:
        suggestions.append(f"机身旋转角速度偏快 ({max_root_ang_vel:.1f} rad/s)，建议降速 (--speed 0.75~0.85) 降低原地甩转打滑风险。")
    if min_foot_clearance < 0.008:
        suggestions.append(f"双脚最小净距偏紧 ({min_foot_clearance * 1000:.1f} mm)，闭环仿真时请留意双脚内侧磕碰。")
    if soft_viol_joints:
        suggestions.append(f"个别关节接近限位 5° 软边界 {soft_viol_joints}（仍在硬限位内），训练时可留意。")
    if motion_valid_ratio is not None and motion_valid_ratio < 0.85:
        suggestions.append("源动作存在遮挡或人物出画，建议裁掉遮挡区间 (--start / --duration) 或使用全身完整入镜的机位。")
    if not suggestions:
        suggestions.append("各项物理、流畅度与稳定性指标均衡，可直接放入 SuperMimic motion_reference 目录训练。")

    flight_mask = ~(contact[:, 0] | contact[:, 1])
    flight_frames = int(flight_mask.sum())
    jump_count = int(np.sum(flight_mask & np.concatenate([[True], ~flight_mask[:-1]])))
    max_jump_clearance_m = float(np.min(sole_pos[flight_mask, :, 2], axis=1).max()) if flight_frames > 0 else 0.0
    com_acc_w = np.gradient(np.gradient(coms, dt, axis=0), dt, axis=0)
    flight_interior = np.zeros(n, dtype=bool)
    if n >= 3:
        flight_interior[1:-1] = flight_mask[1:-1] & flight_mask[:-2] & flight_mask[2:]
    flight_ballistic_err_m_s2 = (
        float(np.median(np.linalg.norm(com_acc_w[flight_interior] - np.array([0.0, 0.0, -9.81]), axis=-1)))
        if np.any(flight_interior)
        else 0.0
    )
    if flight_frames >= 5 and flight_ballistic_err_m_s2 > 4.5:
        red_lines.append(f"腾空段违背地球重力弹道 (中位加速度误差 {flight_ballistic_err_m_s2:.2f} m/s² > 4.5)")
        if red_lines and grade != "D":
            grade, rec_cn, rec_en = "D", "不建议训练 (D级 · 存在明显物理风险或质量不足)", "NO (Grade D - Not Recommended)"

    bal_mask |= (~flight_mask) & (np.max(tau_util, axis=-1) > 0.90)

    hard_dyn = (
        (np.max(np.abs(qd), axis=-1) > 3.4)
        | (np.max(np.abs(qdd[:, leg_ids]), axis=-1) > 42.0)
        | (np.max(np.abs(qdd[:, 1:]), axis=-1) > 55.0)
        | (np.max(np.abs(qddd[:, 1:]), axis=-1) > 950.0)
        | (np.max(tau_util, axis=-1) > 0.88)
        | (np.linalg.norm(root_av, axis=-1) > 4.5)
        | skate_mask
        | coll_mask
        | bal_mask
    )
    # Do not time-stretch ballistic airborne flight frames unless a collision occurs;
    # slowing down flight lengthens hang time and conflicts with real gravity.
    hard_dyn = np.where(flight_mask, coll_mask, hard_dyn)

    return {
        "npz_path": str(npz_path),
        "score": {
            "total": total_score,
            "grade": grade,
            "train_recommended": grade in ("A", "B"),
            "recommendation_cn": rec_cn,
            "recommendation_en": rec_en,
            "breakdown": {
                "physics_25": score_physics,
                "fluidity_25": score_fluidity,
                "stability_25": score_stability,
                "fidelity_25": score_fidelity,
            },
            "red_lines": red_lines,
            "suggestions": suggestions,
        },
        "summary": {
            "fps": fps,
            "frames": int(n),
            "duration_s": round(float((n - 1) * dt), 3),
            "num_dof": len(joint_names),
            "head_mode": targets.head_mode if targets else "unknown",
            "head_range_deg": head_range_deg,
            "arm_rom_deg": round(arm_rom_deg, 2),
        },
        "metrics": {
            "max_joint_speed_rad_s": round(max_joint_speed, 4),
            "max_leg_speed_rad_s": round(max_leg_speed, 4),
            "p99_joint_speed_rad_s": round(p99_joint_speed, 4),
            "max_root_lin_vel_m_s": round(max_root_lin_vel, 4),
            "max_root_ang_vel_rad_s": round(max_root_ang_vel, 4),
            "min_sole_center_z_m": round(min_sole_center_z, 5),
            "min_sole_corner_z_m": round(min_sole_corner_z, 5),
            "stance_skating_p98_m_s": round(skating_p98, 5),
            "stance_yaw_scrub_p98_rad_s": round(yaw_scrub_p98, 4),
            "stance_yaw_scrub_cum_deg": round(yaw_scrub_cum_deg, 1),
            "single_com_offset_p90_m": round(single_com_p90, 5),
            "self_collision_frames": int(collision_frames),
            "com_inside_support_ratio": round(com_inside_ratio, 4),
            "min_com_support_margin_m": round(min_com_margin, 5),
            "min_foot_clearance_m": round(min_foot_clearance, 5),
            "flight_frames": flight_frames,
            "flight_duration_s": round(float(flight_frames * dt), 3),
            "jump_count": jump_count,
            "max_jump_clearance_m": round(max_jump_clearance_m, 5),
        },
        "fluidity": {
            "leg_acc_p99_rad_s2": round(leg_acc_p99, 2),
            "body_jerk_p95_rad_s3": round(body_jerk_p95, 1),
            "body_qd_hf6hz_ratio": round(body_qd_hf6, 4),
        },
        "dynamics": {
            "zmp_inside_support_ratio": round(zmp_inside_ratio, 4),
            "friction_req_p98": round(friction_req_p98, 4),
            "friction_req_max": round(friction_req_max, 4),
            "peak_joint_torque_nm": round(peak_joint_torque_nm, 4),
            "peak_torque_joint": peak_torque_joint,
            "torque_utilization_p98": round(torque_util_p98, 4),
            "torque_saturation_ratio": round(torque_sat_ratio, 4),
            "est_min_vin_v": round(est_min_vin_v, 3),
            "max_single_stance_s": round(max_single_stance_s, 3),
            "flight_ballistic_err_m_s2": round(flight_ballistic_err_m_s2, 3),
        },
        "fidelity": fidelity,
        "loop_continuity": loop_continuity,
        "_repair_masks": (coll_mask, skate_mask, bal_mask, hard_dyn, fps),
    }


def _dilate_smooth_mask(mask: np.ndarray, radius: int, boost_peak: float) -> np.ndarray:
    n = len(mask)
    if n == 0 or not np.any(mask):
        return np.ones(n, dtype=np.float32)
    r = max(1, int(radius))
    kern = np.hanning(2 * r + 3)[1:-1].astype(np.float64)
    kern /= max(float(kern.max()), 1e-6)
    raw = np.zeros(n, dtype=np.float64)
    for idx in np.flatnonzero(mask):
        lo, hi = max(0, idx - r), min(n, idx + r + 1)
        k_lo = lo - (idx - r)
        raw[lo:hi] = np.maximum(raw[lo:hi], kern[k_lo : k_lo + (hi - lo)])
    return (1.0 + (boost_peak - 1.0) * raw).astype(np.float32)


def build_repair_plan(
    report: dict,
    *,
    lead_in_frames: int = 0,
    lead_out_frames: int = 0,
    first_cycle_frames: int | None = None,
) -> dict[str, np.ndarray | bool | int]:
    """Build Pass-2 frame_boost & Pass-3 local_slowdown directly from audit masks (zero re-audit)."""
    coll_mask, skate_mask, bal_mask, hard_dyn, fps = report["_repair_masks"]
    n = len(coll_mask)
    frame_boost = np.stack(
        [
            _dilate_smooth_mask(coll_mask, radius=4, boost_peak=2.8),
            _dilate_smooth_mask(skate_mask, radius=4, boost_peak=3.2),
            _dilate_smooth_mask(bal_mask, radius=6, boost_peak=2.4),
        ],
        axis=-1,
    )
    lo_d = max(0, int(lead_in_frames))
    hi_d = max(lo_d + 4, n - int(lead_out_frames))
    if first_cycle_frames is not None and first_cycle_frames >= 4:
        hi_d = min(hi_d, lo_d + int(first_cycle_frames))
    tau_p98 = float(report.get("dynamics", {}).get("torque_utilization_p98", 0.0))
    # Cap local auto-repair slowdown to 1.15x..1.40x so peak-load frames enter HD1910M safe zone without global slow-mo.
    warp_peak = min(1.40, max(1.15, 1.20 * (max(tau_p98, 0.88) / 0.88)))
    local_slowdown = _dilate_smooth_mask(
        hard_dyn[lo_d:hi_d], radius=max(6, int(round(0.28 * fps))), boost_peak=warp_peak
    ).astype(np.float64)
    return {
        "frame_boost": frame_boost,
        "local_slowdown": local_slowdown,
        "has_boost_targets": bool(coll_mask.any() or skate_mask.any() or bal_mask.any()),
        "coll_count": int(coll_mask.sum()),
        "skate_count": int(skate_mask.sum()),
        "bal_count": int(bal_mask.sum()),
    }
