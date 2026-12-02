"""Configurable Sim2Real stress-test gate for MOZI V1.0 SuperMimic ONNX policies.

Tests any exported `policy.onnx` under exact real MOZI V1.0 hardware parameters
(EEPROM legs P=12 -> BAM 12.4, arms+head P=5 -> BAM 5.0) and configurable
deployment delay / fault profiles (auto-resolved from ONNX metadata or sibling
`manifest.json`, or explicitly overridden via `--profile` / `--delay-ms`).

Usage:
    python -m rl.tasks.supermimic.eval_sim2real --onnx rl/runs/<run>/policy.onnx
    python -m rl.tasks.supermimic.eval_sim2real --motion_name=langzi_tiqiu --profile lowdelay
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from . import robot
from .stress_scenarios import (DELAY_PROFILES, SCENARIOS, DelayProfile, StressScenario,
                               build_scenarios, resolve_stress_profile)
from .release import (
    MAX_JOINT_MAE_DEG, MAX_MAE_RAD, STRESS_STEPS, evaluated_iteration, file_sha256, write_stress_report,
)

# Command high-frequency chatter gate (catches 5-10 Hz standing/OOD limit-cycle oscillation).
MAX_CMD_HF4_RATIO = 0.04
MAX_CMD_DDQ_P95_RAD = 0.08


def run_scenario(
    onnx_path: Path,
    sc: StressScenario,
    *,
    steps: int,
    seed: int = 42,
    force_kp_legs: float | None = None,
    force_kp_others: float | None = None,
    max_mae_rad: float | None = MAX_MAE_RAD,
    max_worst_joint_mae_deg: float | None = MAX_JOINT_MAE_DEG,
    max_cmd_hf4_ratio: float | None = MAX_CMD_HF4_RATIO,
    max_cmd_ddq_p95_rad: float | None = MAX_CMD_DDQ_P95_RAD,
) -> dict:
    # Reuse tools/sim2sim.py standalone MuJoCo + BAM M6 engine.
    root = robot.ROOT
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import tools.sim2sim as s2s

    rng = np.random.default_rng(seed)
    bundle = s2s.SuperMimicOnnxBundle(onnx_path)
    bundle_kp_l = float(getattr(bundle, "kp_fw_legs", 12.4) or 12.4)
    kp_l = (sc.kp_legs * (bundle_kp_l / 12.4)) if force_kp_legs is None else float(force_kp_legs)
    if force_kp_others is not None:
        kp_o = float(force_kp_others)
    elif sc.kp_others is not None:
        kp_o = float(sc.kp_others)
    else:
        kp_o = float(getattr(bundle, "kp_fw_others", 5.0))

    leg_tokens = ("hip_", "knee", "ankle_")
    kp_tree = None
    if hasattr(bundle, "kp_fw_tree"):
        base_tree = np.asarray(bundle.kp_fw_tree, dtype=np.float64).copy()
        leg_scale = float(sc.kp_legs / 12.4)
        for i, name in enumerate(bundle.tree_joint_names):
            if any(tok in name for tok in leg_tokens):
                base_tree[i] = float(force_kp_legs) if force_kp_legs is not None else (base_tree[i] * leg_scale)
            elif force_kp_others is not None or sc.kp_others is not None:
                base_tree[i] = kp_o
        kp_tree = base_tree

    sim = s2s.MoziSuperMimicSim2Sim(
        bundle,
        robot.XML,
        robot.BAM_JSON,
        delay_ms=sc.delay_ms,
        gyro_frame="auto",
        loop_mode="seamless",
        kp_legs=kp_l,
        kp_others=kp_o,
        kp_tree=kp_tree,
    )

    # Apply scenario physical perturbations.
    sim.bam.vin = sc.vin
    sim.bam.vin_drop_gain = sc.vin_drop_gain
    sim.bam.friction_scale = sc.friction_scale

    if sc.kp_asymmetry:
        kp_arr = np.asarray(sim.bam.kp_fw, dtype=np.float64).copy()
        asym = {
            "right_hip_roll": 1.25,
            "left_hip_roll": 0.90,
            "right_knee": 1.15,
            "left_knee": 0.92,
            "right_ankle_pitch": 1.12,
            "left_ankle_pitch": 0.90,
        }
        for i, name in enumerate(bundle.tree_joint_names):
            if name in asym:
                kp_arr[i] *= asym[name]
        sim.bam.kp_fw = kp_arr

    # Foot friction & contact compliance.
    foot_geom_hits = 0
    for g in range(sim.model.ngeom):
        gname = sim.model.geom(g).name
        if "sole_collision" in gname or "foot_collision" in gname:
            sim.model.geom_friction[g, 0] = sc.foot_friction
            sim.model.geom_friction[g, 1] = sc.foot_torsional_friction
            if sc.foot_solref is not None:
                sim.model.geom_solref[g, 0] = sc.foot_solref[0]
                sim.model.geom_solref[g, 1] = sc.foot_solref[1]
            foot_geom_hits += 1
    assert foot_geom_hits > 0, "No foot collision geoms matched for foot_friction perturbation"

    # Mass, inertia & trunk CoM offset.
    if sc.mass_scale != 1.0:
        sim.model.body_mass[1:] *= sc.mass_scale
        sim.model.body_inertia[1:] *= sc.mass_scale
    if sc.inertia_scale != 1.0:
        sim.model.body_inertia[1:] *= sc.inertia_scale
    if any(x != 0.0 for x in sc.com_offset_m):
        sim.model.body_ipos[sim.trunk_id] += np.asarray(sc.com_offset_m, dtype=np.float64)

    # Mechanical encoder zero bias (reading = real + b, servo executes target - b).
    bias_tree = np.zeros(len(bundle.tree_joint_names), dtype=np.float64)
    for i, name in enumerate(bundle.tree_joint_names):
        if name.endswith(("knee", "ankle_pitch")):
            bias_tree[i] = sc.knee_ankle_slop_rad
        elif name.endswith("ankle_roll"):
            bias_tree[i] = sc.ankle_roll_bias_rad
        elif name == "left_hip_roll":
            bias_tree[i] = sc.hip_roll_bias_rad[0]
        elif name == "right_hip_roll":
            bias_tree[i] = sc.hip_roll_bias_rad[1]
    bias_policy = bias_tree[bundle.policy_in_tree_idx]

    # Reset and optional SETTLE phase (1s hold at frame 0 with last_action=0).
    sim.reset(frame=0)
    if sc.cold_start_settle_s > 0.0:
        sim.data.qvel[:] = 0.0
        q0_tgt = bundle.motion["joint_pos"][0] - bias_tree
        sim.bam.q_target[:] = q0_tgt
        n_settle = int(round(sc.cold_start_settle_s / s2s.DT))
        for _ in range(n_settle):
            sim.bam.update(s2s.DT)
            sim._mujoco.mj_step(sim.model, sim.data)
        sim.delay_queue.clear()
        for _ in range(sim.delay_steps + 1):
            sim.delay_queue.append(q0_tgt.copy())
        sim.last_action[:] = 0.0
        sim.time_step = 0
        sim.loop_yaw_offset = 0.0

    # IMU mount rotation, gyro bias, and servo Present-Speed lag ring buffers.
    dp_rad, dr_rad = np.deg2rad(sc.imu_mount_tilt_deg[0]), np.deg2rad(sc.imu_mount_tilt_deg[1])
    cp, sp = float(np.cos(dp_rad)), float(np.sin(dp_rad))
    cr, sr = float(np.cos(dr_rad)), float(np.sin(dr_rad))
    R_imu_mount = np.array(
        [
            [cp, sp * sr, sp * cr],
            [0.0, cr, -sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    gyro_bias_vec = np.asarray(sc.gyro_bias_rad_s, dtype=np.float64)
    use_encoder_fd = getattr(bundle, "joint_vel_source", "servo") == "encoder_fd"
    eff_jvel_lag = 0 if use_encoder_fd else sc.jvel_lag_steps
    imu_buf: deque[np.ndarray] = deque(maxlen=sc.imu_lag_steps + 1)
    jvel_buf: deque[np.ndarray] = deque(maxlen=eff_jvel_lag + 1)
    prev_q_rel: list[np.ndarray | None] = [None]

    def read_proprio() -> np.ndarray:
        R_trunk = sim.data.xmat[sim.trunk_id].reshape(3, 3)
        proj_grav = R_imu_mount @ (R_trunk.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64))
        ang_vel = (R_imu_mount @ sim.data.qvel[3:6].copy()) * sc.gyro_gain + gyro_bias_vec
        imu_now = np.concatenate([proj_grav, ang_vel])
        if not imu_buf:
            for _ in range(sc.imu_lag_steps + 1):
                imu_buf.append(imu_now.copy())
        else:
            imu_buf.append(imu_now.copy())
        imu_used = imu_buf[0].copy()

        q_rel = (sim.data.qpos[sim.policy_qids] + bias_policy) - bundle.default_q_action
        if use_encoder_fd:
            if prev_q_rel[0] is None:
                dq_raw = sim.data.qvel[sim.policy_dids].copy()
            else:
                dq_raw = (q_rel - prev_q_rel[0]) / bundle.policy_dt
            prev_q_rel[0] = q_rel.copy()
            dq_now = dq_raw * sc.jvel_scale
        else:
            dq_now = sim.data.qvel[sim.policy_dids].copy() * sc.jvel_scale
        if not jvel_buf:
            for _ in range(eff_jvel_lag + 1):
                jvel_buf.append(dq_now.copy())
        else:
            jvel_buf.append(dq_now.copy())
        dq = jvel_buf[0].copy()
        if sc.sensor_noise:
            imu_used[:3] += rng.uniform(-0.06, 0.06, size=3)
            imu_used[3:6] += rng.uniform(-0.25, 0.25, size=3)
            q_rel += rng.uniform(-0.012, 0.012, size=len(q_rel))
            dq += rng.uniform(-0.60, 0.60, size=len(dq))
        return np.concatenate([imu_used, q_rel, dq, sim.last_action]).astype(np.float32)

    s0 = read_proprio()
    sim.proprio_hist.clear()
    for _ in range(bundle.history_length):
        sim.proprio_hist.append(s0.copy())

    yaw_drift_rad = np.deg2rad(sc.yaw_drift_deg)
    applied_q_tree = sim.delay_queue[-1].copy()
    prev_dropped = False

    maes: list[float] = []
    joint_err_sum = np.zeros(len(bundle.tree_joint_names), dtype=np.float64)
    heights: list[float] = []
    cmd_hist: list[np.ndarray] = []
    rf_bid = sim._mujoco.mj_name2id(sim.model, sim._mujoco.mjtObj.mjOBJ_BODY, "foot")
    lf_bid = sim._mujoco.mj_name2id(sim.model, sim._mujoco.mjtObj.mjOBJ_BODY, "foot_2")
    rf_zs: list[float] = []
    lf_zs: list[float] = []
    first_fall: int | None = None
    falls = 0
    loops = 0
    T = bundle.num_frames

    for step_idx in range(steps):
        if step_idx in sc.push_steps:
            ang = rng.uniform(0.0, 2.0 * np.pi)
            sim.data.qvel[0] += sc.push_vel_xy * np.cos(ang)
            sim.data.qvel[1] += sc.push_vel_xy * np.sin(ang)

        # Build obs with optional open-loop yaw drift on ref_anchor_ori_b.
        frames = np.stack(list(sim.proprio_hist), axis=0)
        term_chunks = []
        off = 0
        for w in bundle.term_widths:
            term_chunks.append(frames[:, off : off + w].reshape(-1))
            off += w
        hist_flat = np.concatenate(term_chunks, axis=0)

        offsets = np.arange(s2s.NUM_GOAL_FRAMES, dtype=np.int64) * s2s.GOAL_FRAME_STRIDE
        raw_idx = sim.time_step + offsets
        idx = raw_idx % T
        n_wraps = raw_idx // T
        yaw_shifts = sim.loop_yaw_offset + n_wraps * sim.clip_yaw_delta

        ref_pos_arr = getattr(bundle, "ref_joint_pos_A", getattr(bundle, "ref_joint_pos_action", None))
        ref_vel_arr = getattr(bundle, "ref_joint_vel_A", getattr(bundle, "ref_joint_vel_action", None))
        qj = ref_pos_arr[idx]
        vj = ref_vel_arr[idx]
        cmd_flat = np.concatenate([qj, vj], axis=-1).reshape(-1)

        R_trunk = sim.data.xmat[sim.trunk_id].reshape(3, 3)
        # Reconstruct R_obs from observed IMU gravity + yaw (matching board PolicyPlayer.prepare() 1:1).
        g_obs = frames[-1, :3].astype(np.float64)
        g_norm = float(np.linalg.norm(g_obs))
        if g_norm > 1e-6:
            gx, gy, gz = g_obs / g_norm
            roll_o = float(np.arctan2(-gy, -gz))
            pitch_o = float(np.arctan2(gx, np.hypot(gy, gz)))
            yaw_o = float(np.arctan2(R_trunk[1, 0], R_trunk[0, 0])) + yaw_drift_rad
            cy, sy = float(np.cos(yaw_o)), float(np.sin(yaw_o))
            cp_o, sp_o = float(np.cos(pitch_o)), float(np.sin(pitch_o))
            cr_o, sr_o = float(np.cos(roll_o)), float(np.sin(roll_o))
            R_obs = np.array(
                [
                    [cy * cp_o, cy * sp_o * sr_o - sy * cr_o, cy * sp_o * cr_o + sy * sr_o],
                    [sy * cp_o, sy * sp_o * sr_o + cy * cr_o, sy * sp_o * cr_o - cy * sr_o],
                    [-sp_o, cp_o * sr_o, cp_o * cr_o],
                ],
                dtype=np.float64,
            )
        elif yaw_drift_rad != 0.0:
            c, s = np.cos(yaw_drift_rad), np.sin(yaw_drift_rad)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            R_obs = Rz @ R_trunk
        else:
            R_obs = R_trunk
        ori_flat = s2s.relative_ori_rot6d(
            R_obs,
            bundle.ref_anchor_quat_w[idx],
            yaw_shifts=yaw_shifts,
            yaw_align=getattr(bundle, "anchor_ori_yaw_align", "none"),
        )
        obs = np.concatenate([hist_flat, cmd_flat, ori_flat], axis=0).astype(np.float32)

        raw_action = (bundle.act(obs, sim.time_step) if hasattr(bundle, "act") else bundle.infer(obs, sim.time_step))
        if sim.action_clip is not None:
            action = np.clip(raw_action, -sim.action_clip, sim.action_clip)
        else:
            action = raw_action

        q_action = np.clip(
            bundle.default_q_action + bundle.action_scale * action,
            bundle.action_lo,
            bundle.action_hi,
        )
        q_tree = bundle.motion["joint_pos"][sim.time_step].copy()
        q_tree[bundle.policy_in_tree_idx] = q_action
        # Mechanical zero-offset: servo executes target - bias.
        q_tree_cmd = q_tree - bias_tree

        # Bursty MCU late-drop simulation (slightly correlated consecutive drops like UNO Q).
        eff_p = min(0.55, sc.drop_prob * 1.8) if prev_dropped else sc.drop_prob
        dropped = bool(sc.drop_prob > 0.0 and rng.random() < eff_p)
        prev_dropped = dropped
        if not dropped:
            applied_q_tree = q_tree_cmd

        for _ in range(s2s.DECIMATION):
            sim.delay_queue.append(applied_q_tree.copy())
            sim.bam.q_target[:] = sim.delay_queue[0]
            sim.bam.update(s2s.DT)
            sim._mujoco.mj_step(sim.model, sim.data)

        # Frozen runtime player.commit updates last_action regardless of MCU drop.
        sim.last_action[:] = action
        cmd_hist.append(q_action.copy())
        if rf_bid >= 0 and lf_bid >= 0:
            rf_zs.append(float(sim.data.xpos[rf_bid, 2]))
            lf_zs.append(float(sim.data.xpos[lf_bid, 2]))

        cur_frame = sim.time_step
        q_cur = sim.data.qpos[sim.tree_qids]
        q_ref = bundle.motion["joint_pos"][cur_frame]
        abs_err = np.abs(q_cur - q_ref)
        joint_err_sum += abs_err
        maes.append(float(np.mean(abs_err)))

        root_z = float(sim.data.xpos[sim.trunk_id, 2])
        heights.append(root_z)
        grav_z = float((sim.data.xmat[sim.trunk_id].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]))[2])
        fallen = (root_z < 0.12) or (grav_z > -0.50)
        if fallen:
            falls += 1
            if first_fall is None:
                first_fall = step_idx

        inc = 2 if (sc.frame_skip_prob > 0.0 and rng.random() < sc.frame_skip_prob) else 1
        nxt = sim.time_step + inc
        if nxt >= T:
            loops += 1
            sim.loop_yaw_offset = s2s.wrap_to_pi(sim.loop_yaw_offset + sim.clip_yaw_delta)
            sim.time_step = nxt % T
        else:
            sim.time_step = nxt

        sim.proprio_hist.append(read_proprio())

    per_joint_mae_rad = joint_err_sum / max(1, steps)
    worst_idx = int(np.argmax(per_joint_mae_rad))
    worst_joint = str(bundle.tree_joint_names[worst_idx])
    worst_joint_mae_deg = float(np.rad2deg(per_joint_mae_rad[worst_idx]))
    mean_mae_rad = float(np.mean(maes))

    # Command high-frequency chatter metrics (FFT power > 4 Hz and 2nd-order step whip p95).
    cmd_hf4_ratio = 0.0
    cmd_ddq_p95_rad = 0.0
    if len(cmd_hist) >= 16:
        cmd_arr = np.asarray(cmd_hist, dtype=np.float64)
        ddq_cmd = np.diff(cmd_arr, n=2, axis=0)
        cmd_ddq_p95_rad = float(np.percentile(np.abs(ddq_cmd), 95))
        freqs = np.fft.rfftfreq(len(cmd_arr), d=float(bundle.policy_dt))
        psd = np.abs(np.fft.rfft(cmd_arr - cmd_arr.mean(axis=0, keepdims=True), axis=0)) ** 2
        total_p = float(psd[freqs > 0.2].sum())
        if total_p > 1e-9:
            cmd_hf4_ratio = float(psd[freqs > 4.0].sum() / total_p)

    # Foot-lift fidelity telemetry (peak clearance above stance floor in cm for R/L feet).
    foot_max_h_cm = [
        round((max(rf_zs) - min(rf_zs)) * 100.0, 2) if rf_zs else 0.0,
        round((max(lf_zs) - min(lf_zs)) * 100.0, 2) if lf_zs else 0.0,
    ]
    ref_foot_max_h_cm = [0.0, 0.0]
    if "body_pos_w" in bundle.motion and bundle.motion["body_pos_w"].shape[1] > max(robot.FOOT_BODY_INDICES):
        ir, il = robot.FOOT_BODY_INDICES
        rz_ref = bundle.motion["body_pos_w"][:, ir, 2]
        lz_ref = bundle.motion["body_pos_w"][:, il, 2]
        ref_foot_max_h_cm = [
            round(float(np.max(rz_ref) - np.min(rz_ref)) * 100.0, 2),
            round(float(np.max(lz_ref) - np.min(lz_ref)) * 100.0, 2),
        ]

    # Tracking-collapse & high-frequency chatter gate: catch limb-freeze cheats and 5-10 Hz shaking.
    is_nominal = sc.name.startswith("S1")
    tol_mult = 1.0 if is_nominal else 1.25
    collapse_reasons: list[str] = []
    if max_mae_rad is not None and max_mae_rad > 0.0 and mean_mae_rad > max_mae_rad * tol_mult:
        collapse_reasons.append(f"MAE {mean_mae_rad:.3f}>{max_mae_rad * tol_mult:.3f}rad")
    if (
        max_worst_joint_mae_deg is not None
        and max_worst_joint_mae_deg > 0.0
        and worst_joint_mae_deg > max_worst_joint_mae_deg * tol_mult
    ):
        collapse_reasons.append(
            f"{worst_joint} {worst_joint_mae_deg:.1f}>{max_worst_joint_mae_deg * tol_mult:.1f}deg"
        )
    if falls == 0 and max_cmd_hf4_ratio is not None and max_cmd_hf4_ratio > 0.0 and cmd_hf4_ratio > max_cmd_hf4_ratio * tol_mult:
        collapse_reasons.append(f"HF4 {cmd_hf4_ratio * 100:.1f}%>{max_cmd_hf4_ratio * tol_mult * 100:.1f}%")
    if falls == 0 and max_cmd_ddq_p95_rad is not None and max_cmd_ddq_p95_rad > 0.0 and cmd_ddq_p95_rad > max_cmd_ddq_p95_rad * tol_mult:
        collapse_reasons.append(f"ddq95 {cmd_ddq_p95_rad:.3f}>{max_cmd_ddq_p95_rad * tol_mult:.3f}rad")
    tracking_collapsed = bool(collapse_reasons)

    return {
        "scenario": sc.name,
        "desc": sc.desc,
        "delay_ms": sc.delay_ms,
        "steps": steps,
        "loops": loops,
        "first_fall": first_fall,
        "falls": falls,
        "passed": (falls == 0) and (not tracking_collapsed),
        "tracking_collapsed": tracking_collapsed,
        "collapse_reason": "; ".join(collapse_reasons) if collapse_reasons else None,
        "joint_mae_rad": mean_mae_rad,
        "worst_joint": worst_joint,
        "worst_joint_mae_deg": worst_joint_mae_deg,
        "cmd_hf4_ratio": round(cmd_hf4_ratio, 5),
        "cmd_ddq_p95_rad": round(cmd_ddq_p95_rad, 5),
        "foot_max_h_cm": foot_max_h_cm,
        "ref_foot_max_h_cm": ref_foot_max_h_cm,
        "mean_z_m": float(np.mean(heights)),
    }


def run_stress_gate(
    onnx_path: Path,
    *,
    steps: int = STRESS_STEPS,
    seed: int = 42,
    kp_legs: float | None = None,
    kp_others: float | None = None,
    profile: str = "auto",
    delay_ms: float | None = None,
    min_delay_ms: float | None = None,
    max_delay_ms: float | None = None,
    max_mae_rad: float | None = MAX_MAE_RAD,
    max_worst_joint_mae_deg: float | None = MAX_JOINT_MAE_DEG,
    json_out: Path | None = None,
) -> tuple[list[dict], int]:
    """Run all Sim2Real stress scenarios for the resolved delay profile and print a summary table."""
    onnx_path = Path(onnx_path).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="mozi-stress-") as temp_dir:
        snapshot = Path(temp_dir) / onnx_path.name
        shutil.copyfile(onnx_path, snapshot)
        for name in ("manifest.json", "motor.json", "policy.json"):
            source = onnx_path.parent / name
            if source.is_file():
                shutil.copyfile(source, snapshot.parent / name)
        digest = file_sha256(snapshot)
        iteration = evaluated_iteration(onnx_path, digest)
        resolved = resolve_stress_profile(
            snapshot,
            profile=profile,
            delay_ms=delay_ms,
            min_delay_ms=min_delay_ms,
            max_delay_ms=max_delay_ms,
        )
        scenarios = build_scenarios(resolved)
        print("=" * 112)
        print(f"[Sim2Real Stress Gate] ONNX: {onnx_path}")
        print(
            f"  Profile: {resolved.name} "
            f"(delay min={resolved.min_delay_ms:g}ms, nom={resolved.nominal_delay_ms:g}ms, "
            f"typ={resolved.typical_delay_ms:g}ms, tail={resolved.max_delay_ms:g}ms, "
            f"drop={resolved.jitter_drop_prob:.0%}, skip={resolved.jitter_skip_prob:.0%}, "
            f"imu_lag={resolved.imu_lag_steps})"
        )
        print(
            f"  Real Hardware Test Gains: legs={kp_legs or 12.4}, arms+head={kp_others or 'auto(meta)'} | steps={steps} | "
            f"gates: MAE<={max_mae_rad}rad, worst<={max_worst_joint_mae_deg}deg, HF4<={MAX_CMD_HF4_RATIO*100:.0f}%, ddq95<={MAX_CMD_DDQ_P95_RAD}rad"
        )
        print("=" * 112)
        results = []
        for sc in scenarios:
            r = run_scenario(
                snapshot,
                sc,
                steps=steps,
                seed=seed,
                force_kp_legs=kp_legs,
                force_kp_others=kp_others,
                max_mae_rad=max_mae_rad,
                max_worst_joint_mae_deg=max_worst_joint_mae_deg,
            )
            results.append(r)
            if r["passed"]:
                status = "PASS"
            elif r["falls"] > 0:
                status = "FAIL"
            else:
                status = "COLLAPSE"
            ff = "None" if r["first_fall"] is None else str(r["first_fall"])
            sc_name = r["scenario"]
            n_falls = r["falls"]
            n_loops = r["loops"]
            mae = r["joint_mae_rad"]
            wj = r["worst_joint"]
            wdeg = r["worst_joint_mae_deg"]
            hf4 = r["cmd_hf4_ratio"] * 100.0
            fl = r["foot_max_h_cm"]
            mz = r["mean_z_m"]
            print(
                f"  [{status:8s}] {sc_name:26s} | falls={n_falls:4d} (first={ff:>4s}) | "
                f"MAE={mae:.4f} | worst={wj}({wdeg:4.1f}deg) | HF4={hf4:4.1f}% | lift={fl[0]:.1f}/{fl[1]:.1f}cm | z={mz:.3f}m"
            )
    passed = sum(1 for r in results if r["passed"])
    print("-" * 112)
    print(f"Summary: {passed}/{len(results)} scenarios passed (0 falls & no tracking collapse).")
    if json_out is not None:
        json_out = Path(json_out).expanduser().resolve()
        if file_sha256(onnx_path) != digest:
            raise ValueError("ONNX 在压测期间发生变化，请对新版本重新运行 --stress")
        write_stress_report(
            json_out, results, onnx_sha256=digest, iteration=iteration,
            scenarios=[sc.name for sc in scenarios], steps=steps,
            max_mae_rad=max_mae_rad, max_worst_joint_mae_deg=max_worst_joint_mae_deg,
        )
        print(f"[Sim2Real Stress Gate] Report saved -> {json_out}")
    return results, (0 if passed == len(results) else 1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MOZI V1.0 Configurable Sim2Real Stress Gate")
    p.add_argument(
        "--motion_name",
        "--motion-name",
        "-n",
        dest="motion_name",
        type=str,
        default=None,
        help="rl/runs/<motion_name>/ 下的动作名（默认选最新时间戳）",
    )
    p.add_argument("--run", dest="run_id", type=str, default=None, help="可选：指定时间戳子目录")
    p.add_argument("--onnx", type=Path, default=None, help="可选：直接指定 policy.onnx 路径")
    p.add_argument("--steps", type=int, default=STRESS_STEPS, help="Steps per scenario (default: 1050 ~= 2 loops)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kp-legs", type=float, default=None, help="Override test legs Kp (default: 12.4 real P12)")
    p.add_argument("--kp-others", type=float, default=None, help="Override test arms+head Kp (default: 5.0 real P5)")
    p.add_argument(
        "--profile",
        choices=("auto", *sorted(DELAY_PROFILES)),
        default="auto",
        help="Delay/fault stress profile: auto (follow model metadata/manifest) | lowdelay | highdelay",
    )
    p.add_argument("--delay-ms", type=float, default=None, help="Override nominal/fixed test delay (ms)")
    p.add_argument("--min-delay-ms", type=float, default=None, help="Override fast lower-bound delay (ms)")
    p.add_argument("--max-delay-ms", type=float, default=None, help="Override tail upper-bound delay (ms)")
    p.add_argument("--max-mae-rad", type=float, default=MAX_MAE_RAD, help="Nominal MAE tracking-collapse gate (<=0 disables)")
    p.add_argument("--max-worst-joint-deg", type=float, default=MAX_JOINT_MAE_DEG, help="Nominal worst-joint MAE gate in deg (<=0 disables)")
    p.add_argument("--json-out", type=Path, default=None, help="报告输出路径（省略时默认写入同 run 目录）")
    p.add_argument("--no-save-report", action="store_true", help="不写入 sim2real_stress_report.json")
    args = p.parse_args(argv)

    root = robot.ROOT
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools._run_picker import resolve_policy_onnx

    onnx_path = resolve_policy_onnx(onnx=args.onnx, motion_name=args.motion_name, run_id=args.run_id)
    json_out = None if args.no_save_report else (args.json_out or (onnx_path.parent / "sim2real_stress_report.json"))
    _, rc = run_stress_gate(
        onnx_path,
        steps=args.steps,
        seed=args.seed,
        kp_legs=args.kp_legs,
        kp_others=args.kp_others,
        profile=args.profile,
        delay_ms=args.delay_ms,
        min_delay_ms=args.min_delay_ms,
        max_delay_ms=args.max_delay_ms,
        max_mae_rad=None if args.max_mae_rad <= 0 else args.max_mae_rad,
        max_worst_joint_mae_deg=None if args.max_worst_joint_deg <= 0 else args.max_worst_joint_deg,
        json_out=json_out,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
