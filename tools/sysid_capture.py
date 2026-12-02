#!/usr/bin/env python3
"""Offline real-capture Sim2Real SysID tool for MOZI V1.0.

Reconstructs lossless 50 Hz trajectories from a board `capture_*.jsonl` recording
(using SuperMimic's stacked proprio history) and replays the exact recorded motor
commands open-loop through MuJoCo + BAM M6 with a ground plane. Reports:
1. Joint velocity sensor (`0x3A` Present Speed) vs 20 ms encoder finite difference.
2. Open-loop joint/gravity/gyro residuals across latency, Kp, CoM, and floor solref sweeps.
3. Per-joint systematic real-vs-sim bias (revealing static hip_roll/ankle slop & IMU tilt).

Usage:
    python tools/sysid_capture.py /path/to/capture.jsonl [--gen 9] [--steps 100]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.tasks.supermimic import robot
import tools.sim2sim as s2s


def _reconstruct_50hz(
    capture_path: Path, target_gen: int | None = None
) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct lossless 50 Hz `(G, W, Q, V, tgt_A)` from committed SuperMimic policy records."""
    meta = None
    pols_by_gen: dict[int, list[dict]] = {}
    with capture_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r.get("type")
            if t == "metadata":
                meta = r
            elif t == "policy" and r.get("committed"):
                pols_by_gen.setdefault(int(r["motion_generation"]), []).append(r)
    if not pols_by_gen:
        raise RuntimeError(f"No committed policy records found in {capture_path}")

    if target_gen is None:
        target_gen = max(pols_by_gen, key=lambda g: len(pols_by_gen[g]))
    pols = pols_by_gen[target_gen]
    policy_name = str(pols[0].get("policy", "unknown"))

    # Infer proprio history length H from obs width: H * 63 + 440 == obs_dim.
    obs_dim = len(pols[0]["observation"])
    rem = obs_dim - 440
    if rem <= 0 or rem % 63 != 0:
        raise RuntimeError(f"Unsupported SuperMimic observation width {obs_dim} (expected H*63 + 440)")
    H = rem // 63
    j_n = len(robot.JOINTS)
    off_g = 0
    off_w = off_g + H * 3
    off_q = off_w + H * 3
    off_v = off_q + H * j_n
    off_la = off_v + H * j_n

    frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for r in pols:
        s = int(r["playback_step"])
        o = np.asarray(r["observation"], dtype=np.float64)
        g_h = o[off_g:off_w].reshape(H, 3)
        w_h = o[off_w:off_q].reshape(H, 3)
        q_h = o[off_q:off_v].reshape(H, j_n)
        v_h = o[off_v:off_la].reshape(H, j_n)
        la_h = o[off_la : off_la + H * j_n].reshape(H, j_n)
        for k in range(H):
            idx = s - (H - 1 - k)
            if idx >= 0 and idx not in frames:
                frames[idx] = (g_h[k], w_h[k], q_h[k], v_h[k], la_h[k])

    t_max = max(frames) + 1
    contiguous = next((i for i in range(t_max) if i not in frames), t_max)
    if contiguous < 10:
        raise RuntimeError(f"Too few contiguous reconstructed frames ({contiguous}) for gen={target_gen}")

    G = np.array([frames[i][0] for i in range(contiguous)], dtype=np.float64)
    W = np.array([frames[i][1] for i in range(contiguous)], dtype=np.float64)
    Q = np.array([frames[i][2] for i in range(contiguous)], dtype=np.float64)
    V = np.array([frames[i][3] for i in range(contiguous)], dtype=np.float64)
    LA = np.array([frames[i][4] for i in range(contiguous)], dtype=np.float64)

    scales = np.array([robot.ACTION_SCALE[j] for j in robot.JOINTS], dtype=np.float64)
    hard = robot.policy_hard_limits()
    lo = np.array([hard[j][0] for j in robot.JOINTS], dtype=np.float64)
    hi = np.array([hard[j][1] for j in robot.JOINTS], dtype=np.float64)
    tgt_A = np.clip(LA[1:] * scales[None, :], lo[None, :], hi[None, :])
    return target_gen, policy_name, G[:-1], W[:-1], Q[:-1], V[:-1], tgt_A


def _open_loop_replay(
    Q: np.ndarray,
    tgt_A: np.ndarray,
    *,
    delay_ms: float = 24.0,
    vin: float = 8.0,
    kp_legs: float = 12.4,
    kp_others: float = 5.0,
    com_x_m: float = 0.0,
    solref: tuple[float, float] = robot.CONTACT_SOLREF,
    friction_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import mujoco

    bam_params = json.loads(robot.BAM_JSON.read_text())
    model, data = s2s.build_mozi_model(robot.XML, bam_params, robot.TREE_JOINTS)
    trunk_id = model.body(robot.ROOT_BODY).id
    model.body_ipos[trunk_id, 0] += com_x_m
    for g in range(model.ngeom):
        if "sole_collision" in model.geom(g).name:
            model.geom_solref[g, 0] = solref[0]
            model.geom_solref[g, 1] = solref[1]

    kp_vec = np.array(robot.kp_fw_per_tree_joint(kp_legs, kp_others), dtype=np.float64)
    bam = s2s.BamM6Sts3215Controller(
        bam_params,
        list(robot.TREE_JOINTS),
        model,
        data,
        kp_fw=kp_vec,
        vin=vin,
        friction_scale=friction_scale,
    )

    a2c = list(robot.TREE_IN_POLICY_IDX)
    c2a = list(robot.POLICY_IN_TREE_IDX)
    mujoco.mj_resetData(model, data)
    data.qpos[2] = robot.home_height()
    data.qpos[7:] = Q[0, a2c]
    mujoco.mj_forward(model, data)
    z_sole = min(
        float(data.site_xpos[model.site("right_foot").id, 2]),
        float(data.site_xpos[model.site("left_foot").id, 2]),
    )
    data.qpos[2] -= z_sole - 0.0005
    mujoco.mj_forward(model, data)
    bam.reset(data.qpos[7:])

    delay_sub = max(0, int(round(delay_ms / (s2s.DT * 1000.0))))
    q_buf = [Q[0, a2c].copy() for _ in range(delay_sub + 1)]

    n = len(tgt_A)
    gs = np.zeros((n, 3), dtype=np.float64)
    ws = np.zeros((n, 3), dtype=np.float64)
    qs = np.zeros((n, len(robot.JOINTS)), dtype=np.float64)
    for t in range(n):
        qs[t] = data.qpos[7:][c2a]
        R = data.xmat[trunk_id].reshape(3, 3)
        gs[t] = R.T @ np.array([0.0, 0.0, -1.0])
        ws[t] = data.qvel[3:6]
        tgt_c = tgt_A[t, a2c]
        for _ in range(s2s.DECIMATION):
            q_buf.append(tgt_c.copy())
            bam.q_target[:] = q_buf.pop(0)
            bam.update(s2s.DT)
            mujoco.mj_step(model, data)
    return gs, ws, qs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline real-capture Sim2Real SysID for MOZI V1.0")
    p.add_argument("capture", type=Path, help="Path to capture_*.jsonl from UNO Q")
    p.add_argument("--gen", type=int, default=None, help="Specific motion_generation to analyze")
    p.add_argument("--steps", type=int, default=80, help="Horizon (50 Hz steps) for residual comparison")
    args = p.parse_args(argv)

    gen, pname, G, W, Q, V, tgt_A = _reconstruct_50hz(args.capture, args.gen)
    n_cmp = min(int(args.steps), len(G))
    leg_set = set(robot.LEG_JOINTS)
    leg_i = [i for i, j in enumerate(robot.JOINTS) if j in leg_set]
    arm_i = [i for i, j in enumerate(robot.JOINTS) if j not in leg_set and j != "head"]

    print(f"=== SysID Capture: {args.capture.name} | gen={gen} | policy={pname} | T={len(G)} (cmp={n_cmp}) ===")
    # 1. Velocity channel audit
    if len(Q) >= 4:
        dt = robot.POLICY_DT
        v_true = (Q[2:] - Q[:-2]) / (2.0 * dt)
        v_rec = V[1:-1]
        v_fd = (Q[1:-1] - Q[:-2]) / dt
        r_rec = float(np.corrcoef(v_true.ravel(), v_rec.ravel())[0, 1])
        r_fd = float(np.corrcoef(v_true.ravel(), v_fd.ravel())[0, 1])
        rmse_rec = float(np.sqrt(np.mean((v_rec - v_true) ** 2)))
        rmse_fd = float(np.sqrt(np.mean((v_fd - v_true) ** 2)))
        print(
            f"[Velocity] recorded_obs: r={r_rec:.3f} rmse={rmse_rec:.3f} rad/s | "
            f"20ms encoder_fd: r={r_fd:.3f} rmse={rmse_fd:.3f} rad/s"
        )

    # 2. Parameter sweep
    print("\n[Open-Loop MuJoCo+BAM Sweep]")
    candidates = [
        ("nom 24ms 8.0V P12.4 solref(10ms/0.7)", dict(delay_ms=24.0, vin=8.0, kp_legs=12.4)),
        ("fast 16ms 8.0V P12.4", dict(delay_ms=16.0, vin=8.0, kp_legs=12.4)),
        ("mid  36ms 8.0V P12.4", dict(delay_ms=36.0, vin=8.0, kp_legs=12.4)),
        ("hard floor solref(5ms/0.4) 24ms", dict(delay_ms=24.0, solref=(0.005, 0.4))),
        ("soft legs Kp=10.0 24ms", dict(delay_ms=24.0, kp_legs=10.0)),
        ("low-V 7.4V fric=1.25x 24ms", dict(delay_ms=24.0, vin=7.4, friction_scale=1.25)),
        ("CoM_x +10mm 24ms", dict(delay_ms=24.0, com_x_m=0.010)),
        ("CoM_x -10mm 24ms", dict(delay_ms=24.0, com_x_m=-0.010)),
    ]
    best = None
    best_qs = None
    for label, kw in candidates:
        gs, ws, qs = _open_loop_replay(Q, tgt_A, **kw)
        leg_e = math.degrees(float(np.sqrt(np.mean((qs[:n_cmp, leg_i] - Q[:n_cmp, leg_i]) ** 2))))
        arm_e = math.degrees(float(np.sqrt(np.mean((qs[:n_cmp, arm_i] - Q[:n_cmp, arm_i]) ** 2))))
        g_e = math.degrees(float(np.sqrt(np.mean((gs[:n_cmp] - G[:n_cmp]) ** 2))))
        score = leg_e + arm_e + 0.5 * g_e
        print(f"  {label:38s}: leg_q={leg_e:4.2f}° arm_q={arm_e:4.2f}° grav={g_e:4.2f}°")
        if best is None or score < best[0]:
            best = (score, label, gs)
            best_qs = qs

    # 3. Top per-joint systematic bias under best match
    assert best is not None and best_qs is not None
    print(f"\n[Top Per-Joint Systematic Bias (q_sim - q_real) under '{best[1]}']")
    biases = [
        (robot.JOINTS[i], math.degrees(float(np.mean(best_qs[:n_cmp, i] - Q[:n_cmp, i]))),
         math.degrees(float(np.sqrt(np.mean((best_qs[:n_cmp, i] - Q[:n_cmp, i]) ** 2)))))
        for i in range(len(robot.JOINTS))
    ]
    for name, b_deg, r_deg in sorted(biases, key=lambda x: abs(x[1]), reverse=True)[:8]:
        print(f"  {name:22s}: bias={b_deg:+5.2f}° rmse={r_deg:4.2f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
