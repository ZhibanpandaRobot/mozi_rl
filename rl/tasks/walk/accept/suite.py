"""Acceptance cases, metrics, grading and reports for one (latency profile, ankle gap) combination.

Graded cases, per latency and seed (20):
  speed   vx in SPEEDS, 12 s: achieved speed (body-frame mean over 4-12 s), double support
  dir     backward / lateral / turning commands: tracking ratio
  stand   zero command 20 s: lift-offs, double support, trunk rate rms, drift
  stop    0.2 m/s for 6 s, then 0: time until both feet stay down
  robust  vx 0.2 with leg Kp x 0.85 / x 1.5, and a 0.3 m/s lateral / forward kick at t = 5 s
Every case fails on a fall. Diagnostic cases (start, reverse) and the extended metrics are reported but not graded.
"""

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import robot
from .env import GAPS, AcceptEnv, load_trace

SPEEDS = (0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4)
DIRS = {
    "back_0.15": (-0.15, 0.0, 0.0),
    "left_0.10": (0.0, 0.1, 0.0),
    "right_0.10": (0.0, -0.1, 0.0),
    "turnL_0.5": (0.0, 0.0, 0.5),
    "turnR_0.5": (0.0, 0.0, -0.5),
    "fwd0.2_turnL0.3": (0.2, 0.0, 0.3),
}
SPEC = dict(
    speed_abs_tol=0.03,  # |v - cmd| <= max(abs, rel * cmd)
    speed_rel_tol=0.20,
    walk_double_support_max=0.80,  # with a command the robot must step
    stand_liftoffs_per_s_max=0.1,  # zero command: at most one lift-off per 10 s
    stand_double_support_min=0.97,
    stand_rate_rms_max=0.15,  # rad/s, trunk roll / pitch rate rms at zero command
    stand_drift_max=0.05,  # m/s mean speed at zero command
    stop_settle_max_s=2.0,  # after a stop both feet stay down within 2 s
    dir_tol=0.30,  # |achieved / cmd - 1|
    falls_max=0,
)
DT = 0.02
EMA_TAU = 0.5  # training velocity EMA
ARM_GAIN, ARM_EMA_S = 0.8, 0.5  # gait arm-swing reference
# Final-stage reward weights of the walk recipe, to express reversal penalties in training units.
W_TRAIN = dict(action_reversal=-12.5, joint_reversal=-3.0, hip_yaw_reversal=-20.0, action_acc=-1.0)
REV_JOINTS = (
    "right_hip_roll",
    "left_hip_roll",
    "right_ankle_roll",
    "left_ankle_roll",
    "right_shoulder_roll",
    "left_shoulder_roll",
    "right_elbow",
    "left_elbow",
)
LEG_KEYS = ("hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll", "hip_yaw")
BAND = (4.0, 12.0)  # Hz, the real-robot oscillation band
DIAG_KINDS = ("start", "reverse")
KICKS = ((0.15, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.2, 0.0))  # standing kick test, body-frame m/s
RAW_CASES = ("vx_0.05", "vx_0.10", "vx_0.20", "vx_0.30", "vx_0.40", "stand", "stop", "start_0.20", "reverse_0.20")


class OnnxPolicy:
    def __init__(self, path):
        import onnxruntime as ort

        from ..replay import validate_metadata

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        validate_metadata(self.session)
        self.name = self.session.get_inputs()[0].name

    def __call__(self, obs):
        return self.session.run(None, {self.name: np.asarray(obs, np.float32)[None]})[0][0]


def rollout(policy, schedule, seed, latency_ms, seconds, gap=None, kp_scale=1.0, kick=None):
    """schedule: [(t_start, (vx, vy, wz)), ...]; kick: (t, body-frame velocity). Returns per-step arrays."""
    env = AcceptEnv(seed, latency_ms, gap, kp_scale=kp_scale)
    obs = env.reset(schedule[0][1])
    rec = defaultdict(list)
    rot = env.data.xmat[env.trunk].reshape(3, 3)
    heading0 = rot[:2, 0] / max(np.linalg.norm(rot[:2, 0]), 1e-9)
    fell, si = False, 0
    for k in range(int(round(seconds / DT))):
        t = k * DT
        while si + 1 < len(schedule) and t >= schedule[si + 1][0]:
            si += 1
            env.command = np.asarray(schedule[si][1], np.float32)
            obs[60:63] = env.command
        if kick is not None and abs(t - kick[0]) < 1e-9:
            env.kick(kick[1])
        action = policy(obs)
        obs, fell, info = env.step(action)
        g = info["gravity"]
        rec["t"].append(t)
        rec["cmd"].append(env.command.copy())
        rec["v"].append(info["velocity"][:2])
        rec["wz"].append(info["yaw_rate"])
        rec["rate"].append(obs[0:2].astype(float))
        rec["contact"].append(info["contact"])
        rec["pos"].append(info["position"][:2])
        rec["tilt"].append(math.degrees(math.acos(max(-1.0, min(1.0, -g[2])))))
        rec["act"].append(np.asarray(action, float))
        rec["qt"].append(env.data.qpos[env.motor.qpos_ids[1:]].copy())
        rec["qd"].append(env.data.qvel[env.motor.dof_ids[1:]].copy())
        rec["tgt"].append(env.issued[1:].copy())
        rec["grav"].append(np.asarray(g, float))
        if fell:
            break
    out = {k: np.asarray(v) for k, v in rec.items()}
    out.update(fell=fell, seconds=seconds, heading0=heading0)
    out.update(home=robot.HOME[1:].copy(), names=list(robot.ACTION_NAMES))
    return out


# ---- metrics -----------------------------------------------------------------------------------------------------
def ema(x, tau=EMA_TAU):
    """First-order EMA with alpha = dt / tau, seeded with the first sample."""
    a = DT / tau
    out = np.empty(len(x), dtype=float)
    s = float(x[0]) if len(x) else 0.0
    for i, v in enumerate(x):
        s = s + a * (v - s) if i else float(v)
        out[i] = s
    return out


def movavg(x, n=10):
    x = np.asarray(x, float)
    if len(x) < n:
        return x
    c = np.cumsum(np.r_[0.0, x])
    out = np.empty_like(x)
    out[n - 1 :] = (c[n:] - c[:-n]) / n
    out[: n - 1] = c[1:n] / np.arange(1, n)
    return out


def _first(t, cond, t0):
    idx = np.where(cond & (t >= t0))[0]
    return float(t[idx[0]] - t0) if len(idx) else None


def _steady(t, v, target, t0, tol, win=1.0):
    """First time after t0 at which the 0.2 s moving average is within tol and stays so on average for `win` s."""
    n = int(round(win / DT))
    raw = movavg(v, 10)
    for i in np.where(t >= t0)[0]:
        if i + n > len(v):
            break
        if abs(raw[i] - target) <= tol and abs(raw[i : i + n].mean() - target) <= tol:
            return float(t[i] - t0)
    return None


def _lifts(c):
    return np.r_[False, (c[:-1] & ~c[1:]).any(1)] if len(c) else np.zeros(0, bool)


def timing(r, t_cmd, target):
    """Response to a command change at t_cmd towards vx = target."""
    t = r["t"]
    if len(t) < 20 or t[-1] < t_cmd + 1.0:
        return dict(fell=bool(r["fell"]), fell_at=float(t[-1]) if len(t) else 0.0)
    vx = r["v"][:, 0]
    raw, e = movavg(vx, 10), ema(vx)
    sgn = np.sign(target)
    tol = max(SPEC["speed_abs_tol"], SPEC["speed_rel_tol"] * abs(target))
    prev = float(r["cmd"][max(0, int(round(t_cmd / DT)) - 1), 0])
    out = dict(
        fell=bool(r["fell"]),
        first_step_s=_first(t, _lifts(r["contact"]), t_cmd),
        t50_raw_s=_first(t, sgn * raw >= 0.5 * abs(target), t_cmd),
        t50_ema_s=_first(t, sgn * e >= 0.5 * abs(target), t_cmd),
        steady_s=_steady(t, vx, target, t_cmd, tol),
    )
    if prev * target < 0:
        out["zero_raw_s"] = _first(t, sgn * raw >= 0.0, t_cmd)
        out["zero_ema_s"] = _first(t, sgn * e >= 0.0, t_cmd)
    return out


def _spectrum_band(x):
    """Per column: share of the detrended signal power inside BAND, and the peak frequency."""
    x = np.asarray(x, float)
    x = x - x.mean(0)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), DT)
    p[0] = 0.0
    total = p.sum(0)
    total[total == 0] = 1.0
    return p[(f >= BAND[0]) & (f <= BAND[1])].sum(0) / total, f[p.argmax(0)]


def gait_metrics(r, t0):
    """Steady-walking quality after t0: stance knee, arm swing, trunk pitch, reversal penalties, 4-12 Hz content."""
    t = r["t"]
    m = t >= t0
    if m.sum() < 100:
        return None
    names = r["names"]
    ix = {n: i for i, n in enumerate(names)}
    q, qd, a, c, home = r["qt"][m], r["qd"][m], r["act"][m], r["contact"][m], r["home"]
    out = {}
    for k, side in enumerate(("right", "left")):  # stance knee: middle 30-70 % of every complete contact
        kn = np.degrees(q[:, ix[f"{side}_knee"]])
        cc = c[:, k].astype(int)
        vals = []
        edges = np.flatnonzero(np.diff(np.r_[0, cc, 0]))
        for s0, s1 in zip(edges[::2], edges[1::2], strict=True):
            if s1 - s0 >= 5 and s0 > 0 and s1 < len(cc):
                vals.extend(kn[s0 + int(0.3 * (s1 - s0)) : s0 + int(0.7 * (s1 - s0)) + 1])
        out[f"knee_mid_{side}"] = [float(np.median(vals)), float(np.percentile(vals, 90))] if vals else None
        out[f"knee_contact_mean_{side}"] = float(kn[c[:, k]].mean()) if c[:, k].any() else None

    def p2p(x):
        return float(np.percentile(x, 95) - np.percentile(x, 5))

    for side, other in (("right", "left"), ("left", "right")):  # arm target = gain x (other hip pitch - its EMA)
        sh = ix[f"{side}_shoulder_pitch"]
        hp = r["qt"][:, ix[f"{other}_hip_pitch"]]
        tgt = (ARM_GAIN * (hp - ema(hp, ARM_EMA_S)))[m]
        act = q[:, sh] - home[sh]
        tp, ap = p2p(tgt), p2p(act)
        out[f"arm_{side}"] = dict(
            target_p2p_deg=math.degrees(tp),
            actual_p2p_deg=math.degrees(ap),
            ratio=ap / tp if tp > 1e-4 else None,
            corr=float(np.corrcoef(tgt, act)[0, 1]) if tp > 1e-4 and ap > 1e-4 else None,
        )
    pitch = np.degrees(np.arcsin(np.clip(r["grav"][m, 0], -1, 1)))  # + = forward lean
    out["pitch_mean_deg"], out["pitch_std_deg"] = float(pitch.mean()), float(pitch.std())
    d1 = np.diff(a, axis=0)
    ar = np.clip(-(d1[1:] * d1[:-1]), 0.0, None)
    qr = np.clip(-(qd[1:] * qd[:-1]), 0.0, None)
    acc = (a[2:] - 2 * a[1:-1] + a[:-2]) ** 2
    jr = [ix[n] for n in REV_JOINTS]
    hy = [ix["right_hip_yaw"], ix["left_hip_yaw"]]
    out["pen"] = dict(
        action_reversal=W_TRAIN["action_reversal"] * float(ar.sum(1).mean()),
        joint_reversal=W_TRAIN["joint_reversal"] * float(qr[:, jr].sum(1).mean()),
        hip_yaw_reversal=W_TRAIN["hip_yaw_reversal"] * float(qr[:, hy].sum(1).mean()),
        action_acc=W_TRAIN["action_acc"] * float(acc.sum(1).mean()),
    )
    per = ar.mean(0) * W_TRAIN["action_reversal"]
    out["action_reversal_top"] = [(names[i], round(float(per[i]), 4)) for i in np.argsort(per)[:4]]
    legs = [i for i, n in enumerate(names) if any(k in n for k in LEG_KEYS)]
    flips = (np.diff(np.sign(d1), axis=0) != 0).sum(0) / (len(a) * DT)
    out["action_dirchg_per_s_legs"] = float(flips[legs].mean())
    ba, _ = _spectrum_band(a[:, legs])
    bt, _ = _spectrum_band(r["tgt"][m][:, legs])
    bq, _ = _spectrum_band(q[:, legs])
    out.update(band_action_legs=float(ba.mean()), band_target_legs=float(bt.mean()), band_q_legs=float(bq.mean()))
    j = int(np.argmax(ba))
    out["band_action_max"] = [names[legs[j]], float(ba[j])]
    return out


def low_speed(r, cmd):
    """From rest: displacement along the start heading vs cmd x duration, lift-offs, first step."""
    if len(r["t"]) < 20:
        return None
    disp = float((r["pos"][-1] - r["pos"][0]) @ r["heading0"])
    ideal = cmd[0] * (r["t"][-1] + DT)
    lift = _lifts(r["contact"])
    return dict(
        disp_m=disp,
        ideal_m=ideal,
        disp_ratio=disp / ideal if ideal else None,
        liftoffs=int(lift.sum()),
        first_step_s=_first(r["t"], lift, 0.0),
    )


def _liftoffs(c):
    return int((c[:-1] & ~c[1:]).sum()) if len(c) > 1 else 0


def metrics(r, t0, t1=None):
    t = r["t"]
    m = (t >= t0) & (t < (t1 if t1 is not None else 1e9))
    if m.sum() < 10:
        return dict(fell=bool(r["fell"]), n=int(m.sum()))
    c = r["contact"][m]
    dur = m.sum() * DT
    lo = _liftoffs(c[:, 0]) + _liftoffs(c[:, 1])
    act = r["act"][m]
    rate = r["rate"][m]
    return dict(
        fell=bool(r["fell"]),
        n=int(m.sum()),
        vx=float(r["v"][m, 0].mean()),
        vy=float(r["v"][m, 1].mean()),
        wz=float(r["wz"][m].mean()),
        double_support=float(c.all(1).mean()),
        liftoffs=lo,
        liftoffs_per_s=lo / dur,
        step_hz=lo / dur / 2.0,
        rate_rms=float(np.sqrt((rate**2).mean(0)).max()),
        roll_rate_rms=float(np.sqrt((rate[:, 0] ** 2).mean())),
        pitch_rate_rms=float(np.sqrt((rate[:, 1] ** 2).mean())),
        tilt_mean=float(r["tilt"][m].mean()),
        tilt_max=float(r["tilt"][m].max()),
        action_rate_rms=float(np.sqrt((np.diff(act, axis=0) ** 2).mean())) if len(act) > 1 else 0.0,
    )


def settle_time(r, t_stop):
    """Seconds after t_stop until both feet are down and stay down to the end of the rollout."""
    t = r["t"]
    m = t >= t_stop
    if r["fell"] or not m.any():
        return None
    cc, tt = r["contact"].all(1)[m], t[m]
    if not cc[-1]:
        return float("inf")
    air = np.where(~cc)[0]
    return 0.0 if not len(air) else float(tt[air[-1]] + DT - t_stop)


# ---- cases -------------------------------------------------------------------------------------------------------
def cases(lats, seeds, quick=False, kinds=None):
    """lats: latency labels, e.g. (12, 16, 20) in ms or ("fw1130",)."""
    speeds = (0.05, 0.15, 0.3) if quick else SPEEDS
    out = []
    for lat in lats:
        for s in range(seeds):
            for v in speeds:
                out.append(dict(kind="speed", name=f"vx_{v:.2f}", lat=lat, seed=s, cmd=(v, 0.0, 0.0)))
            out.append(dict(kind="stand", name="stand", lat=lat, seed=s, cmd=(0.0, 0.0, 0.0)))
            out.append(dict(kind="stop", name="stop", lat=lat, seed=s, cmd=(0.2, 0.0, 0.0)))
            for v in (0.2,) if quick else (0.1, 0.2):
                out.append(dict(kind="start", name=f"start_{v:.2f}", lat=lat, seed=s, cmd=(v, 0.0, 0.0)))
            out.append(dict(kind="reverse", name="reverse_0.20", lat=lat, seed=s, cmd=(0.2, 0.0, 0.0)))
            if quick:
                continue
            for n, c in DIRS.items():
                out.append(dict(kind="dir", name=n, lat=lat, seed=s, cmd=c))
            for k in (0.85, 1.5):
                out.append(dict(kind="robust", name=f"kp_x{k}", lat=lat, seed=s, cmd=(0.2, 0.0, 0.0), kp=k))
            for n, kv in (("kick_lat", (0.0, 0.3, 0.0)), ("kick_fwd", (0.3, 0.0, 0.0))):
                out.append(dict(kind="robust", name=n, lat=lat, seed=s, cmd=(0.2, 0.0, 0.0), kick=(5.0, kv)))
    return [c for c in out if kinds is None or c["kind"] in kinds]


_POLICIES = {}


def latency_ms(lat):
    if lat == "fw1130":
        return load_trace()
    return float(lat)


def run_case(args):
    """args = (onnx path, gap name, case, raw dir or None). Returns the case row with its result."""
    onnx, gap_name, case, raw_dir = args
    if onnx not in _POLICIES:
        _POLICIES[onnx] = OnnxPolicy(onnx)
    policy = _POLICIES[onnx]
    k, s, cmd = case["kind"], case["seed"], case["cmd"]
    common = dict(seed=s, latency_ms=latency_ms(case["lat"]), gap=GAPS[gap_name])
    start = time.time()
    if k in ("speed", "dir"):
        r = rollout(policy, [(0.0, cmd)], seconds=12.0, **common)
        res = metrics(r, 4.0)
        if k == "speed":
            res.update(low=low_speed(r, cmd), gait=gait_metrics(r, 4.0), timing=timing(r, 0.0, cmd[0]))
    elif k == "stand":
        r = rollout(policy, [(0.0, cmd)], seconds=20.0, **common)
        res = metrics(r, 2.0)
        res["drift"] = math.hypot(res["vx"], res["vy"]) if "vx" in res else None
    elif k == "stop":
        r = rollout(policy, [(0.0, cmd), (6.0, (0.0, 0.0, 0.0))], seconds=12.0, **common)
        res = metrics(r, 8.0)
        res.update(walk=metrics(r, 2.0, 6.0), settle_s=settle_time(r, 6.0))
        if len(r["t"]) > 300:
            i6 = int(round(6.0 / DT))
            res["stop_dist_m"] = float((r["pos"][-1] - r["pos"][i6]) @ r["heading0"])
            res["stop_liftoffs"] = int(_lifts(r["contact"][i6:]).sum())
    elif k == "start":  # stand 2 s, then the command
        r = rollout(policy, [(0.0, (0.0, 0.0, 0.0)), (2.0, cmd)], seconds=10.0, **common)
        res = metrics(r, 5.0)
        res["timing"] = timing(r, 2.0, cmd[0])
    elif k == "reverse":  # walk 6 s, then the opposite command
        r = rollout(policy, [(0.0, cmd), (6.0, tuple(-x for x in cmd))], seconds=12.0, **common)
        res = metrics(r, 9.0)
        res["timing"] = timing(r, 6.0, -cmd[0])
    else:
        r = rollout(policy, [(0.0, cmd)], seconds=12.0, kp_scale=case.get("kp", 1.0), kick=case.get("kick"), **common)
        res = metrics(r, 2.0)
    res["fell_at"] = float(r["t"][-1]) if r["fell"] else None
    if raw_dir and s == 0 and case.get("raw") and case["name"] in RAW_CASES:
        keys = ("t", "cmd", "v", "wz", "contact", "pos", "act", "qt", "qd", "tgt", "grav")
        np.savez_compressed(
            Path(raw_dir) / f"{case['name']}_{case['lat']}_s{s}.npz",
            names=np.array(r["names"]),
            home=r["home"],
            **{key: r[key] for key in keys},
        )
    row = dict(case, cmd=list(cmd), kick=case.get("kick"), gap=gap_name, result=res)
    row["wall_s"] = round(time.time() - start, 1)
    row.pop("raw", None)
    row["fails"] = grade(row)
    return row


def kick_case(args):
    """Stand still, kick at 2 s; trunk pitch (or roll for a lateral kick) peak-to-peak per 2 s window."""
    onnx, gap_name, lat, kv = args
    if onnx not in _POLICIES:
        _POLICIES[onnx] = OnnxPolicy(onnx)
    r = rollout(_POLICIES[onnx], [(0.0, (0.0, 0.0, 0.0))], 0, float(lat), 12.0, GAPS[gap_name], kick=(2.0, kv))
    t, g = r["t"], r["grav"]
    angle = np.degrees(np.arctan2(g[:, 1] if kv[1] else g[:, 0], -g[:, 2]))
    windows = []
    for a in (2, 4, 6, 8, 10):
        m = (t >= a) & (t < a + 2)
        windows.append(float(np.ptp(angle[m])) if m.any() else None)
    return dict(gap=gap_name, lat=lat, kick=kv, axis="roll" if kv[1] else "pitch", p2p_deg=windows,
                fell_at=float(t[-1]) if r["fell"] else None)


# ---- grading and reports -----------------------------------------------------------------------------------------
def grade(row):
    k, r, c, S = row["kind"], row["result"], row["cmd"], SPEC
    fails = []
    if r.get("fell"):
        fails.append(f"摔倒 @{r.get('fell_at') or 0:.1f}s")
    if "vx" not in r:
        return fails or ["数据不足"]
    if k == "speed":
        tol = max(S["speed_abs_tol"], S["speed_rel_tol"] * c[0])
        if abs(r["vx"] - c[0]) > tol:
            fails.append(f"速度 {r['vx']:.3f}（指令 {c[0]:.2f}，容差 ±{tol:.3f}）")
        if r["double_support"] > S["walk_double_support_max"]:
            fails.append(f"双脚着地 {r['double_support']:.0%}（不迈步）")
    elif k == "stand":
        if r["liftoffs_per_s"] > S["stand_liftoffs_per_s_max"]:
            fails.append(f"抬脚 {r['liftoffs']} 次 / 18 s")
        if r["double_support"] < S["stand_double_support_min"]:
            fails.append(f"双脚着地 {r['double_support']:.0%}")
        if r["rate_rms"] > S["stand_rate_rms_max"]:
            fails.append(f"角速度 rms {r['rate_rms']:.2f}")
        if r["drift"] is not None and r["drift"] > S["stand_drift_max"]:
            fails.append(f"漂移 {r['drift']:.3f} m/s")
    elif k == "stop":
        st = r.get("settle_s")
        if st is None or st > S["stop_settle_max_s"]:
            fails.append("停下后一直踏步" if st == float("inf") else f"停下用时 {st if st is None else round(st, 2)} s")
    elif k == "dir":
        i = 2 if c[2] and not c[0] else (0 if c[0] else 1)
        got = r["wz"] if i == 2 else (r["vx"] if i == 0 else r["vy"])
        if abs(got / c[i] - 1.0) > S["dir_tol"]:
            fails.append(f"跟踪 {got:+.3f} / {c[i]:+.2f} = {got / c[i]:.0%}")
    return fails


def lat_label(lat):
    return "fw1130 实测延迟序列" if lat == "fw1130" else f"固定延迟 {lat} ms"


def _fmt(xs, fmt, none="—"):
    """Seed values -> mean, or the list when some are missing."""
    vals = [x for x in xs if x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))]
    if not xs:
        return none
    if len(vals) == len(xs):
        return fmt.format(float(np.mean(vals)))
    def one(x):
        return none if x is None else ("∞" if isinstance(x, float) and math.isinf(x) else fmt.format(x))

    return "/".join(one(x) for x in xs)


def ext_report(rows, lats):
    """Extended diagnostics (not graded). Cells = mean over seeds ('a/b' when a seed has no value)."""
    by = defaultdict(list)
    for r in rows:
        by[(r["name"], r["lat"])].append(r)
    out = [
        "",
        "# 扩展诊断（不计入通过数）",
        "",
        "时间从指令变化时刻算起。“实际”= 0.2 s 滑动平均的机身 vx，“EMA”= 训练用的 0.5 s EMA。"
        "稳定 = 之后 1 s 平均速度落在速度容差内。多个种子取均值；某个种子没有值时逐个列出（— = 没达到 / 摔倒）。",
        "",
    ]
    for lat in lats:
        out += [
            f"## {lat_label(lat)}",
            "",
            "### 起步与换向",
            "",
            "| 用例 | 摔 | 首次抬脚 s | 实际到 50% s | EMA 到 50% s | 稳定 s | 实际过零 s | EMA 过零 s |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n in ("start_0.10", "start_0.20", "reverse_0.20"):
            rs = by.get((n, lat))
            if not rs:
                continue
            T = [r["result"].get("timing") or {} for r in rs]
            rev = n.startswith("rev")
            out.append(
                f"| {n} | {sum(bool(r['result'].get('fell')) for r in rs)} | "
                f"{_fmt([t.get('first_step_s') for t in T], '{:.2f}')} | {_fmt([t.get('t50_raw_s') for t in T], '{:.2f}')} | "
                f"{_fmt([t.get('t50_ema_s') for t in T], '{:.2f}')} | {_fmt([t.get('steady_s') for t in T], '{:.2f}')} | "
                f"{_fmt([t.get('zero_raw_s') for t in T], '{:.2f}') if rev else ''} | "
                f"{_fmt([t.get('zero_ema_s') for t in T], '{:.2f}') if rev else ''} |"
            )
        out += [
            "",
            "### 从静止起步的各档速度（12 s，含起步）",
            "",
            "| 指令 | 位移 m（理想） | 位移比 | 首次抬脚 s | 抬脚次数 | 实际到 50% s | 稳态 vx（4–12 s） | 双脚着地 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for v in SPEEDS:
            rs = by.get((f"vx_{v:.2f}", lat))
            if not rs:
                continue
            lo = [r["result"].get("low") or {} for r in rs]
            T = [r["result"].get("timing") or {} for r in rs]
            out.append(
                f"| {v:.2f} | {_fmt([x.get('disp_m') for x in lo], '{:.2f}')}（{v * 12:.2f}） | "
                f"{_fmt([x.get('disp_ratio') for x in lo], '{:.0%}')} | {_fmt([x.get('first_step_s') for x in lo], '{:.2f}')} | "
                f"{_fmt([x.get('liftoffs') for x in lo], '{:.0f}')} | {_fmt([t.get('t50_raw_s') for t in T], '{:.2f}')} | "
                f"{_fmt([r['result'].get('vx') for r in rs], '{:+.3f}')} | "
                f"{_fmt([r['result'].get('double_support') for r in rs], '{:.0%}')} |"
            )
        rs = by.get(("stop", lat))
        if rs:
            out += [
                "",
                f"停下（0.2 → 0）：停后位移 {_fmt([r['result'].get('stop_dist_m') for r in rs], '{:.3f}')} m，"
                f"停后抬脚 {_fmt([r['result'].get('stop_liftoffs') for r in rs], '{:.0f}')} 次（6 s 内）。",
            ]
        out += [
            "",
            "### 稳态步态（4–12 s）",
            "",
            "| 指令 | 支撑中期膝 右 中位/P90 | 左 | 着地全程膝均值 右,左 | 肩摆 目标/实际 峰峰值 右 | 左 | 实际/目标 右,左 | 相关 右,左 | 俯仰均值 | 俯仰 std |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for v in SPEEDS:
            rs = by.get((f"vx_{v:.2f}", lat))
            if not rs:
                continue
            G = [x for x in (r["result"].get("gait") for r in rs) if x]
            if not G:
                out.append(f"| {v:.2f} | — | — | — | — | — | — | — | — | — |")
                continue

            def kn(side, j, G=G):
                return _fmt([x[f"knee_mid_{side}"][j] if x.get(f"knee_mid_{side}") else None for x in G], "{:.1f}")

            def arm(side, key, fmt="{:.1f}", G=G):
                return _fmt([x[f"arm_{side}"][key] for x in G], fmt)

            def kc(side, G=G):
                return _fmt([x.get(f"knee_contact_mean_{side}") for x in G], "{:.1f}")

            out.append(
                f"| {v:.2f} | {kn('right', 0)}/{kn('right', 1)}° | {kn('left', 0)}/{kn('left', 1)}° | {kc('right')},{kc('left')}° | "
                f"{arm('right', 'target_p2p_deg')}/{arm('right', 'actual_p2p_deg')}° | "
                f"{arm('left', 'target_p2p_deg')}/{arm('left', 'actual_p2p_deg')}° | "
                f"{arm('right', 'ratio', '{:.2f}')},{arm('left', 'ratio', '{:.2f}')} | "
                f"{arm('right', 'corr', '{:.2f}')},{arm('left', 'corr', '{:.2f}')} | "
                f"{_fmt([x['pitch_mean_deg'] for x in G], '{:+.1f}')}° | {_fmt([x['pitch_std_deg'] for x in G], '{:.2f}')}° |"
            )
        out += [
            "",
            "### 反转惩罚（训练单位：权重 × 每步均值）与 4–12 Hz 成分（腿）",
            "",
            "| 指令 | action_reversal | joint_reversal | hip_yaw_reversal | action_acc | 合计 | 动作换向 次/s | 4–12 Hz 占比 动作 → 目标 → 关节角 | 动作 4–12 Hz 最大关节 | action_reversal 最大的关节 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for v in SPEEDS:
            rs = by.get((f"vx_{v:.2f}", lat))
            G = [x for x in (r["result"].get("gait") for r in rs or ()) if x]
            if not G:
                continue

            def pen(key, G=G):
                return float(np.mean([x["pen"][key] for x in G]))

            total = pen("action_reversal") + pen("joint_reversal") + pen("hip_yaw_reversal")
            g0 = G[0]
            out.append(
                f"| {v:.2f} | {pen('action_reversal'):.3f} | {pen('joint_reversal'):.3f} | {pen('hip_yaw_reversal'):.3f} | "
                f"{pen('action_acc'):.3f} | {total:.3f} | {np.mean([x['action_dirchg_per_s_legs'] for x in G]):.1f} | "
                f"{np.mean([x['band_action_legs'] for x in G]):.0%} → {np.mean([x['band_target_legs'] for x in G]):.0%} → "
                f"{np.mean([x['band_q_legs'] for x in G]):.0%} | {g0['band_action_max'][0]} {g0['band_action_max'][1]:.0%} | "
                f"{', '.join(f'{n} {w:.3f}' for n, w in g0['action_reversal_top'][:2])} |"
            )
        out.append("")
    out += ["（最大关节两列取种子 0。）", ""]
    return out


def report(rows, out_dir, onnx, lats, gap_name):
    """Write report.md and summary.json; returns (passed, total) over the graded cases."""
    for row in rows:
        row["fails"] = grade(row)
    by = defaultdict(list)
    for row in rows:
        by[(row["name"], row["lat"])].append(row)
    names = list(dict.fromkeys(r["name"] for r in rows))
    lines = [
        f"# 行走验收：{Path(onnx).name}",
        "",
        f"生成 {time.strftime('%Y-%m-%d %H:%M')}；原生 MuJoCo + BAM HD1910M；踝关节间隙 {gap_name}；"
        "种子 0 = 标称，其余 = 随机化。每格：通过种子数 / 总数，后面是各种子均值。",
        "",
        "规格：" + "；".join(f"{k}={v}" for k, v in SPEC.items()),
        "",
    ]
    summary = {}
    for lat in lats:
        lines += [
            f"## {lat_label(lat)}",
            "",
            "| 用例 | 通过 | 实际 vx | vy | wz | 双脚着地 | 步频 Hz | 角速度 rms | 最大倾斜 | 动作变化 rms | 其他 | 失败原因 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for n in names:
            rs = by.get((n, lat))
            if not rs or rs[0]["kind"] in DIAG_KINDS:
                continue
            ok = sum(not r["fails"] for r in rs)
            R = [r["result"] for r in rs if "vx" in r["result"]]

            def f(key, fmt, R=R):
                return fmt.format(np.mean([x[key] for x in R])) if R and all(key in x for x in R) else "—"

            extra = ""
            if rs[0]["kind"] == "stop":
                st = [r["result"].get("settle_s") for r in rs]
                extra = "停下 " + ",".join(
                    "倒" if x is None else ("不停" if x == float("inf") else f"{x:.1f}s") for x in st
                )
            if rs[0]["kind"] == "stand":
                extra = f"抬脚 {','.join(str(r['result'].get('liftoffs', '—')) for r in rs)}"
            why = "；".join(sorted({w for r in rs for w in r["fails"]}))[:160]
            lines.append(
                f"| {n} | {ok}/{len(rs)} | {f('vx', '{:+.3f}')} | {f('vy', '{:+.3f}')} | {f('wz', '{:+.2f}')} | "
                f"{f('double_support', '{:.0%}')} | {f('step_hz', '{:.2f}')} | {f('rate_rms', '{:.2f}')} | "
                f"{f('tilt_max', '{:.1f}°')} | {f('action_rate_rms', '{:.3f}')} | {extra} | {why} |"
            )
            summary[f"{n}@{lat}"] = dict(passed=ok, total=len(rs), fails=sorted({w for r in rs for w in r["fails"]}))
        lines.append("")
    passed = sum(v["passed"] for v in summary.values())
    total = sum(v["total"] for v in summary.values())
    falls = sum(bool(r["result"].get("fell")) for r in rows if r["kind"] not in DIAG_KINDS)
    lines.insert(4, f"**总计：{passed}/{total} 通过，摔倒 {falls} 次**")
    lines.insert(5, "")
    lines += ext_report(rows, lats)
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    data = dict(onnx=str(onnx), gap=gap_name, spec=SPEC, lats=list(lats), passed=passed, total=total, falls=falls)
    data["cases"] = summary
    (out_dir / "summary.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return passed, total, falls
