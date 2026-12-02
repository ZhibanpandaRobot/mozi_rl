"""Shared SuperMimic stress profiles for native simulation and host release checks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .configs.asset_cfg import DT, POLICY_DT


@dataclass(frozen=True)
class StressScenario:
    name: str
    desc: str
    delay_ms: float = 52.0
    kp_legs: float = 12.4
    kp_others: float | None = None
    kp_asymmetry: bool = False
    vin: float = 7.7
    vin_drop_gain: float = 0.12
    friction_scale: float = 1.0
    foot_friction: float = 0.8
    foot_torsional_friction: float = 0.01
    foot_solref: tuple[float, float] | None = None
    mass_scale: float = 1.0
    inertia_scale: float = 1.0
    com_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    knee_ankle_slop_rad: float = 0.0
    ankle_roll_bias_rad: float = 0.0
    hip_roll_bias_rad: tuple[float, float] = (0.0, 0.0)
    drop_prob: float = 0.0
    frame_skip_prob: float = 0.0
    imu_lag_steps: int = 0
    gyro_gain: float = 1.0
    imu_mount_tilt_deg: tuple[float, float] = (0.0, 0.0)
    gyro_bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    jvel_lag_steps: int = 0
    jvel_scale: float = 1.0
    yaw_drift_deg: float = 0.0
    sensor_noise: bool = False
    cold_start_settle_s: float = 0.0
    push_steps: tuple[int, ...] = ()
    push_vel_xy: float = 0.0


@dataclass(frozen=True)
class DelayProfile:
    """Configurable deployment latency & fault envelope for Sim2Real stress testing."""

    name: str
    min_delay_ms: float
    nominal_delay_ms: float
    typical_delay_ms: float
    max_delay_ms: float
    jitter_drop_prob: float
    jitter_skip_prob: float
    imu_lag_steps: int


DELAY_PROFILES: dict[str, DelayProfile] = {
    # Current 2026-11-21 apply-on-arrival UNO Q board (measured p50 ~12-16 ms, p99 ~15-19 ms, 0% drop).
    "lowdelay": DelayProfile(
        name="lowdelay",
        min_delay_ms=12.0,
        nominal_delay_ms=16.0,
        typical_delay_ms=20.0,
        max_delay_ms=28.0,
        jitter_drop_prob=0.03,
        jitter_skip_prob=0.02,
        imu_lag_steps=1,
    ),
    # Legacy 45 ms fixed-latency UNO Q board (52-72 ms + bursty late-drops + 40 ms IMU lag).
    "highdelay": DelayProfile(
        name="highdelay",
        min_delay_ms=52.0,
        nominal_delay_ms=52.0,
        typical_delay_ms=60.0,
        max_delay_ms=72.0,
        jitter_drop_prob=0.20,
        jitter_skip_prob=0.08,
        imu_lag_steps=2,
    ),
}


def build_scenarios(profile: DelayProfile) -> tuple[StressScenario, ...]:
    """Generate the full Sim2Real stress-test suite parameterized by `profile`."""
    nom = float(profile.nominal_delay_ms)
    fast = float(profile.min_delay_ms)
    typ = float(profile.typical_delay_ms)
    tail = float(profile.max_delay_ms)
    drop = float(profile.jitter_drop_prob)
    skip = float(profile.jitter_skip_prob)
    imu_lag = int(profile.imu_lag_steps)
    imu_ms = int(round(imu_lag * POLICY_DT * 1000.0))

    items: list[StressScenario] = [
        StressScenario(
            name=f"S1_nominal_p12_{int(round(nom))}ms",
            desc=f"Real P12/P5 nominal ({nom:g}ms, u=0.8, 7.7V)",
            delay_ms=nom,
        ),
    ]
    if fast < nom - 1e-6:
        items.append(
            StressScenario(
                name=f"S1b_fast_p12_{int(round(fast))}ms",
                desc=f"Fast lower-bound delay ({fast:g}ms, u=0.8, 7.7V)",
                delay_ms=fast,
            )
        )
    items.extend(
        [
            StressScenario(
                name=f"S2_unoq_{int(round(tail))}ms_drop{int(round(drop * 100))}",
                desc=f"UNO Q tail ({tail:g}ms + {drop:.0%} bursty drop + {skip:.0%} skip)",
                delay_ms=tail,
                drop_prob=drop,
                frame_skip_prob=skip,
            ),
            StressScenario(
                name="S3_hw_mismatch_slop_lowv",
                desc=f"HW mismatch (-4deg knee/ankle slop, -3deg ankle_roll, asym Kp, +8% mass, 7.2V, {typ:g}ms)",
                delay_ms=typ,
                kp_asymmetry=True,
                vin=7.2,
                vin_drop_gain=0.20,
                friction_scale=1.20,
                mass_scale=1.08,
                com_offset_m=(0.008, -0.005, 0.0),
                knee_ankle_slop_rad=-0.070,
                ankle_roll_bias_rad=-0.052,
            ),
            StressScenario(
                name="S3b_real_soft_legs_com",
                desc=f"Real capture stress (Kp_legs=9.0, hip_roll +4.6/-4.0deg, CoM -1.8cm, fric 1.35x, {typ:g}ms)",
                delay_ms=typ,
                kp_legs=9.0,
                vin=7.2,
                vin_drop_gain=0.18,
                friction_scale=1.35,
                com_offset_m=(-0.018, 0.0, 0.0),
                hip_roll_bias_rad=(0.080, -0.070),
            ),
            StressScenario(
                name="S3c_hardfloor_inertia_tilt",
                desc=f"Hard tile (solref=5ms/0.4, tors=0.02), 1.8x inertia, +2.5deg IMU pitch, 0.04 gyro bias ({typ:g}ms)",
                delay_ms=typ,
                foot_torsional_friction=0.02,
                foot_solref=(0.005, 0.4),
                inertia_scale=1.8,
                imu_mount_tilt_deg=(2.5, -1.0),
                gyro_bias_rad_s=(0.03, -0.04, 0.03),
                sensor_noise=True,
            ),
            StressScenario(
                name="S3d_real_combo_tilt",
                desc=f"Real-fall combo (1.15x mass, 1.8x iner, CoM +15/+20mm, Kp_legs=8.0, hard floor, +2deg IMU, {typ:g}ms)",
                delay_ms=typ,
                kp_legs=8.0,
                kp_asymmetry=True,
                vin=8.3,
                friction_scale=1.25,
                mass_scale=1.15,
                inertia_scale=1.8,
                com_offset_m=(0.015, 0.0, 0.020),
                foot_torsional_friction=0.02,
                foot_solref=(0.005, 0.4),
                imu_mount_tilt_deg=(2.0, -1.0),
                sensor_noise=True,
            ),
            StressScenario(
                name="S3e_real_hip_splay",
                desc=f"Real board hip-roll splay (-6.5/+6.1deg, +2.2deg ankle, Kp_legs=9.0 asym, 1.08x mass, {typ:g}ms)",
                delay_ms=typ,
                kp_legs=9.0,
                kp_asymmetry=True,
                vin=8.2,
                friction_scale=1.25,
                mass_scale=1.08,
                com_offset_m=(0.010, 0.0, 0.015),
                hip_roll_bias_rad=(-0.113, 0.106),
                ankle_roll_bias_rad=0.038,
                foot_solref=(0.005, 0.4),
            ),
            StressScenario(
                name="S4a_slippery_floor",
                desc=f"Slippery floor (u=0.45, {typ:g}ms)",
                delay_ms=typ,
                foot_friction=0.45,
            ),
            StressScenario(
                name="S4b_sticky_floor",
                desc=f"Sticky rubber floor (u=1.40, {typ:g}ms)",
                delay_ms=typ,
                foot_friction=1.40,
            ),
            StressScenario(
                name="S5_sensor_imu_yaw",
                desc=f"IMU {imu_ms}ms lag + 1.15x gyro + +12deg yaw drift + noise ({typ:g}ms)",
                delay_ms=typ,
                imu_lag_steps=imu_lag,
                gyro_gain=1.15,
                yaw_drift_deg=12.0,
                sensor_noise=True,
            ),
            StressScenario(
                name="S5b_real_jvel_8p4v_yaw25",
                desc=f"Real STS3215 (20ms jvel lag, 0.90x jvel, 8.4V LiPo, +1.2cm CoM, +25deg yaw, {typ:g}ms)",
                delay_ms=typ,
                vin=8.4,
                com_offset_m=(0.012, 0.0, 0.0),
                imu_lag_steps=imu_lag,
                jvel_lag_steps=1,
                jvel_scale=0.90,
                yaw_drift_deg=25.0,
                sensor_noise=True,
            ),
            StressScenario(
                name="S6_coldstart_push",
                desc=f"SETTLE(1s, last_act=0) -> RUNNING + 2x 0.12 m/s pushes ({typ:g}ms)",
                delay_ms=typ,
                cold_start_settle_s=1.0,
                push_steps=(120, 300),
                push_vel_xy=0.12,
            ),
        ]
    )
    return tuple(items)


# Backward-compatible default scenario tuple.
SCENARIOS: tuple[StressScenario, ...] = build_scenarios(DELAY_PROFILES["highdelay"])


def _read_run_delay_hints(onnx_path: Path) -> dict[str, float | int]:
    """Read trained delay / fault hints from ONNX metadata, motor.json, and manifest.json."""
    hints: dict[str, float | int] = {}
    step_ms = DT * 1000.0

    manifest_path = onnx_path.parent / "manifest.json"
    if manifest_path.is_file():
        try:
            rec = json.loads(manifest_path.read_text()).get("recipe", {})
            if isinstance(rec, dict):
                if "delay_min_lag" in rec:
                    hints["delay_min_ms"] = float(rec["delay_min_lag"]) * step_ms
                if "delay_max_lag" in rec:
                    hints["delay_max_ms"] = float(rec["delay_max_lag"]) * step_ms
                if rec.get("delay_nominal_lag") is not None:
                    hints["delay_nominal_ms"] = float(rec["delay_nominal_lag"]) * step_ms
                if "wm_action_drop_prob" in rec:
                    hints["drop_prob"] = float(rec["wm_action_drop_prob"])
                if "wm_frame_skip_prob" in rec:
                    hints["skip_prob"] = float(rec["wm_frame_skip_prob"])
                if "actor_imu_lag_max" in rec:
                    hints["imu_lag_steps"] = int(rec["actor_imu_lag_max"])
        except Exception:
            pass

    motor_path = onnx_path.parent / "motor.json"
    if motor_path.is_file():
        try:
            mj = json.loads(motor_path.read_text())
            if isinstance(mj, dict):
                for key in ("delay_min_ms", "delay_max_ms", "delay_nominal_ms"):
                    if key in mj and mj[key] is not None:
                        hints[key] = float(mj[key])
        except Exception:
            pass

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        meta = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        ).get_modelmeta().custom_metadata_map
        for key in ("delay_min_ms", "delay_max_ms", "delay_nominal_ms"):
            if key in meta:
                hints[key] = float(meta[key])
        if "delay_min_ms" not in hints and "delay_min_lag" in meta:
            hints["delay_min_ms"] = float(meta["delay_min_lag"]) * step_ms
        if "delay_max_ms" not in hints and "delay_max_lag" in meta:
            hints["delay_max_ms"] = float(meta["delay_max_lag"]) * step_ms
        if "delay_nominal_ms" not in hints and "delay_nominal_lag" in meta:
            hints["delay_nominal_ms"] = float(meta["delay_nominal_lag"]) * step_ms
    except Exception:
        pass

    return hints


def resolve_stress_profile(
    onnx_path: Path,
    *,
    profile: str = "auto",
    delay_ms: float | None = None,
    min_delay_ms: float | None = None,
    max_delay_ms: float | None = None,
) -> DelayProfile:
    """Resolve the active stress-test delay profile from explicit preset, run metadata, and overrides."""
    step_ms = DT * 1000.0
    if profile != "auto":
        if profile not in DELAY_PROFILES:
            raise ValueError(f"Unknown stress profile {profile!r}; expected 'auto' or {sorted(DELAY_PROFILES)}")
        base = DELAY_PROFILES[profile]
    else:
        hints = _read_run_delay_hints(onnx_path)
        if "delay_min_ms" in hints and "delay_max_ms" in hints:
            lo = float(hints["delay_min_ms"])
            hi = float(hints["delay_max_ms"])
            nom = float(hints.get("delay_nominal_ms", lo))
            nom = max(lo, min(hi, nom))
            typ_raw = nom + 0.35 * (hi - nom)
            typ = max(nom, min(hi, round(typ_raw / step_ms) * step_ms))
            # Match legacy tail (max - 1..2 substeps if wide highdelay, else hi clamped cleanly).
            tail = hi if hi <= 40.0 else max(typ, hi - 2.0 * step_ms)
            default_drop = 0.03 if hi <= 40.0 else 0.20
            default_skip = 0.02 if hi <= 40.0 else 0.08
            default_imu = 1 if hi <= 40.0 else 2
            drop = float(hints.get("drop_prob", default_drop))
            # Keep at least 20% bursty drop for legacy 45 ms profile if trained with >= 0.15.
            if hi > 40.0 and drop >= 0.15:
                drop = max(drop, 0.20)
            base = DelayProfile(
                name=f"auto({lo:g}-{hi:g}ms)",
                min_delay_ms=lo,
                nominal_delay_ms=nom,
                typical_delay_ms=typ,
                max_delay_ms=tail,
                jitter_drop_prob=drop,
                jitter_skip_prob=float(hints.get("skip_prob", default_skip)),
                imu_lag_steps=int(hints.get("imu_lag_steps", default_imu)),
            )
        else:
            base = DELAY_PROFILES["lowdelay"]

    lo = base.min_delay_ms if min_delay_ms is None else float(min_delay_ms)
    hi = base.max_delay_ms if max_delay_ms is None else float(max_delay_ms)
    nom = base.nominal_delay_ms if delay_ms is None else float(delay_ms)
    if delay_ms is not None and min_delay_ms is None and max_delay_ms is None:
        # Single explicit --delay-ms pins all scenarios to that delay for clean A/B comparison.
        lo = hi = typ = nom
    else:
        lo = min(lo, nom)
        hi = max(hi, nom)
        typ = max(nom, min(hi, round((nom + 0.35 * (hi - nom)) / step_ms) * step_ms))

    return DelayProfile(
        name=base.name if (delay_ms is None and min_delay_ms is None and max_delay_ms is None) else f"custom({lo:g}-{hi:g}ms)",
        min_delay_ms=lo,
        nominal_delay_ms=nom,
        typical_delay_ms=typ,
        max_delay_ms=hi,
        jitter_drop_prob=base.jitter_drop_prob,
        jitter_skip_prob=base.jitter_skip_prob,
        imu_lag_steps=base.imu_lag_steps,
    )
