"""Pure-Python domain randomization configuration for SuperMimic on MOZI V1.0.

Single active configuration: edit the field values below directly to adjust or
disable any DR term (set optional ranges to `None` or booleans to `False`).

Three clearly separated layers:
1. `PhysicsDrCfg`    : Real-sim physics DR exposed to World Model & Critic via `SimContext`.
2. `ResetPerturbCfg` : Initial-state perturbation and cold-start sampling at episode reset.
3. `DeploymentDrCfg` : WorldModelEnv / Actor-only deployment faults & sensor distortions
                       (never corrupts real-sim World Model dynamics supervision).

Runtime event callbacks live in `rl/tasks/supermimic/randomization.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# Uniform sensor-noise half-widths (+/-) per actor proprio term, scaled by `actor_proprio_noise_scale`:
#   projected_gravity: IMU gravity vector noise
#   base_ang_vel     : gyroscope angular velocity noise (rad/s)
#   joint_pos        : servo encoder position noise (rad)
#   joint_vel        : joint velocity noise (rad/s)
#   actions          : last action (internal command, noise-free)
PROPRIO_NOISE_HALF_WIDTHS: dict[str, float] = {
    "projected_gravity": 0.05,
    "base_ang_vel": 0.2,
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "actions": 0.0,
}


@dataclass(frozen=True)
class FootFrictionDrCfg:
    """Sole sliding + torsional friction DR (real-floor bimodal mixture or uniform range)."""

    bimodal: bool = True                              # True: bimodal mixture; False: uniform only
    uniform_range: tuple[float, float] = (0.45, 1.80) # Range when bimodal=False
    bimodal_range: tuple[float, float] = (0.45, 1.80) # Tail range & SimContext norm bounds (remaining 1 - p1 - p2)
    peak1_mean: float = 0.80                          # Peak 1 (smooth floor) Normal mean
    peak1_std: float = 0.08                           # Peak 1 Normal std
    peak1_clamp: tuple[float, float] = (0.60, 1.00)   # Peak 1 clamp bounds
    peak1_prob: float = 0.40                          # Peak 1 sampling weight
    peak2_mean: float = 1.30                          # Peak 2 (high-grip floor) Normal mean
    peak2_std: float = 0.10                           # Peak 2 Normal std
    peak2_clamp: tuple[float, float] = (1.20, 1.80)   # Peak 2 clamp bounds
    peak2_prob: float = 0.40                          # Peak 2 sampling weight
    # Torsional friction (condim=4): rubber sole twist resistance on real floors.
    torsional_range: tuple[float, float] | None = (0.002, 0.030)
    torsional_nominal: float = 0.010
    torsional_nominal_prob: float = 0.2


@dataclass(frozen=True)
class SlopDrCfg:
    """Encoder zero-offset / mechanical clearance DR calibrated to MOZI V1.0 legs.

    Single source of truth for both `randomize_knee_ankle_slop()` and
    `SimContext` `EncoderBiasSpec` normalization bounds.
    """

    enabled: bool = True                                          # True: MOZI V1.0 full-body slop/zero DR; False: simple startup bias
    simple_bias_range_rad: tuple[float, float] = (-0.02, 0.02)    # Uniform startup bias range when enabled=False
    default_bias_half_rad: float = 0.045                          # Upper-body & default zero-bias half-width (~+-2.6 deg)
    hip_pitch_shared_range_rad: tuple[float, float] = (-0.055, 0.055)  # Shared L/R pelvis/hip_pitch zero offset (~+-3.2 deg)
    hip_pitch_side_half_rad: float = 0.025                        # Per-side L/R hip_pitch asymmetry
    hip_pitch_clamp_rad: tuple[float, float] = (-0.075, 0.075)    # Final clamp bounds for hip_pitch (~+-4.3 deg)
    hip_yaw_half_rad: float = 0.075                               # Hip-yaw spline / zero-offset half-width (~+-4.3 deg)
    hip_yaw_symmetric_prob: float = 0.5                           # Prob. that L/R hip_yaw splay zero-offset is symmetric
    knee_ankle_shared_range_rad: tuple[float, float] = (-0.085, 0.070)  # Shared L/R knee & ankle_pitch clearance (bwd & fwd lean)
    knee_ankle_side_half_rad: float = 0.025                       # Per-side L/R asymmetry added on top of shared slop
    knee_ankle_clamp_rad: tuple[float, float] = (-0.105, 0.095)   # Final clamp bounds for knee & ankle_pitch (-6.0..+5.4 deg)
    ankle_roll_half_rad: float = 0.075                            # Ankle-roll zero-offset half-width (~+-4.3 deg)
    # Real MOZI V1.0 board measured static standing hip_roll splay L=-0.1135 / R=+0.1059 rad (~+-6.5 deg);
    # +-0.150 rad (~+-8.6 deg) covers live static splay, spline zero tolerance, and single-leg gear compliance.
    hip_roll_half_rad: float = 0.150                              # Hip-roll zero-offset / splay half-width
    hip_roll_symmetric_prob: float = 0.5                          # Prob. that L/R hip_roll splay is symmetric vs independent
    nominal_prob: float = 0.15                                    # Fraction of envs pinned to near-zero nominal bias
    nominal_bias_half_rad: float = 0.012                          # Near-zero nominal bias half-width (~+-0.7 deg)

    def sim_ctx_ranges(self, joint_names: tuple[str, ...]) -> list[tuple[float, float]]:
        """Per-joint normalization ranges matching `randomize_knee_ankle_slop()`."""
        out: list[tuple[float, float]] = []
        for name in joint_names:
            if name.endswith(("knee", "ankle_pitch")):
                out.append(self.knee_ankle_clamp_rad)
            elif name.endswith("hip_pitch"):
                out.append(self.hip_pitch_clamp_rad)
            elif name.endswith("hip_yaw") and self.hip_yaw_half_rad > 0.0:
                out.append((-self.hip_yaw_half_rad, self.hip_yaw_half_rad))
            elif name.endswith("ankle_roll"):
                out.append((-self.ankle_roll_half_rad, self.ankle_roll_half_rad))
            elif name.endswith("hip_roll") and self.hip_roll_half_rad > 0.0:
                out.append((-self.hip_roll_half_rad, self.hip_roll_half_rad))
            else:
                out.append((-self.default_bias_half_rad, self.default_bias_half_rad))
        return out


@dataclass(frozen=True)
class PhysicsDrCfg:
    """Real-sim physics DR parameters (exposed to WM & Critic via SimContext)."""

    # Real capture effective leg stiffness under load/voltage-sag sits ~55-120% of nominal;
    # real stance `hip_roll` has 1.3-1.85x BAM stiffness (`rl/core/randomization/joint_strength.py`),
    # so covering (0.65, 1.85) on `hip_roll` eliminates policy over-abduction ("外撇") on real hardware.
    kp_scale_legs_range: tuple[float, float] | None = (0.55, 1.20)                # Per-episode Kp multiplier for leg joints (None=off)
    kp_scale_hip_roll_range: tuple[float, float] | None = (0.65, 1.85)            # Per-episode Kp multiplier for left/right_hip_roll
    kp_scale_others_range: tuple[float, float] | None = (0.75, 1.20)              # Per-episode Kp multiplier for arms + head (None=off)
    kp_scale_nominal_prob: float = 0.2                                            # Fraction of envs pinned to nominal 1.0x Kp
    # Upper bound 1.65 covers loaded knee/hip gear stiction observed in real capture.
    bam_friction_range: tuple[float, float] = (0.80, 1.65)                        # BAM internal motor/gear friction scale range
    foot_friction: FootFrictionDrCfg = field(default_factory=FootFrictionDrCfg)   # Sole/floor sliding + torsional friction DR
    # Floor contact compliance solref=(timeconst, dampratio) DR: covers hard tile (0.005, 0.4) to soft mat (0.02, 1.0).
    foot_solref_tc_range: tuple[float, float] | None = (0.005, 0.020)             # Sole solref timeconst range (s)
    foot_solref_dr_range: tuple[float, float] | None = (0.40, 1.00)               # Sole solref dampratio range
    foot_solref_nominal_prob: float = 0.2                                         # Fraction pinned to nominal (0.01, 0.7)
    # Per-axis (x, y, z) trunk CoM offset half-width in meters; covers real +15..18mm forward & +20..25mm higher CoM.
    base_com_range_m: float | tuple[float, float, float] = (0.022, 0.015, 0.025)  # Trunk CoM offset half-width (x, y, z) in meters
    body_mass_scale_range: tuple[float, float] | None = (0.90, 1.20)              # Whole-body link mass scale range centered on 1.160 kg real hardware
    # Principal inertia scale DR around 1.160 kg MJCF inertia (covers battery/board peripheral distribution).
    body_inertia_scale_range: tuple[float, float] | None = (0.80, 2.20)           # Whole-body inertia scale range (None=off)
    body_inertia_nominal_prob: float = 0.2                                        # Fraction pinned to nominal 1.0x inertia
    slop: SlopDrCfg = field(default_factory=SlopDrCfg)                            # Joint encoder zero-offset & mechanical slop DR
    push_interval_s: tuple[float, float] | None = (1.5, 3.0)                      # Random push interval range in seconds (None=off)
    push_vel_xy_m_s: float = 0.16                                                 # Max horizontal velocity impulse per push (m/s)

    def resolved_base_com_ranges(self) -> tuple[float, float, float]:
        """Return per-axis (x, y, z) CoM offset half-widths in meters."""
        r = self.base_com_range_m
        if isinstance(r, (tuple, list)):
            if len(r) != 3:
                raise ValueError(f"base_com_range_m tuple must have 3 elements (x, y, z), got {r!r}")
            return (float(r[0]), float(r[1]), float(r[2]))
        v = float(r)
        return (v, v, v)


@dataclass(frozen=True)
class ResetPerturbCfg:
    pose_x: tuple[float, float] = (-0.03, 0.03)               # Initial root X position perturbation (m)
    pose_y: tuple[float, float] = (-0.03, 0.03)               # Initial root Y position perturbation (m)
    pose_z: tuple[float, float] = (-0.01, 0.01)               # Initial root Z height perturbation (m)
    pose_roll: tuple[float, float] = (-0.20, 0.20)            # Initial root roll perturbation (rad, ~+-11.5 deg; teaches OOD edge-tip recovery)
    pose_pitch: tuple[float, float] = (-0.20, 0.20)           # Initial root pitch perturbation (rad, ~+-11.5 deg)
    pose_yaw: tuple[float, float] = (-0.20, 0.20)             # Initial root yaw perturbation (rad, ~+-11.5 deg)
    vel_x: tuple[float, float] = (-0.10, 0.10)                # Initial root linear velocity X perturbation (m/s)
    vel_y: tuple[float, float] = (-0.10, 0.10)                # Initial root linear velocity Y perturbation (m/s)
    vel_z: tuple[float, float] = (-0.05, 0.05)                # Initial root linear velocity Z perturbation (m/s)
    vel_roll: tuple[float, float] = (-0.55, 0.55)             # Initial root angular velocity roll perturbation (rad/s)
    vel_pitch: tuple[float, float] = (-0.55, 0.55)            # Initial root angular velocity pitch perturbation (rad/s)
    vel_yaw: tuple[float, float] = (-0.30, 0.30)              # Initial root angular velocity yaw perturbation (rad/s)
    joint_position_range: tuple[float, float] = (-0.08, 0.08) # Initial per-joint angle perturbation (rad, ~+-4.6 deg)
    cold_start_prob: float = 0.15                             # Prob. of stationary frame-0 cold start (zero vel, damped noise)

    def pose_range_dict(self) -> dict[str, tuple[float, float]]:
        return {
            "x": self.pose_x,
            "y": self.pose_y,
            "z": self.pose_z,
            "roll": self.pose_roll,
            "pitch": self.pose_pitch,
            "yaw": self.pose_yaw,
        }

    def velocity_range_dict(self) -> dict[str, tuple[float, float]]:
        return {
            "x": self.vel_x,
            "y": self.vel_y,
            "z": self.vel_z,
            "roll": self.vel_roll,
            "pitch": self.vel_pitch,
            "yaw": self.vel_yaw,
        }


@dataclass(frozen=True)
class DeploymentDrCfg:
    """WorldModelEnv / Actor-side deployment fault & sensor DR (never corrupts WM MSE)."""

    wm_action_drop_prob: float = 0.12
    wm_frame_skip_prob: float = 0.05
    actor_imu_lag_max: int = 1
    actor_gyro_gain_range: tuple[float, float] = (0.85, 1.25)
    # Static IMU mounting / floor tilt (pitch/roll) & thermal gyro zero-bias DR.
    actor_imu_mount_tilt_deg: float = 3.0
    actor_gyro_bias_rad_s: float = 0.05
    actor_yaw_drift_rad: float = 0.35
    actor_proprio_noise_scale: float = 1.6
    # With `joint_vel_source="encoder_fd"`, the 10 ms midpoint lag is modeled explicitly by (q[t]-q[t-1])/dt;
    # keep light residual scale DR (and `actor_jvel_lag_max` overridable for legacy 0x3A "servo" mode).
    actor_jvel_lag_max: int = 0
    actor_jvel_scale_range: tuple[float, float] = (0.95, 1.05)


@dataclass(frozen=True)
class RandomizationCfg:
    """Active domain randomization bundle for SuperMimic training."""

    physics: PhysicsDrCfg = field(default_factory=PhysicsDrCfg)
    reset: ResetPerturbCfg = field(default_factory=ResetPerturbCfg)
    deployment: DeploymentDrCfg = field(default_factory=DeploymentDrCfg)

    def to_dict(self) -> dict:
        return asdict(self)


RANDOMIZATION = RandomizationCfg()
