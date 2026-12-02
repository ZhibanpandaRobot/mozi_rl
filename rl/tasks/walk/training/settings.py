"""Final walk settings, independent of CLI parsing and training imports."""

from dataclasses import dataclass, field, fields, is_dataclass


@dataclass(frozen=True)
class GaitConfig:
    knee_stance_max_deg: float = 15.0
    knee_weight: float = -8.0
    arm_gain: float = 0.8
    arm_sigma_deg: float = 6.0
    arm_ema_s: float = 0.5
    arm_weight: float = -0.3
    ramp_iters: int = 500


@dataclass(frozen=True)
class ArmsConfig:
    weight: float = -0.2
    bound_weight: float = -20.0
    sigma_deg: dict = field(default_factory=lambda: {"shoulder_pitch": 20.0, "shoulder_roll": 10.0, "elbow": 10.0})
    arm_envelope_deg: float = 20.0
    shoulder_pitch_envelope_deg: tuple = (-30.0, 30.0)


@dataclass(frozen=True)
class PostureConfig:
    ramp: tuple = (0.4, 0.8, 2.0)
    gate_floor: float = 0.2
    pitch_excess: tuple = (-2.0, 8.0)


@dataclass(frozen=True)
class GapConfig:
    max_deg: float = 6.0
    k_lo: float = 1.5
    k_hi: float = 8.0
    k_start: float = 10.0
    c: float = 0.02
    arm: float = 0.0003
    damp: float = 0.002
    fric: float = 0.002
    stop_rad: float = 0.2
    names: tuple = ("gap_r", "gap_l")


@dataclass(frozen=True)
class TrackingConfig:
    stand_frac: float = 0.25
    stand_reward: float = 2.0
    stand_qd_sigma: float = 1.5
    ema_tau_s: float = 0.5
    track_tol: tuple = (0.03, 0.15)
    fine_tol_scale: float = 0.6


@dataclass(frozen=True)
class TurningConfig:
    rot: tuple = (0.25, 0.2, 1.0)
    yaw_tol: tuple = (0.08, 0.25, 1.5)
    spin: float = -0.1
    ramp_iters: int = 1
    std_floor: tuple = (0.07, 0.055)


@dataclass(frozen=True)
class TrackingPenaltiesConfig:
    yaw_coarse: tuple = (0.2, 0.3, 2.0)
    yaw_l1: float = -0.5
    small_progress: tuple = (1.0, 0.15, 0.3)
    hipyaw_relax: float = 0.2
    body_angvel: float = -0.2


@dataclass(frozen=True)
class ContactConfig:
    torsion: tuple = (0.002, 0.02)
    stance_yaw: tuple = (-10.0, 0.035)
    heading_hold: tuple = (0.3, 0.5)
    sole_flat: tuple = (-20.0, 0.3)


@dataclass(frozen=True)
class RewardTuningConfig:
    lin_std2: float = 0.06
    lin_weight: float = 3.0
    fine_lin_weight: float = 2.0
    yaw_fine_std2: float = 0.15
    yaw_fine_weight: float = 1.5
    l1_weight: float = -0.5
    halve: tuple = ("action_reversal", "hip_yaw_reversal", "angular_momentum")
    halve_factor: float = 0.5


@dataclass(frozen=True)
class ObservationsConfig:
    hipyaw_dev_relax: float = 0.2
    qd_noise: tuple = (0.8, 500.0)
    fall_penalty: float = -5.0


@dataclass(frozen=True)
class YawConfig:
    yaw_deadzone: float = 0.2


@dataclass(frozen=True)
class StanceConfig:
    width: tuple = (-40.0, 0.085, 0.11, 0.03)
    toe: float = -30.0
    air: tuple = (0.125, 0.45, 0.7, 0.125, 0.3)
    flight: float = -4.0
    ramp_iters: int = 500


@dataclass(frozen=True)
class SlowGaitConfig:
    sensor: str = "feet_ground_contact"
    settle_s: float = 0.6
    debounce_s: float = 0.05
    metric_band: tuple = (0.02, 0.12)


@dataclass(frozen=True)
class LateralConfig:
    lift: tuple = (-1.5, 0.025, 1.5)
    close: tuple = (-0.3, 0.1, 0.02, 3.0)
    drag: tuple = (-1.0, 0.9, 0.08)
    early: tuple = (-0.75, 2.0, 5.5, 2.2, 0.6, 300.0)
    cmd: tuple = (0.15, 0.2, 0.03, 0.05, 0.15)
    ramp_iters: float = 300.0
    vy_min: float = 0.03
    vx_max: float = 0.02
    wz_max: float = 0.2
    settle_s: float = 0.6


@dataclass(frozen=True)
class SoftLimitsConfig:
    weight: float = -2.0
    quad: float = 20.0
    table: str = "current"


@dataclass(frozen=True)
class ImuConfig:
    gyro_bias: float = 0.03
    mount_deg: float = 2.0
    nominal_p: float = 0.2


@dataclass(frozen=True)
class FrictionConfig:
    start: tuple = (0.8, 1.3)
    wide: tuple = (0.8, 1.3)
    distribution: str = "measured-bimodal"


@dataclass(frozen=True)
class StrengthConfig:
    legs: float = 12.4
    others: float = 5.0
    leg_dr: tuple = (0.85, 1.6)
    roll_dr: tuple = (0.8, 1.5)
    nominal_p: float = 0.2


@dataclass(frozen=True)
class ImuDelayConfig:
    base_ang_vel: tuple = (0, 0)
    projected_gravity: tuple = (0, 0)
    update_period: int = 64


@dataclass(frozen=True)
class FineTrackingConfig:
    lin_weight: float = 1.0
    yaw_std2: float = 0.05
    yaw_weight: float = 0.5


@dataclass(frozen=True)
class SlowCommandsConfig:
    fraction: float = 0.3
    forward: float = 0.5
    backward: float = 0.25
    lateral: float = 0.25
    speed: tuple = (0.02, 0.25)
    lateral_speed: tuple = (0.02, 0.15)
    low_p: float = 0.6
    low_mid: float = 0.12


@dataclass(frozen=True)
class GateConfig:
    recover: float = 0.9
    max_wait_iters: int = 1000
    ema: float = 0.01


@dataclass(frozen=True)
class InitialGaitConfig:
    air_time: tuple = (0.125, 0.3)
    swing_target: float = 0.025
    swing_weight: float = -8.0
    clearance_target: float = 0.025
    fine_lin_std2: float = 0.03


@dataclass(frozen=True)
class HeadingConfig:
    K: float = 1.5
    W: float = 0.5
    offset: float = 0.35
    heading_std2: float = 0.05
    start_speed: tuple = (0.15, 0.25)
    start_forward: float = 0.8


@dataclass(frozen=True)
class WalkConfig:
    """One final recipe; scratch/continuation control ramps, not experiment selection."""

    from_scratch: bool = True
    iterations: int = 25000
    resume_iteration: int = 0
    iteration_scale: float = 1.0
    steps_per_iter: int = 24
    extra: tuple = ("action_acc", "joint_vel_change", "action_reversal", "joint_reversal", "hip_yaw_reversal")
    soft_limits: SoftLimitsConfig = field(default_factory=SoftLimitsConfig)
    offset_groups: dict = field(
        default_factory=lambda: {
            "pitch": {
                "joints": ("right_knee", "left_knee", "right_ankle_pitch", "left_ankle_pitch"),
                "types": (0, 0, 1, 1),
                "lo": -0.10471975511965978,
                "hi": 0.05235987755982989,
                "side": 0.03490658503988659,
                "drift": 0.026179938779914945,
            },
            "roll": {
                "joints": ("right_ankle_roll", "left_ankle_roll", "right_hip_roll", "left_hip_roll"),
                "types": (0, 0, 1, 1),
                "lo": -0.05235987755982989,
                "hi": 0.05235987755982989,
                "side": 0.026179938779914945,
                "drift": 0.008726646259971648,
            },
        }
    )
    offset_nominal_p: float = 0.2
    offset_nominal: float = 0.008726646259971648
    offset_drift_s: tuple = (2.0, 4.0)
    imu: ImuConfig = field(default_factory=ImuConfig)
    friction: FrictionConfig = field(default_factory=FrictionConfig)
    push_angular: float = 0.5
    scales: tuple = ("pitch", "roll", "imu", "latency", "strength")
    strength: StrengthConfig = field(default_factory=StrengthConfig)
    imu_delay: ImuDelayConfig = field(default_factory=ImuDelayConfig)
    fine_tracking: FineTrackingConfig = field(default_factory=FineTrackingConfig)
    slow_commands: SlowCommandsConfig = field(default_factory=SlowCommandsConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    initial_gait: InitialGaitConfig = field(default_factory=InitialGaitConfig)
    smoothing: dict = field(
        default_factory=lambda: {
            "action_rate_l2": (-0.1, -0.3),
            "action_acc": (0.0, -1.0),
            "joint_vel_change": (0.0, -2e-06),
            "body_ang_vel": (-0.05, -0.2),
        }
    )
    reversals: dict = field(
        default_factory=lambda: {
            "action_reversal": (0.0, -25.0),
            "joint_reversal": (0.0, -3.0),
            "hip_yaw_reversal": (0.0, -40.0),
        }
    )
    momentum: dict = field(default_factory=lambda: {"angular_momentum": (-0.02, -300.0)})
    heading: HeadingConfig = field(default_factory=HeadingConfig)
    gait: GaitConfig = field(default_factory=GaitConfig)
    arms: ArmsConfig = field(default_factory=ArmsConfig)
    std: float = 0.5
    entropy: float = 0.004
    reset_std: float = 0.07
    swing_w: float = 2.0
    foot_target: float = 0.02
    posture: PostureConfig = field(default_factory=PostureConfig)
    gap: GapConfig = field(default_factory=GapConfig)
    upright_pitch: float = 3.0
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    turning: TurningConfig = field(default_factory=TurningConfig)
    tracking_penalties: TrackingPenaltiesConfig = field(default_factory=TrackingPenaltiesConfig)
    contact: ContactConfig = field(default_factory=ContactConfig)
    leg_margin: float = 14.0
    arm_margin: float = 30.0
    bound_penalty: float = -1.0
    observations: ObservationsConfig = field(default_factory=ObservationsConfig)
    yaw: YawConfig = field(default_factory=YawConfig)
    stance: StanceConfig = field(default_factory=StanceConfig)
    slow_gait: SlowGaitConfig = field(default_factory=SlowGaitConfig)
    lateral: LateralConfig = field(default_factory=LateralConfig)
    lat_ring: int = 8
    lat_max_lag: int = 40
    near_hard_deg: float = 5.0
    reward_tuning: RewardTuningConfig = field(default_factory=RewardTuningConfig)

    def __post_init__(self):
        if self.iterations < 1 or self.resume_iteration < 0 or self.iteration_scale <= 0:
            raise ValueError("Invalid walk training progress or curriculum scale")


def configuration_snapshot(value):
    """Record configuration without serializing callback owners or runtime caches."""
    if is_dataclass(value) and (not isinstance(value, type)):
        return {item.name: configuration_snapshot(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {key: configuration_snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [configuration_snapshot(item) for item in value]
    if callable(value):
        return f"{value.__module__}:{value.__qualname__}"
    return value
