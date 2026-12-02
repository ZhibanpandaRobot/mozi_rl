"""Pure-Python SuperMimic training configuration for MOZI V1.0.

Single active training configuration combining `ACTUATOR`, `RANDOMIZATION`,
`REWARD`, `AlgoCfg`, and default CLI launch settings (`TrainLaunchCfg`).
Zero torch / mjlab / mujoco imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from .actuator_cfg import ACTUATOR, ActuatorCfg, min_action_history_len
from .asset_cfg import DECIMATION, asset_summary
from .randomization_cfg import RANDOMIZATION, RandomizationCfg
from .reward_cfg import REWARD, TrackingRewardCfg


@dataclass(frozen=True)
class AlgoCfg:
    """World model, actor/critic architecture, termination, and task-mix settings."""

    representation: str = "gencoord"
    # World model action-history length K: None = auto-compute from `actuator.delay_max_lag`.
    action_history_len: int | None = None
    # Actor proprio history window length H (in 50 Hz policy steps; 8 = 160 ms covers 2x servo step response).
    actor_history_len: int = 8
    actor_obs_mode: str = "proprio"
    # Heading-free anchor orientation ("current": frame 0 aligned to robot yaw -> zero open-loop yaw drift; "none": legacy).
    anchor_ori_yaw_align: str = "current"
    # Joint velocity channel ("encoder_fd": 20 ms encoder finite-diff matching 100 Hz runtime; "servo": legacy 0x3A).
    joint_vel_source: str = "encoder_fd"
    include_velocity_task: bool = False
    slot_mix: tuple[tuple[str, float], ...] = (("motion", 1.0),)
    wm_horizon: int = 12
    policy_horizon: int = 16
    wm_hidden_dims: tuple[int, ...] = (512, 512, 512)
    actor_hidden_dims: tuple[int, ...] = (512, 512)
    critic_hidden_dims: tuple[int, ...] = (512, 512)
    latent_dim: int = 64
    # Compact temporal history encoder + training-only RMA privileged SimContext prediction head (0 disables).
    history_encoder_dim: int = 128
    priv_aux_weight: float = 0.05
    # CAPS spatial smoothness penalty: suppresses sensor-noise & OOD-tilt limit-cycle whips
    # without penalizing legitimate motion tracking.
    caps_spatial_weight: float = 0.35
    caps_noise_scale: float = 0.5
    latent_bc_weight: float = 1.0
    anchor_pos_threshold: float = 0.12
    anchor_ori_threshold: float = 0.80
    termination_softness: float = 0.10
    soft_limit_margin_deg: float = 5.0
    use_mozi_reward_scale: bool = True
    reward_profile: str = "sim2real"

    def slot_mix_dict(self) -> dict[str, float]:
        return dict(self.slot_mix)

    def to_dict(self, *, resolved_action_history_len: int | None = None) -> dict:
        d = asdict(self)
        d["slot_mix"] = self.slot_mix_dict()
        if resolved_action_history_len is not None:
            d["action_history_len"] = resolved_action_history_len
        return d


@dataclass(frozen=True)
class TrainLaunchCfg:
    """Default training launch & runner parameters (overridable via `train.py` CLI)."""

    default_recipe: str = "gencoord-moziv1"
    # Optional CLI-level delay overrides (None = use `configs/actuator_cfg.py::ACTUATOR`).
    delay_min_lag: int | None = None
    delay_max_lag: int | None = None
    delay_nominal_lag: int | None = None
    delay_nominal_prob: float | None = None
    cyclic: bool = True
    num_envs: int = 2048
    iterations: int = 10000
    buffer_size: int = 500
    wm_batch_size: int = 2048
    wm_num_batches: int = 10
    policy_batch_size: int = 2048
    # 24.0 with wm_horizon=12 keeps the exact 0.40 updates/iter (= 2000 WM/Policy updates per 5000 iters @ 4096 envs).
    replay_ratio: float = 24.0
    save_interval: int = 1000
    log_interval: int = 20
    seed: int = 42
    min_free_vram_gb: float = 6.0


DEFAULT_TRAIN_LAUNCH = TrainLaunchCfg()


@dataclass(frozen=True)
class SuperMimicRecipe:
    """Composite training config combining actuator, randomization, reward, and algorithm."""

    name: str = "gencoord-moziv1"
    actuator: ActuatorCfg = field(default_factory=lambda: ACTUATOR)
    randomization: RandomizationCfg = field(default_factory=lambda: RANDOMIZATION)
    reward: TrackingRewardCfg = field(default_factory=lambda: REWARD)
    algo: AlgoCfg = field(default_factory=AlgoCfg)

    @property
    def action_history_len(self) -> int:
        if self.algo.action_history_len is not None:
            return int(self.algo.action_history_len)
        return min_action_history_len(self.actuator.delay_max_lag, DECIMATION)

    def __getattr__(self, name: str):
        """Read-only backward-compatible lookup for legacy flat recipe field names."""
        if name == "foot_friction_bimodal":
            return self.randomization.physics.foot_friction.bimodal
        if name == "knee_ankle_slop_dr":
            return self.randomization.physics.slop.enabled
        for sub in (
            self.algo,
            self.actuator,
            self.randomization.physics,
            self.randomization.reset,
            self.randomization.deployment,
        ):
            if hasattr(sub, name):
                return getattr(sub, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def resolved_delay_nominal_lag(self) -> int:
        return self.actuator.resolved_delay_nominal_lag()

    def slot_mix_dict(self) -> dict[str, float]:
        return self.algo.slot_mix_dict()

    def with_overrides(
        self,
        *,
        delay_min_lag: int | None = None,
        delay_max_lag: int | None = None,
        delay_nominal_lag: int | None = None,
        delay_nominal_prob: float | None = None,
        kp_fw_legs: float | None = None,
        kp_fw_others: float | None = None,
        action_history_len: int | None = None,
        wm_action_drop_prob: float | None = None,
        wm_frame_skip_prob: float | None = None,
        actor_imu_lag_max: int | None = None,
        actor_jvel_lag_max: int | None = None,
        auto_resize_action_history: bool = True,
    ) -> SuperMimicRecipe:
        """Return a validated copy with optional CLI/programmatic overrides applied."""
        act, rand, algo = self.actuator, self.randomization, self.algo

        if any(
            v is not None
            for v in (delay_min_lag, delay_max_lag, delay_nominal_lag, delay_nominal_prob)
        ):
            d_min = act.delay_min_lag if delay_min_lag is None else int(delay_min_lag)
            d_max = act.delay_max_lag if delay_max_lag is None else int(delay_max_lag)
            if d_min < 0 or d_max < d_min:
                raise ValueError(f"Invalid delay lag range: min={d_min}, max={d_max}")
            if delay_nominal_lag is not None:
                d_nom: int | None = int(delay_nominal_lag)
                if not (d_min <= d_nom <= d_max):
                    raise ValueError(
                        f"Invalid delay_nominal_lag={d_nom}: must be inside [{d_min}, {d_max}]"
                    )
            elif act.delay_nominal_lag is not None:
                d_nom = max(d_min, min(d_max, int(act.delay_nominal_lag)))
            else:
                d_nom = None
            nom_prob = (
                act.delay_nominal_prob if delay_nominal_prob is None else float(delay_nominal_prob)
            )
            if not (0.0 <= nom_prob <= 1.0):
                raise ValueError(f"Invalid delay_nominal_prob={nom_prob}: must be in [0.0, 1.0]")
            act = replace(
                act,
                delay_min_lag=d_min,
                delay_max_lag=d_max,
                delay_nominal_lag=d_nom,
                delay_nominal_prob=nom_prob,
            )
            if auto_resize_action_history and delay_max_lag is not None and action_history_len is None:
                algo = replace(algo, action_history_len=min_action_history_len(d_max, DECIMATION))

        if kp_fw_legs is not None or kp_fw_others is not None:
            act = replace(
                act,
                kp_fw_legs=act.kp_fw_legs if kp_fw_legs is None else float(kp_fw_legs),
                kp_fw_others=act.kp_fw_others if kp_fw_others is None else float(kp_fw_others),
            )

        dep = rand.deployment
        if wm_action_drop_prob is not None:
            if not (0.0 <= wm_action_drop_prob <= 1.0):
                raise ValueError("wm_action_drop_prob must be in [0.0, 1.0]")
            dep = replace(dep, wm_action_drop_prob=float(wm_action_drop_prob))
        if wm_frame_skip_prob is not None:
            if not (0.0 <= wm_frame_skip_prob <= 1.0):
                raise ValueError("wm_frame_skip_prob must be in [0.0, 1.0]")
            dep = replace(dep, wm_frame_skip_prob=float(wm_frame_skip_prob))
        if actor_imu_lag_max is not None:
            if actor_imu_lag_max < 0:
                raise ValueError("actor_imu_lag_max must be >= 0")
            dep = replace(dep, actor_imu_lag_max=int(actor_imu_lag_max))
        if actor_jvel_lag_max is not None:
            if actor_jvel_lag_max < 0:
                raise ValueError("actor_jvel_lag_max must be >= 0")
            dep = replace(dep, actor_jvel_lag_max=int(actor_jvel_lag_max))
        if dep is not rand.deployment:
            rand = replace(rand, deployment=dep)

        if action_history_len is not None:
            if action_history_len < 1:
                raise ValueError("action_history_len must be >= 1")
            algo = replace(algo, action_history_len=int(action_history_len))

        return replace(self, actuator=act, randomization=rand, algo=algo)

    def to_dict(self) -> dict:
        """Serialize with backward-compatible top-level keys plus structured `sections`."""
        phys = self.randomization.physics
        dep = self.randomization.deployment
        k = self.action_history_len
        return {
            "name": self.name,
            **self.algo.to_dict(resolved_action_history_len=k),
            "kp_fw_legs": self.actuator.kp_fw_legs,
            "kp_fw_others": self.actuator.kp_fw_others,
            "vin_range": self.actuator.vin_range,
            "delay_min_lag": self.actuator.delay_min_lag,
            "delay_max_lag": self.actuator.delay_max_lag,
            "episode_constant_delay": self.actuator.episode_constant_delay,
            "delay_nominal_lag": self.actuator.delay_nominal_lag,
            "delay_nominal_prob": self.actuator.delay_nominal_prob,
            "delay_step_jitter_max": self.actuator.delay_step_jitter_max,
            "kp_scale_legs_range": phys.kp_scale_legs_range,
            "kp_scale_others_range": phys.kp_scale_others_range,
            "bam_friction_range": phys.bam_friction_range,
            "foot_friction_bimodal": phys.foot_friction.bimodal,
            "foot_solref_tc_range": phys.foot_solref_tc_range,
            "foot_solref_dr_range": phys.foot_solref_dr_range,
            "base_com_range_m": phys.base_com_range_m,
            "body_mass_scale_range": phys.body_mass_scale_range,
            "body_inertia_scale_range": phys.body_inertia_scale_range,
            "knee_ankle_slop_dr": phys.slop.enabled,
            "push_interval_s": phys.push_interval_s,
            "push_vel_xy_m_s": phys.push_vel_xy_m_s,
            "cold_start_prob": self.randomization.reset.cold_start_prob,
            **asdict(dep),
            "sections": {
                "asset": asset_summary(),
                "actuator": self.actuator.to_dict(),
                "randomization": self.randomization.to_dict(),
                "reward": self.reward.to_dict(),
                "algo": self.algo.to_dict(resolved_action_history_len=k),
            },
        }


DEFAULT_RECIPE = "gencoord-moziv1"
TRAIN_CFG = SuperMimicRecipe(name=DEFAULT_RECIPE)
RECIPES: dict[str, SuperMimicRecipe] = {DEFAULT_RECIPE: TRAIN_CFG}


def get_recipe(name: str = DEFAULT_RECIPE) -> SuperMimicRecipe:
    if name not in RECIPES:
        raise ValueError(
            f"Unknown SuperMimic recipe {name!r}; expected one of {sorted(RECIPES)}"
        )
    return RECIPES[name]
