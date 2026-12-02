"""Offline-first joint World-Model + BPTT Actor-Critic training runner for MOZI V1.0.

Ported and adapted from HybridRobotics/supermimic
(`src/supermimic/runners/supermimic_runner.py`, Apache License 2.0).

Local adaptations:
- Offline-first logging (`metrics.jsonl` + TensorBoard + `run_dir` checkpoints);
  W&B is opt-in (`use_wandb=False` by default).
- Full BAM 50ms latency support via `action_history_len` ring buffer tracked
  during real sim collection and passed into `ReplayBuffer` -> `WorldModelLearner`
  -> `WorldModelEnv`.
- Wires MOZI V1.0 `obs_joint_indices=robot.POLICY_IN_TREE_IDX` (19-DoF C-order
  physics -> 19-DoF Policy A-order actor proprio & goal content, including `head`) and MOZI reward scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING, Literal

import torch
from tensordict import TensorDict

from .. import robot
from ..envs.world_model_env import WorldModelEnv, sample_start
from ..learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
    BpttPolicyLearner,
    BpttPolicyLearnerCfg,
)
from ..learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from ..models import Dynamics, MultiEncoderAE, build_mlp, roll_action_history
from ..configs.reward_cfg import resolve_tracking_reward_cfg
from ..configs.train_cfg import DEFAULT_RECIPE, SuperMimicRecipe, get_recipe
from ..replay_buffer import FieldSpec, ReplayBuffer
from ..representations import (
    StateRepresentation,
    apply_loop_transform_to_aux,
    create_representation,
)
from ..sim_context import SimContext
from ..tasks.task_spec import (
    TasksCfg,
    build_actor_obs_td,
    mozi_velocity_task_cfg,
    resolve_task_specs,
)
from ..utils.helpers import extract_action_scale_offset, unpack_obs_dims
from ..utils.logger import Logger
from .exporter import export_actor_as_onnx
from .reset_sampling import ReturnSampler, ReturnSamplerCfg

if TYPE_CHECKING:
    from mjlab.rl import RslRlVecEnvWrapper


@dataclass
class SuperMimicRunnerCfg:
    run_name: str | None = None
    run_dir: str | None = None
    use_wandb: bool = False
    wandb_project: str = "mozi_supermimic"
    load_world_model: str | None = None
    resume_dir: str | None = None
    buffer_size: int = 1000
    representation: str = "gencoord"
    actor_obs: str = "proprio"
    anchor_ori_yaw_align: str = "none"
    joint_vel_source: str = "servo"
    log_interval: int = 1
    save_interval: int = 500
    history_length: int = 4
    action_history_len: int = 4
    termination_softness: float = 0.10
    soft_limit_margin_deg: float = 5.0
    use_mozi_reward_scale: bool = True
    reward_profile: str = "mozi"
    wm_action_drop_prob: float = 0.0
    wm_frame_skip_prob: float = 0.0
    actor_imu_lag_max: int = 0
    actor_gyro_gain_range: tuple[float, float] = (1.0, 1.0)
    actor_imu_mount_tilt_deg: float = 0.0
    actor_gyro_bias_rad_s: float = 0.0
    actor_yaw_drift_rad: float = 0.0
    actor_proprio_noise_scale: float = 1.0
    actor_jvel_lag_max: int = 0
    actor_jvel_scale_range: tuple[float, float] = (1.0, 1.0)
    dynamics_hidden_dims: tuple[int, ...] = (512, 512, 512)
    wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
    max_iterations: int = 5000
    replay_ratio: float = 16.0
    latent_dim: int = 64
    history_encoder_dim: int = 0
    priv_aux_weight: float = 0.0
    actor_hidden_dims: tuple[int, ...] = (512, 512)
    critic_hidden_dims: tuple[int, ...] = (512, 512)
    latent_bc_weight: float = 1.0
    tasks: TasksCfg = field(
        default_factory=lambda: TasksCfg(
            velocity=mozi_velocity_task_cfg(), include_velocity=False
        )
    )
    slot_mix: dict[str, float] = field(default_factory=lambda: {"motion": 1.0})
    policy: BpttPolicyLearnerCfg | ActorCriticPolicyLearnerCfg = field(
        default_factory=lambda: ActorCriticPolicyLearnerCfg(horizon=16)
    )
    sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
    return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)

    @classmethod
    def from_recipe(
        cls,
        recipe: str | SuperMimicRecipe = DEFAULT_RECIPE,
        *,
        max_iterations: int = 5000,
        save_interval: int = 500,
        log_interval: int = 1,
        run_dir: str | None = None,
        run_name: str | None = None,
    ) -> SuperMimicRunnerCfg:
        rec = get_recipe(recipe) if isinstance(recipe, str) else recipe
        algo = rec.algo
        deploy = rec.randomization.deployment
        return cls(
            run_name=run_name or rec.name,
            run_dir=run_dir,
            representation=algo.representation,
            actor_obs=algo.actor_obs_mode,
            anchor_ori_yaw_align=algo.anchor_ori_yaw_align,
            joint_vel_source=algo.joint_vel_source,
            history_length=algo.actor_history_len,
            action_history_len=rec.action_history_len,
            termination_softness=algo.termination_softness,
            soft_limit_margin_deg=algo.soft_limit_margin_deg,
            use_mozi_reward_scale=algo.use_mozi_reward_scale,
            reward_profile=algo.reward_profile,
            wm_action_drop_prob=deploy.wm_action_drop_prob,
            wm_frame_skip_prob=deploy.wm_frame_skip_prob,
            actor_imu_lag_max=deploy.actor_imu_lag_max,
            actor_gyro_gain_range=deploy.actor_gyro_gain_range,
            actor_imu_mount_tilt_deg=deploy.actor_imu_mount_tilt_deg,
            actor_gyro_bias_rad_s=deploy.actor_gyro_bias_rad_s,
            actor_yaw_drift_rad=deploy.actor_yaw_drift_rad,
            actor_proprio_noise_scale=deploy.actor_proprio_noise_scale,
            actor_jvel_lag_max=deploy.actor_jvel_lag_max,
            actor_jvel_scale_range=deploy.actor_jvel_scale_range,
            dynamics_hidden_dims=algo.wm_hidden_dims,
            wm=WorldModelLearnerCfg(horizon=algo.wm_horizon),
            max_iterations=max_iterations,
            save_interval=save_interval,
            log_interval=log_interval,
            latent_dim=algo.latent_dim,
            history_encoder_dim=algo.history_encoder_dim,
            priv_aux_weight=algo.priv_aux_weight,
            actor_hidden_dims=algo.actor_hidden_dims,
            critic_hidden_dims=algo.critic_hidden_dims,
            latent_bc_weight=algo.latent_bc_weight,
            tasks=TasksCfg(
                velocity=mozi_velocity_task_cfg(),
                include_velocity=algo.include_velocity_task,
            ),
            slot_mix=algo.slot_mix_dict(),
            policy=ActorCriticPolicyLearnerCfg(
                horizon=algo.policy_horizon,
                caps_spatial_weight=algo.caps_spatial_weight,
                caps_noise_scale=algo.caps_noise_scale,
            ),
        )


@dataclass
class WorldModel:
    """World model bundle + env dimensions that sized it."""

    representation: StateRepresentation
    dynamics: Dynamics
    sim_context: SimContext
    num_goals: int
    num_actions: int

    def bundle(self) -> dict:
        return {
            "dynamics": self.dynamics.state_dict(),
            "sim_context": self.sim_context.state_dict(),
            "action_history_len": self.dynamics.action_history_len,
        }

    def load_bundle(self, bundle: dict) -> None:
        self.dynamics.load_state_dict(bundle["dynamics"])
        self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(
    cfg: SuperMimicRunnerCfg, env: RslRlVecEnvWrapper, device: str
) -> WorldModel:
    """Construct representation, SimContext, and Dynamics sized by `env` and `cfg`."""
    if cfg.history_length > 1 and cfg.actor_obs != "proprio":
        raise RuntimeError("history_length > 1 requires actor_obs='proprio'")

    obs, _ = env.reset()
    num_full_state, num_goals = unpack_obs_dims(obs)
    num_actions = env.num_actions

    print(
        f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}, "
        f"Actions: {num_actions}, Action History K={cfg.action_history_len}"
    )

    sim_context = SimContext.from_env(env.unwrapped, allow_empty=True)
    sim_ctx_dim = sim_context.output_dim
    print(
        f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
    )

    default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
    reward_cfg = resolve_tracking_reward_cfg(
        cfg.reward_profile, use_mozi_reward_scale=cfg.use_mozi_reward_scale
    )
    representation = create_representation(
        cfg.representation,
        num_full_state,
        num_actions,
        env.unwrapped.step_dt,
        env.unwrapped.cfg.decimation,
        default_joint_pos,
        actor_obs_mode=cfg.actor_obs,
        obs_joint_indices=robot.POLICY_IN_TREE_IDX,
        reward_cfg=reward_cfg,
        proprio_noise_scale=cfg.actor_proprio_noise_scale,
        soft_limit_margin_deg=cfg.soft_limit_margin_deg,
        anchor_ori_yaw_align=cfg.anchor_ori_yaw_align,
        joint_vel_source=cfg.joint_vel_source,
    ).to(device)
    representation.bind(env.unwrapped, sim_context)

    print(
        f"[INFO] Representation: {cfg.representation} "
        f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
        f"pred={representation.prediction_dim}, actor_proprio={representation.proprio_obs_dim(num_actions)})"
    )

    action_scale, action_offset = extract_action_scale_offset(env)
    dynamics = Dynamics(
        representation,
        num_actions,
        sim_ctx_dim,
        action_scale,
        action_offset,
        hidden_dims=cfg.dynamics_hidden_dims,
        action_history_len=cfg.action_history_len,
    ).to(device)

    return WorldModel(
        representation=representation,
        dynamics=dynamics,
        sim_context=sim_context,
        num_goals=num_goals,
        num_actions=num_actions,
    )


def build_actor(
    cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> MultiEncoderAE:
    representation = wm.representation
    obs_dim = (
        representation.rep_state_dim
        if cfg.actor_obs == "rep_state"
        else representation.proprio_obs_dim(wm.num_actions)
    )
    actor = MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=wm.num_actions,
        task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
        slot_mix=cfg.slot_mix,
        latent_dim=cfg.latent_dim,
        hidden_dims=cfg.actor_hidden_dims,
        latent_bc_weight=cfg.latent_bc_weight,
        history_length=cfg.history_length,
        history_encoder_dim=cfg.history_encoder_dim,
        sim_ctx_dim=wm.sim_context.output_dim,
        priv_aux_weight=cfg.priv_aux_weight,
    ).to(device)
    # Initialize decoder head strictly inside active interior of one-sided 0-bounded joints
    # (knees [0,+130deg], shoulder_roll [0,+180]/[-180,0]) so random init never traps a joint
    # in the hard-clipped dead zone where the World Model sees zero Jacobian.
    final_linear = next(
        (m for m in reversed(list(actor.decoder.modules())) if isinstance(m, torch.nn.Linear)),
        None,
    )
    if final_linear is not None and final_linear.out_features == len(robot.JOINTS):
        with torch.no_grad():
            final_linear.weight.mul_(0.1)
            final_linear.bias.zero_()
            hlims = robot.policy_hard_limits()
            for i, jn in enumerate(robot.JOINTS):
                lo, hi = hlims[jn]
                if abs(lo) < 1e-4 and hi > 0.2:
                    final_linear.bias[i] = 0.25
                elif abs(hi) < 1e-4 and lo < -0.2:
                    final_linear.bias[i] = -0.25
    return actor


class Ratio:
    """Rate controller returning how many learner updates to run at each env step."""

    def __init__(self, ratio: float) -> None:
        self._ratio = ratio
        self._prev: int | None = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self._ratio == 0:
            return 0
        if self._ratio < 0:
            return 1
        if self._prev is None:
            self._prev = step
            return 1
        repeats = int((step - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


class SuperMimicRunner:
    """Co-trains the differentiable world model and BPTT multi-encoder actor."""

    def __init__(
        self,
        env: RslRlVecEnvWrapper,
        cfg: SuperMimicRunnerCfg,
        *,
        log_dir: Path | str | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.device = device
        self.log_dir = Path(log_dir) if log_dir is not None else self._default_log_dir()
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._init_common()
        self._init_policy()
        self._load_optional_checkpoints()

        self.logger = Logger(
            run_name=cfg.run_name or self.log_dir.name,
            num_envs=env.num_envs,
            max_episode_length=env.max_episode_length,
            device=device,
            log_dir=self.log_dir,
            use_tensorboard=True,
            use_wandb=cfg.use_wandb,
        )

    def _default_log_dir(self) -> Path:
        if self.cfg.run_dir:
            return Path(self.cfg.run_dir)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return robot.ROOT / "rl" / "runs" / f"{ts}_supermimic"

    def _init_common(self) -> None:
        wm = build_world_model(self.cfg, self.env, self.device)
        self._wm = wm
        self._representation = wm.representation
        self._dynamics = wm.dynamics
        self._sim_context = wm.sim_context
        self._num_goals = wm.num_goals
        self._num_actions = wm.num_actions

        self.action_manager = self.env.unwrapped.action_manager
        self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
        self.motion = self.motion_cmd.motion

        self.replay_buffer = ReplayBuffer(
            schema=self._buffer_schema(),
            buffer_size=self.cfg.buffer_size,
            num_envs=self.env.num_envs,
            device=self.device,
        )
        self.world_model_learner = WorldModelLearner(
            self._dynamics, self._representation, self.cfg.wm, device=self.device
        )

        self._pending_norm_updates: list[tuple] = []
        self._sim_history: torch.Tensor | None = None
        self._sim_action_history: torch.Tensor | None = None
        self._collection_steps: int = 0
        self._warmup_excite_steps: int = 300
        hlims = robot.policy_hard_limits()
        scales = robot.ACTION_SCALE
        self._valid_act_lo = torch.tensor(
            [max(-robot.ACTION_CLIP, hlims[n][0] / scales[n]) for n in robot.JOINTS],
            device=self.device,
            dtype=torch.float32,
        )
        self._valid_act_hi = torch.tensor(
            [min(robot.ACTION_CLIP, hlims[n][1] / scales[n]) for n in robot.JOINTS],
            device=self.device,
            dtype=torch.float32,
        )
        self._act_scale_vec = torch.tensor(
            [scales[n] for n in robot.JOINTS], device=self.device, dtype=torch.float32
        )
        self._policy_in_tree_idx = torch.tensor(
            robot.POLICY_IN_TREE_IDX, device=self.device, dtype=torch.long
        )
        self._pos_zero_bounded = (self._valid_act_lo.abs() < 1e-4) & (self._valid_act_hi > 0.2)
        self._neg_zero_bounded = (self._valid_act_hi.abs() < 1e-4) & (self._valid_act_lo < -0.2)

    def _init_policy(self) -> None:
        actor = build_actor(self.cfg, self._wm, self.device)
        self._active_task_specs = [
            ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
        ]

        critic_input_dim = (
            self._representation.rep_state_dim
            + self._num_goals
            + self._sim_context.output_dim
        )
        critic = build_mlp(
            critic_input_dim,
            self.cfg.critic_hidden_dims,
            output_dim=1,
        ).to(self.device)

        self.wm_env = WorldModelEnv(
            dynamics=self._dynamics,
            representation=self._representation,
            env=self.env,
            task_specs=self._active_task_specs,
            history_length=self.cfg.history_length,
            termination_softness=self.cfg.termination_softness,
            action_drop_prob=self.cfg.wm_action_drop_prob,
            frame_skip_prob=self.cfg.wm_frame_skip_prob,
            imu_lag_max=self.cfg.actor_imu_lag_max,
            gyro_gain_range=self.cfg.actor_gyro_gain_range,
            imu_mount_tilt_deg=self.cfg.actor_imu_mount_tilt_deg,
            gyro_bias_rad_s=self.cfg.actor_gyro_bias_rad_s,
            yaw_drift_rad=self.cfg.actor_yaw_drift_rad,
            jvel_lag_max=self.cfg.actor_jvel_lag_max,
            jvel_scale_range=self.cfg.actor_jvel_scale_range,
        )
        if torch.device(self.device).type == "cuda":
            self.wm_env.step = torch.compile(self.wm_env.step)  # type: ignore[method-assign]
            self.wm_env.reset = torch.compile(self.wm_env.reset)  # type: ignore[method-assign]

        self._configure_reset_sampling()

        policy_cfg = self.cfg.policy
        if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
            self.policy_learner: BpttPolicyLearner = ActorCriticPolicyLearner(
                actor, critic, self.wm_env, policy_cfg, device=self.device
            )
        else:
            self.policy_learner = BpttPolicyLearner(
                actor, self.wm_env, policy_cfg, device=self.device
            )

    def _load_optional_checkpoints(self) -> None:
        if self.cfg.load_world_model:
            p = Path(self.cfg.load_world_model)
            print(f"[INFO] Warm-starting World Model from {p}")
            self._wm.load_bundle(torch.load(p, map_location=self.device, weights_only=False))
        if self.cfg.resume_dir:
            rdir = Path(self.cfg.resume_dir)
            print(f"[INFO] Resuming SuperMimic weights from {rdir}")
            self._wm.load_bundle(
                torch.load(rdir / "world_model.pt", map_location=self.device, weights_only=False)
            )
            self.policy_learner.actor.load_state_dict(
                torch.load(rdir / "actor.pt", map_location=self.device, weights_only=False)
            )
            critic = getattr(self.policy_learner, "critic", None)
            if critic is not None and (rdir / "critic.pt").is_file():
                critic.load_state_dict(
                    torch.load(rdir / "critic.pt", map_location=self.device, weights_only=False)
                )

    def _seed_sim_history(self) -> None:
        if self.cfg.history_length > 1:
            seed = self._representation.add_proprio_noise(
                self.env.get_observations()["actor"].to(self.device)
            )
            self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)
        if self.cfg.action_history_len > 1:
            self._sim_action_history = torch.zeros(
                self.env.num_envs,
                self.cfg.action_history_len,
                self._num_actions,
                device=self.device,
                dtype=torch.float32,
            )

    def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
        if self.cfg.history_length == 1:
            return sensor.unsqueeze(1)
        assert self._sim_history is not None
        return self._sim_history

    def _advance_sim_history(
        self, next_actor: torch.Tensor, raw_actions: torch.Tensor, dones: torch.Tensor
    ) -> None:
        reset_mask = dones.bool()
        if self.cfg.history_length > 1:
            assert self._sim_history is not None
            next_sensor = self._representation.add_proprio_noise(next_actor)
            shifted = torch.cat(
                [self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1
            )
            self._sim_history = torch.where(
                reset_mask.view(-1, 1, 1), next_sensor.unsqueeze(1), shifted
            )
        if self.cfg.action_history_len > 1:
            assert self._sim_action_history is not None
            rolled = roll_action_history(self._sim_action_history, raw_actions)
            self._sim_action_history = torch.where(
                reset_mask.view(-1, 1, 1), torch.zeros_like(rolled), rolled
            )

    @property
    def _stores_actor_obs(self) -> bool:
        return (
            self._representation.actor_obs_mode == "proprio"
            and self.cfg.history_length > 1
        )

    def _buffer_schema(self) -> dict[str, FieldSpec]:
        schema = {
            "state": FieldSpec(self._representation.full_state_dim),
            "action": FieldSpec(self._num_actions),
            "prev_action": FieldSpec(self._num_actions),
            "motion_time": FieldSpec(dtype=torch.long),
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
            "sim_ctx": FieldSpec(self._sim_context.output_dim),
        }
        if self._stores_actor_obs:
            schema["actor_obs"] = FieldSpec(
                self._representation.proprio_obs_dim(self._num_actions)
            )
        if self.cfg.action_history_len > 1:
            schema["action_history"] = FieldSpec(
                self.cfg.action_history_len * self._num_actions
            )
        if getattr(self.motion, "cyclic", False):
            schema["loop_offset"] = FieldSpec(3)
        return schema

    def _configure_reset_sampling(self) -> None:
        self._sampler: ReturnSampler | None = None
        env_mode = self.motion_cmd.cfg.sampling_mode
        expected = (
            "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
        )
        if env_mode != expected:
            raise RuntimeError(
                f"runner sampling_mode={self.cfg.sampling_mode!r} needs motion command in "
                f"{expected!r} mode, got {env_mode!r}"
            )
        if self.cfg.sampling_mode != "return":
            return
        self._sampler = ReturnSampler(
            cfg=self.cfg.return_sampler,
            bin_count=self.motion_cmd.bin_count,
            frame_count=self.motion.time_step_total,
            num_envs=self.env.num_envs,
            max_step_reward=self.wm_env.max_step_reward,
            device=self.device,
        )

    def _build_sim_obs_td(
        self,
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        sim_actor_obs: torch.Tensor,
        motion_times: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> TensorDict:
        proprio = self.cfg.actor_obs == "proprio"
        sensor = self._representation.compute_actor_sensor(
            rep_state,
            sim_ctx,
            aux_state=aux_state,
            sim_actor_obs=sim_actor_obs if proprio else None,
            noisy=proprio,
        )
        goal_aux = aux_state
        if getattr(self.motion, "cyclic", False) and hasattr(self.motion_cmd, "loop_pos_offset"):
            goal_aux = apply_loop_transform_to_aux(
                aux_state,
                self.motion_cmd.loop_pos_offset.to(self.device),
                self.motion_cmd.loop_yaw_offset.to(self.device),
                inverse=True,
            )
        goals = {
            ts.name: ts.extract_training_goal(self.motion, motion_times, goal_aux)
            for ts in self._active_task_specs
        }
        return build_actor_obs_td(goals, self._collection_history(sensor))

    def _step_and_store(
        self,
        actions: torch.Tensor,
        curr_states: torch.Tensor,
        actor_td: TensorDict,
        extra_fields: dict[str, torch.Tensor],
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        motion_times = self.motion_cmd.time_steps.to(self.device).clone()
        raw_actions = actions.detach().clone()
        prev_action = self.action_manager.action.to(self.device).clone()

        next_obs, rewards, dones, extras = self.env.step(actions)
        truncated = extras.get(
            "time_outs",
            torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
        ).to(self.device, dtype=torch.bool)
        terminated = dones.to(self.device, dtype=torch.bool) & ~truncated

        fields: dict[str, torch.Tensor] = {
            "state": curr_states,
            "action": raw_actions,
            "prev_action": prev_action,
            "motion_time": motion_times,
            "terminated": terminated,
            "truncated": truncated,
            **extra_fields,
        }
        if getattr(self.motion, "cyclic", False) and hasattr(self.motion_cmd, "loop_pos_offset"):
            fields["loop_offset"] = torch.cat(
                [
                    self.motion_cmd.loop_pos_offset.to(self.device)[:, :2],
                    self.motion_cmd.loop_yaw_offset.to(self.device)[:, None],
                ],
                dim=-1,
            ).clone()
        self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))
        self._pending_norm_updates.append(
            (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
        )
        return next_obs, rewards, dones, extras

    def _flush_normalization(self) -> None:
        if not self._pending_norm_updates:
            return
        states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
        self.world_model_learner.update_normalization(
            torch.cat(states), torch.cat(actions)
        )
        self.policy_learner.actor.train()
        for actor_td in actor_inputs:
            self.policy_learner.actor.update_normalization(actor_td)
        self._pending_norm_updates.clear()

    def step(self) -> int:
        with torch.inference_mode():
            obs = self.env.get_observations()
            curr_states = obs["full_state"].to(self.device)
            sim_actor_obs = obs["actor"].to(self.device)
            motion_times = self.motion_cmd.time_steps.to(self.device).clone()

            rep_state = self._representation.represent(curr_states)
            aux_state = self._representation.extract_aux_state(curr_states)
            sim_ctx = self._sim_context.read(self.env.unwrapped)
            actor_td = self._build_sim_obs_td(
                rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
            )
            actions = self.policy_learner.actor(actor_td).clamp(
                -robot.ACTION_CLIP, robot.ACTION_CLIP
            )
            # During early fresh-run collection, add bounded valid-range excitation noise so the
            # World Model observes rich dynamics & non-zero Jacobians across all 19 joints (incl. 0-bounded).
            if (
                self._collection_steps < self._warmup_excite_steps
                and not self.cfg.resume_dir
                and not self.cfg.load_world_model
                and actions.shape[-1] == self._valid_act_lo.numel()
            ):
                noise_std = 0.25 * (1.0 - self._collection_steps / self._warmup_excite_steps)
                actions = (actions + torch.randn_like(actions) * noise_std).clamp(
                    self._valid_act_lo, self._valid_act_hi
                )
            # Persistent one-sided dead-stop escape during training collection: if a 0-bounded joint
            # (knees, shoulder_roll) stays pinned near 0 while reference demands >0.15 rad, excite
            # 25% of envs strictly into the active interior so the World Model Jacobian never dies!
            if (
                actions.shape[-1] == self._act_scale_vec.numel()
                and hasattr(self.motion, "joint_pos")
            ):
                ref_q_pol = self.motion.joint_pos[motion_times][:, self._policy_in_tree_idx]
                q_cmd_pol = actions * self._act_scale_vec
                env_pick = (torch.rand(actions.shape[0], 1, device=self.device) < 0.25)
                stuck_pos = env_pick & self._pos_zero_bounded & (ref_q_pol > 0.15) & (q_cmd_pol < 0.06)
                stuck_neg = env_pick & self._neg_zero_bounded & (ref_q_pol < -0.15) & (q_cmd_pol > -0.06)
                if stuck_pos.any() or stuck_neg.any():
                    kick = 0.08 + 0.22 * torch.rand_like(actions)
                    actions = torch.where(stuck_pos, (actions.clamp(min=0.0) + kick).clamp(max=self._valid_act_hi), actions)
                    actions = torch.where(stuck_neg, (actions.clamp(max=0.0) - kick).clamp(min=self._valid_act_lo), actions)
            self._collection_steps += 1

            extra_fields: dict[str, torch.Tensor] = {"sim_ctx": sim_ctx}
            if self._stores_actor_obs:
                extra_fields["actor_obs"] = sim_actor_obs
            if self.cfg.action_history_len > 1:
                assert self._sim_action_history is not None
                extra_fields["action_history"] = self._sim_action_history.reshape(
                    self.env.num_envs, -1
                ).clone()

            next_obs, rewards, dones, extras = self._step_and_store(
                actions, curr_states, actor_td=actor_td, extra_fields=extra_fields
            )
            self._advance_sim_history(
                next_obs["actor"].to(self.device), actions.detach(), dones
            )
            terminated = self.env.unwrapped.termination_manager.terminated.to(
                self.device, dtype=torch.bool
            )
            self.logger.process_env_step(rewards, terminated, extras)

            if self._sampler is not None:
                manager = self.env.unwrapped.termination_manager
                truncated = manager.time_outs.to(self.device, dtype=torch.bool)
                clip_end = getattr(
                    self.motion_cmd,
                    "at_clip_end",
                    torch.zeros_like(truncated),
                ).to(self.device, dtype=torch.bool)
                weights = self._sampler.record(
                    motion_times,
                    rewards,
                    terminated & ~truncated,
                    clip_end,
                    truncated & ~clip_end,
                )
                if weights is not None:
                    self.motion_cmd.set_sampling_distribution(weights)

        self._flush_normalization()
        return self.env.num_envs

    def save_checkpoint(self, *, export_onnx: bool = True, step: int | None = None) -> list[str]:
        """Save `world_model.pt`, `actor.pt`, `critic.pt`, and validated ONNX policy."""
        wm_path = self.log_dir / "world_model.pt"
        actor_path = self.log_dir / "actor.pt"
        torch.save(self._wm.bundle(), wm_path)
        torch.save(self.policy_learner.actor.state_dict(), actor_path)
        written = [str(wm_path), str(actor_path)]

        critic = getattr(self.policy_learner, "critic", None)
        if critic is not None:
            critic_path = self.log_dir / "critic.pt"
            torch.save(critic.state_dict(), critic_path)
            written.append(str(critic_path))

        if export_onnx and self._representation.actor_obs_mode == "proprio":
            written += export_actor_as_onnx(
                actor=self.policy_learner.actor,
                env=self.env.unwrapped,
                path=self.log_dir,
                run_name=self.cfg.run_name or self.log_dir.name,
                term_widths=self._representation.proprio_term_widths(self._num_actions),
                anchor_ori_yaw_align=self._representation.anchor_ori_yaw_align,
                joint_vel_source=self._representation.joint_vel_source,
            )
            canonical = self.log_dir / "policy.onnx"
            if step is not None and canonical.is_file():
                ckpt_dir = self.log_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                snap = ckpt_dir / f"policy_iter{step}.onnx"
                shutil.copy2(canonical, snap)
                written.append(str(snap))
        return written

    def run(self) -> dict[str, float]:
        """Run the full joint world-model + BPTT policy training loop."""
        if self.cfg.use_wandb:
            import wandb

            wandb.init(
                project=self.cfg.wandb_project,
                name=self.cfg.run_name or self.log_dir.name,
                config={"runner_cfg": asdict(self.cfg)},
            )

        self.env.reset()
        self._seed_sim_history()
        print(
            f"[INFO] Starting SuperMimic training for {self.cfg.max_iterations} steps -> {self.log_dir}",
            flush=True,
        )

        should_train = Ratio(
            self.env.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )

        num_collected_steps = 0
        start_time = time.time()
        wm_learn_time = 0.0
        policy_learn_time = 0.0
        loss_dict: dict[str, torch.Tensor] = {}
        last_row: dict[str, float] = {}
        log_count = 0
        warmup_notified = False
        first_update_done = False

        try:
            for step in range(self.cfg.max_iterations):
                num_collected_steps += self.step()

                if (
                    not warmup_notified
                    and self.replay_buffer.num_transitions < self.cfg.wm.horizon
                ):
                    print(
                        f"[INFO] [Warmup] Filling ReplayBuffer "
                        f"({self.replay_buffer.num_transitions}/{self.cfg.wm.horizon} steps) "
                        "before first WM/Policy update...",
                        flush=True,
                    )
                    warmup_notified = True

                for _ in range(should_train(step)):
                    if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
                        continue

                    is_first_compile = not first_update_done
                    if is_first_compile:
                        print(
                            f"[INFO] [Compile] Step {step}: first WM + BPTT policy update — "
                            "running torch.compile & CUDA Graph capture (~1-2 min once, please wait)...",
                            flush=True,
                        )
                        compile_t0 = time.time()

                    data = (
                        self.replay_buffer.sample(
                            self.cfg.wm.horizon, self.cfg.wm.batch_size
                        )
                        for _ in range(self.cfg.wm.num_batches)
                    )
                    starts = (
                        sample_start(
                            self.replay_buffer,
                            self.cfg.history_length,
                            self.cfg.policy.batch_size,
                            action_history_len=self.cfg.action_history_len,
                        )
                        for _ in range(self.cfg.policy.num_batches)
                    )

                    t0 = time.time()
                    wm_logs = self.world_model_learner.update(data)
                    wm_learn_time += time.time() - t0

                    t1 = time.time()
                    policy_logs = self.policy_learner.update(starts)
                    policy_learn_time += time.time() - t1

                    if is_first_compile:
                        first_update_done = True
                        print(
                            f"[INFO] [Compile] Done in {time.time() - compile_t0:.1f}s — "
                            "entering high-speed training!",
                            flush=True,
                        )

                    loss_dict.update(wm_logs)
                    loss_dict.update(policy_logs)

                if (step + 1) % self.cfg.log_interval == 0 or step == self.cfg.max_iterations - 1:
                    elapsed = time.time() - start_time
                    collect_time = max(0.0, elapsed - wm_learn_time - policy_learn_time)
                    last_row = self.logger.log(
                        it=step,
                        total_it=self.cfg.max_iterations,
                        collect_time=collect_time,
                        wm_learn_time=wm_learn_time,
                        policy_learn_time=policy_learn_time,
                        loss_dict=loss_dict,
                        num_collected_steps=num_collected_steps,
                    )
                    log_count += 1
                    start_time = time.time()
                    wm_learn_time = 0.0
                    policy_learn_time = 0.0
                    num_collected_steps = 0

                if (step + 1) % self.cfg.save_interval == 0:
                    self.save_checkpoint(export_onnx=True, step=step + 1)
        finally:
            self.logger.close()
            if self.cfg.use_wandb:
                import wandb

                if wandb.run is not None:
                    wandb.finish()

        return last_row
