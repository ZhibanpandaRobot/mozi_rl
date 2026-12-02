"""Differentiable world model environment for motion tracking.

Ported and adapted from HybridRobotics/supermimic
(`src/supermimic/envs/world_model_env.py`, Apache License 2.0).

Local adaptations:
- Supports `Dynamics.action_history_len >= 1` via differentiable
  `roll_action_history` so BAM 48-80 ms actuator delay flows through BPTT.
- Supports optional frozen-runtime deployment fault & sensor DR purely inside
  imagined BPTT rollouts (`action_drop_prob`, `frame_skip_prob`, `imu_lag_max`,
  `gyro_gain_range`, `yaw_drift_rad`, `jvel_lag_max`, `jvel_scale_range`)
  without corrupting World Model dynamics supervision.
- Tracks `prev_last_actions` for 2nd-order action smoothness regularization.
- 100% `torch.compile` and CUDA-Graph safe (static shapes, zero `.item()`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from mjlab.utils.lab_api.math import quat_mul

from .. import robot
from ..models import Dynamics, roll_action_history
from ..representations import (
    advance_loop_seam,
    apply_loop_transform_to_aux,
    quat_from_yaw,
    rotate_xy_by_yaw,
)
from ..tasks.task_spec import TaskSpec, build_actor_obs_td

if TYPE_CHECKING:
    from mjlab.rl import RslRlVecEnvWrapper

    from ..replay_buffer import ReplayBuffer
    from ..representations import StateRepresentation


def _motion_body_state(
    motion: object, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if hasattr(motion, "body_state"):
        return motion.body_state(motion_times)  # type: ignore[attr-defined]
    return (
        motion.body_pos_w[motion_times],  # type: ignore[attr-defined]
        motion.body_quat_w[motion_times],  # type: ignore[attr-defined]
        motion.body_lin_vel_w[motion_times],  # type: ignore[attr-defined]
        motion.body_ang_vel_w[motion_times],  # type: ignore[attr-defined]
    )


def _motion_ends(motion: object, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if hasattr(motion, "motion_ends"):
        return motion.motion_ends.to(device=device, dtype=dtype)  # type: ignore[attr-defined]
    return torch.tensor([motion.time_step_total], device=device, dtype=dtype)  # type: ignore[attr-defined]


class WorldModelEnv:
    """Differentiable world model env for imagined BPTT rollouts."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: StateRepresentation,
        env: RslRlVecEnvWrapper,
        task_specs: list[TaskSpec],
        history_length: int,
        termination_softness: float,
        action_clip: float | None = robot.ACTION_CLIP,
        *,
        action_drop_prob: float = 0.0,
        frame_skip_prob: float = 0.0,
        imu_lag_max: int = 0,
        gyro_gain_range: tuple[float, float] = (1.0, 1.0),
        imu_mount_tilt_deg: float = 0.0,
        gyro_bias_rad_s: float = 0.0,
        yaw_drift_rad: float = 0.0,
        jvel_lag_max: int = 0,
        jvel_scale_range: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        max_step_reward = env.unwrapped.step_dt * sum(
            term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
        )
        motion_cmd = env.unwrapped.command_manager.get_term("motion")
        terms = env.cfg.terminations
        self._init_core(
            dynamics=dynamics,
            representation=representation,
            motion=motion_cmd.motion,
            task_specs=task_specs,
            history_length=history_length,
            termination_softness=termination_softness,
            max_step_reward=max_step_reward,
            anchor_index=motion_cmd.motion_anchor_body_index,
            anchor_pos_threshold=terms["anchor_pos"].params["threshold"],
            anchor_ori_threshold=terms["anchor_ori"].params["threshold"],
            action_clip=action_clip,
            action_drop_prob=action_drop_prob,
            frame_skip_prob=frame_skip_prob,
            imu_lag_max=imu_lag_max,
            gyro_gain_range=gyro_gain_range,
            imu_mount_tilt_deg=imu_mount_tilt_deg,
            gyro_bias_rad_s=gyro_bias_rad_s,
            yaw_drift_rad=yaw_drift_rad,
            jvel_lag_max=jvel_lag_max,
            jvel_scale_range=jvel_scale_range,
        )

    @classmethod
    def from_components(
        cls,
        *,
        dynamics: Dynamics,
        representation: StateRepresentation,
        motion: object,
        task_specs: list[TaskSpec],
        history_length: int,
        termination_softness: float,
        max_step_reward: float,
        anchor_index: int = 0,
        anchor_pos_threshold: float = 0.12,
        anchor_ori_threshold: float = 0.8,
        action_clip: float | None = robot.ACTION_CLIP,
        action_drop_prob: float = 0.0,
        frame_skip_prob: float = 0.0,
        imu_lag_max: int = 0,
        gyro_gain_range: tuple[float, float] = (1.0, 1.0),
        imu_mount_tilt_deg: float = 0.0,
        gyro_bias_rad_s: float = 0.0,
        yaw_drift_rad: float = 0.0,
        jvel_lag_max: int = 0,
        jvel_scale_range: tuple[float, float] = (1.0, 1.0),
    ) -> WorldModelEnv:
        """Construct directly from components without requiring a full mjlab env."""
        instance = cls.__new__(cls)
        instance._init_core(
            dynamics=dynamics,
            representation=representation,
            motion=motion,
            task_specs=task_specs,
            history_length=history_length,
            termination_softness=termination_softness,
            max_step_reward=max_step_reward,
            anchor_index=anchor_index,
            anchor_pos_threshold=anchor_pos_threshold,
            anchor_ori_threshold=anchor_ori_threshold,
            action_clip=action_clip,
            action_drop_prob=action_drop_prob,
            frame_skip_prob=frame_skip_prob,
            imu_lag_max=imu_lag_max,
            gyro_gain_range=gyro_gain_range,
            imu_mount_tilt_deg=imu_mount_tilt_deg,
            gyro_bias_rad_s=gyro_bias_rad_s,
            yaw_drift_rad=yaw_drift_rad,
            jvel_lag_max=jvel_lag_max,
            jvel_scale_range=jvel_scale_range,
        )
        return instance

    def _init_core(
        self,
        *,
        dynamics: Dynamics,
        representation: StateRepresentation,
        motion: object,
        task_specs: list[TaskSpec],
        history_length: int,
        termination_softness: float,
        max_step_reward: float,
        anchor_index: int,
        anchor_pos_threshold: float,
        anchor_ori_threshold: float,
        action_clip: float | None = robot.ACTION_CLIP,
        action_drop_prob: float = 0.0,
        frame_skip_prob: float = 0.0,
        imu_lag_max: int = 0,
        gyro_gain_range: tuple[float, float] = (1.0, 1.0),
        imu_mount_tilt_deg: float = 0.0,
        gyro_bias_rad_s: float = 0.0,
        yaw_drift_rad: float = 0.0,
        jvel_lag_max: int = 0,
        jvel_scale_range: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
        if termination_softness <= 0.0:
            raise ValueError(
                f"termination_softness must be positive, got {termination_softness}"
            )
        self.dynamics = dynamics
        self.representation = representation
        self.motion = motion
        self.task_specs = task_specs
        self.history_length = history_length
        self.max_step_reward = max_step_reward
        self._anchor_index = anchor_index
        self._termination_softness = termination_softness
        self._anchor_pos_threshold = anchor_pos_threshold
        self._anchor_ori_threshold = anchor_ori_threshold
        self._action_clip = float(action_clip) if action_clip is not None else None

        # Sim2Real deployment-fault & actor-sensor DR settings.
        self._action_drop_prob = float(action_drop_prob)
        self._frame_skip_prob = float(frame_skip_prob)
        self._imu_lag_max = int(imu_lag_max)
        self._gyro_gain_lo = float(gyro_gain_range[0])
        self._gyro_gain_hi = float(gyro_gain_range[1])
        self._use_gyro_gain = (self._gyro_gain_hi > self._gyro_gain_lo) or (
            self._gyro_gain_lo != 1.0
        )
        if imu_mount_tilt_deg < 0.0:
            raise ValueError(f"imu_mount_tilt_deg must be >= 0, got {imu_mount_tilt_deg}")
        self._imu_mount_tilt_rad = math.radians(float(imu_mount_tilt_deg))
        if gyro_bias_rad_s < 0.0:
            raise ValueError(f"gyro_bias_rad_s must be >= 0, got {gyro_bias_rad_s}")
        self._gyro_bias_rad_s = float(gyro_bias_rad_s)
        self._yaw_drift_rad = float(yaw_drift_rad)
        self._jvel_lag_max = int(jvel_lag_max)
        if self._jvel_lag_max < 0:
            raise ValueError(f"jvel_lag_max must be >= 0, got {jvel_lag_max}")
        self._jvel_scale_lo = float(jvel_scale_range[0])
        self._jvel_scale_hi = float(jvel_scale_range[1])
        if self._jvel_scale_hi < self._jvel_scale_lo:
            raise ValueError(
                f"jvel_scale_range must satisfy lo <= hi, got {jvel_scale_range!r}"
            )
        self._use_jvel_scale = (self._jvel_scale_hi > self._jvel_scale_lo) or (
            self._jvel_scale_lo != 1.0
        )

        self._action_history: torch.Tensor | None = None
        self._loop_pos_offset: torch.Tensor | None = None
        self._loop_yaw_offset: torch.Tensor | None = None
        self._applied_action: torch.Tensor | None = None
        self._drop_p: torch.Tensor | None = None
        self._skip_p: torch.Tensor | None = None
        self._imu_buf: torch.Tensor | None = None
        self._imu_lag: torch.Tensor | None = None
        self._imu_mount_rot: torch.Tensor | None = None
        self._imu_mount_quat_inv: torch.Tensor | None = None
        self._gyro_gain: torch.Tensor | None = None
        self._gyro_bias: torch.Tensor | None = None
        self._yaw_drift: torch.Tensor | None = None
        self._jvel_buf: torch.Tensor | None = None
        self._jvel_lag: torch.Tensor | None = None
        self._jvel_scale: torch.Tensor | None = None
        self._prev_qj: torch.Tensor | None = None
        self._fd_vj_tree: torch.Tensor | None = None

    def reset(self, batch: TensorDict) -> TensorDict:
        """Reset imagined state, goals, sensor history, and action delay queue."""
        full_states = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_states).detach()
        self.rep_state = self.representation.represent(full_states).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        if "action_window" in batch.keys() and batch["action_window"].shape[1] >= 2:
            self.prev_last_actions = batch["action_window"][:, -2].detach()
        else:
            self.prev_last_actions = self.last_actions.clone()
        self.sim_ctx = batch["sim_ctx"]
        self.motion_times = batch["motion_time"]

        B_init = self.motion_times.shape[0]
        dev = self.aux_state.device
        dtype = self.aux_state.dtype

        if getattr(self.motion, "cyclic", False):
            self._loop_pos_offset = torch.zeros((B_init, 3), device=dev, dtype=dtype)
            if "loop_offset" in batch.keys():
                lo = batch["loop_offset"].detach()
                self._loop_pos_offset[:, :2] = lo[:, :2]
                self._loop_yaw_offset = lo[:, 2].clone()
            else:
                self._loop_yaw_offset = torch.zeros((B_init,), device=dev, dtype=dtype)
        else:
            self._loop_pos_offset = None
            self._loop_yaw_offset = None

        # Sample per-rollout Sim2Real deployment fault & sensor distortion parameters (20% nominal).
        if self._action_drop_prob > 0.0:
            dp = torch.rand((B_init, 1), device=dev, dtype=dtype) * self._action_drop_prob
            nom = torch.rand((B_init, 1), device=dev) < 0.2
            self._drop_p = torch.where(nom, torch.zeros_like(dp), dp)
            self._applied_action = self.last_actions.clone()
        else:
            self._drop_p = None
            self._applied_action = None

        if self._frame_skip_prob > 0.0:
            sp = torch.rand((B_init,), device=dev, dtype=dtype) * self._frame_skip_prob
            nom = torch.rand((B_init,), device=dev) < 0.2
            self._skip_p = torch.where(nom, torch.zeros_like(sp), sp)
        else:
            self._skip_p = None

        if self._use_gyro_gain:
            gg = self._gyro_gain_lo + (
                self._gyro_gain_hi - self._gyro_gain_lo
            ) * torch.rand((B_init, 1), device=dev, dtype=dtype)
            nom = torch.rand((B_init, 1), device=dev) < 0.2
            self._gyro_gain = torch.where(nom, torch.ones_like(gg), gg)
        else:
            self._gyro_gain = None

        if self._imu_mount_tilt_rad > 0.0:
            dp = (torch.rand((B_init,), device=dev, dtype=dtype) * 2.0 - 1.0) * self._imu_mount_tilt_rad
            dr = (torch.rand((B_init,), device=dev, dtype=dtype) * 2.0 - 1.0) * self._imu_mount_tilt_rad
            nom = torch.rand((B_init,), device=dev) < 0.2
            dp = torch.where(nom, torch.zeros_like(dp), dp)
            dr = torch.where(nom, torch.zeros_like(dr), dr)
            cp, sp = torch.cos(dp), torch.sin(dp)
            cr, sr = torch.cos(dr), torch.sin(dr)
            zero = torch.zeros_like(cp)
            # R_mount = Ry(dp) @ Rx(dr) applied consistently to body gravity, gyro, and actor ref_anchor_ori_b.
            row0 = torch.stack([cp, sp * sr, sp * cr], dim=-1)
            row1 = torch.stack([zero, cr, -sr], dim=-1)
            row2 = torch.stack([-sp, cp * sr, cp * cr], dim=-1)
            self._imu_mount_rot = torch.stack([row0, row1, row2], dim=-2)
            chp, shp = torch.cos(0.5 * dp), torch.sin(0.5 * dp)
            chr_, shr_ = torch.cos(0.5 * dr), torch.sin(0.5 * dr)
            self._imu_mount_quat_inv = torch.stack(
                [chp * chr_, -chp * shr_, -shp * chr_, shp * shr_], dim=-1
            )
        else:
            self._imu_mount_rot = None
            self._imu_mount_quat_inv = None

        if self._gyro_bias_rad_s > 0.0:
            gb = (torch.rand((B_init, 3), device=dev, dtype=dtype) * 2.0 - 1.0) * self._gyro_bias_rad_s
            nom = torch.rand((B_init, 1), device=dev) < 0.2
            self._gyro_bias = torch.where(nom, torch.zeros_like(gb), gb)
        else:
            self._gyro_bias = None

        if self.representation.joint_vel_source == "encoder_fd":
            qj0, vj0 = self.joint_state.chunk(2, dim=-1)
            self._prev_qj = qj0.detach()
            self._fd_vj_tree = vj0.detach()
        else:
            self._prev_qj = None
            self._fd_vj_tree = None

        if self._yaw_drift_rad > 0.0:
            yd = (torch.rand((B_init,), device=dev, dtype=dtype) * 2.0 - 1.0) * self._yaw_drift_rad
            nom = torch.rand((B_init,), device=dev) < 0.2
            self._yaw_drift = torch.where(nom, torch.zeros_like(yd), yd)
        else:
            self._yaw_drift = None

        if self._use_jvel_scale:
            js = self._jvel_scale_lo + (
                self._jvel_scale_hi - self._jvel_scale_lo
            ) * torch.rand((B_init, 1), device=dev, dtype=dtype)
            nom = torch.rand((B_init, 1), device=dev) < 0.2
            self._jvel_scale = torch.where(nom, torch.ones_like(js), js)
        else:
            self._jvel_scale = None

        need_raw0 = self.representation.actor_obs_mode == "proprio" and (
            self._imu_lag_max > 0 or self._jvel_lag_max > 0
        )
        raw0 = (
            self.representation.compute_wm_obs(
                self.rep_state, self.aux_state, self.joint_state, self.sim_ctx
            )
            if need_raw0
            else None
        )

        if self._imu_lag_max > 0 and raw0 is not None:
            self._imu_buf = (
                raw0[:, :6].unsqueeze(1).expand(B_init, self._imu_lag_max + 1, 6).clone()
            )
            lags = torch.randint(0, self._imu_lag_max + 1, (B_init,), device=dev, dtype=torch.long)
            nom = torch.rand((B_init,), device=dev) < 0.2
            lags = torch.where(nom, torch.zeros_like(lags), lags)
            slot = (self._imu_lag_max - lags).clamp(0, self._imu_lag_max)
            self._imu_lag = (
                torch.nn.functional.one_hot(slot, num_classes=self._imu_lag_max + 1)
                .to(dtype=dtype)
                .unsqueeze(-1)
            )
        else:
            self._imu_buf = None
            self._imu_lag = None

        if self._jvel_lag_max > 0 and raw0 is not None:
            j_dim = self.representation.num_obs_joints
            vj0 = raw0[:, 6 + j_dim : 6 + 2 * j_dim]
            self._jvel_buf = (
                vj0.unsqueeze(1).expand(B_init, self._jvel_lag_max + 1, j_dim).clone()
            )
            lags = torch.randint(0, self._jvel_lag_max + 1, (B_init,), device=dev, dtype=torch.long)
            nom = torch.rand((B_init,), device=dev) < 0.2
            lags = torch.where(nom, torch.zeros_like(lags), lags)
            slot = (self._jvel_lag_max - lags).clamp(0, self._jvel_lag_max)
            self._jvel_lag = (
                torch.nn.functional.one_hot(slot, num_classes=self._jvel_lag_max + 1)
                .to(dtype=dtype)
                .unsqueeze(-1)
            )
        else:
            self._jvel_buf = None
            self._jvel_lag = None

        # Initialize action history queue (B, K, A) for delayed BAM dynamics when K > 1.
        K = self.dynamics.action_history_len
        if K > 1:
            B, A = self.last_actions.shape
            if "action_history" in batch.keys():
                self._action_history = (
                    batch["action_history"].detach().reshape(B, K, A)
                )
            elif "action_window" in batch.keys():
                self._action_history = batch["action_window"][:, -K:].detach()
            else:
                self._action_history = (
                    self.last_actions.unsqueeze(1).expand(B, K, A).clone()
                )
        else:
            self._action_history = None

        self._update_goal()
        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(batch)
        self._latest_sensor = self._synth_sensor(push_buffers=False)
        return self.get_observations()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        """Advance one imagined step with full BPTT differentiability."""
        if self._action_clip is not None:
            actions = actions.clamp(-self._action_clip, self._action_clip)

        # Optional MCU late-drop simulation: holds previous applied target while actor last_action updates.
        if self._drop_p is not None and self._applied_action is not None:
            drop = torch.rand_like(self._drop_p) < self._drop_p
            effective_action = torch.where(drop, self._applied_action, actions)
            self._applied_action = effective_action
        else:
            effective_action = actions

        if self.dynamics.action_history_len > 1:
            assert self._action_history is not None
            self._action_history = roll_action_history(self._action_history, effective_action)
            dyn_action = self._action_history
        else:
            dyn_action = effective_action

        prev_qj = (
            self.joint_state.chunk(2, dim=-1)[0]
            if self.representation.joint_vel_source == "encoder_fd"
            else None
        )
        self.aux_state, self.rep_state = self.dynamics(
            self.rep_state, dyn_action, self.aux_state, self.sim_ctx
        )
        self.joint_state = self.representation.joint_state(self.rep_state)
        if prev_qj is not None:
            next_qj, _ = self.joint_state.chunk(2, dim=-1)
            self._fd_vj_tree = (next_qj - prev_qj) / self.representation.dt
            self._prev_qj = next_qj
        term_prob = self._compute_term_prob(self.aux_state, *self._ref_body_state[:2])
        target_joint_pos = (
            self.motion.joint_pos[self.motion_times]
            if hasattr(self.motion, "joint_pos")
            else None
        )
        rewards = self.representation.compute_wm_reward_from_reference(
            self.rep_state,
            self.aux_state,
            self.joint_state,
            actions,
            self.last_actions,
            *self._ref_body_state,
            target_joint_pos=target_joint_pos,
            prev_last_action=self.prev_last_actions,
        )
        self.prev_last_actions = self.last_actions
        self.last_actions = actions

        self._compute_commands()

        if self.history_length > 1:
            self._past_sensors = torch.cat(
                [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
            )
        self._latest_sensor = self._synth_sensor(push_buffers=True)

        return self.get_observations(), rewards, term_prob

    def _synth_sensor(self, *, push_buffers: bool = True) -> torch.Tensor:
        use_encoder_fd = (
            self.representation.joint_vel_source == "encoder_fd"
            and self._fd_vj_tree is not None
        )
        if self.representation.actor_obs_mode != "proprio" or (
            self._imu_buf is None
            and self._imu_mount_rot is None
            and self._gyro_gain is None
            and self._gyro_bias is None
            and self._jvel_buf is None
            and self._jvel_scale is None
            and not use_encoder_fd
        ):
            return self.representation.compute_actor_sensor(
                self.rep_state,
                self.sim_ctx,
                aux_state=self.aux_state,
                joint_state=self.joint_state,
                last_action=self.last_actions,
                noisy=True,
            )

        raw = self.representation.compute_wm_obs(
            self.rep_state, self.aux_state, self.joint_state, self.sim_ctx
        )
        imu = raw[:, :6]
        if self._imu_buf is not None and self._imu_lag is not None:
            if push_buffers:
                self._imu_buf = torch.cat([self._imu_buf[:, 1:], imu.unsqueeze(1)], dim=1)
            imu = (self._imu_buf * self._imu_lag).sum(dim=1)

        g_b = imu[:, :3]
        w_b = imu[:, 3:6]
        if self._imu_mount_rot is not None:
            g_b = torch.bmm(self._imu_mount_rot, g_b.unsqueeze(-1)).squeeze(-1)
            w_b = torch.bmm(self._imu_mount_rot, w_b.unsqueeze(-1)).squeeze(-1)
        if self._gyro_gain is not None:
            w_b = w_b * self._gyro_gain
        if self._gyro_bias is not None:
            w_b = w_b + self._gyro_bias
        imu = torch.cat([g_b, w_b], dim=-1)

        j_dim = self.representation.num_obs_joints
        jpos = raw[:, 6 : 6 + j_dim]
        if use_encoder_fd:
            assert self._fd_vj_tree is not None
            obs_idx = self.representation._goal_joint_indices()
            jvel = self._fd_vj_tree[..., obs_idx] if obs_idx is not None else self._fd_vj_tree
        else:
            jvel = raw[:, 6 + j_dim : 6 + 2 * j_dim]
        if self._jvel_buf is not None and self._jvel_lag is not None:
            if push_buffers:
                self._jvel_buf = torch.cat([self._jvel_buf[:, 1:], jvel.unsqueeze(1)], dim=1)
            jvel = (self._jvel_buf * self._jvel_lag).sum(dim=1)

        if self._jvel_scale is not None:
            jvel = jvel * self._jvel_scale

        obs = torch.cat([imu, jpos, jvel, self.last_actions], dim=-1)
        return self.representation.add_proprio_noise(obs)

    def get_observations(self) -> TensorDict:
        history = self._latest_sensor.unsqueeze(1)
        if self.history_length > 1:
            history = torch.cat([self._past_sensors, history], dim=1)
        critic = torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)
        return build_actor_obs_td(
            self._task_goal_obs, history, critic, sim_ctx=self.sim_ctx
        )

    def _compute_term_prob(
        self,
        aux_state: torch.Tensor,
        ref_body_pos_w: torch.Tensor,
        ref_body_quat_w: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable soft termination matching hard threshold rules."""
        anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
        anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
        height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
        ref_gravity_z = 2.0 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
        root_gravity_z = 2.0 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
        tilt_error = (ref_gravity_z - root_gravity_z).abs()
        normalized_error = torch.maximum(
            height_error / self._anchor_pos_threshold,
            tilt_error / self._anchor_ori_threshold,
        )
        return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

    def _compute_commands(self) -> None:
        ends = _motion_ends(
            self.motion, self.motion_times.device, self.motion_times.dtype
        )
        pos = torch.searchsorted(ends, self.motion_times, right=True).clamp(
            max=ends.numel() - 1
        )
        if self._skip_p is not None:
            inc = 1 + (torch.rand_like(self._skip_p) < self._skip_p).to(
                self.motion_times.dtype
            )
            next_motion_times = self.motion_times + inc
        else:
            next_motion_times = self.motion_times + 1

        at_end = next_motion_times >= ends[pos]
        if getattr(self.motion, "cyclic", False) and hasattr(self.motion, "clip_starts"):
            c_start = self.motion.clip_starts[pos]
            c_len = (ends[pos] - c_start).clamp(min=1)
            wrapped = c_start + (next_motion_times - ends[pos]) % c_len
            self.motion_times = torch.where(at_end, wrapped, next_motion_times)
            assert self._loop_pos_offset is not None and self._loop_yaw_offset is not None
            self._loop_pos_offset, self._loop_yaw_offset = advance_loop_seam(
                self._loop_pos_offset,
                self._loop_yaw_offset,
                self.motion.clip_start_pos[pos],
                self.motion.clip_end_pos[pos],
                self.motion.clip_yaw_deltas[pos],
                at_end,
            )
        else:
            last_valid = ends[pos] - 1
            self.motion_times = torch.where(at_end, last_valid, next_motion_times)
        self._update_goal()

    def _update_goal(self) -> None:
        bp, bq, blv, bav = _motion_body_state(self.motion, self.motion_times)
        goal_aux = self.aux_state
        if (
            getattr(self.motion, "cyclic", False)
            and self._loop_pos_offset is not None
            and self._loop_yaw_offset is not None
        ):
            yaw = self._loop_yaw_offset
            pos_off = self._loop_pos_offset
            bp = rotate_xy_by_yaw(bp, yaw[:, None]) + pos_off[:, None, :]
            bq = quat_mul(quat_from_yaw(yaw[:, None]).expand_as(bq), bq)
            blv = rotate_xy_by_yaw(blv, yaw[:, None])
            bav = rotate_xy_by_yaw(bav, yaw[:, None])
            goal_aux = apply_loop_transform_to_aux(
                self.aux_state, pos_off, yaw, inverse=True
            )
        self._ref_body_state = (bp, bq, blv, bav)
        self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
            self.motion, self.motion_times, goal_aux
        )
        need_yaw_drift = (
            self._yaw_drift is not None
            and self.representation.anchor_ori_yaw_align != "current"
        )
        if self._imu_mount_quat_inv is not None or need_yaw_drift:
            obs_q = goal_aux[..., 3:7]
            if self._imu_mount_quat_inv is not None:
                # Match board PolicyPlayer: g_imu = R_m @ g_b <=> R_trunk_obs = R_trunk @ R_m^T.
                obs_q = quat_mul(obs_q, self._imu_mount_quat_inv)
            if need_yaw_drift and self._yaw_drift is not None:
                obs_q = quat_mul(quat_from_yaw(self._yaw_drift), obs_q)
            obs_aux = torch.cat([goal_aux[..., :3], obs_q], dim=-1)
            _, actor_goal = self.representation.compute_wm_goal(
                self.motion, self.motion_times, obs_aux
            )
        self._task_goal_obs = {"motion": actor_goal}
        for ts in self.task_specs[1:]:
            self._task_goal_obs[ts.name] = ts.extract_training_goal(
                self.motion, self.motion_times, goal_aux
            )

    def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
        """Apply episode-consistent sensor DR and proprio noise to predecessor frames."""
        past = batch["sensor_window"][:, :-1]
        if self.representation.actor_obs_mode != "proprio":
            return past
        if (
            self._imu_mount_rot is not None
            or self._gyro_gain is not None
            or self._gyro_bias is not None
            or self._jvel_scale is not None
        ):
            j_dim = self.representation.num_obs_joints
            g_p = past[..., :3]
            w_p = past[..., 3:6]
            if self._imu_mount_rot is not None:
                g_p = torch.einsum("bij,bhj->bhi", self._imu_mount_rot, g_p)
                w_p = torch.einsum("bij,bhj->bhi", self._imu_mount_rot, w_p)
            if self._gyro_gain is not None:
                w_p = w_p * self._gyro_gain.unsqueeze(1)
            if self._gyro_bias is not None:
                w_p = w_p + self._gyro_bias.unsqueeze(1)
            jvel_p = past[..., 6 + j_dim : 6 + 2 * j_dim]
            if self._jvel_scale is not None:
                jvel_p = jvel_p * self._jvel_scale.unsqueeze(1)
            past = torch.cat(
                [g_p, w_p, past[..., 6 : 6 + j_dim], jvel_p, past[..., 6 + 2 * j_dim :]],
                dim=-1,
            )
        noisy = self.representation.add_proprio_noise(past)
        pad = batch["pad_mask"][:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_start(
    buffer: ReplayBuffer,
    history_length: int,
    batch_size: int,
    action_history_len: int = 1,
) -> TensorDict:
    """Sample start states for `WorldModelEnv.reset`.

    When `history_length > 1`, attaches `sensor_window` (B, H, obs_dim) and
    `pad_mask` (B, H). When `action_history_len > 1` and the buffer does not
    already store an explicit `action_history` field, attaches `action_window`
    (B, K, A) from causal `prev_action` history.
    """
    window_len = max(history_length, action_history_len)
    if window_len == 1:
        return buffer.sample(1, batch_size).squeeze(1)

    window, padded = buffer.sample_causal(window_len, batch_size)
    start = window[:, -1]
    if history_length > 1:
        start = start.set(
            "sensor_window", window["actor_obs"][:, -history_length:]
        ).set("pad_mask", padded[:, -history_length:])
    if (
        action_history_len > 1
        and "action_history" not in start.keys()
        and "prev_action" in window.keys()
    ):
        start = start.set(
            "action_window", window["prev_action"][:, -action_history_len:]
        )
    return start
