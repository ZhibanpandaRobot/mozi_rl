"""mjlab 1.3.0 action and motion-command shims for SuperMimic on MOZI V1.0.

Fixes two gaps in `mjlab==1.3.0`:
1. `OrderedJointPositionAction`: `mjlab 1.3.0`'s `BaseAction._find_targets`
   ignores `preserve_order=True` for JOINT actions, silently returning Tree
   C-order instead of Strategy A-order (causing hip pitch/yaw torque swaps on
   MOZI V1.0). We resolve joints by name with `preserve_order=True` and assert
   exact order match.
2. `SuperMimicMotionCommand`: subclasses `MotionCommand` to use `MotionLibrary`
   (multi-clip NPZ + clip-boundary handling + attached `ForwardKinematics`) and
   adds `sampling_mode='external'` driven by `ReturnSampler`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import sample_uniform

from .motion import MotionLibrary
from .representations import advance_loop_seam, quat_from_yaw, rotate_xy_by_yaw
from .utils.forward_kinematics import ForwardKinematics


class OrderedJointPositionAction(JointPositionAction):
    """JointPositionAction that strictly honors `cfg.actuator_names` order."""

    def _find_targets(self, cfg: JointPositionActionCfg) -> tuple[list[int], list[str]]:
        ids, names = self._entity.find_joints(
            cfg.actuator_names, preserve_order=cfg.preserve_order
        )
        if cfg.preserve_order and isinstance(cfg.actuator_names, (list, tuple)):
            if tuple(names) != tuple(cfg.actuator_names):
                raise ValueError(
                    f"OrderedJointPositionAction expected {tuple(cfg.actuator_names)}, "
                    f"got {tuple(names)}"
                )
        return ids, names


@dataclass(kw_only=True)
class OrderedJointPositionActionCfg(JointPositionActionCfg):
    preserve_order: bool = True

    def build(self, env: ManagerBasedRlEnv) -> OrderedJointPositionAction:
        return OrderedJointPositionAction(self, env)


class SuperMimicMotionCommand(MotionCommand):
    """Multi-clip MotionCommand with `external` (ReturnSampler) reset mode and FK."""

    cfg: SuperMimicMotionCommandCfg

    def __init__(self, cfg: SuperMimicMotionCommandCfg, env: ManagerBasedRlEnv):
        # Call CommandTerm.__init__ via MotionCommand, then swap in MotionLibrary
        # cleanly without double-loading if motion_file is a dir/manifest.
        from mjlab.managers.command_manager import CommandTerm
        import numpy as np

        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(
            self.cfg.anchor_body_name
        )
        self.motion_anchor_body_index = self.cfg.body_names.index(
            self.cfg.anchor_body_name
        )
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )

        # Build exact ForwardKinematics from the live env's MjModel.
        fk = ForwardKinematics(
            env.sim.mj_model,
            body_ids=self.robot.indexing.body_ids,
            joint_q_adr=self.robot.indexing.joint_q_adr,
            body_rows=self.body_indexes,
            device=self.device,
        )
        self.motion = MotionLibrary(
            self.cfg.motion_file,
            body_indexes=self.body_indexes,
            device=self.device,
            fk=fk,
            cyclic=self.cfg.cyclic,
        )
        if tuple(self.robot.joint_names) != self.motion.joint_names:
            raise ValueError(
                f"Entity/motion joint order mismatch: {self.robot.joint_names} "
                f"vs {self.motion.joint_names}"
            )

        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.at_clip_end = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.loop_pos_offset = torch.zeros(self.num_envs, 3, device=self.device)
        self.loop_yaw_offset = torch.zeros(self.num_envs, device=self.device)
        self.body_pos_relative_w = torch.zeros(
            self.num_envs, len(cfg.body_names), 3, device=self.device
        )
        self.body_quat_relative_w = torch.zeros(
            self.num_envs, len(cfg.body_names), 4, device=self.device
        )
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.bin_count = int(self.motion.time_step_total // (1.0 / env.step_dt)) + 1
        self.bin_failed_count = torch.zeros(
            self.bin_count, dtype=torch.float, device=self.device
        )
        self._current_bin_failed = torch.zeros(
            self.bin_count, dtype=torch.float, device=self.device
        )
        self._external_probs = torch.full(
            (self.bin_count,), 1.0 / self.bin_count, dtype=torch.float, device=self.device
        )
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
            device=self.device,
        )
        self.kernel = self.kernel / self.kernel.sum()

        for metric in (
            "error_anchor_pos",
            "error_anchor_rot",
            "error_anchor_lin_vel",
            "error_anchor_ang_vel",
            "error_body_pos",
            "error_body_rot",
            "error_body_lin_vel",
            "error_body_ang_vel",
            "error_joint_pos",
            "error_joint_vel",
            "sampling_entropy",
            "sampling_top1_prob",
            "sampling_top1_bin",
        ):
            self.metrics[metric] = torch.zeros(self.num_envs, device=self.device)

        self._ghost_model = None
        self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    def set_external_distribution(self, probs: torch.Tensor) -> None:
        """Install a normalized per-bin reset distribution (driven by `ReturnSampler`)."""
        if probs.shape != (self.bin_count,):
            raise ValueError(
                f"Expected distribution shape ({self.bin_count},), got {tuple(probs.shape)}"
            )
        p = probs.to(device=self.device, dtype=torch.float32).clamp(min=0.0)
        total = p.sum()
        if not torch.isfinite(total) or total.item() <= 0.0:
            raise ValueError("External reset distribution must have positive finite sum")
        self._external_probs.copy_(p / total)

    def set_sampling_distribution(self, probs: torch.Tensor) -> None:
        self.set_external_distribution(probs)

    def _external_sampling(self, env_ids: torch.Tensor) -> None:
        probs = self._external_probs
        sampled_bins = torch.multinomial(probs, len(env_ids), replacement=True)
        u = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
        self.time_steps[env_ids] = (
            (sampled_bins.float() + u) / self.bin_count * (self.motion.time_step_total - 1)
        ).long().clamp(0, self.motion.time_step_total - 1)

        H = -(probs * (probs + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else 1.0
        pmax, imax = probs.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    @property
    def body_pos_w(self) -> torch.Tensor:
        raw = self.motion.body_pos_w[self.time_steps]
        if self.cfg.cyclic:
            raw = (
                rotate_xy_by_yaw(raw, self.loop_yaw_offset[:, None])
                + self.loop_pos_offset[:, None, :]
            )
        return raw + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        raw = self.motion.body_quat_w[self.time_steps]
        if self.cfg.cyclic:
            from mjlab.utils.lab_api.math import quat_mul

            raw = quat_mul(quat_from_yaw(self.loop_yaw_offset[:, None]).expand_as(raw), raw)
        return raw

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        raw = self.motion.body_lin_vel_w[self.time_steps]
        if self.cfg.cyclic:
            raw = rotate_xy_by_yaw(raw, self.loop_yaw_offset[:, None])
        return raw

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        raw = self.motion.body_ang_vel_w[self.time_steps]
        if self.cfg.cyclic:
            raw = rotate_xy_by_yaw(raw, self.loop_yaw_offset[:, None])
        return raw

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self.motion_anchor_body_index]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.loop_pos_offset[env_ids] = 0.0
        self.loop_yaw_offset[env_ids] = 0.0
        if self.cfg.sampling_mode == "external":
            self._external_sampling(env_ids)
            cold_mask = None
            if self.cfg.cold_start_prob > 0.0 and len(env_ids) > 0:
                cold_mask = (
                    torch.rand(len(env_ids), device=self.device) < self.cfg.cold_start_prob
                )
                if cold_mask.any():
                    n_clips = int(self.motion.clip_starts.numel())
                    clip_idx = torch.randint(
                        0, n_clips, (len(env_ids),), device=self.device
                    )
                    starts = self.motion.clip_starts[clip_idx]
                    self.time_steps[env_ids] = torch.where(
                        cold_mask, starts, self.time_steps[env_ids]
                    )
            # Reuse MotionCommand's perturbation + sim state write by temporarily
            # avoiding its sampling branch.
            self._apply_reset_perturbations_and_write(env_ids, cold_mask=cold_mask)
            self.at_clip_end[env_ids] = False
            return
        super()._resample_command(env_ids)
        self.at_clip_end[env_ids] = False

    def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
        self.loop_pos_offset[env_ids] = 0.0
        self.loop_yaw_offset[env_ids] = 0.0
        super().reset_to_frame(env_ids, frame)

    def _apply_reset_perturbations_and_write(
        self, env_ids: torch.Tensor, *, cold_mask: torch.Tensor | None = None
    ) -> None:
        from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

        root_pos = self.body_pos_w[env_ids, 0].clone()
        root_ori = self.body_quat_w[env_ids, 0].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

        pose_ranges = torch.tensor(
            [
                self.cfg.pose_range.get(key, (0.0, 0.0))
                for key in ("x", "y", "z", "roll", "pitch", "yaw")
            ],
            device=self.device,
        )
        rand_pose = sample_uniform(
            pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        vel_ranges = torch.tensor(
            [
                self.cfg.velocity_range.get(key, (0.0, 0.0))
                for key in ("x", "y", "z", "roll", "pitch", "yaw")
            ],
            device=self.device,
        )
        rand_vel = sample_uniform(
            vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids].clone()
        joint_noise = sample_uniform(
            lower=self.cfg.joint_position_range[0],
            upper=self.cfg.joint_position_range[1],
            size=joint_pos.shape,
            device=joint_pos.device,
        )
        if cold_mask is not None and cold_mask.any():
            cm = cold_mask.unsqueeze(-1)
            rand_pose = torch.where(cm, rand_pose * 0.25, rand_pose)
            rand_vel = torch.where(cm, torch.zeros_like(rand_vel), rand_vel)
            joint_noise = torch.where(cm, joint_noise * 0.30, joint_noise)
            root_lin_vel = torch.where(cm, torch.zeros_like(root_lin_vel), root_lin_vel)
            root_ang_vel = torch.where(cm, torch.zeros_like(root_ang_vel), root_ang_vel)
            joint_vel = torch.where(cm, torch.zeros_like(joint_vel), joint_vel)

        root_pos += rand_pose[:, 0:3]
        root_ori = quat_mul(
            quat_from_euler_xyz(rand_pose[:, 3], rand_pose[:, 4], rand_pose[:, 5]),
            root_ori,
        )
        root_lin_vel += rand_vel[:, :3]
        root_ang_vel += rand_vel[:, 3:]
        joint_pos += joint_noise

        self._write_reference_state_to_sim(
            env_ids,
            root_pos,
            root_ori,
            root_lin_vel,
            root_ang_vel,
            joint_pos,
            joint_vel,
        )

    def _update_command(self) -> None:
        next_steps = self.time_steps + 1
        ends = self.motion.motion_ends
        pos = torch.searchsorted(ends, next_steps).clamp(max=ends.numel() - 1)
        hit_end = ends[pos] == next_steps
        self.at_clip_end = hit_end

        if self.cfg.cyclic:
            wrapped = self.motion.clip_starts[pos]
            self.time_steps = torch.where(hit_end, wrapped, next_steps)
            self.loop_pos_offset, self.loop_yaw_offset = advance_loop_seam(
                self.loop_pos_offset,
                self.loop_yaw_offset,
                self.motion.clip_start_pos[pos],
                self.motion.clip_end_pos[pos],
                self.motion.clip_yaw_deltas[pos],
                hit_end,
            )
        elif self.cfg.hold_final_frame:
            self.time_steps = torch.where(hit_end, self.time_steps, next_steps)
        else:
            self.time_steps = next_steps
            env_ids = torch.where(hit_end)[0]
            if env_ids.numel() > 0:
                self._resample_command(env_ids)

        self.update_relative_body_poses()

        if self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = (
                self.cfg.adaptive_alpha * self._current_bin_failed
                + (1.0 - self.cfg.adaptive_alpha) * self.bin_failed_count
            )
            self._current_bin_failed.zero_()


@dataclass
class SuperMimicMotionCommandCfg(MotionCommandCfg):
    sampling_mode: Literal["adaptive", "uniform", "start", "external"] = "external"  # type: ignore[assignment]
    hold_final_frame: bool = False
    cyclic: bool = False
    cold_start_prob: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> SuperMimicMotionCommand:
        return SuperMimicMotionCommand(self, env)
