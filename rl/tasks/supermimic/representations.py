"""World-model state representations for SuperMimic on MOZI V1.0.

Ported and adapted from HybridRobotics/supermimic
(`src/supermimic/representations.py`, Apache License 2.0).

Phase 1 implements `GenCoordRepresentation` backed by our local differentiable
`ForwardKinematics` (`utils/forward_kinematics.py`).

Local adaptations for MOZI V1.0:
- Supports `obs_joint_indices` so physics/FK/limits run on all 19 Tree C-order
  joints, while actor proprio & motion goal windows emit exact 19-DoF Policy
  A-order (`head` + 18 body joints via `robot.POLICY_IN_TREE_IDX`).
- Supports configurable `TrackingRewardCfg` (upstream defaults or MOZI preset).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    subtract_frame_transforms,
)

from . import robot
from .configs.randomization_cfg import PROPRIO_NOISE_HALF_WIDTHS
from .utils.forward_kinematics import ForwardKinematics
from .utils.gencoord_helpers import (
    compute_gencoord_state,
    decompose_rep_state,
    infer_num_joints_from_state_dim,
    rep_state_dim_from_num_joints,
)
from .utils.helpers import quat_integrate, quat_to_rot6d
from .rewards import (
    DEFAULT_TRACKING_REWARD_CFG,
    TrackingRewardCfg,
    tracking_reward,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.tracking.mdp.commands import MotionLoader


# ---------------------------------------------------------------------------
# Goal layout constants
# ---------------------------------------------------------------------------
# Strided future window of NUM_GOAL_FRAMES spaced GOAL_FRAME_STRIDE steps apart.
# At 50 Hz (0.02 s/step), stride 5 = 0.1 s spacing -> ~0.9 s lookahead.
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5

# wm_goal    = [content, rel_pos_b(3*N), rel_ori_b(6*N)]
# actor_goal = [content, rel_ori_b(6*N)]
GOAL_REL_POS_DIM = 3 * NUM_GOAL_FRAMES
GOAL_REL_ORI_DIM = 6 * NUM_GOAL_FRAMES


def actor_goal_dim(num_goals: int) -> int:
    """Number of goal dims seen by the actor (wm_goal minus rel_pos_b)."""
    return num_goals - GOAL_REL_POS_DIM


def term_major_to_temporal(
    flat: torch.Tensor, term_widths: list[int], history_length: int
) -> torch.Tensor:
    """Convert mjlab's term-major flat obs to a ``(B, H, sum(w_i))`` frame-major window."""
    parts = []
    off = 0
    for w in term_widths:
        chunk = flat[..., off : off + history_length * w]
        parts.append(chunk.unflatten(-1, (history_length, w)))
        off += history_length * w
    return torch.cat(parts, dim=-1)


def extract_actor_goal(wm_goal: torch.Tensor) -> torch.Tensor:
    """Extract actor goal from full WM goal by removing rel_pos_b dims."""
    tail = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
    return torch.cat([wm_goal[..., :-tail], wm_goal[..., -GOAL_REL_ORI_DIM:]], dim=-1)


def _root_loss_blocks(aux_state: torch.Tensor) -> dict[str, torch.Tensor]:
    """World root position (3) and rotation (9) as squared-error channels.

    Rotation is scaled by sqrt(0.5) so 0.5*||dR||_F^2 = 2(1 - cos theta) ~= theta^2.
    """
    rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
    return {"root_pos": aux_state[..., :3], "root_ori": rot * math.sqrt(0.5)}


def yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Extract exact ZYX world-Z yaw angle (rad) from wxyz quaternion(s) ``(..., 4)``."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def align_target_quat_yaw_to_root(
    root_quat: torch.Tensor, target_quat: torch.Tensor
) -> torch.Tensor:
    """Rotate target window quats around world Z so frame 0 matches `root_quat`'s ZYX yaw.

    Preserves exact pitch/roll tracking error at frame 0 (100% observable from IMU
    projected gravity) and future relative yaw increments `yaw(ref[k]) - yaw(ref[0])`,
    eliminating dependence on unobservable open-loop yaw integration on real hardware.
    """
    yaw_r = yaw_from_quat_wxyz(root_quat)
    yaw_0 = yaw_from_quat_wxyz(target_quat[:, 0, :])
    q_align = quat_from_yaw(yaw_r - yaw_0)
    return quat_mul(q_align[:, None, :].expand_as(target_quat), target_quat)


def assemble_anchor_window(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    *,
    yaw_align: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-frame motion anchor expressed relative to the robot's current root.

    When `yaw_align == "current"`, target orientations are rotated around world Z so
    frame 0's ZYX yaw equals `root_quat`'s ZYX yaw (heading-free representation).
    """
    if yaw_align == "current":
        target_quat = align_target_quat_yaw_to_root(root_quat, target_quat)
    elif yaw_align != "none":
        raise ValueError(f"Unsupported yaw_align={yaw_align!r}; expected 'none' or 'current'")
    num_envs, num_frames = target_pos.shape[:2]
    root_pos = root_pos[:, None, :].expand(num_envs, num_frames, 3).reshape(-1, 3)
    root_quat = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
    rel_pos, rel_ori_w = subtract_frame_transforms(
        root_pos, root_quat, target_pos.reshape(-1, 3), target_quat.reshape(-1, 4)
    )
    rel_pos = rel_pos.reshape(num_envs, -1)
    rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, -1)
    return rel_pos, rel_ori


def _assemble_goal(
    content: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble ``(wm_goal, actor_goal)``; only wm_goal carries rel_pos_b."""
    rel_pos, rel_ori = assemble_anchor_window(
        root_pos, root_quat, target_pos, target_quat, yaw_align="none"
    )
    wm_goal = torch.cat([content, rel_pos, rel_ori], dim=-1)
    actor_goal = torch.cat([content, rel_ori], dim=-1)
    return wm_goal, actor_goal


def _assemble_goal_heading_free(
    content: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble ``(wm_goal, actor_goal)`` with world-yaw WM/Critic goal and heading-free Actor goal."""
    rel_pos, wm_rel_ori = assemble_anchor_window(
        root_pos, root_quat, target_pos, target_quat, yaw_align="none"
    )
    _, actor_rel_ori = assemble_anchor_window(
        root_pos, root_quat, target_pos, target_quat, yaw_align="current"
    )
    wm_goal = torch.cat([content, rel_pos, wm_rel_ori], dim=-1)
    actor_goal = torch.cat([content, actor_rel_ori], dim=-1)
    return wm_goal, actor_goal


_compiled_assemble_goal = torch.compile(_assemble_goal)
_compiled_assemble_goal_heading_free = torch.compile(_assemble_goal_heading_free)


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """Build wxyz Z-rotation quaternion(s) from yaw angle(s) in radians."""
    half = 0.5 * yaw
    z = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z, z, torch.sin(half)], dim=-1)


def rotate_xy_by_yaw(vec: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) around world Z by `yaw` (broadcastable to `vec.shape[:-1]`)."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    x = vec[..., 0]
    y = vec[..., 1]
    rx = c * x - s * y
    ry = s * x + c * y
    rz = vec[..., 2].expand_as(rx)
    return torch.stack([rx, ry, rz], dim=-1)


def apply_loop_transform_to_aux(
    aux_state: torch.Tensor,
    loop_pos_offset: torch.Tensor,
    loop_yaw_offset: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Transform `aux_state = [pos(3), quat(4)]` between cycle-0 and cycle-c frames."""
    pos = aux_state[..., :3]
    quat = aux_state[..., 3:7]
    if inverse:
        neg_yaw = -loop_yaw_offset
        p_out = rotate_xy_by_yaw(pos - loop_pos_offset, neg_yaw)
        q_out = quat_mul(quat_from_yaw(neg_yaw), quat)
    else:
        p_out = rotate_xy_by_yaw(pos, loop_yaw_offset) + loop_pos_offset
        q_out = quat_mul(quat_from_yaw(loop_yaw_offset), quat)
    return torch.cat([p_out, q_out], dim=-1)


def advance_loop_seam(
    loop_pos_offset: torch.Tensor,
    loop_yaw_offset: torch.Tensor,
    clip_start_pos: torch.Tensor,
    clip_end_pos: torch.Tensor,
    clip_yaw_delta: torch.Tensor,
    wrap_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update `(loop_pos_offset, loop_yaw_offset)` seamlessly when crossing `T-1 -> 0`."""
    new_yaw = loop_yaw_offset + clip_yaw_delta
    p_end_rot = rotate_xy_by_yaw(clip_end_pos, loop_yaw_offset)
    p_start_rot = rotate_xy_by_yaw(clip_start_pos, new_yaw)
    new_pos = loop_pos_offset.clone()
    new_pos[..., :2] = loop_pos_offset[..., :2] + p_end_rot[..., :2] - p_start_rot[..., :2]
    out_yaw = torch.where(wrap_mask, new_yaw, loop_yaw_offset)
    out_pos = torch.where(wrap_mask.unsqueeze(-1), new_pos, loop_pos_offset)
    return out_pos, out_yaw


def _clip_bounds(
    motion: MotionLoader, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if hasattr(motion, "motion_ends"):
        motion_ends = motion.motion_ends
    else:
        motion_ends = torch.tensor(
            [motion.time_step_total], device=motion_times.device, dtype=motion_times.dtype
        )
    if hasattr(motion, "clip_starts"):
        clip_starts = motion.clip_starts
    else:
        clip_starts = torch.cat(
            [torch.zeros(1, device=motion_ends.device, dtype=motion_ends.dtype), motion_ends[:-1]]
        )
    clip = torch.searchsorted(motion_ends, motion_times, right=True)
    clip = clip.clamp(max=motion_ends.numel() - 1)
    return clip, clip_starts, motion_ends


def goal_window_indices(
    motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
    """Strided future frame indices ``[t, t+stride, ..., t+(N-1)*stride]``.

    When ``motion.cyclic`` is True, wraps modulo each clip's length so the policy
    observes continuous lookahead across ``T-1 -> 0`` instead of braking at clip end.
    """
    clip, clip_starts, motion_ends = _clip_bounds(motion, motion_times)
    offsets = (
        torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
    )
    if getattr(motion, "cyclic", False):
        c_start = clip_starts[clip]
        c_len = motion_ends[clip] - c_start
        local_t = motion_times - c_start
        return c_start[:, None] + (local_t[:, None] + offsets) % c_len[:, None]
    last_valid = motion_ends[clip] - 1
    return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def motion_goal_window(
    motion: MotionLoader,
    motion_times: torch.Tensor,
    joint_indices: torch.Tensor | Sequence[int] | None = None,
) -> torch.Tensor:
    """Windowed joint targets ``(E, N * 2J)``: per frame ``[joint_pos, joint_vel]``."""
    idx = goal_window_indices(motion, motion_times)
    qj = motion.joint_pos[idx]
    vj = motion.joint_vel[idx]
    if joint_indices is not None:
        qj = qj[..., joint_indices]
        vj = vj[..., joint_indices]
    frames = torch.cat([qj, vj], dim=-1)
    return frames.reshape(frames.shape[0], -1)


def motion_anchor_window(
    motion: MotionLoader, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Motion root world pose ``(pos (E, N, 3), quat (E, N, 4))`` over the goal window.

    When ``motion.cyclic`` is True, frames that wrap past clip end are rigidly stitched
    onto the end-of-cycle XY/yaw pose so lookahead remains continuous across ``T-1 -> 0``.
    """
    idx = goal_window_indices(motion, motion_times)
    if hasattr(motion, "root_pos_w") and hasattr(motion, "root_quat_w"):
        pos, quat = motion.root_pos_w[idx], motion.root_quat_w[idx]
    else:
        pos, quat = motion.body_pos_w[idx, 0], motion.body_quat_w[idx, 0]

    if getattr(motion, "cyclic", False) and hasattr(motion, "clip_yaw_deltas"):
        clip, clip_starts, motion_ends = _clip_bounds(motion, motion_times)
        offsets = (
            torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
        )
        c_start = clip_starts[clip]
        c_len = motion_ends[clip] - c_start
        n_wraps = ((motion_times - c_start)[:, None] + offsets) // c_len[:, None]  # (E, N)
        # Static wrap pass count (no GPU->CPU .item() sync inside torch.compile / CUDA Graphs).
        max_wraps = int(getattr(motion, "max_goal_wraps", 1))
        p_start = motion.clip_start_pos[clip][:, None, :]  # (E, 1, 3)
        p_end = motion.clip_end_pos[clip][:, None, :]      # (E, 1, 3)
        d_yaw = motion.clip_yaw_deltas[clip][:, None]      # (E, 1)
        shift_pos = torch.zeros_like(pos)
        shift_yaw = torch.zeros(pos.shape[:2], device=pos.device, dtype=pos.dtype)
        for step_w in range(1, max_wraps + 1):
            mask = n_wraps >= step_w
            shift_pos, shift_yaw = advance_loop_seam(
                shift_pos, shift_yaw, p_start, p_end, d_yaw, mask
            )
        pos = rotate_xy_by_yaw(pos, shift_yaw) + shift_pos
        quat = quat_mul(quat_from_yaw(shift_yaw), quat)
    return pos, quat


def create_representation(
    name: str,
    full_state_dim: int,
    num_actions: int,
    dt: float,
    decimation: int,
    default_joint_pos: torch.Tensor,
    actor_obs_mode: str,
    *,
    obs_joint_indices: Sequence[int] | None = None,
    reward_cfg: TrackingRewardCfg = DEFAULT_TRACKING_REWARD_CFG,
    proprio_noise_scale: float = 1.0,
    soft_limit_margin_deg: float = 5.0,
    anchor_ori_yaw_align: str = "none",
    joint_vel_source: str = "servo",
) -> StateRepresentation:
    """Create a state representation wired up for world-model training & reward."""
    if anchor_ori_yaw_align not in ("none", "current"):
        raise ValueError(
            f"anchor_ori_yaw_align must be 'none' or 'current', got {anchor_ori_yaw_align!r}"
        )
    if joint_vel_source not in ("servo", "encoder_fd"):
        raise ValueError(
            f"joint_vel_source must be 'servo' or 'encoder_fd', got {joint_vel_source!r}"
        )
    if name == "gencoord":
        num_joints = infer_num_joints_from_state_dim(full_state_dim)
        rep: StateRepresentation = GenCoordRepresentation(
            num_joints,
            default_joint_pos,
            obs_joint_indices=obs_joint_indices,
            reward_cfg=reward_cfg,
        )
    elif name == "maxcoord":
        raise NotImplementedError(
            "MaxCoordRepresentation is scheduled for Phase 2; use 'gencoord'."
        )
    else:
        raise ValueError(
            f"Unknown representation: {name!r}. Expected 'gencoord' (or 'maxcoord')."
        )
    rep.actor_obs_mode = actor_obs_mode  # type: ignore[assignment]
    rep.anchor_ori_yaw_align = anchor_ori_yaw_align  # type: ignore[assignment]
    rep.joint_vel_source = joint_vel_source  # type: ignore[assignment]
    rep._soft_limit_margin_deg = float(soft_limit_margin_deg)
    if actor_obs_mode == "proprio":
        rep.register_buffer(
            "_proprio_noise_bounds",
            rep.proprio_noise_bounds(num_actions, default_joint_pos.device)
            * float(proprio_noise_scale),
            persistent=False,
        )
    rep.dt = dt
    # Semi-implicit composition of `decimation` physics substeps under constant accel.
    rep.substep_coeff = (decimation + 1) / (2 * decimation)
    return rep


class StateRepresentation(nn.Module, ABC):
    """Abstract base class for differentiable world-model state representations."""

    full_state_dim: int
    rep_state_dim: int
    prediction_dim: int
    num_joints: int
    num_obs_joints: int
    actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state"
    anchor_ori_yaw_align: Literal["none", "current"] = "none"
    joint_vel_source: Literal["servo", "encoder_fd"] = "servo"

    LOSS_WEIGHT_CONFIG: dict[str, str] = {
        "root_pos": "nominal_error_root_pose_pos",
        "root_ori": "nominal_error_root_pose_ori",
    }

    substep_coeff: float = 1.0
    dt: float = 0.02

    def __init__(self, reward_cfg: TrackingRewardCfg = DEFAULT_TRACKING_REWARD_CFG):
        super().__init__()
        self.reward_cfg = reward_cfg
        self._soft_joint_pos_limits: torch.Tensor
        self._soft_limit_margin_deg: float = 5.0
        self._encoder_bias_slice: slice | None = None
        self.register_buffer("_encoder_bias_mean", None, persistent=False)
        self.register_buffer("_encoder_bias_scale", None, persistent=False)
        self.register_buffer("_action_scale_buf", None, persistent=False)
        self.register_buffer("_action_to_tree_idx", None, persistent=False)
        self.register_buffer("_action_hard_limits_buf", None, persistent=False)

    @abstractmethod
    def represent(self, full_state: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        """Extract auxiliary root pose ``[root_pos(3), root_quat(4)]``."""
        ...

    @abstractmethod
    def apply_prediction(
        self,
        aux_state: torch.Tensor,
        curr_rep_state: torch.Tensor,
        prediction: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def reconstruct_full_state(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> torch.Tensor: ...

    def bind(self, env: ManagerBasedRlEnv, sim_context: object = None) -> None:
        """Resolve env-dependent tensors (HOME-safe soft joint limits, encoder_bias, action scale, FK)."""
        robot_asset = env.scene["robot"]
        device = robot_asset.data.soft_joint_pos_limits.device
        dtype = robot_asset.data.soft_joint_pos_limits.dtype
        # Use include_home=True soft limits so all-zero HOME boundaries (knees, shoulder_roll)
        # do not suffer artificial standing penalties in either real env or WorldModelEnv.
        joint_names = tuple(getattr(robot_asset, "joint_names", ()))
        if joint_names == robot.TREE_JOINTS:
            sl_dict = robot.soft_limits(
                margin_deg=self._soft_limit_margin_deg, include_home=True
            )
            sl_tensor = torch.tensor(
                [sl_dict[n] for n in joint_names], device=device, dtype=dtype
            )
            robot_asset.data.soft_joint_pos_limits[:] = sl_tensor.unsqueeze(0)
            self._soft_joint_pos_limits = sl_tensor
        else:
            self._soft_joint_pos_limits = robot_asset.data.soft_joint_pos_limits[0]

        # Register action scale & A->C mapping for scaled smoothness & torque-proxy rewards.
        if self.num_joints == len(robot.TREE_JOINTS):
            scale_t = torch.tensor(
                [robot.ACTION_SCALE[n] for n in robot.JOINTS],
                device=device,
                dtype=torch.float32,
            )
            idx_t = torch.tensor(robot.TREE_IN_POLICY_IDX, device=device, dtype=torch.long)
            hlims = robot.policy_hard_limits()
            ah_t = torch.tensor(
                [hlims[n] for n in robot.JOINTS], device=device, dtype=torch.float32
            )
            self.register_buffer("_action_scale_buf", scale_t, persistent=False)
            self.register_buffer("_action_to_tree_idx", idx_t, persistent=False)
            self.register_buffer("_action_hard_limits_buf", ah_t, persistent=False)

        # Bind encoder_bias slice from sim_context so WorldModelEnv._synth_sensor()
        # exposes realistic mechanical zero-offset/slop to the actor during BPTT rollouts.
        if sim_context is not None and hasattr(sim_context, "find"):
            eb_slice = sim_context.find("encoder_bias")
            if eb_slice is not None and (eb_slice.stop - eb_slice.start) == self.num_joints:
                self._encoder_bias_slice = eb_slice
                self.register_buffer(
                    "_encoder_bias_mean",
                    sim_context.mean[eb_slice].to(device=device, dtype=torch.float32),
                    persistent=False,
                )
                self.register_buffer(
                    "_encoder_bias_scale",
                    sim_context.scale[eb_slice].to(device=device, dtype=torch.float32),
                    persistent=False,
                )

    @abstractmethod
    def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
        """``[joint_pos, joint_vel]`` in Tree/physics column order."""
        ...

    @abstractmethod
    def compute_wm_obs(
        self,
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        joint_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize state-derived proprio (without `last_action`) from WM state."""
        ...

    def proprio_obs_dim(self, num_actions: int) -> int:
        return sum(self.proprio_term_widths(num_actions))

    def proprio_term_widths(self, num_actions: int) -> list[int]:
        """Widths of ``[projected_gravity, base_ang_vel, joint_pos, joint_vel, actions]``."""
        return [3, 3, self.num_obs_joints, self.num_obs_joints, num_actions]

    def proprio_noise_bounds(
        self, num_actions: int, device: torch.device | str
    ) -> torch.Tensor:
        widths = self.proprio_term_widths(num_actions)
        halves = PROPRIO_NOISE_HALF_WIDTHS.values()
        return torch.cat(
            [torch.full((w,), h, device=device) for w, h in zip(widths, halves, strict=True)]
        )

    def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs + ((torch.rand_like(obs) * 2.0 - 1.0) * self._proprio_noise_bounds).detach()

    def compute_actor_sensor(
        self,
        rep_state: torch.Tensor,
        sim_ctx: torch.Tensor,
        aux_state: torch.Tensor | None = None,
        joint_state: torch.Tensor | None = None,
        last_action: torch.Tensor | None = None,
        sim_actor_obs: torch.Tensor | None = None,
        noisy: bool = False,
    ) -> torch.Tensor:
        if self.actor_obs_mode == "rep_state":
            return rep_state
        if sim_actor_obs is not None:
            obs = sim_actor_obs
        else:
            if aux_state is None or joint_state is None or last_action is None:
                raise ValueError(
                    "aux_state, joint_state and last_action are required to synthesize "
                    "proprio obs when sim_actor_obs is None"
                )
            obs = self.compute_wm_obs(rep_state, aux_state, joint_state, sim_ctx)
            obs = torch.cat([obs, last_action], dim=-1)
        if noisy:
            obs = self.add_proprio_noise(obs)
        return obs

    def _goal_joint_indices(self) -> torch.Tensor | None:
        return getattr(self, "_obs_joint_indices", None)

    def compute_wm_goal(
        self,
        motion: MotionLoader,
        motion_times: torch.Tensor,
        aux_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``(wm_goal, actor_goal)`` from the future motion window."""
        content = motion_goal_window(motion, motion_times, self._goal_joint_indices())
        target_pos, target_quat = motion_anchor_window(motion, motion_times)
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
        if self.anchor_ori_yaw_align == "current":
            fn = _compiled_assemble_goal_heading_free if root_pos.is_cuda else _assemble_goal_heading_free
        else:
            fn = _compiled_assemble_goal if root_pos.is_cuda else _assemble_goal
        return fn(content, root_pos, root_quat, target_pos, target_quat)

    @abstractmethod
    def world_frame_bodies(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def compute_wm_reward_from_reference(
        self,
        next_rep_state: torch.Tensor,
        next_aux_state: torch.Tensor,
        next_joint_state: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        target_body_pos_w: torch.Tensor,
        target_body_quat_w: torch.Tensor,
        target_body_lin_vel_w: torch.Tensor,
        target_body_ang_vel_w: torch.Tensor,
        *,
        target_joint_pos: torch.Tensor | None = None,
        prev_last_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return tracking_reward(
            next_aux_state,
            *self.world_frame_bodies(next_aux_state, next_rep_state),
            next_joint_state,
            action,
            last_action,
            target_body_pos_w,
            target_body_quat_w,
            target_body_lin_vel_w,
            target_body_ang_vel_w,
            self._soft_joint_pos_limits,
            self.dt,
            cfg=self.reward_cfg,
            target_joint_pos=target_joint_pos,
            prev_last_action=prev_last_action,
            action_scale=self._action_scale_buf,
            action_to_tree_idx=self._action_to_tree_idx,
            action_hard_limits=self._action_hard_limits_buf,
            foot_body_indices=robot.FOOT_BODY_INDICES,
        )

    @abstractmethod
    def loss_blocks(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> dict[str, torch.Tensor]: ...


class GenCoordRepresentation(StateRepresentation):
    """Generalized-coordinate (joint-space) representation.

    Full state: ``[root_pos(3), root_quat(4), qj(N), root_lin_vel(3), root_ang_vel(3), vj(N)]``
    Rep state:  ``[z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]``
    Prediction: ``[dv_b(3), dw_b(3), dvj(N)]`` — accel-level deltas in current root frame.
    """

    LOSS_WEIGHT_CONFIG = {
        **StateRepresentation.LOSS_WEIGHT_CONFIG,
        "joint_pos": "nominal_error_joint_pos",
        "joint_vel": "nominal_error_joint_vel",
    }

    def __init__(
        self,
        num_joints: int,
        default_joint_pos: torch.Tensor,
        *,
        obs_joint_indices: Sequence[int] | None = None,
        reward_cfg: TrackingRewardCfg = DEFAULT_TRACKING_REWARD_CFG,
    ):
        super().__init__(reward_cfg=reward_cfg)
        self.num_joints = num_joints
        self.full_state_dim = 13 + 2 * num_joints
        self.rep_state_dim = rep_state_dim_from_num_joints(num_joints)
        self.prediction_dim = 6 + num_joints
        self.register_buffer("_default_joint_pos", default_joint_pos.clone())
        if obs_joint_indices is not None:
            idx = torch.as_tensor(list(obs_joint_indices), dtype=torch.long, device=default_joint_pos.device)
            if idx.ndim != 1 or idx.numel() == 0:
                raise ValueError("obs_joint_indices must be a non-empty 1-D sequence")
            self.register_buffer("_obs_joint_indices", idx, persistent=False)
            self.num_obs_joints = int(idx.numel())
        else:
            self._obs_joint_indices = None
            self.num_obs_joints = num_joints
        self.fk: ForwardKinematics

    def bind(self, env: ManagerBasedRlEnv, sim_context: object = None) -> None:
        super().bind(env, sim_context)
        motion_cmd = env.command_manager.get_term("motion")
        if hasattr(motion_cmd.motion, "fk"):
            self.fk = motion_cmd.motion.fk
        else:
            robot_asset = env.scene["robot"]
            body_ids = robot_asset.indexing.body_ids
            joint_q_adr = robot_asset.indexing.joint_q_adr
            body_rows = getattr(motion_cmd, "body_indexes", torch.arange(len(body_ids)))
            self.fk = ForwardKinematics(
                env.sim.mj_model,
                body_ids=body_ids,
                joint_q_adr=joint_q_adr,
                body_rows=body_rows,
                device=env.device,
            )

    def bind_standalone(
        self,
        fk: ForwardKinematics,
        soft_joint_pos_limits: torch.Tensor,
    ) -> None:
        """Bind FK and soft limits directly (for standalone CPU tests / offline eval)."""
        self.fk = fk
        self._soft_joint_pos_limits = soft_joint_pos_limits

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        flat = full_state.reshape(-1, self.full_state_dim)
        rep = compute_gencoord_state(flat)
        return rep.reshape(*full_state.shape[:-1], -1)

    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        return full_state[..., :7]

    def apply_prediction(
        self,
        aux_state: torch.Tensor,
        curr_rep_state: torch.Tensor,
        prediction: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-implicit joint-space integration of accel-level deltas."""
        N = self.num_joints
        c = self.substep_coeff
        _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
        dv_b = prediction[..., 0:3]
        dw_b = prediction[..., 3:6]
        dvj = prediction[..., 6 : 6 + N]

        next_v_cur = v_b + dv_b
        next_w_cur = w_b + dw_b
        next_vj = vj + dvj
        next_qj = qj + (vj + c * dvj) * dt

        root_pos = aux_state[..., :3]
        root_quat = aux_state[..., 3:7]
        v_global = quat_apply(root_quat, next_v_cur)
        w_global = quat_apply(root_quat, next_w_cur)
        v_pose = quat_apply(root_quat, v_b + c * dv_b)
        w_pose = quat_apply(root_quat, w_b + c * dw_b)
        next_root_pos = root_pos + v_pose * dt
        next_root_quat = quat_integrate(root_quat, w_pose, dt)

        next_v_b = quat_apply_inverse(next_root_quat, v_global)
        next_w_b = quat_apply_inverse(next_root_quat, w_global)
        world_down = torch.zeros_like(v_global)
        world_down[..., 2] = -1.0
        next_g_b = quat_apply_inverse(next_root_quat, world_down)

        next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
        next_rep = torch.cat(
            [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
            dim=-1,
        )
        return next_aux, next_rep

    def reconstruct_full_state(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> torch.Tensor:
        z, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
        root_pos = aux_state[..., :3]
        root_quat = aux_state[..., 3:7]
        root_pos = torch.cat([root_pos[..., :2], z], dim=-1)
        v_global = quat_apply(root_quat, v_b)
        w_global = quat_apply(root_quat, w_b)
        return torch.cat([root_pos, root_quat, qj, v_global, w_global, vj], dim=-1)

    def loss_blocks(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        _, _, _, _, joint_pos, joint_vel = decompose_rep_state(rep_state)
        return {
            **_root_loss_blocks(aux_state),
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
        }

    def world_frame_bodies(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
        root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
        pos, quat, lin_vel, ang_vel = self.fk(
            root_pos,
            root_quat,
            qj,
            quat_apply(root_quat, v_b),
            quat_apply(root_quat, w_b),
            vj,
        )
        return pos, matrix_from_quat(quat), lin_vel, ang_vel

    def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
        _, _, _, _, qj, vj = decompose_rep_state(rep_state)
        return torch.cat([qj, vj], dim=-1)

    def compute_wm_obs(
        self,
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        joint_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> torch.Tensor:
        del aux_state
        _, g_b, _, w_b, _, _ = decompose_rep_state(rep_state)
        qj, vj = joint_state.chunk(2, dim=-1)
        if (
            self._encoder_bias_slice is not None
            and self._encoder_bias_mean is not None
            and self._encoder_bias_scale is not None
            and sim_ctx.shape[-1] >= self._encoder_bias_slice.stop
        ):
            eb = (
                sim_ctx[..., self._encoder_bias_slice] * self._encoder_bias_scale
                + self._encoder_bias_mean
            )
            qj = qj + eb
        if self._obs_joint_indices is not None:
            idx = self._obs_joint_indices
            qj_obs = qj[..., idx] - self._default_joint_pos[idx]
            vj_obs = vj[..., idx]
        else:
            qj_obs = qj - self._default_joint_pos
            vj_obs = vj
        return torch.cat([g_b, w_b, qj_obs, vj_obs], dim=-1)
