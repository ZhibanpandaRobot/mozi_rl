"""Shared geometry and tensor utilities for SuperMimic.

Ported from HybridRobotics/supermimic (`src/supermimic/utils/helpers.py`,
Apache License 2.0).
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_mul


def extract_action_scale_offset(env: object) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract action scale and default offset from an env's action manager.

    Handles both scalar (float/int) and per-joint tensor `_scale` / `_offset`,
    returning 1-D `(A,)` float32 tensors on the environment device.
    """
    action_manager = env.unwrapped.action_manager  # type: ignore[attr-defined]
    action_term = action_manager.get_term(action_manager.active_terms[0])
    device = env.unwrapped.device  # type: ignore[attr-defined]
    num_actions = int(action_term.action_dim)

    raw_scale = getattr(action_term, "_scale", getattr(action_term, "scale", 1.0))
    if isinstance(raw_scale, torch.Tensor):
        scale = raw_scale.to(device=device, dtype=torch.float32)
        if scale.dim() > 1:
            scale = scale[0]
    else:
        scale = torch.full((num_actions,), float(raw_scale), device=device, dtype=torch.float32)

    raw_offset = getattr(action_term, "_offset", 0.0)
    if isinstance(raw_offset, torch.Tensor):
        offset = raw_offset.to(device=device, dtype=torch.float32)
        if offset.dim() > 1:
            offset = offset[0]
    else:
        offset = torch.full((num_actions,), float(raw_offset), device=device, dtype=torch.float32)

    return scale, offset


def matrix_to_quat(rot_mat: torch.Tensor) -> torch.Tensor:
    """Rotation matrix to wxyz quaternion — torch.compile / CUDA-graph safe.

    Uses ``torch.clamp`` + ``torch.gather`` instead of boolean advanced indexing
    so tensor shapes stay static.
    """
    m00, m01, m02 = rot_mat[..., 0, 0], rot_mat[..., 0, 1], rot_mat[..., 0, 2]
    m10, m11, m12 = rot_mat[..., 1, 0], rot_mat[..., 1, 1], rot_mat[..., 1, 2]
    m20, m21, m22 = rot_mat[..., 2, 0], rot_mat[..., 2, 1], rot_mat[..., 2, 2]

    q_abs = torch.sqrt(
        torch.clamp(
            torch.stack(
                [
                    1.0 + m00 + m11 + m22,
                    1.0 + m00 - m11 - m22,
                    1.0 - m00 + m11 - m22,
                    1.0 - m00 - m11 + m22,
                ],
                dim=-1,
            ),
            min=1e-10,
        )
    )

    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )  # (..., 4, 4)

    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].clamp(min=0.1))

    best = q_abs.argmax(dim=-1)
    best_expanded = best[..., None, None].expand(*best.shape, 1, 4)
    return quat_candidates.gather(-2, best_expanded).squeeze(-2)


def small_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` without TF32 rounding, fusable by ``torch.compile``."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation (first two columns) to 3x3 matrix."""
    cols = rot6d.unflatten(-1, (3, 2))
    a1 = cols[..., 0]
    a2 = cols[..., 1]

    b1 = torch.nn.functional.normalize(a1, dim=-1)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = torch.nn.functional.normalize(a2 - dot * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-1)


def rotation_error_magnitude(mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    """Geodesic angular distance between two rotation matrices, in radians."""
    tr = torch.sum(mat1 * mat2, dim=(-2, -1))
    cos_angle = torch.clamp((tr - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cos_angle)


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions to 6D rotation representation."""
    mat = matrix_from_quat(quat)
    return mat[..., :2].flatten(-2, -1)


def unpack_obs_dims(obs: object) -> tuple[int, int]:
    """Extract ``(full_state_dim, goal_dim)`` from a TensorDict/dict or tensor."""
    state_obs = obs["full_state"] if hasattr(obs, "keys") else obs  # type: ignore[index]
    goal_obs = obs["goal"] if hasattr(obs, "keys") else obs  # type: ignore[index]
    return state_obs.shape[-1], goal_obs.shape[-1]


def rodrigues_precompute(
    omega: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose axis-angle vector into ``(unit_axis, cos_angle, sin_angle)``."""
    angle = torch.sqrt((omega * omega).sum(-1, keepdim=True) + 1e-8)
    k = omega / angle
    return k, torch.cos(angle), torch.sin(angle)


def rodrigues_apply(
    v: torch.Tensor,
    k: torch.Tensor,
    cos_a: torch.Tensor,
    sin_a: torch.Tensor,
) -> torch.Tensor:
    """Rotate 3-vectors ``v`` with precomputed Rodrigues quantities."""
    k_cross_v = torch.linalg.cross(k, v, dim=-1)
    k_dot_v = (k * v).sum(-1, keepdim=True)
    return cos_a * v + sin_a * k_cross_v + (1.0 - cos_a) * k_dot_v * k


def rodrigues_rotate(v: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vectors ``v`` by axis-angle ``omega``."""
    k, cos_a, sin_a = rodrigues_precompute(omega)
    return rodrigues_apply(v, k, cos_a, sin_a)


def quat_integrate(
    quat: torch.Tensor, ang_vel: torch.Tensor, dt: float
) -> torch.Tensor:
    """Integrate wxyz quaternion by world-frame angular velocity over ``dt``."""
    omega = ang_vel * dt
    norm_sq = (omega * omega).sum(dim=-1, keepdim=True)
    norm_safe = torch.sqrt(norm_sq + 1e-8)
    half_angle = norm_safe / 2.0
    axis = omega / norm_safe
    delta_q = torch.cat([torch.cos(half_angle), torch.sin(half_angle) * axis], dim=-1)
    q_next = quat_mul(delta_q, quat)
    return q_next / torch.norm(q_next, dim=-1, keepdim=True)
