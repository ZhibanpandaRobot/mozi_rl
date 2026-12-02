"""Differentiable batched forward kinematics for floating-base robots.

Ported and adapted from HybridRobotics/mjlab_research
(`src/mjlab/utils/forward_kinematics.py`, Apache License 2.0) so that
SuperMimic's GenCoord world model runs cleanly on `mjlab==1.3.0`.

Computes world-frame body link pose and velocity matching MuJoCo's
`mj_forward` + `mj_objectVelocity(..., mjOBJ_XBODY, ..., flg_local=0)` and
mjlab's `body_link_pose_w` / `body_link_vel_w` conventions.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np
import torch

Vec = tuple[torch.Tensor, ...]


class ForwardKinematics:
    """Precomputed kinematic path constants and differentiable batched FK pass.

    Parameters
    ----------
    mj_model:
        Compiled MuJoCo model of the robot (single-robot model).
    body_ids:
        Robot's global MuJoCo body ids in entity order; `body_ids[0]` must be
        the free-joint root directly under `world` (id 0).
    joint_q_adr:
        MuJoCo `qpos` addresses corresponding to each column of `joint_pos` /
        `joint_vel`.
    body_rows:
        Entity body indices (indexes into `body_ids`) to return, in output order.
    dtype:
        Tensor dtype for precomputed kinematic constants.
    device:
        Target torch device.
    """

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        body_ids: torch.Tensor | Sequence[int],
        joint_q_adr: torch.Tensor | Sequence[int],
        body_rows: torch.Tensor | Sequence[int],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ):
        body_id_list = [int(x) for x in body_ids]
        q_adr_list = [int(x) for x in joint_q_adr]
        row_indices = [int(x) for x in body_rows]
        if not row_indices:
            raise ValueError("body_rows must be non-empty")

        rows = [body_id_list[row] for row in row_indices]
        col_of = {adr: col for col, adr in enumerate(q_adr_list)}
        tree: set[int] = set()
        for body in rows:
            cur = body
            while cur and cur not in tree:
                tree.add(cur)
                cur = int(mj_model.body_parentid[cur])
        order = sorted(tree)  # MuJoCo guarantees parent id < child id

        free, hinge = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE
        zero, identity = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        # (parent_step, joint_col, qpos0, axis, anchor, offset_pos, offset_quat).
        # Step 0 is the root identity; fixed/padded steps index column J (zero pad).
        fixed = (len(col_of), 0.0, zero, zero)
        steps: list[tuple] = [(0, *fixed, zero, identity)]
        step_of = {order[0]: 0}
        for body in order:
            parent = int(mj_model.body_parentid[body])
            first = int(mj_model.body_jntadr[body])
            joints = range(first, first + int(mj_model.body_jntnum[body]))
            kinds = [mj_model.jnt_type[j] for j in joints]
            is_root = body == body_id_list[0]
            if (parent == 0) != is_root or kinds != ([free] if is_root else [hinge] * len(kinds)):
                raise ValueError(
                    f"body {mj_model.body(body).name}: needs the entity's first body as its "
                    "free-joint root under the world, with only hinge joints below it"
                )
            if is_root:
                continue
            adrs = [int(mj_model.jnt_qposadr[j]) for j in joints]
            hinges = [
                (col_of[a], float(mj_model.qpos0[a]), mj_model.jnt_axis[j], mj_model.jnt_pos[j])
                for j, a in zip(joints, adrs, strict=True)
            ]
            step = step_of[parent]
            offset = mj_model.body_pos[body], mj_model.body_quat[body]
            for joint in hinges or [fixed]:
                steps.append((step, *joint, *offset))
                step, offset = len(steps) - 1, (zero, identity)
            step_of[body] = step

        # Front-pad every returned body's root-to-body path to uniform depth.
        # Keep depth >= 1 so root-only queries still broadcast cleanly to (..., R).
        paths = []
        for body in rows:
            step, path = step_of[body], []
            while step:
                path.append(step)
                step = steps[step][0]
            paths.append(path[::-1])
        depth = max(1, max(map(len, paths)))
        paths = [[0] * (depth - len(path)) + path for path in paths]

        # Precompute per-step parent-frame anchor, parent-frame axis, local anchor,
        # offset quaternion o, and o * (0, axis) for fast batched quaternion turning.
        consts = np.zeros((depth, len(rows), 17), dtype=np.float64)
        for r, path in enumerate(paths):
            for d, step in enumerate(path):
                _, _, _, axis, anchor, offset_pos, offset_quat = steps[step]
                parent_anchor = np.zeros(3, dtype=np.float64)
                parent_axis = np.zeros(3, dtype=np.float64)
                turned = np.zeros(4, dtype=np.float64)
                mujoco.mju_rotVecQuat(parent_anchor, anchor, offset_quat)
                mujoco.mju_rotVecQuat(parent_axis, axis, offset_quat)
                mujoco.mju_mulQuat(turned, offset_quat, np.concatenate([[0.0], axis]))
                consts[d, r] = np.concatenate(
                    [offset_pos + parent_anchor, parent_axis, anchor, offset_quat, turned]
                )

        self.consts = torch.as_tensor(consts, device=device, dtype=dtype)
        by_step = [[steps[s] for s in path] for path in zip(*paths, strict=True)]
        self.col = torch.tensor([[s[1] for s in d] for d in by_step], device=device, dtype=torch.long)
        self.qpos0 = torch.tensor(
            [[s[2] for s in d] for d in by_step], device=device, dtype=dtype
        )
        self.num_joints = len(col_of)
        self.num_bodies = len(rows)
        self.body_names = [mj_model.body(b).name.split("/")[-1] for b in rows]
        names = {
            int(adr): mj_model.joint(j).name.split("/")[-1]
            for j, adr in enumerate(mj_model.jnt_qposadr)
        }
        self.joint_names = [names[adr] for adr in col_of if adr in names]

    @classmethod
    def from_mj_model(
        cls,
        mj_model: mujoco.MjModel,
        *,
        body_names: Sequence[str] | None = None,
        joint_names: Sequence[str] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> ForwardKinematics:
        """Build directly from a single-robot MjModel without requiring an mjlab Entity."""
        body_ids = list(range(1, mj_model.nbody))
        if not body_ids:
            raise ValueError("MjModel contains no non-world bodies")
        name_to_row = {mj_model.body(bid).name: row for row, bid in enumerate(body_ids)}
        if body_names is None:
            body_rows = list(range(len(body_ids)))
        else:
            body_rows = [name_to_row[name] for name in body_names]

        if joint_names is None:
            hinge_ids = [
                j for j in range(mj_model.njnt) if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            ]
        else:
            hinge_ids = [mj_model.joint(name).id for name in joint_names]
        joint_q_adr = [int(mj_model.jnt_qposadr[j]) for j in hinge_ids]
        return cls(
            mj_model,
            body_ids=body_ids,
            joint_q_adr=joint_q_adr,
            body_rows=body_rows,
            dtype=dtype,
            device=device,
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> ForwardKinematics:
        """Move precomputed constants to a target device and/or floating dtype."""
        if device is not None or dtype is not None:
            self.consts = self.consts.to(device=device, dtype=dtype)
            self.qpos0 = self.qpos0.to(device=device, dtype=dtype)
        if device is not None:
            self.col = self.col.to(device=device)
        return self

    def __call__(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute world-frame poses and link velocities for all configured bodies.

        Inputs
        ------
        root_pos:      ``(..., 3)`` world position of root link
        root_quat:     ``(..., 4)`` world wxyz quaternion of root link
        joint_pos:     ``(..., J)`` hinge joint angles matching `joint_names`
        root_lin_vel:  ``(..., 3)`` world linear velocity of root link origin
        root_ang_vel:  ``(..., 3)`` world angular velocity of root link
        joint_vel:     ``(..., J)`` hinge joint velocities matching `joint_names`

        Returns
        -------
        ``(pos_w, quat_w, lin_vel_w, ang_vel_w)`` with shapes
        ``(..., R, 3)``, ``(..., R, 4)``, ``(..., R, 3)``, ``(..., R, 3)``.
        """
        joint_pos, joint_vel = (
            torch.nn.functional.pad(x, (0, 1)) for x in (joint_pos, joint_vel)
        )
        zero, one = root_pos.new_zeros(()), root_pos.new_ones(())
        pos: Vec = (zero, zero, zero)
        quat: Vec = (one, zero, zero, zero)
        lin: Vec = (zero, zero, zero)
        ang: Vec = (zero, zero, zero)

        for col, qpos0, consts in zip(self.col, self.qpos0, self.consts, strict=True):
            c = consts.unbind(-1)
            half = (joint_pos[..., col] - qpos0) / 2.0
            # Hinge anchor and angular twist in the root frame, from parent pose.
            anchor = _add(pos, _rotate(quat, c[:3]))
            twist = tuple(a * joint_vel[..., col] for a in _rotate(quat, c[3:6]))
            turn = tuple(
                half.cos() * o + half.sin() * t for o, t in zip(c[9:13], c[13:], strict=True)
            )
            quat = _mul(quat, turn)
            pos = _sub(anchor, _rotate(quat, c[6:9]))
            ang = _add(ang, twist)
            lin = _add(lin, _cross(anchor, twist))

        w, x, y, z = root_quat.unsqueeze(-2).unbind(-1)
        norm = (w * w + x * x + y * y + z * z).sqrt()
        root = (w / norm, x / norm, y / norm, z / norm)
        pos = _rotate(root, pos)
        ang = _add(root_ang_vel.unsqueeze(-2).unbind(-1), _rotate(root, ang))
        lin = _add(root_lin_vel.unsqueeze(-2).unbind(-1), _rotate(root, lin))
        lin = _add(lin, _cross(ang, pos))
        pos = _add(root_pos.unsqueeze(-2).unbind(-1), pos)
        state = torch.stack([*pos, *_mul(root, quat), *lin, *ang], dim=-1)
        pos_w, quat_w, lin_vel_w, ang_vel_w = state.split((3, 4, 3, 3), dim=-1)
        return pos_w, quat_w, lin_vel_w, ang_vel_w


def _add(a: Vec, b: Vec) -> Vec:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _sub(a: Vec, b: Vec) -> Vec:
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate(q: Vec, v: Vec) -> Vec:
    """Rotate 3-vector `v` by unit wxyz quaternion `q`."""
    t = tuple(2.0 * x for x in _cross(q[1:], v))
    return _add(_add(v, tuple(q[0] * x for x in t)), _cross(q[1:], t))


def _mul(a: Vec, b: Vec) -> Vec:
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )
