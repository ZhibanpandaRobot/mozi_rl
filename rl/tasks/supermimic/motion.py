"""Single-clip and multi-clip 50 Hz motion library for SuperMimic on MOZI V1.0.

Supports:
- A single `.npz` clip (compatible with `mozi-motion-v1` and `mjlab` tracking NPZ).
- A directory containing `.npz` clips (sorted deterministically).
- A JSON manifest listing clips (`{"clips": [{"path": "..."}, ...]}` or list of paths).

Validates joint names, body names, sampling rate (50 Hz), finiteness, and
unit quaternions against `rl.tasks.supermimic.robot` (`TREE_JOINTS` / `TREE_BODIES`),
automatically re-indexing when an NPZ stores named columns in a different order.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import robot
from .utils.forward_kinematics import ForwardKinematics


def _decode_str_array(arr: np.ndarray) -> tuple[str, ...]:
    return tuple(
        x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
        for x in arr.tolist()
    )


def resolve_motion_files(motion_source: str | Path) -> list[Path]:
    """Resolve a single NPZ, directory of NPZs, or JSON manifest into clip paths."""
    src = Path(motion_source).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Motion source does not exist: {src}")
    if src.is_dir():
        files = sorted(p for p in src.glob("*.npz") if p.is_file())
        if not files:
            raise ValueError(f"No .npz motion files found in directory: {src}")
        return files
    if src.suffix == ".json":
        payload = json.loads(src.read_text())
        raw_clips = payload["clips"] if isinstance(payload, dict) else payload
        if not isinstance(raw_clips, list) or not raw_clips:
            raise ValueError(f"Motion manifest has no clips: {src}")
        files = []
        for entry in raw_clips:
            raw_path = entry["path"] if isinstance(entry, dict) else entry
            p = Path(raw_path)
            if not p.is_absolute():
                p = (src.parent / p).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Manifest clip missing: {p}")
            files.append(p)
        return files
    if src.suffix == ".npz":
        return [src]
    raise ValueError(f"Unsupported motion source {src}; expected .npz, directory, or .json manifest")


def _reorder_axis(
    arr: np.ndarray,
    actual_names: tuple[str, ...] | None,
    expected_names: tuple[str, ...],
    kind: str,
    clip_path: Path,
) -> np.ndarray:
    """Validate or reorder axis 1 of `arr` from `actual_names` to `expected_names`."""
    if actual_names is None:
        if arr.shape[1] != len(expected_names):
            raise ValueError(
                f"{clip_path.name}: {kind} width {arr.shape[1]} != expected {len(expected_names)}"
            )
        return arr
    if actual_names == expected_names:
        return arr
    if set(actual_names) != set(expected_names):
        missing = sorted(set(expected_names) - set(actual_names))
        extra = sorted(set(actual_names) - set(expected_names))
        raise ValueError(
            f"{clip_path.name}: {kind} name mismatch (missing={missing}, extra={extra})"
        )
    idx = [actual_names.index(n) for n in expected_names]
    return arr[:, idx]


def _load_single_clip(
    clip_path: Path,
    expected_joints: tuple[str, ...],
    expected_bodies: tuple[str, ...],
) -> dict[str, np.ndarray]:
    with np.load(clip_path, allow_pickle=False) as data:
        required = (
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"{clip_path.name}: missing required NPZ keys {missing}")

        if "fps" in data:
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if not np.isclose(fps, robot.FPS, atol=1e-2):
                raise ValueError(
                    f"{clip_path.name}: expected {robot.FPS} Hz motion, got fps={fps}"
                )

        joint_names = _decode_str_array(data["joint_names"]) if "joint_names" in data else None
        body_names = _decode_str_array(data["body_names"]) if "body_names" in data else None

        jp = _reorder_axis(
            np.asarray(data["joint_pos"], dtype=np.float32),
            joint_names,
            expected_joints,
            "joint",
            clip_path,
        )
        jv = _reorder_axis(
            np.asarray(data["joint_vel"], dtype=np.float32),
            joint_names,
            expected_joints,
            "joint",
            clip_path,
        )
        bp = _reorder_axis(
            np.asarray(data["body_pos_w"], dtype=np.float32),
            body_names,
            expected_bodies,
            "body",
            clip_path,
        )
        bq = _reorder_axis(
            np.asarray(data["body_quat_w"], dtype=np.float32),
            body_names,
            expected_bodies,
            "body",
            clip_path,
        )
        blv = _reorder_axis(
            np.asarray(data["body_lin_vel_w"], dtype=np.float32),
            body_names,
            expected_bodies,
            "body",
            clip_path,
        )
        bav = _reorder_axis(
            np.asarray(data["body_ang_vel_w"], dtype=np.float32),
            body_names,
            expected_bodies,
            "body",
            clip_path,
        )

    T = jp.shape[0]
    if T < 2:
        raise ValueError(f"{clip_path.name}: clip needs at least 2 frames, got {T}")
    for key, arr in (
        ("joint_pos", jp),
        ("joint_vel", jv),
        ("body_pos_w", bp),
        ("body_quat_w", bq),
        ("body_lin_vel_w", blv),
        ("body_ang_vel_w", bav),
    ):
        if arr.shape[0] != T:
            raise ValueError(f"{clip_path.name}: {key} length {arr.shape[0]} != {T}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{clip_path.name}: non-finite values in {key}")

    qnorm = np.linalg.norm(bq, axis=-1, keepdims=True)
    if np.any(qnorm < 1e-4):
        raise ValueError(f"{clip_path.name}: near-zero quaternion norm in body_quat_w")
    bq = bq / qnorm

    return {
        "joint_pos": jp,
        "joint_vel": jv,
        "body_pos_w": bp,
        "body_quat_w": bq,
        "body_lin_vel_w": blv,
        "body_ang_vel_w": bav,
    }


class MotionLibrary:
    """Concatenated single- or multi-clip motion library for SuperMimic + mjlab 1.3."""

    def __init__(
        self,
        motion_source: str | Path,
        body_indexes: torch.Tensor | Sequence[int] | None = None,
        device: torch.device | str = "cpu",
        *,
        expected_joints: tuple[str, ...] = robot.TREE_JOINTS,
        expected_bodies: tuple[str, ...] = robot.TREE_BODIES,
        fk: ForwardKinematics | None = None,
        cyclic: bool = False,
    ) -> None:
        self.cyclic = bool(cyclic)
        self.device = torch.device(device)
        self.source = Path(motion_source).expanduser().resolve()
        self.files = resolve_motion_files(self.source)
        self.clip_names = tuple(p.stem for p in self.files)
        self.fps = float(robot.FPS)
        self.joint_names = expected_joints

        hasher = hashlib.sha256()
        clips = []
        lengths = []
        for path in self.files:
            raw_bytes = path.read_bytes()
            hasher.update(path.name.encode("utf-8"))
            hasher.update(hashlib.sha256(raw_bytes).digest())
            clip = _load_single_clip(path, expected_joints, expected_bodies)
            clips.append(clip)
            lengths.append(int(clip["joint_pos"].shape[0]))
        self.sha256 = hasher.hexdigest()

        starts = np.cumsum([0, *lengths[:-1]], dtype=np.int64)
        ends = np.cumsum(lengths, dtype=np.int64)
        self.clip_lengths = torch.tensor(lengths, dtype=torch.long, device=self.device)
        self.clip_starts = torch.tensor(starts, dtype=torch.long, device=self.device)
        self.motion_ends = torch.tensor(ends, dtype=torch.long, device=self.device)
        self.num_clips = len(clips)

        def _cat(key: str) -> torch.Tensor:
            return torch.as_tensor(
                np.concatenate([c[key] for c in clips], axis=0),
                dtype=torch.float32,
                device=self.device,
            )

        self.joint_pos = _cat("joint_pos")
        self.joint_vel = _cat("joint_vel")
        self._body_pos_w = _cat("body_pos_w")
        self._body_quat_w = _cat("body_quat_w")
        self._body_lin_vel_w = _cat("body_lin_vel_w")
        self._body_ang_vel_w = _cat("body_ang_vel_w")

        if body_indexes is None:
            self._body_indexes = torch.arange(
                len(expected_bodies), dtype=torch.long, device=self.device
            )
        else:
            self._body_indexes = torch.as_tensor(
                body_indexes, dtype=torch.long, device=self.device
            )
        self.body_names = tuple(expected_bodies[int(i)] for i in self._body_indexes.tolist())
        self.body_pos_w = self._body_pos_w[:, self._body_indexes]
        self.body_quat_w = self._body_quat_w[:, self._body_indexes]
        self.body_lin_vel_w = self._body_lin_vel_w[:, self._body_indexes]
        self.body_ang_vel_w = self._body_ang_vel_w[:, self._body_indexes]

        # Root world-frame aliases used by SuperMimic task_spec & representations.
        self.root_pos_w = self._body_pos_w[:, 0]
        self.root_quat_w = self._body_quat_w[:, 0]
        self.root_lin_vel_w = self._body_lin_vel_w[:, 0]
        self.root_ang_vel_w = self._body_ang_vel_w[:, 0]

        # Per-clip seam geometry for seamless cyclic looping (end -> start rigid stitch).
        end_idx = self.motion_ends - 1
        self.clip_start_pos = self.root_pos_w[self.clip_starts].clone()  # (C, 3)
        self.clip_end_pos = self.root_pos_w[end_idx].clone()  # (C, 3)
        q_start = self.root_quat_w[self.clip_starts]
        q_end = self.root_quat_w[end_idx]
        yaw_start = torch.atan2(
            2.0 * (q_start[:, 0] * q_start[:, 3] + q_start[:, 1] * q_start[:, 2]),
            1.0 - 2.0 * (q_start[:, 2] ** 2 + q_start[:, 3] ** 2),
        )
        yaw_end = torch.atan2(
            2.0 * (q_end[:, 0] * q_end[:, 3] + q_end[:, 1] * q_end[:, 2]),
            1.0 - 2.0 * (q_end[:, 2] ** 2 + q_end[:, 3] ** 2),
        )
        self.max_goal_wraps = int(1 + 45 // max(1, min(lengths)))
        self.clip_yaw_deltas = torch.remainder(
            yaw_end - yaw_start + torch.pi, 2.0 * torch.pi
        ) - torch.pi  # (C,)

        self.time_step_total = int(self.joint_pos.shape[0])
        self.fk: ForwardKinematics = (
            fk
            if fk is not None
            else robot.build_fk(
                body_names=self.body_names,
                joint_names=expected_joints,
                device=str(self.device),
                dtype=torch.float32,
            )
        )

    def body_state(
        self, time_steps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w)`` at `time_steps`."""
        return (
            self.body_pos_w[time_steps],
            self.body_quat_w[time_steps],
            self.body_lin_vel_w[time_steps],
            self.body_ang_vel_w[time_steps],
        )


def save_procedural_demo_motion(
    output_path: str | Path,
    *,
    kind: str = "squat_wave",
    duration_s: float = 3.0,
) -> Path:
    """Generate a physically consistent 50 Hz MOZI V1.0 NPZ clip via Step 1 FK.

    Intended for CPU unit tests, `--dry-run`, and GPU smoke verification before
    real mocap datasets are connected.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    T = max(20, int(round(duration_s * robot.FPS)))
    t = torch.arange(T, dtype=torch.float64) * robot.POLICY_DT
    # Smooth window (0 at start/end) so clip starts and ends cleanly at zero HOME.
    env = torch.sin(torch.pi * t / (t[-1] + 1e-8)).pow(2)

    qj = torch.zeros(T, len(robot.TREE_JOINTS), dtype=torch.float64)
    if kind == "squat_wave":
        phase = 2.0 * torch.pi * t / max(duration_s, 0.5)
        knee = 0.25 * env * (0.5 - 0.5 * torch.cos(2.0 * phase))
        hip_p = -0.5 * knee
        ankle_p = -0.5 * knee
        arm_wave = -0.6 * env * torch.sin(phase)
        for side in ("right", "left"):
            qj[:, robot.TREE_JOINTS.index(f"{side}_knee")] = knee
            qj[:, robot.TREE_JOINTS.index(f"{side}_hip_pitch")] = hip_p
            qj[:, robot.TREE_JOINTS.index(f"{side}_ankle_pitch")] = ankle_p
        qj[:, robot.TREE_JOINTS.index("right_shoulder_pitch")] = arm_wave
        qj[:, robot.TREE_JOINTS.index("left_shoulder_pitch")] = -arm_wave
    elif kind == "stand":
        pass
    else:
        raise ValueError(f"Unknown procedural motion kind: {kind!r}")

    # Clamp strictly inside soft limits.
    soft = robot.soft_limits()
    for i, name in enumerate(robot.TREE_JOINTS):
        lo, hi = soft[name]
        qj[:, i] = qj[:, i].clamp(lo, hi)

    vj = torch.gradient(qj, spacing=robot.POLICY_DT, dim=0)[0]

    # Compute root height per frame so the lowest foot stays near ground level.
    fk = robot.build_fk(dtype=torch.float64)
    root_pos = torch.zeros(T, 3, dtype=torch.float64)
    root_quat = torch.zeros(T, 4, dtype=torch.float64)
    root_quat[:, 0] = 1.0
    zeros3 = torch.zeros(T, 3, dtype=torch.float64)
    bp0, _, _, _ = fk(root_pos, root_quat, qj, zeros3, zeros3, vj)
    foot_r = robot.TREE_BODIES.index("foot")
    foot_l = robot.TREE_BODIES.index("foot_2")
    # Sole site sits 0.0275 m below foot body origin in foot frame.
    min_foot_z = torch.minimum(bp0[:, foot_r, 2], bp0[:, foot_l, 2]) - 0.0275
    root_pos[:, 2] = -min_foot_z + 0.001
    root_lin = torch.gradient(root_pos, spacing=robot.POLICY_DT, dim=0)[0]

    body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w = fk(
        root_pos, root_quat, qj, root_lin, zeros3, vj
    )
    # Enforce frame-to-frame quaternion sign continuity.
    bq_np = body_quat_w.numpy()
    for k in range(1, T):
        dot = (bq_np[k] * bq_np[k - 1]).sum(axis=-1, keepdims=True)
        bq_np[k] = np.where(dot < 0.0, -bq_np[k], bq_np[k])

    np.savez(
        out,
        fps=np.array(robot.FPS, dtype=np.int32),
        joint_names=np.array(robot.TREE_JOINTS),
        body_names=np.array(robot.TREE_BODIES),
        joint_pos=qj.numpy().astype(np.float32),
        joint_vel=vj.numpy().astype(np.float32),
        body_pos_w=body_pos_w.numpy().astype(np.float32),
        body_quat_w=bq_np.astype(np.float32),
        body_lin_vel_w=body_lin_vel_w.numpy().astype(np.float32),
        body_ang_vel_w=body_ang_vel_w.numpy().astype(np.float32),
        metadata=np.array(
            json.dumps(
                {
                    "schema": "mozi-motion-v1",
                    "robot": robot.MODEL_ID,
                    "source_kind": "procedural_demo",
                    "kind": kind,
                }
            )
        ),
    )
    return out
