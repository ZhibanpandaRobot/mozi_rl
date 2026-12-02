"""ONNX exporter, parity verifier (< 1e-4), and inference wrapper for SuperMimic.

Ported and adapted from HybridRobotics/supermimic (`src/supermimic/runners/exporter.py`,
Apache License 2.0) to conform to MOZI V1.0's `mozi-supermimic-v1` deploy contract:
- Full 19-DoF Policy A-order actuated joints (`ONNX_JOINT_NAMES == JOINTS == head + BODY_JOINTS`).
- Verifies every exported ONNX graph against PyTorch over 20 random inputs using
  `onnxruntime` (`max_abs_error < 1e-4`) and writes `policy_contract.json`.
- Supports both live `ManagerBasedRlEnv` export and standalone CPU export.
"""

from __future__ import annotations
from ....policy_manifest import write_policy_files

import copy
import hashlib
import json
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn as nn

from .. import CONTRACT_VERSION, robot
from ..models import MultiEncoderAE
from ..representations import term_major_to_temporal

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from ..motion import MotionLibrary

_MOTION_OUTPUT_NAMES = [
    "actions",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
]


def _export_onnx(
    module: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    path: Path,
) -> nn.Module:
    """Export a detached CPU copy of `module` to ONNX and return the CPU copy."""
    cpu_mod = copy.deepcopy(module).cpu().eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        cpu_mod,
        sample_inputs,
        str(path),
        export_params=True,
        opset_version=18,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={},
        dynamo=False,
    )
    return cpu_mod


def _attach_mozi_metadata(onnx_path: Path, meta: dict[str, str]) -> None:
    import onnx

    model = onnx.load(str(onnx_path))
    existing = {p.key: p.value for p in model.metadata_props}
    existing.update({k: str(v) for k, v in meta.items()})
    onnx.helper.set_model_props(model, existing)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def _verify_onnx_parity(
    cpu_module: nn.Module,
    onnx_path: Path,
    input_specs: list[tuple[str, tuple[int, ...], str]],
    *,
    num_samples: int = 20,
    max_tol: float = 1e-4,
    time_step_max: int = 1,
) -> float:
    """Check PyTorch vs ONNXRuntime max absolute error on actions across random inputs."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(42)
    max_err = 0.0
    with torch.inference_mode():
        for _ in range(num_samples):
            feed: dict[str, np.ndarray] = {}
            pt_inputs: list[torch.Tensor] = []
            for name, shape, kind in input_specs:
                if kind == "time_step":
                    arr = rng.integers(0, max(1, time_step_max), size=shape).astype(np.float32)
                else:
                    arr = rng.normal(0.0, 0.3, size=shape).astype(np.float32)
                feed[name] = arr
                pt_inputs.append(torch.from_numpy(arr))
            pt_out = cpu_module(*pt_inputs)
            pt_act = (pt_out[0] if isinstance(pt_out, tuple) else pt_out).numpy()
            ort_act = session.run(None, feed)[0]
            err = float(np.max(np.abs(pt_act - ort_act)))
            max_err = max(max_err, err)
    if not np.isfinite(max_err) or max_err > max_tol:
        raise RuntimeError(
            f"ONNX parity check failed for {onnx_path.name}: max_abs_error={max_err:.6g} > {max_tol}"
        )
    return max_err


class _SingleEncoderOnnx(nn.Module):
    """Single-task slice of `MultiEncoderAE`: ``cat([term_major_history, goal]) -> action``.

    Exports the optional `history_encoder` + skip-connection `latest_obs`, omitting the
    training-only RMA `priv_head` so deployment inference stays compact and exact.
    """

    def __init__(
        self, actor: MultiEncoderAE, task_name: str, term_widths: list[int]
    ) -> None:
        super().__init__()
        self.obs_normalizer = actor.obs_normalizer
        self.goal_normalizer = actor.goal_normalizers[task_name]
        self.encoder = actor.encoders[task_name]
        self.history_encoder = getattr(actor, "history_encoder", None)
        self.decoder = actor.decoder
        self.history_length = actor.history_length
        self.hist_size = actor.history_length * actor.obs_dim
        self.term_widths = list(term_widths)
        self.goal_dim = next(ts for ts in actor.task_specs if ts.name == task_name).goal_dim
        self.input_size = self.hist_size + self.goal_dim
        self.action_clip = float(robot.ACTION_CLIP)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        history = term_major_to_temporal(
            x[..., : self.hist_size], self.term_widths, self.history_length
        )
        goal = x[..., self.hist_size :]
        history_n = self.obs_normalizer(history)
        z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
        if self.history_encoder is not None:
            h_feat = self.history_encoder(history_n.flatten(start_dim=1))
            latest_n = history_n[:, -1, :]
            raw = self.decoder(torch.cat([z, h_feat, latest_n], dim=-1))
        else:
            raw = self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))
        return torch.clamp(raw, -self.action_clip, self.action_clip)


class _MotionDeployWrapper(nn.Module):
    """Encoder slice + baked reference motion lookup tables."""

    def __init__(
        self,
        actor: MultiEncoderAE,
        motion: MotionLibrary,
        task_name: str,
        term_widths: list[int],
        command_table: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.actor = _SingleEncoderOnnx(actor, task_name, term_widths)
        self._has_command = command_table is not None
        self.obs_input_size = (
            self.actor.hist_size if self._has_command else self.actor.input_size
        )
        if self._has_command:
            assert command_table is not None
            self.register_buffer("_command_table", command_table.detach().cpu())

        frames = torch.arange(motion.time_step_total, device=motion.joint_pos.device)
        body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w = motion.body_state(frames)
        self.register_buffer("_joint_pos", motion.joint_pos.detach().cpu())
        self.register_buffer("_joint_vel", motion.joint_vel.detach().cpu())
        self.register_buffer("_body_pos_w", body_pos_w.detach().cpu())
        self.register_buffer("_body_quat_w", body_quat_w.detach().cpu())
        self.register_buffer("_body_lin_vel_w", body_lin_vel_w.detach().cpu())
        self.register_buffer("_body_ang_vel_w", body_ang_vel_w.detach().cpu())
        self._time_step_total = int(self._joint_pos.shape[0])

    def forward(
        self, x: torch.Tensor, time_step: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        t = torch.clamp(time_step.long().squeeze(-1), min=0, max=self._time_step_total - 1)
        actor_in = (
            torch.cat([x, self._command_table[t]], dim=-1) if self._has_command else x
        )
        return (
            self.actor(actor_in),
            self._joint_pos[t],
            self._joint_vel[t],
            self._body_pos_w[t],
            self._body_quat_w[t],
            self._body_lin_vel_w[t],
            self._body_ang_vel_w[t],
        )


def _base_mozi_contract(
    *,
    task_slot: str,
    actor: MultiEncoderAE,
    term_widths: list[int],
    run_name: str,
    motion_sha256: str,
    obs_names: list[str],
    obs_history_lengths: list[int],
    input_dim: int,
    has_motion_buffers: bool,
    motion_length: int,
    cyclic_motion: bool = False,
    kp_fw_legs: float = 5.0,
    kp_fw_others: float = 5.0,
    kp_fw_per_joint: tuple[float, ...] | list[float] | None = None,
    delay_min_lag: int | None = None,
    delay_max_lag: int | None = None,
    delay_nominal_lag: int | None = None,
    anchor_ori_yaw_align: str = "none",
    joint_vel_source: str = "servo",
) -> dict[str, str]:
    hard_A = robot.policy_hard_limits()
    soft_A = robot.policy_soft_limits()
    kp_vec_A = (
        tuple(float(x) for x in kp_fw_per_joint)
        if kp_fw_per_joint is not None
        else robot.kp_fw_per_policy_joint(kp_fw_legs, kp_fw_others)
    )
    contract = {
        "contract_version": CONTRACT_VERSION,
        "task": "supermimic",
        "task_slot": task_slot,
        "run_name": run_name,
        "robot": robot.MODEL_ID,
        # Strategy A-order with leading head matches mozi_runtime deploy checks.
        "joint_names": ",".join(robot.ONNX_JOINT_NAMES),
        "action_joint_names": ",".join(robot.JOINTS),
        "tree_joint_names": ",".join(robot.TREE_JOINTS),
        "body_names": ",".join(robot.TRACKED_BODIES),
        "anchor_body_name": robot.ROOT_BODY,
        "default_joint_pos": ",".join(str(robot.HOME[n]) for n in robot.ONNX_JOINT_NAMES),
        "action_clip": str(robot.ACTION_CLIP),
        "action_scale": ",".join(str(robot.ACTION_SCALE[n]) for n in robot.JOINTS),
        "joint_limits": json.dumps({k: list(v) for k, v in hard_A.items()}),
        "soft_joint_limits": json.dumps({k: list(v) for k, v in soft_A.items()}),
        "policy_dt": str(robot.POLICY_DT),
        "history_length": str(actor.history_length),
        "proprio_obs_dim": str(actor.obs_dim),
        "term_widths": json.dumps(list(term_widths)),
        "observation_names": json.dumps(obs_names),
        "observation_history_lengths": json.dumps(obs_history_lengths),
        "input_dim": str(input_dim),
        "action_dim": str(len(robot.JOINTS)),
        "has_motion_buffers": "true" if has_motion_buffers else "false",
        "motion_length": str(motion_length),
        "cyclic_motion": "true" if cyclic_motion else "false",
        "motion_sha256": motion_sha256,
        "xml_sha256": hashlib.sha256(robot.XML.read_bytes()).hexdigest(),
        "bam_sha256": hashlib.sha256(robot.BAM_JSON.read_bytes()).hexdigest(),
        "bam_motor": "sts3215",
        "firmware_kp": str(kp_fw_others),
        "kp_fw_legs": str(kp_fw_legs),
        "kp_fw_others": str(kp_fw_others),
        "kp_fw_per_joint": ",".join(str(x) for x in kp_vec_A),
        "includes_head": "true",
        "head_control": "policy",
        "gyro_frame": "trunk",
        "anchor_ori_yaw_align": str(anchor_ori_yaw_align),
        "joint_vel_source": str(joint_vel_source),
        "last_action_semantics": "clipped",
        "action_semantics": "clip(default_joint_pos + action_scale * clip(action, -action_clip, action_clip), joint_limits)",
        "deployment_status": "candidate_not_hardware_validated",
    }
    if delay_min_lag is not None and delay_max_lag is not None:
        step_ms = robot.DT * 1000.0
        d_min = int(delay_min_lag)
        d_max = int(delay_max_lag)
        d_nom = d_min if delay_nominal_lag is None else max(d_min, min(d_max, int(delay_nominal_lag)))
        contract.update(
            {
                "delay_min_lag": str(d_min),
                "delay_max_lag": str(d_max),
                "delay_nominal_lag": str(d_nom),
                "delay_min_ms": f"{d_min * step_ms:g}",
                "delay_max_ms": f"{d_max * step_ms:g}",
                "delay_nominal_ms": f"{d_nom * step_ms:g}",
            }
        )
    return contract


def export_actor_standalone(
    *,
    actor: MultiEncoderAE,
    motion: MotionLibrary,
    path: str | Path,
    run_name: str,
    term_widths: list[int],
    include_motion_buffers: bool | None = None,
    kp_fw_legs: float = 5.0,
    kp_fw_others: float = 5.0,
    kp_fw_per_joint: tuple[float, ...] | list[float] | None = None,
    delay_min_lag: int | None = None,
    delay_max_lag: int | None = None,
    delay_nominal_lag: int | None = None,
    anchor_ori_yaw_align: str = "none",
    joint_vel_source: str = "servo",
) -> dict:
    """Export per-task ONNX policies + `policy_contract.json` without needing a GPU env."""
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_terms = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions"]
    bake_buffers = (
        motion.time_step_total <= 15_000
        if include_motion_buffers is None
        else include_motion_buffers
    )

    single_motion = len(actor.task_specs) == 1 and actor.task_specs[0].name == "motion"
    artifacts: dict[str, dict] = {}
    for ts in actor.task_specs:
        filename = "policy.onnx" if single_motion else f"policy_{ts.name}.onnx"
        onnx_path = out_dir / filename
        if ts.name == "motion" and bake_buffers:
            wrapper = _MotionDeployWrapper(actor, motion, "motion", term_widths)
            cpu_mod = _export_onnx(
                wrapper,
                (torch.zeros(1, wrapper.obs_input_size), torch.zeros(1, 1)),
                ["obs", "time_step"],
                _MOTION_OUTPUT_NAMES,
                onnx_path,
            )
            obs_names = actor_terms + ["command", "motion_anchor_ori_b"]
            hist_lens = [actor.history_length] * len(actor_terms) + [1, 1]
            meta = _base_mozi_contract(
                task_slot="motion",
                actor=actor,
                term_widths=term_widths,
                run_name=run_name,
                motion_sha256=motion.sha256,
                obs_names=obs_names,
                obs_history_lengths=hist_lens,
                input_dim=wrapper.obs_input_size,
                has_motion_buffers=True,
                motion_length=motion.time_step_total,
                cyclic_motion=bool(getattr(motion, "cyclic", False)),
                kp_fw_legs=kp_fw_legs,
                kp_fw_others=kp_fw_others,
                kp_fw_per_joint=kp_fw_per_joint,
                delay_min_lag=delay_min_lag,
                delay_max_lag=delay_max_lag,
                delay_nominal_lag=delay_nominal_lag,
                anchor_ori_yaw_align=anchor_ori_yaw_align,
                joint_vel_source=joint_vel_source,
            )
            _attach_mozi_metadata(onnx_path, meta)
            err = _verify_onnx_parity(
                cpu_mod,
                onnx_path,
                [
                    ("obs", (1, wrapper.obs_input_size), "normal"),
                    ("time_step", (1, 1), "time_step"),
                ],
                time_step_max=motion.time_step_total,
            )
            artifacts[ts.name] = {
                "file": filename,
                "onnx_max_abs_error": err,
                "input_shape": [1, wrapper.obs_input_size],
                "output_shape": [1, len(robot.JOINTS)],
                **meta,
            }
        else:
            wrapper = _SingleEncoderOnnx(actor, ts.name, term_widths)
            cpu_mod = _export_onnx(
                wrapper,
                (torch.zeros(1, wrapper.input_size),),
                ["obs"],
                ["actions"],
                onnx_path,
            )
            goal_names = (
                ["command", "motion_anchor_ori_b"] if ts.name == "motion" else ["command"]
            )
            obs_names = actor_terms + goal_names
            hist_lens = [actor.history_length] * len(actor_terms) + [1] * len(goal_names)
            meta = _base_mozi_contract(
                task_slot=ts.name,
                actor=actor,
                term_widths=term_widths,
                run_name=run_name,
                motion_sha256=motion.sha256,
                obs_names=obs_names,
                obs_history_lengths=hist_lens,
                input_dim=wrapper.input_size,
                has_motion_buffers=False,
                motion_length=motion.time_step_total,
                cyclic_motion=bool(getattr(motion, "cyclic", False)),
                kp_fw_legs=kp_fw_legs,
                kp_fw_others=kp_fw_others,
                kp_fw_per_joint=kp_fw_per_joint,
                delay_min_lag=delay_min_lag,
                delay_max_lag=delay_max_lag,
                delay_nominal_lag=delay_nominal_lag,
                anchor_ori_yaw_align=anchor_ori_yaw_align,
                joint_vel_source=joint_vel_source,
            )
            _attach_mozi_metadata(onnx_path, meta)
            err = _verify_onnx_parity(
                cpu_mod,
                onnx_path,
                [("obs", (1, wrapper.input_size), "normal")],
            )
            artifacts[ts.name] = {
                "file": filename,
                "onnx_max_abs_error": err,
                "input_shape": [1, wrapper.input_size],
                "output_shape": [1, len(robot.JOINTS)],
                **meta,
            }

    # Provide canonical `policy.onnx` for the primary motion encoder (no duplicate copy for single-task).
    if "motion" in artifacts:
        motion_src = out_dir / artifacts["motion"]["file"]
        canonical = out_dir / "policy.onnx"
        if motion_src != canonical:
            shutil.copy2(motion_src, canonical)
        primary = dict(artifacts["motion"])
        primary["file"] = "policy.onnx"
        primary["exported_tasks"] = list(artifacts.keys())
        primary["tasks"] = artifacts
    else:
        first_key = next(iter(artifacts))
        primary = dict(artifacts[first_key])
        primary["exported_tasks"] = list(artifacts.keys())
        primary["tasks"] = artifacts

    write_policy_files(out_dir, primary, "playback" if primary["task_slot"] == "motion" else "velocity")
    return primary


def export_actor_as_onnx(
    actor: MultiEncoderAE,
    env: ManagerBasedRlEnv,
    path: str | Path,
    run_name: str,
    term_widths: list[int],
    *,
    anchor_ori_yaw_align: str = "none",
    joint_vel_source: str = "servo",
) -> list[str]:
    """Export actor ONNX files from a live `ManagerBasedRlEnv` and return written paths."""
    from mjlab.tasks.tracking.mdp import MotionCommand

    motion = cast(MotionCommand, env.command_manager.get_term("motion")).motion
    kp_fw_legs = 5.0
    kp_fw_others = 5.0
    kp_fw_per_joint: tuple[float, ...] | None = None
    delay_min_lag: int | None = None
    delay_max_lag: int | None = None
    delay_nominal_lag: int | None = None
    for act in getattr(env.scene["robot"], "actuators", ()):
        if hasattr(act, "cfg") and hasattr(act.cfg, "kp_fw_legs"):
            kp_fw_legs = float(act.cfg.kp_fw_legs)
            kp_fw_others = float(act.cfg.kp_fw_others)
            kp_map = dict(getattr(act.cfg, "kp_fw_map", ()))
            if kp_map:
                kp_fw_per_joint = tuple(
                    float(kp_map.get(n, kp_fw_legs if n in robot.LEG_JOINTS else kp_fw_others))
                    for n in robot.JOINTS
                )
            if hasattr(act.cfg, "delay_min_lag") and hasattr(act.cfg, "delay_max_lag"):
                delay_min_lag = int(act.cfg.delay_min_lag)
                delay_max_lag = int(act.cfg.delay_max_lag)
                raw_nom = getattr(act.cfg, "delay_nominal_lag", None)
                delay_nominal_lag = None if raw_nom is None else int(raw_nom)
            break
    contract = export_actor_standalone(
        actor=actor,
        motion=motion,  # type: ignore[arg-type]
        path=path,
        run_name=run_name,
        term_widths=term_widths,
        kp_fw_legs=kp_fw_legs,
        kp_fw_others=kp_fw_others,
        kp_fw_per_joint=kp_fw_per_joint,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_nominal_lag=delay_nominal_lag,
        anchor_ori_yaw_align=anchor_ori_yaw_align,
        joint_vel_source=joint_vel_source,
    )
    out_dir = Path(path)
    written = [str(out_dir / info["file"]) for info in contract.get("tasks", {}).values()]
    canonical = str(out_dir / "policy.onnx")
    if (out_dir / "policy.onnx").is_file() and canonical not in written:
        written.append(canonical)
    return written


class SuperMimicPolicy:
    """Validated ONNXRuntime inference wrapper for `mozi-supermimic-v1` policies."""

    def __init__(self, onnx_path: str | Path) -> None:
        import onnxruntime as ort

        self.path = Path(onnx_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.meta = dict(meta)

        if meta.get("contract_version") != CONTRACT_VERSION:
            raise ValueError(
                f"Expected contract_version={CONTRACT_VERSION!r}, got {meta.get('contract_version')!r}"
            )
        if tuple(meta["joint_names"].split(",")) != robot.ONNX_JOINT_NAMES:
            raise ValueError("ONNX joint_names does not match head + Strategy A-order")
        if tuple(meta["action_joint_names"].split(",")) != robot.JOINTS:
            raise ValueError("ONNX action_joint_names does not match Strategy A-order")
        if not np.isclose(float(meta["policy_dt"]), robot.POLICY_DT):
            raise ValueError(f"Policy dt mismatch: {meta['policy_dt']} != {robot.POLICY_DT}")

        self.history_length = int(meta["history_length"])
        self.proprio_obs_dim = int(meta["proprio_obs_dim"])
        self.term_widths = [int(w) for w in json.loads(meta["term_widths"])]
        self.input_dim = int(meta["input_dim"])
        self.action_dim = int(meta["action_dim"])
        self.has_motion_buffers = meta.get("has_motion_buffers") == "true"
        self.anchor_ori_yaw_align = meta.get("anchor_ori_yaw_align", "none")
        self.joint_vel_source = meta.get("joint_vel_source", "servo")
        self.action_scale = np.array(
            [float(x) for x in meta["action_scale"].split(",")], dtype=np.float32
        )
        if self.action_dim != len(robot.JOINTS) or self.action_scale.shape != (self.action_dim,):
            raise ValueError(
                f"Action dim/scale mismatch: action_dim={self.action_dim}, "
                f"scale_shape={self.action_scale.shape}, expected {len(robot.JOINTS)}"
            )

    def __call__(self, obs: np.ndarray, time_step: int = 0) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.shape != (self.input_dim,) or not np.isfinite(x).all():
            raise ValueError(
                f"Invalid obs shape/values: expected ({self.input_dim},), got {x.shape}"
            )
        feed = {"obs": x[None]}
        if self.has_motion_buffers:
            feed["time_step"] = np.array([[float(time_step)]], dtype=np.float32)
        act = self.session.run(None, feed)[0][0]
        if not np.isfinite(act).all():
            raise FloatingPointError("Non-finite policy action")
        return act
