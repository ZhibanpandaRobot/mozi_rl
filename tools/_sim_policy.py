# SPDX-License-Identifier: GPL-3.0-only
"""Resolve an exported model and execute native walk or standup replay."""

import hashlib
import json
import math
import time
from pathlib import Path

from rl.policy_manifest import SCHEMA, write_json

LOCOMOTION_RECIPES = ("walk", "standup")


def resolve_description(model=None, description=None):
    import onnxruntime as ort

    if description is not None:
        description = Path(description).expanduser().resolve()
    else:
        model = Path(model).expanduser().resolve()
        for name in ("policy.json", "policy_contract.json"):
            candidate = model.with_name(name)
            if candidate.is_file():
                description = candidate
                break
    contract, role = {}, None
    if description is not None:
        root = description.parent
        document = json.loads(description.read_text(encoding="utf-8"))
        schema = document.get("schema")
        if schema in (SCHEMA, "mozi.policy/v1"):
            binding = document["onnx"]
            filename = binding["file"]
            role = document.get("role", "playback" if schema == "mozi.policy/v1" else None)
            if role not in {"playback", "velocity", "recovery"}:
                raise ValueError(f"Unknown policy role: {role!r}")
            contract = document.get("training_contract", binding.get("metadata", {}))
        elif schema is None and description.name == "policy_contract.json":
            filename, binding, contract = document.get("file", "policy.onnx"), {}, document
        else:
            raise ValueError(f"Unsupported policy description: {description}")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("ONNX file must be adjacent to the policy description")
        declared = (root / filename).resolve()
        if declared.parent != root or (model is not None and model != declared):
            raise ValueError("Selected ONNX differs from the policy description")
        model = declared
        expected = binding.get("sha256") or contract.get("onnx_sha256")
        if schema == SCHEMA and not expected:
            raise ValueError("Missing onnx.sha256")
        if expected:
            with model.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("ONNX SHA-256 mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    for key in (
        "contract_version",
        "task_slot",
        "joint_names",
        "gyro_frame",
        "observation_names",
        "action_scale",
        "policy_dt",
        "action_joint_names",
        "default_joint_pos",
        "motion_sha256",
    ):
        if key in contract and str(contract[key]) != metadata.get(key):
            raise ValueError(f"ONNX metadata differs from its description: {key}")
    version = metadata.get("contract_version")
    if version == "mozi-supermimic-v1" and metadata.get("task_slot") == "motion":
        family, actual = "supermimic", "playback"
    elif version is None and metadata.get("recipe") in LOCOMOTION_RECIPES:
        family, actual = metadata["recipe"], "velocity"
    else:
        raise ValueError(f"No native simulation adapter for contract {version!r}")
    if role is not None and role != actual:
        raise ValueError(f"Policy role {role!r} disagrees with the ONNX contract ({actual})")
    return model, family


def replay_locomotion(model, family, args):
    from contextlib import nullcontext

    import numpy as np
    import onnxruntime as ort

    from rl.tasks.walk.replay import DELAY_TICKS, DT, SUBSTEPS, WalkReplay, validate_metadata

    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    validate_metadata(session)
    name = session.get_inputs()[0].name
    if args.delay_ms is not None and (not math.isfinite(args.delay_ms) or args.delay_ms < 0):
        raise ValueError("Expected finite nonnegative delay in ms")
    ticks = DELAY_TICKS if args.delay_ms is None else round(args.delay_ms / (1000 * DT))
    if family == "standup":
        from rl.tasks.standup.replay import RecoveryReplay

        env = RecoveryReplay(ticks)
        obs = env.reset(args.command, args.start)
    else:
        env = WalkReplay(delay_ticks=ticks)
        obs = env.reset(args.command)
    steps = args.steps or (600 if args.headless else 10000)
    if args.report:
        out = args.report.expanduser().resolve()
        if out.suffix != ".json" or out.name in {
            "policy.json",
            "policy_contract.json",
            "status.json",
            "motor.json",
            "manifest.json",
        }:
            raise ValueError("Choose a separate JSON file for the replay report")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    viewer_context = nullcontext()
    if not args.headless:
        from rl.core.viewer import launch_passive

        viewer_context = launch_passive(env.model, env.data)
    velocities, recovering_steps = [], 0
    tilted = bool(-obs[5] < 0.5)
    fell = False
    with viewer_context as viewer:
        for _ in range(steps):
            start = time.monotonic()
            if viewer is not None and not viewer.is_running():
                break
            if family == "standup":
                obs = env.policy_observation(obs)
                recovering_steps += int(env.recovering)
            (action,) = session.run(None, {name: obs[None]})
            obs, _ = env.step(action[0])
            if not np.isfinite(obs).all():
                raise FloatingPointError("Nonfinite simulation observation")
            rot = env.data.xmat[env.trunk].reshape(3, 3)
            local = rot.T @ env.data.qvel[:3]
            velocities.append([local[0], local[1], env.data.qvel[5]])
            previously_tilted, tilted = tilted, bool(-obs[5] < 0.5)
            fell |= tilted and not previously_tilted
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, DT * SUBSTEPS / args.speed - (time.monotonic() - start)))
    report = dict(
        schema="mozi.velocity-replay/v1",
        onnx_sha256=digest,
        recipe=family,
        command=list(args.command),
        requested_steps=steps,
        completed_steps=len(velocities),
        mean_velocity=np.mean(velocities, axis=0).tolist() if velocities else None,
        mean_absolute_error=np.abs(np.array(velocities) - args.command).mean(0).tolist() if velocities else None,
        fell=fell,
        recovery_steps=recovering_steps,
        start=args.start,
        delay_ms=1000 * DT * ticks,
    )
    if args.report:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, report)
    print(json.dumps(report))
