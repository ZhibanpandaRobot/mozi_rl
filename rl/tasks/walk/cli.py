"""Train, export or replay the walking policy."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    mode = argparse.ArgumentParser(add_help=False)
    mode.add_argument("--task", choices=["walk"], default="walk")
    mode.add_argument("--train", action="store_true")
    selected, remaining = mode.parse_known_args()
    if selected.train:
        command = [sys.executable, "-m", "rl.tasks.walk.training.train", *remaining]
        raise SystemExit(subprocess.call(command))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["walk"], default="walk")
    parser.add_argument("--train", action="store_true", help="Use PPO training (combine with --help for its options)")
    parser.add_argument("--export-dir", type=Path, help="Export the checkpoint into a new policy bundle directory")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Walk checkpoint (.pt) with 63 actor and 80 critic inputs"
    )
    parser.add_argument("--reference-onnx", type=Path, help="Compare actions against the reference export")
    parser.add_argument("--replay-trace", type=Path, help="Run standing and forward MuJoCo cases and save a new NPZ")
    parser.add_argument("--steps", type=int, default=250, help="Policy steps per replay case")
    args = parser.parse_args()
    if args.replay_trace and (not args.reference_onnx or args.steps < 1):
        parser.error("--replay-trace requires --reference-onnx and positive --steps")

    if args.export_dir and args.replay_trace:
        parser.error("Select export or replay in one invocation")
    if args.export_dir:
        from .export import export_checkpoint

        export_checkpoint(args.checkpoint, args.export_dir, args.reference_onnx)
        return

    import torch

    from .checkpoint import load_checkpoint

    torch.set_num_threads(1)
    policy = load_checkpoint(args.checkpoint)
    generator = torch.Generator().manual_seed(42)
    observations = torch.randn(128, 63, generator=generator)
    actions = policy.actions(observations)
    values = policy.values(torch.randn(128, 80, generator=generator))
    if not (actions.isfinite().all() and values.isfinite().all()):
        raise ValueError("Checkpoint produced non-finite actions or values")
    print(f"Loaded iteration {policy.iteration} on CPU (actor 63 -> 18, critic 80 -> 1)")
    if args.reference_onnx:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(str(args.reference_onnx), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        reference = np.concatenate([session.run(None, {name: row[None]})[0] for row in observations.numpy()])
        if reference.shape != actions.shape:
            raise ValueError(f"Unexpected ONNX action shape {reference.shape}")
        error = np.abs(actions.numpy() - reference).max()
        print(f"Maximum absolute action error on {len(reference)} observations: {error:.8g}")
        if not error < 1e-4:
            raise ValueError("Reference action comparison failed")
        if args.replay_trace:
            from .replay import compare_rollouts

            compare_rollouts(policy, session, args.steps, args.replay_trace)
