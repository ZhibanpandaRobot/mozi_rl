"""Export the symmetric walk actor as a portable velocity policy."""

from pathlib import Path

import numpy as np

from rl.policy_manifest import write_policy_files

from . import robot


def export_checkpoint(checkpoint, directory, reference=None):
    import onnx
    import onnxruntime as ort
    import torch

    from .checkpoint import load_checkpoint, mirror_action, mirror_actor_obs
    from .replay import validate_metadata

    class Actor(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.onnx_actor = actor.as_onnx(verbose=False)

        def forward(self, obs):
            direct = self.onnx_actor(obs)
            mirrored = self.onnx_actor(mirror_actor_obs(obs))
            return (direct + mirror_action(mirrored)) * 0.5

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    policy = load_checkpoint(checkpoint)
    path = directory / "walk.onnx"
    actor = Actor(policy.actor).eval()
    torch.onnx.export(
        actor,
        torch.zeros(1, robot.OBS_DIM),
        str(path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=18,
        dynamo=False,
    )
    meta = robot.onnx_metadata("walk")
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    validate_metadata(session)
    generator = torch.Generator().manual_seed(42)
    obs = torch.randn(128, robot.OBS_DIM, generator=generator)
    expected = policy.actions(obs).numpy()
    actual = np.concatenate([session.run(None, {"obs": row[None]})[0] for row in obs.numpy()])
    error = float(np.max(np.abs(expected - actual)))
    if not error < 1e-4:
        raise ValueError(f"ONNX parity failed: {error}")
    if reference is not None:
        ref = ort.InferenceSession(str(reference), options, providers=["CPUExecutionProvider"])
        validate_metadata(ref)
        name = ref.get_inputs()[0].name
        values = np.concatenate([ref.run(None, {name: row[None]})[0] for row in obs.numpy()])
        ref_error = float(np.max(np.abs(actual - values)))
        if not ref_error < 1e-4:
            raise ValueError(f"Reference ONNX parity failed: {ref_error}")
    write_policy_files(
        directory,
        dict(
            meta,
            file=path.name,
            task="velocity",
            checkpoint_iteration=policy.iteration,
            onnx_max_abs_error=error,
        ),
        "velocity",
    )
    print(f"Exported {path} (max PyTorch/ONNX action error {error:.8g})")
    return path
