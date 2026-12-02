"""Standup student and the frozen 60-input recovery teachers."""

from pathlib import Path, PosixPath

import torch
from torch import nn


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(63))
        self.register_buffer("den", torch.ones(63))
        self.register_buffer("Mo", torch.eye(63))
        self.register_buffer("Ma", torch.eye(18))

        def branch():
            return nn.Sequential(
                nn.Linear(63, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 18),
            )

        self.f = branch()
        self.g = branch()

    def forward(self, x):
        direct = self.f((x - self.mean) / self.den)
        reflected = self.g((x @ self.Mo - self.mean) / self.den)
        return 0.5 * (direct + reflected @ self.Ma)


def load_student(path):
    # Server checkpoints also store the training run directory as a PosixPath.
    with torch.serialization.safe_globals([PosixPath]):
        data = torch.load(path, map_location="cpu", weights_only=True)
    model = Student()
    model.load_state_dict(data["student"], strict=True)
    return model


def save_student(model, iteration, args, path):
    tmp = path.with_suffix(".pt.tmp")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    torch.save(dict(student=model.state_dict(), iter=iteration, args=config), tmp)
    tmp.replace(path)


def load_teacher(path, device):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict({"actor": torch.zeros(1, 60)}, batch_size=[1])
    model = MLPModel(
        obs,
        {"actor": ["actor"]},
        "actor",
        18,
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "std_type": "scalar", "init_std": 0.6},
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["actor_state_dict"], strict=True)
    return model.requires_grad_(False).to(device).eval()


def export_onnx(student, path):
    """Export the student with the standup recipe metadata and check ONNX/PyTorch parity."""
    import copy

    import onnx
    import onnxruntime as ort

    from ..walk import robot

    model = copy.deepcopy(student).cpu().eval()
    tmp = Path(path).with_suffix(".onnx.tmp")
    torch.onnx.export(
        model,
        torch.zeros(1, robot.OBS_DIM),
        str(tmp),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    exported = onnx.load(str(tmp))
    onnx.helper.set_model_props(exported, robot.onnx_metadata("standup"))
    onnx.checker.check_model(exported)
    onnx.save(exported, str(tmp))
    session = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    obs = torch.randn(16, robot.OBS_DIM) * 0.5
    actual = torch.cat([torch.from_numpy(session.run(None, {"obs": row[None].numpy()})[0]) for row in obs])
    with torch.no_grad():
        error = float((actual - model(obs)).abs().max())
    if not error < 1e-4:
        tmp.unlink()
        raise ValueError(f"ONNX action error {error} exceeds tolerance")
    tmp.replace(path)
    return error
