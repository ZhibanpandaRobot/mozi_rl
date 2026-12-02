"""Resolve a local ONNX policy for inference."""

from contextlib import contextmanager
from pathlib import Path


@contextmanager
def policy_file(path, run_dir=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".onnx":
        raise ValueError("Expected an ONNX policy. Historical zero-HOME checkpoints are unsupported.")
    yield path
