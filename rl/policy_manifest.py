# SPDX-License-Identifier: GPL-3.0-only
"""Write portable policy descriptions alongside the original training contract."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

SCHEMA = "mozi.policy/v2"


def write_json(path: Path, document: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_policy_files(directory: Path, contract: dict, role: str) -> None:
    """Publish the versioned descriptor after the actor has passed ONNX parity."""
    directory = Path(directory)
    filename = contract.get("file", "policy.onnx")
    model = directory / filename
    if Path(filename).name != filename or model.suffix != ".onnx":
        raise ValueError(f"Expected an ONNX file next to the descriptor: {filename!r}")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(directory / "policy_contract.json", contract)
    write_json(directory / "policy.json", {
        "schema": SCHEMA,
        "role": role,
        "onnx": {"file": filename, "sha256": digest},
        "training_contract": contract,
    })
