"""Read-only training-stack and robot-model preflight.

Defaults to verifying the active MOZI V1.0 (19-DoF STS3215 / SuperMimic) robot
contract and installed dependencies without requiring legacy HD1910 BAM support.
Pass ``--walk-standup`` to check the walk replay and stand-up model instead.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import sys


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_supermimic_preflight(*, require_bam: bool = False) -> dict:
    from ..tasks.supermimic import robot
    from ..tasks.supermimic.configs.actuator_cfg import ACTUATOR

    report = robot.audit()

    cuda_available = False
    gpu_name: str | None = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    except ImportError:
        pass

    bam_module: str | None = None
    bam_api_compatible: bool | None = None
    bam_missing_params: list[str] = []
    try:
        from ..core.runtime import load_mjlab

        load_mjlab()
        import bam.mjlab

        bam_module = inspect.getfile(bam.mjlab)
        required = {"vin_drop_gain_range", "vin_range", "kp_fw", "delay_min_lag"}
        bam_missing_params = sorted(required - set(inspect.signature(bam.mjlab.BamActuatorCfg).parameters))
        bam_api_compatible = len(bam_missing_params) == 0
    except Exception:
        bam_api_compatible = False if require_bam else None

    if require_bam and bam_api_compatible is not True:
        raise RuntimeError(
            "Incompatible or missing BAM/mjlab installation "
            f"(missing={bam_missing_params}); install pinned Rhoban/bam per docs/en/tools.md."
        )

    return {
        "task": "supermimic",
        "python": sys.executable,
        "cuda_available": cuda_available,
        "gpu": gpu_name,
        "model_id": report["model_id"],
        "mass_kg": round(report["mass_kg"], 4),
        "dof": report["dof"],
        "action_dof": report["action_dof"],
        "policy_dt": report["policy_dt"],
        "bam_json": ACTUATOR.bam_json_rel_path,
        "bam_module": bam_module,
        "bam_api_compatible": bam_api_compatible,
        "bam_missing_params": bam_missing_params,
        "versions": {
            n: _pkg_version(n)
            for n in (
                "numpy",
                "mujoco",
                "onnxruntime-gpu",
                "onnxruntime",
                "torch",
                "mujoco-warp",
                "warp-lang",
                "mjlab",
                "rsl-rl-lib",
                "better-actuator-models",
            )
        },
    }


def _run_walk_standup_preflight() -> dict:
    import mujoco

    from ..core.runtime import load_mjlab
    from ..tasks.standup.assets import load
    from ..tasks.walk.replay import WalkReplay

    load_mjlab()
    import torch

    walk = WalkReplay()
    xml, info = load("real")
    standup = mujoco.MjModel.from_xml_path(str(xml))
    cuda_available = bool(torch.cuda.is_available())
    return {
        "task": "walk_standup",
        "python": sys.executable,
        "cuda_available": cuda_available,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
        "versions": {n: _pkg_version(n) for n in ("torch", "mujoco", "mjlab", "rsl-rl-lib", "onnxruntime")},
        "walk": {"servos": int(walk.model.nu), "observation_dim": int(walk.observe().size)},
        "standup": {"servos": int(standup.nu), "mass_kg": info["mass_kg"]},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MOZI RL read-only environment and robot-model preflight.")
    parser.add_argument(
        "--walk-standup",
        action="store_true",
        help="Check the walk replay and stand-up model instead of the default SuperMimic preflight.",
    )
    parser.add_argument(
        "--require-bam",
        action="store_true",
        help="Exit non-zero if the pinned BAM + mjlab training stack is missing or incompatible.",
    )
    args = parser.parse_args(argv)

    summary = (
        _run_walk_standup_preflight() if args.walk_standup else _run_supermimic_preflight(require_bam=args.require_bam)
    )
    print(json.dumps(summary, indent=2))
    if not summary["cuda_available"]:
        print("CPU preflight complete. GPU training requires an NVIDIA CUDA device.")


if __name__ == "__main__":
    main()
