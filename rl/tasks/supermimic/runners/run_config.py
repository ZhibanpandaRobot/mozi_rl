"""Rebuild and validate a serialized `SuperMimicRunnerCfg` from JSON/YAML."""

from __future__ import annotations

import dataclasses
import types
from typing import Any, Union, get_args, get_origin, get_type_hints

from .supermimic_runner import SuperMimicRunnerCfg


def load_runner_cfg(run_config: dict[str, Any]) -> SuperMimicRunnerCfg:
    """Reconstruct `SuperMimicRunnerCfg` from `run_config` or `run_config['runner_cfg']`."""
    raw = run_config.get("runner_cfg", run_config)
    if not raw or not isinstance(raw, dict):
        raise ValueError("Serialized config has no valid runner_cfg dict")
    defaulted: list[str] = []
    cfg = _rebuild(SuperMimicRunnerCfg, raw, defaulted, "")
    if defaulted:
        print(f"[WARN] runner cfg missing fields, using current defaults: {defaulted}")
    return cfg


def _rebuild(cls: type, raw: dict[str, Any], defaulted: list[str], prefix: str) -> Any:
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        if f.name not in raw:
            defaulted.append(f"{prefix}{f.name}")
            continue
        kwargs[f.name] = _coerce(
            hints[f.name], raw[f.name], defaulted, f"{prefix}{f.name}."
        )
    return cls(**kwargs)


def _coerce(hint: Any, value: Any, defaulted: list[str], prefix: str) -> Any:
    origin = get_origin(hint)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    is_union = origin is Union or origin is types.UnionType
    candidates = get_args(hint) if is_union else (hint,)
    variants = [c for c in candidates if _is_cfg_type(c)]
    if variants and isinstance(value, dict):
        return _rebuild(_pick_variant(variants, value), value, defaulted, prefix)
    return value


def _is_cfg_type(hint: Any) -> bool:
    return isinstance(hint, type) and dataclasses.is_dataclass(hint)


def _pick_variant(variants: list[type], raw: dict[str, Any]) -> type:
    def score(variant: type) -> tuple[int, int]:
        names = {f.name for f in dataclasses.fields(variant)}
        return (len(names & raw.keys()), -len(names))

    return max(variants, key=score)
