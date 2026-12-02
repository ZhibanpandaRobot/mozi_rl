"""Per-env sim-context conditioning for the SuperMimic world model.

Ported and extended from HybridRobotics/supermimic
(`src/supermimic/sim_context.py`, Apache License 2.0).

Local adaptation for MOZI V1.0 + BAM:
- Adds `BamContextSpec` to expose per-env BAM actuator DR parameters
  (`vin_tensor`, `vin_drop_gain`, `friction_scale`, `delay_lag`, and optional
  per-joint `kp_scale`) to the world model and critic without leaking privileged
  info to the actor.
- Adds `BodyMassSpec` to expose per-env mass scale DR when enabled.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import re
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEGENERATE_HALF_WIDTH = 1e-3


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
    assert hi >= lo, f"empty range: lo={lo}, hi={hi}"
    half = (hi - lo) / 2.0
    return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


class SimContextSpec(ABC):
    name: str
    dim: int

    @abstractmethod
    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]: ...

    @abstractmethod
    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor: ...

    @staticmethod
    def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
        return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


class FootFrictionSpec(SimContextSpec):
    """Per-env sole sliding (and optional torsional) friction read from one matching geom."""

    name = "foot_friction"
    dim = 1

    def __init__(self) -> None:
        self._geom_idx: int | None = None
        self._has_torsional: bool = False

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"FootFrictionSpec: no event {self.name!r} on env.cfg.events")
        params = event_cfg.params
        ranges = params["ranges"]
        asset_cfg = params["asset_cfg"]
        asset = env.scene[asset_cfg.name]
        pattern = asset_cfg.geom_names
        if isinstance(pattern, str):
            pat = re.compile(pattern)
            matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
        elif isinstance(pattern, (list, tuple)) and pattern:
            matches = [
                i
                for i, name in enumerate(asset.geom_names)
                if any(re.fullmatch(p, name) or p == name for p in pattern)
            ]
        else:
            raise ValueError(f"FootFrictionSpec: {self.name!r} has empty geom_names")
        if not matches:
            raise ValueError(
                f"FootFrictionSpec: no geoms in {asset_cfg.name!r} match {pattern!r}"
            )
        self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
        out = [ranges[0] if isinstance(ranges, dict) else ranges]
        tors = params.get("torsional_range")
        if tors is not None and float(tors[1]) > float(tors[0]):
            self._has_torsional = True
            self.dim = 2
            out.append((float(tors[0]), float(tors[1])))
        else:
            self._has_torsional = False
            self.dim = 1
        return out

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._geom_idx is None:
            raise RuntimeError("FootFrictionSpec.read() called before bind()")
        if self._has_torsional:
            return env.sim.model.geom_friction[:, self._geom_idx, :2]
        return env.sim.model.geom_friction[:, self._geom_idx : self._geom_idx + 1, 0]


class FootSolrefSpec(SimContextSpec):
    """Per-env sole contact compliance (`geom_solref = [timeconst, dampratio]`)."""

    name = "foot_solref"
    dim = 2

    def __init__(self) -> None:
        self._geom_idx: int | None = None

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"FootSolrefSpec: no event {self.name!r} on env.cfg.events")
        params = event_cfg.params
        asset_cfg = params["asset_cfg"]
        asset = env.scene[asset_cfg.name]
        pattern = asset_cfg.geom_names
        if isinstance(pattern, str):
            pat = re.compile(pattern)
            matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
        else:
            matches = [
                i
                for i, name in enumerate(asset.geom_names)
                if any(re.fullmatch(p, name) or p == name for p in pattern)
            ]
        if not matches:
            raise ValueError(f"FootSolrefSpec: no geoms match {pattern!r}")
        self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
        tc = params["tc_range"]
        dr_r = params["dr_range"]
        return [(float(tc[0]), float(tc[1])), (float(dr_r[0]), float(dr_r[1]))]

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._geom_idx is None:
            raise RuntimeError("FootSolrefSpec.read() called before bind()")
        return env.sim.model.geom_solref[:, self._geom_idx, :2]


class CoMOffsetSpec(SimContextSpec):
    name = "base_com"
    dim = 3

    def __init__(self) -> None:
        self._body_id: int | None = None

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"CoMOffsetSpec: no event {self.name!r} on env.cfg.events")
        params = event_cfg.params
        ranges = params["ranges"]
        asset_cfg = params["asset_cfg"]
        if len(asset_cfg.body_names) != 1:
            raise ValueError(
                f"CoMOffsetSpec: expected exactly 1 body_name, got {asset_cfg.body_names!r}"
            )
        body_name = asset_cfg.body_names[0]
        asset = env.scene[asset_cfg.name]
        self._body_id = self._global_entity_id(
            asset, "body", asset.body_names.index(body_name)
        )
        return [ranges[i] for i in range(self.dim)]

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._body_id is None:
            raise RuntimeError("CoMOffsetSpec.read() called before bind()")
        return env.sim.model.body_ipos[:, self._body_id, :]


class BodyMassSpec(SimContextSpec):
    """Per-env total mass scale relative to nominal MJCF trunk mass."""

    name = "body_mass"
    dim = 1

    def __init__(self) -> None:
        self._body_id: int | None = None
        self._nominal_mass: float = 1.0

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"BodyMassSpec: no event {self.name!r} on env.cfg.events")
        params = event_cfg.params
        ranges = params["ranges"]
        asset_cfg = params.get("asset_cfg")
        asset_name = "robot" if asset_cfg is None else asset_cfg.name
        asset = env.scene[asset_name]
        self._body_id = self._global_entity_id(asset, "body", 0)
        mj_model = getattr(env.sim, "mj_model", None)
        if mj_model is not None:
            self._nominal_mass = float(mj_model.body_mass[self._body_id])
        else:
            self._nominal_mass = float(env.sim.model.body_mass[:, self._body_id].mean().item())
        if self._nominal_mass <= 0.0:
            self._nominal_mass = 1.0
        lo, hi = ranges if isinstance(ranges, (tuple, list)) else (0.9, 1.1)
        return [(float(lo), float(hi))]

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._body_id is None:
            raise RuntimeError("BodyMassSpec.read() called before bind()")
        return (
            env.sim.model.body_mass[:, self._body_id : self._body_id + 1]
            / self._nominal_mass
        )


class BodyInertiaSpec(SimContextSpec):
    """Per-env principal inertia scale relative to nominal MJCF trunk inertia."""

    name = "body_inertia"
    dim = 1

    def __init__(self) -> None:
        self._body_id: int | None = None
        self._nominal_inertia_mean: float = 1.0

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"BodyInertiaSpec: no event {self.name!r} on env.cfg.events")
        params = event_cfg.params
        ranges = params["ranges"]
        asset_cfg = params.get("asset_cfg")
        asset_name = "robot" if asset_cfg is None else asset_cfg.name
        asset = env.scene[asset_name]
        self._body_id = self._global_entity_id(asset, "body", 0)
        mj_model = getattr(env.sim, "mj_model", None)
        if mj_model is not None:
            self._nominal_inertia_mean = float(mj_model.body_inertia[self._body_id].mean())
        else:
            self._nominal_inertia_mean = float(
                env.sim.model.body_inertia[:, self._body_id, :].mean().item()
            )
        if self._nominal_inertia_mean <= 0.0:
            self._nominal_inertia_mean = 1.0
        lo, hi = ranges if isinstance(ranges, (tuple, list)) else (0.75, 2.20)
        return [(float(lo), float(hi))]

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._body_id is None:
            raise RuntimeError("BodyInertiaSpec.read() called before bind()")
        return (
            env.sim.model.body_inertia[:, self._body_id, :].mean(dim=-1, keepdim=True)
            / self._nominal_inertia_mean
        )


class EncoderBiasSpec(SimContextSpec):
    name = "encoder_bias"
    dim = 0

    def __init__(self) -> None:
        self._asset_name: str | None = None

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"EncoderBiasSpec: no event {self.name!r} on env.cfg.events")
        params = event_cfg.params
        asset_cfg = params.get("asset_cfg")
        self._asset_name = "robot" if asset_cfg is None else asset_cfg.name
        self.dim = env.scene[self._asset_name].num_joints
        if "sim_ctx_ranges" in params:
            return [tuple(r) for r in params["sim_ctx_ranges"]]
        return [params["bias_range"]] * self.dim

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._asset_name is None:
            raise RuntimeError("EncoderBiasSpec.read() called before bind()")
        return env.scene[self._asset_name].data.encoder_bias


class BamContextSpec(SimContextSpec):
    """Per-env BAM actuator DR parameters (`vin`, `vin_drop_gain`, `friction_scale`, `delay_lag`, optional `kp_scale`)."""

    name = "bam_actuator"
    dim = 0

    def __init__(self, asset_name: str = "robot") -> None:
        self._asset_name = asset_name
        self._act_index: int | None = None
        self._fields: list[str] = []
        self._kp_dim: int = 0

    @staticmethod
    def _find_bam(env: ManagerBasedRlEnv, asset_name: str):
        asset = env.scene[asset_name]
        actuators = getattr(asset, "actuators", ())
        for idx, act in enumerate(actuators):
            if hasattr(act, "vin_tensor") and hasattr(act, "cfg"):
                return idx, act
        return None, None

    def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
        idx, act = self._find_bam(env, self._asset_name)
        if act is None:
            raise RuntimeError(f"BamContextSpec: no BAM actuator on scene[{self._asset_name!r}]")
        self._act_index = idx
        self._fields = []
        self._kp_dim = 0
        ranges: list[tuple[float, float]] = []

        vin_range = getattr(act.cfg, "vin_range", None)
        if vin_range is not None and vin_range[1] > vin_range[0]:
            self._fields.append("vin")
            ranges.append((float(vin_range[0]), float(vin_range[1])))

        drop_range = getattr(act.cfg, "vin_drop_gain_range", None)
        if (
            drop_range is not None
            and drop_range[1] > drop_range[0]
            and getattr(act, "vin_drop_gain", None) is not None
        ):
            self._fields.append("vin_drop_gain")
            ranges.append((float(drop_range[0]), float(drop_range[1])))

        fric_event = env.cfg.events.get("bam_friction")
        if fric_event is not None and hasattr(act, "friction_scale"):
            lo = float(fric_event.params.get("low", 0.9))
            hi = float(fric_event.params.get("high", 1.1))
            if hi > lo:
                self._fields.append("friction_scale")
                ranges.append((lo, hi))

        delay_buf = getattr(act, "_delay_buffer", None)
        if delay_buf is not None:
            min_lag = int(getattr(act.cfg, "delay_min_lag", 0))
            max_lag = int(getattr(act.cfg, "delay_max_lag", 0))
            if max_lag > min_lag:
                self._fields.append("delay_lag")
                ranges.append((float(min_lag), float(max_lag)))

        kp_event = env.cfg.events.get("bam_kp_scale")
        if kp_event is not None and getattr(act, "kp_scale", None) is not None:
            n_j = env.scene[self._asset_name].num_joints
            legs_r = kp_event.params.get("legs_range", (0.85, 1.25))
            others_r = kp_event.params.get("others_range", (0.85, 1.15))
            hr_r = kp_event.params.get("hip_roll_range")
            cands_lo = [legs_r[0], others_r[0]] + ([hr_r[0]] if hr_r is not None else [])
            cands_hi = [legs_r[1], others_r[1]] + ([hr_r[1]] if hr_r is not None else [])
            lo = float(min(cands_lo))
            hi = float(max(cands_hi))
            if hi > lo:
                self._fields.append("kp_scale")
                self._kp_dim = n_j
                ranges.extend([(lo, hi)] * n_j)

        self.dim = len(ranges)
        return ranges

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._act_index is None:
            raise RuntimeError("BamContextSpec.read() called before bind()")
        act = env.scene[self._asset_name].actuators[self._act_index]
        cols: list[torch.Tensor] = []
        for field_name in self._fields:
            if field_name == "vin":
                cols.append(act.vin_tensor.float())
            elif field_name == "vin_drop_gain":
                cols.append(act.vin_drop_gain.float())
            elif field_name == "friction_scale":
                fs = act.friction_scale.float()
                if fs.ndim == 2 and fs.shape[1] > 1:
                    fs = fs.mean(dim=-1, keepdim=True)
                cols.append(fs)
            elif field_name == "delay_lag":
                buf = act._delay_buffer
                lags = getattr(buf, "_fixed", None)
                if lags is None:
                    lags = buf.current_lags
                cols.append(lags.float().unsqueeze(-1))
            elif field_name == "kp_scale":
                rel = act.kp_scale.float() / act.default_kp_scale.float().clamp(min=1e-6)
                if rel.shape[1] == 1 and self._kp_dim > 1:
                    rel = rel.expand(-1, self._kp_dim)
                cols.append(rel)
        if not cols:
            return torch.zeros((env.num_envs, 0), device=env.device, dtype=torch.float32)
        return torch.cat(cols, dim=-1)


class SimContext(nn.Module):
    """Per-env normalized physics DR context vector fed to World Model and Critic."""

    def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
        super().__init__()
        self.specs = list(specs)
        if ranges:
            stats = [_mean_scale(lo, hi) for lo, hi in ranges]
            mean = torch.tensor([m for m, _ in stats], dtype=torch.float32)
            scale = torch.tensor([s for _, s in stats], dtype=torch.float32)
        else:
            mean = torch.zeros(0, dtype=torch.float32)
            scale = torch.ones(0, dtype=torch.float32)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)

    @classmethod
    def from_env(cls, env: ManagerBasedRlEnv, *, allow_empty: bool = True) -> SimContext:
        """Discover, build, and bind specs from active DR events and BAM actuator."""
        specs: list[SimContextSpec] = []
        ranges: list[tuple[float, float]] = []
        for candidate in (
            FootFrictionSpec,
            FootSolrefSpec,
            CoMOffsetSpec,
            BodyMassSpec,
            BodyInertiaSpec,
            EncoderBiasSpec,
        ):
            if candidate.name in env.cfg.events:
                spec = candidate()
                r = spec.bind(env)
                specs.append(spec)
                ranges.extend(r)

        bam_idx, _ = BamContextSpec._find_bam(env, "robot")
        if bam_idx is not None:
            bam_spec = BamContextSpec("robot")
            r = bam_spec.bind(env)
            if bam_spec.dim > 0:
                specs.append(bam_spec)
                ranges.extend(r)

        if not specs and not allow_empty:
            raise RuntimeError(
                "No sim_ctx specs derived from env (foot_friction, base_com, body_mass, encoder_bias, bam_actuator)."
            )
        return cls(specs, ranges).to(env.device)

    @property
    def output_dim(self) -> int:
        return sum(spec.dim for spec in self.specs)

    def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if not self.specs:
            return torch.zeros((env.num_envs, 0), device=env.device, dtype=torch.float32)
        raw = torch.cat([s.read(env) for s in self.specs], dim=-1)
        return (raw - self.mean) / self.scale

    def find(self, name: str) -> slice | None:
        offset = 0
        for spec in self.specs:
            if spec.name == name:
                return slice(offset, offset + spec.dim)
            offset += spec.dim
        return None

    def denormalize(self, sim_ctx: torch.Tensor, columns: slice) -> torch.Tensor:
        return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]
