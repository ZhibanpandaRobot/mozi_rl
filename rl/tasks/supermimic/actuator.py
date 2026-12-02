"""MOZI V1.0 BAM STS3215 actuator implementation for SuperMimic.

Declarative parameters (gains, voltage/sag, delay presets) live in
`configs/actuator_cfg.py`. This module implements the mjlab/BAM runtime class
`MoziSts3215Bam` and the factory `build_bam_actuator_cfg()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import types

import torch

from rl.core.actuator import Sts3215Bam, Sts3215BamCfg

from . import robot
from .configs.actuator_cfg import ActuatorCfg

_LEG_JOINT_SET = frozenset(robot.LEG_JOINTS)


class MoziSts3215Bam(Sts3215Bam):
    """Sts3215Bam with strict target order, per-joint nominal Kp, and episode-constant delay."""

    cfg: MoziSts3215BamCfg

    def edit_spec(self, spec, target_names: list[str]) -> None:
        super().edit_spec(spec, target_names)
        by_target = {
            (act.target.name if hasattr(act.target, "name") else str(act.target)): act
            for act in self._mjs_actuators
        }
        self._mjs_actuators = [by_target[name] for name in target_names]

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        kp_map = dict(getattr(self.cfg, "kp_fw_map", ()))
        kp_legs = float(getattr(self.cfg, "kp_fw_legs", self._base_kp))
        kp_others = float(getattr(self.cfg, "kp_fw_others", self._base_kp))
        if (
            kp_map
            or kp_legs != self._base_kp
            or kp_others != self._base_kp
            or getattr(self.cfg, "per_joint_kp_scale", False)
        ):
            kp_vec = torch.tensor(
                [
                    float(kp_map.get(name, kp_legs if name in _LEG_JOINT_SET else kp_others))
                    for name in self.target_names
                ],
                dtype=torch.float32,
                device=device,
            )
            row = (kp_vec / float(self._base_kp)).unsqueeze(0)
            self.default_kp_scale = row.expand(self._num_envs, -1).clone()
            self.kp_scale = self.default_kp_scale.clone()

        # Optional per-episode base actuator delay + causal per-policy-step jitter.
        buf = getattr(self, "_delay_buffer", None)
        if (
            getattr(self.cfg, "episode_constant_delay", False)
            and buf is not None
            and int(self.cfg.delay_max_lag) > int(self.cfg.delay_min_lag)
        ):
            buf._fixed = torch.full(
                (self._num_envs,),
                int(self.cfg.delay_min_lag),
                dtype=torch.long,
                device=device,
            )
            jitter_max = max(0, int(getattr(self.cfg, "delay_step_jitter_max", 0)))
            buf._jitter_max = jitter_max
            buf._jitter_target = buf._fixed.clone()
            buf._jitter_prev = buf._fixed.clone()
            lo_lag = int(self.cfg.delay_min_lag)
            hi_lag = int(self.cfg.delay_max_lag)
            period = int(robot.DECIMATION)

            def _fixed_sample(buf_self, mask):
                del mask
                if buf_self._jitter_max <= 0:
                    return buf_self._fixed
                refresh = (buf_self._step_count % period) == 0
                j = torch.randint(
                    -buf_self._jitter_max,
                    buf_self._jitter_max + 1,
                    buf_self._fixed.shape,
                    dtype=torch.long,
                    device=buf_self._fixed.device,
                )
                cand = (buf_self._fixed + j).clamp(lo_lag, hi_lag)
                buf_self._jitter_target = torch.where(refresh, cand, buf_self._jitter_target)
                live = torch.minimum(buf_self._jitter_target, buf_self._jitter_prev + 1)
                buf_self._jitter_prev = live
                return live

            buf._sample_lags = types.MethodType(_fixed_sample, buf)
            self._resample_episode_delay(None)

    def _resample_episode_delay(self, env_ids: torch.Tensor | slice | None) -> None:
        buf = getattr(self, "_delay_buffer", None)
        if buf is None or not hasattr(buf, "_fixed"):
            return
        lo = int(self.cfg.delay_min_lag)
        hi = int(self.cfg.delay_max_lag)
        idx = slice(None) if env_ids is None else env_ids
        target = buf._fixed[idx]
        lags = torch.randint(lo, hi + 1, target.shape, dtype=torch.long, device=target.device)
        nom_p = float(getattr(self.cfg, "delay_nominal_prob", 0.2))
        if nom_p > 0.0:
            raw_nom = getattr(self.cfg, "delay_nominal_lag", None)
            nom_lag = lo if raw_nom is None else max(lo, min(hi, int(raw_nom)))
            nom = torch.rand(target.shape, device=target.device) < nom_p
            lags = torch.where(nom, torch.full_like(lags, nom_lag), lags)
        buf._fixed[idx] = lags
        if hasattr(buf, "_jitter_target"):
            buf._jitter_target[idx] = lags
            buf._jitter_prev[idx] = lags

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self._resample_episode_delay(env_ids)


@dataclass(kw_only=True)
class MoziSts3215BamCfg(Sts3215BamCfg):
    kp_fw_legs: float = 5.0
    kp_fw_others: float = 5.0
    kp_fw_map: tuple[tuple[str, float], ...] = ()
    per_joint_kp_scale: bool = False
    episode_constant_delay: bool = False
    delay_nominal_lag: int | None = None
    delay_nominal_prob: float = 0.2
    delay_step_jitter_max: int = 0

    def build(self, entity, target_ids, target_names):
        return MoziSts3215Bam(self, entity, target_ids, target_names)


def build_bam_actuator_cfg(
    act_cfg: ActuatorCfg,
    *,
    has_kp_dr: bool = False,
    randomize: bool = True,
    play: bool = False,
    target_names: tuple[str, ...] = robot.TREE_JOINTS,
) -> MoziSts3215BamCfg:
    """Build a `MoziSts3215BamCfg` from declarative `ActuatorCfg` settings."""
    if randomize:
        delay_min = act_cfg.delay_min_lag
        delay_max = act_cfg.delay_max_lag
    elif act_cfg.delay_nominal_lag is not None:
        delay_min = act_cfg.resolved_delay_nominal_lag()
        delay_max = delay_min
    else:
        delay_min = act_cfg.delay_max_lag
        delay_max = act_cfg.delay_max_lag

    kp_map = tuple((n, act_cfg.joint_kp_fw(n)) for n in target_names)

    return MoziSts3215BamCfg(
        motor_name=None,
        model=None,
        json_path=str(act_cfg.bam_json_path),
        kp_fw=act_cfg.base_kp_fw,
        kp_fw_legs=act_cfg.kp_fw_legs,
        kp_fw_others=act_cfg.kp_fw_others,
        kp_fw_map=kp_map,
        per_joint_kp_scale=has_kp_dr,
        episode_constant_delay=act_cfg.episode_constant_delay and randomize and not play,
        delay_nominal_lag=act_cfg.delay_nominal_lag,
        delay_nominal_prob=act_cfg.delay_nominal_prob,
        delay_step_jitter_max=act_cfg.delay_step_jitter_max if (randomize and not play) else 0,
        target_names_expr=target_names,
        vin_range=act_cfg.vin_range if randomize else (act_cfg.vin_nominal, act_cfg.vin_nominal),
        vin_drop_gain_range=(
            act_cfg.sag_range if randomize else (act_cfg.sag_nominal, act_cfg.sag_nominal)
        ),
        vin_min=act_cfg.vin_min,
        delay_min_lag=delay_min,
        delay_max_lag=delay_max,
    )
