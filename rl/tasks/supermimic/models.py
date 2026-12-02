"""World model Dynamics, MultiEncoderAE actor, and CUDA-graph-safe normalization.

Ported and adapted from HybridRobotics/supermimic (`src/supermimic/models.py`,
Apache License 2.0).

Local adaptation for MOZI BAM actuator latency:
- `Dynamics` adds an optional `action_history_len` slot (default `1` = upstream
  single-step parity; `3` or `4` covers MOZI's 48-50 ms BAM DelayBuffer at 50 Hz).
- `roll_action_history` shifts the `(..., K, A)` action queue differentiably so
  BPTT gradients flow back through every delayed action step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

if TYPE_CHECKING:
    from .representations import StateRepresentation


class TaskSpecLike(Protocol):
    """Minimal task-spec interface required by `MultiEncoderAE`."""

    name: str
    goal_dim: int


class _CudaGraphNormalization(EmpiricalNormalization):
    """EmpiricalNormalization with in-place `_std` update for CUDA-graph safety."""

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        std_buf = self._std
        super().update(x)
        std_buf.copy_(self._std)
        self._std = std_buf


def build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...],
    output_dim: int,
) -> nn.Sequential:
    """Build an MLP: ``input_dim -> (Linear -> LN -> GELU)* -> Linear(output_dim)``."""
    layers: list[nn.Module] = []
    curr = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
        curr = h
    layers.append(nn.Linear(curr, output_dim))
    return nn.Sequential(*layers)


def roll_action_history(
    action_history: torch.Tensor, new_action: torch.Tensor
) -> torch.Tensor:
    """Shift an action history queue ``(..., K, A)`` left and append ``new_action`` ``(..., A)``.

    Preserves the PyTorch autograd graph across all ``K`` slots so BPTT can
    backpropagate delayed actuator effects to earlier policy actions.
    """
    if action_history.ndim < 2:
        raise ValueError(
            f"Expected action_history with shape (..., K, A), got {tuple(action_history.shape)}"
        )
    if action_history.shape[-1] != new_action.shape[-1]:
        raise ValueError(
            f"Action dim mismatch: history {action_history.shape[-1]} vs new {new_action.shape[-1]}"
        )
    if action_history.shape[-2] == 1:
        return new_action.unsqueeze(-2)
    return torch.cat([action_history[..., 1:, :], new_action.unsqueeze(-2)], dim=-2)


class Dynamics(nn.Module):
    """Differentiable forward model: ``(rep_state, action_or_history, aux_state, sim_ctx) -> (next_aux, next_rep)``.

    ``action`` is raw post-clamp policy output. `Dynamics` applies
    ``proc = action * scale + offset`` per action slot before shared
    per-frame normalization.

    When ``action_history_len == 1``, accepts ``(B, A)`` or ``(B, 1, A)``.
    When ``action_history_len == K > 1``, accepts ``(B, K, A)`` or flattened
    ``(B, K * A)`` (oldest-to-newest along the K axis).
    """

    def __init__(
        self,
        representation: StateRepresentation,
        num_actions: int,
        sim_ctx_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...],
        action_history_len: int = 1,
    ):
        super().__init__()
        if action_history_len < 1:
            raise ValueError(f"action_history_len must be >= 1, got {action_history_len}")

        self.num_rep_state = representation.rep_state_dim
        self.num_actions = num_actions
        self.action_history_len = action_history_len
        self.dt = representation.dt
        self._apply_prediction = representation.apply_prediction

        self.register_buffer("action_scale", action_scale.clone())
        self.register_buffer("action_offset", action_offset.clone())

        self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
        # Shared per-frame normalizer across all K action-history slots.
        self.action_normalizer = _CudaGraphNormalization(num_actions)

        self.mlp = build_mlp(
            self.num_rep_state + action_history_len * num_actions + sim_ctx_dim,
            hidden_dims,
            output_dim=representation.prediction_dim,
        )

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw policy output to joint commands: ``action * scale + offset``."""
        return action * self.action_scale + self.action_offset

    def _normalize_action_input(self, action: torch.Tensor) -> torch.Tensor:
        K, A = self.action_history_len, self.num_actions
        if K == 1:
            if action.ndim >= 2 and action.shape[-2] == 1 and action.shape[-1] == A:
                action = action.squeeze(-2)
            if action.shape[-1] != A:
                raise ValueError(f"Expected action last dim {A}, got {tuple(action.shape)}")
            return self.action_normalizer(self.proc(action))

        if action.ndim >= 2 and action.shape[-2] == K and action.shape[-1] == A:
            frames = action
        elif action.shape[-1] == K * A:
            frames = action.unflatten(-1, (K, A))
        else:
            raise ValueError(
                f"Expected action history shape (..., {K}, {A}) or (..., {K * A}), "
                f"got {tuple(action.shape)}"
            )
        normed = self.action_normalizer(self.proc(frames))
        return normed.flatten(start_dim=-2)

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_norm = self.state_normalizer(rep_state)
        action_norm = self._normalize_action_input(action)
        x = torch.cat([state_norm, action_norm, sim_ctx], dim=-1)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            prediction = self.mlp(x).float()
        return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

    @torch.jit.unused
    def update_action_normalizer(self, raw_actions: torch.Tensor) -> None:
        """Update per-frame action normalizer from ``(..., A)`` or ``(..., K, A)``."""
        flat = raw_actions.reshape(-1, self.num_actions)
        self.action_normalizer.update(self.proc(flat))

    def normalizers(self) -> list[_CudaGraphNormalization]:
        return [self.state_normalizer, self.action_normalizer]


class MultiEncoderAE(nn.Module):
    """Per-task goal encoders + optional RMA history encoder + shared decoder."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        task_specs: list[TaskSpecLike],
        slot_mix: dict[str, float],
        latent_dim: int,
        hidden_dims: tuple[int, ...],
        latent_bc_weight: float,
        history_length: int,
        *,
        history_encoder_dim: int = 0,
        sim_ctx_dim: int = 0,
        priv_aux_weight: float = 0.0,
    ):
        super().__init__()
        if not task_specs:
            raise ValueError("task_specs must be non-empty")
        if history_encoder_dim < 0:
            raise ValueError(f"history_encoder_dim must be >= 0, got {history_encoder_dim}")
        if priv_aux_weight < 0.0:
            raise ValueError(f"priv_aux_weight must be >= 0, got {priv_aux_weight}")
        self.obs_dim = obs_dim
        self.history_length = history_length
        self.latent_dim = latent_dim
        self.latent_bc_weight = latent_bc_weight
        self.history_encoder_dim = int(history_encoder_dim)
        self.sim_ctx_dim = int(sim_ctx_dim)
        self.priv_aux_weight = float(priv_aux_weight)
        self.task_specs = task_specs
        self._task_names = [ts.name for ts in task_specs]
        self._anchor = self._task_names[0]
        self._aux_loss = torch.zeros(0)
        self._priv_loss = torch.zeros(0)

        self.obs_normalizer = _CudaGraphNormalization(obs_dim)
        self.goal_normalizers = nn.ModuleDict(
            {ts.name: _CudaGraphNormalization(ts.goal_dim) for ts in task_specs}
        )
        self.encoders = nn.ModuleDict(
            {
                ts.name: build_mlp(ts.goal_dim, hidden_dims, output_dim=latent_dim)
                for ts in task_specs
            }
        )
        if self.history_encoder_dim > 0:
            self.history_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(history_length * obs_dim, self.history_encoder_dim),
                nn.LayerNorm(self.history_encoder_dim),
                nn.GELU(),
            )
            decoder_in = latent_dim + self.history_encoder_dim + obs_dim
            self.priv_head: nn.Module | None = (
                nn.Linear(self.history_encoder_dim, self.sim_ctx_dim)
                if self.sim_ctx_dim > 0 and self.priv_aux_weight > 0.0
                else None
            )
        else:
            self.history_encoder = None
            self.priv_head = None
            decoder_in = latent_dim + history_length * obs_dim

        self.decoder = build_mlp(
            decoder_in,
            hidden_dims,
            output_dim=action_dim,
        )

        self.set_slot_mix(slot_mix)

    def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
        """Set fractional slot allocation per task. Missing entries default to 0."""
        unknown = set(slot_mix) - set(self._task_names)
        if unknown:
            raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
        fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
        if any(frac < 0.0 for frac in fractions):
            raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
        total = sum(fractions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"slot_mix must sum to 1.0; got {total}")
        self._slot_fractions = fractions

    def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        """Contiguous ``(lo, hi)`` per task at ``batch_size``; last absorbs remainder."""
        ranges: list[tuple[int, int]] = []
        off = 0
        last = len(self._slot_fractions) - 1
        for i, frac in enumerate(self._slot_fractions):
            hi = batch_size if i == last else off + int(round(batch_size * frac))
            ranges.append((off, hi))
            off = hi
        return ranges

    def forward(self, obs_td: TensorDict) -> torch.Tensor:
        slots = self.slot_ranges(obs_td.shape[0])
        enc_outs: list[torch.Tensor] = []
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if lo == hi:
                continue
            goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
            enc_outs.append(self.encoders[name](goal_n))

        self._aux_loss = self._compute_aux_loss(obs_td, slots)

        z = torch.cat([torch.tanh(eo) for eo in enc_outs], dim=0)
        history_n = self.obs_normalizer(obs_td["history"])
        if self.history_encoder is not None:
            h_feat = self.history_encoder(history_n.flatten(start_dim=1))
            if (
                self.training
                and self.priv_head is not None
                and "sim_ctx" in obs_td.keys()
            ):
                target_ctx = obs_td["sim_ctx"].detach()
                priv_mse = (self.priv_head(h_feat) - target_ctx).pow(2).mean(dim=-1)
                self._priv_loss = self.priv_aux_weight * priv_mse
                self._aux_loss = self._aux_loss + self._priv_loss
            else:
                self._priv_loss = torch.zeros(0, device=z.device)
            latest_n = history_n[:, -1, :]
            return self.decoder(torch.cat([z, h_feat, latest_n], dim=-1))
        self._priv_loss = torch.zeros(0, device=z.device)
        return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

    def _compute_aux_loss(
        self, obs_td: TensorDict, slots: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Per-env latent BC loss pulling non-anchor encoders toward anchor latent."""
        out = torch.zeros(obs_td.shape[0], device=obs_td.device)
        if not self.training or self.latent_bc_weight == 0.0:
            return out
        anchor = self._anchor
        anchor_goal_d = self.goal_normalizers[anchor](obs_td[f"goal_{anchor}"]).detach()
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if name == anchor or lo == hi:
                continue
            goal_n_d = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi]).detach()
            z = torch.tanh(self.encoders[name](goal_n_d))
            with torch.no_grad():
                z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
            out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
        return out

    def auxiliary_loss(self) -> torch.Tensor:
        return self._aux_loss

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        stats: dict[str, torch.Tensor] = {}
        if self._aux_loss.numel() > 0:
            stats["bc_loss"] = self._aux_loss.mean().detach()
        if self._priv_loss.numel() > 0:
            stats["priv_loss"] = self._priv_loss.mean().detach()
        return stats

    @torch.jit.unused
    def update_normalization(self, obs_td: TensorDict) -> None:
        obs = obs_td["history"][:, -1]
        self.obs_normalizer.update(obs)
        for name, (lo, hi) in zip(
            self._task_names, self.slot_ranges(obs.shape[0]), strict=True
        ):
            if lo == hi:
                continue
            self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])
