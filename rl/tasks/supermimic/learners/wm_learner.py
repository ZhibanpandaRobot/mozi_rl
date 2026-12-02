"""World model learner (k-step autoregressive supervised dynamics training).

Ported and adapted from HybridRobotics/supermimic
(`src/supermimic/learners/wm_learner.py`, Apache License 2.0).

Local adaptations:
- Supports `Dynamics.action_history_len >= 1`: when `K > 1`, initializes the
  delayed action queue from `td["action_history"][:, 0]` (if present) or repeats
  `actions[:, 0]` and rolls `actions[:, k]` forward through the k-step rollout.
- Compiles hot kernels only on CUDA so CPU tests remain fast and clean.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from ..models import Dynamics, roll_action_history
from .learner_utils import (
    CapturedUpdate,
    _optimize_step,
    build_optimizers,
    graph_state,
)

if TYPE_CHECKING:
    from ..representations import StateRepresentation


@dataclass
class WorldModelLearnerCfg:
    lr: float = 2e-4
    num_batches: int = 10
    batch_size: int = 2048
    horizon: int = 8

    # Bryson's Rule nominal errors — integrated root pose
    nominal_error_root_pose_pos: float = 0.01
    nominal_error_root_pose_ori: float = 0.02

    # Bryson's Rule nominal errors — gencoord joint channels
    nominal_error_joint_pos: float = 0.1
    nominal_error_joint_vel: float = 3.14

    # Reserved for maxcoord
    nominal_error_body_pos: float = 0.05
    nominal_error_body_rot: float = 0.1
    nominal_error_body_vel: float = 1.0
    nominal_error_body_avel: float = 3.14


class WorldModelLearner:
    """Supervised multi-step world-model trainer."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: StateRepresentation,
        cfg: WorldModelLearnerCfg,
        device: str = "cpu",
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.cfg = cfg
        self.device = device

        self._all_params = list(dynamics.parameters())
        self.optimizers = build_optimizers([dynamics], self.cfg.lr, device=self.device)

        self.loss_group_weights = {
            name: 1.0 / getattr(cfg, attr) ** 2
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }

        use_compile = torch.device(device).type == "cuda"
        self._compiled_rollout = (
            torch.compile(self._rollout) if use_compile else self._rollout
        )
        self._compiled_compute_losses = (
            torch.compile(self._compute_losses) if use_compile else self._compute_losses
        )
        self._compiled_represent = (
            torch.compile(self.representation.represent)
            if use_compile
            else self.representation.represent
        )
        self._captured_update = CapturedUpdate(
            self._update_from,
            lambda: graph_state([dynamics, representation], self.optimizers),
        )

    def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
        """Update dynamics state and per-frame action normalizers from collected data."""
        rep_states = self.representation.represent(states)
        rep_states_flat = rep_states.reshape(-1, rep_states.shape[-1])
        actions_flat = actions.reshape(-1, self.dynamics.num_actions)

        normalizers = self.dynamics.normalizers()
        for n in normalizers:
            n.train()

        self.dynamics.state_normalizer.update(rep_states_flat)
        self.dynamics.action_normalizer.update(self.dynamics.proc(actions_flat))

        for n in normalizers:
            n.eval()

    def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.dynamics.train()
        for p in self._all_params:
            p.requires_grad_(True)
        items = list(data)
        keys = ["state", "action", "sim_ctx"]
        if (
            self.dynamics.action_history_len > 1
            and items
            and "action_history" in items[0].keys()
        ):
            keys.append("action_history")
        batches = torch.stack([td.select(*keys) for td in items])
        return self._captured_update(batches)

    def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
        stats = []
        has_action_hist = "action_history" in batches.keys()

        for td in batches.unbind(0):
            full_states = td["state"]
            actions = td["action"]

            all_rep_states = self._compiled_represent(full_states)
            all_aux_states = self.representation.extract_aux_state(full_states)
            init_rep_state = all_rep_states[:, 0, :]
            init_aux = all_aux_states[:, 0, :]
            sim_ctx = td["sim_ctx"][:, 0]
            init_action_hist = td["action_history"][:, 0] if has_action_hist else None

            pred_rep_states, pred_aux_states = self._compiled_rollout(
                init_rep_state, actions, init_aux, sim_ctx, init_action_hist
            )

            loss_state, group_mse = self._compiled_compute_losses(
                pred_rep_states,
                pred_aux_states,
                all_rep_states[:, 1:],
                all_aux_states[:, 1:],
            )

            _optimize_step(self.optimizers, loss_state, self._all_params, max_norm=1.0)
            stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())

        names = ["state", *self.loss_group_weights]
        means = torch.stack(stats).mean(0)
        return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

    def _rollout(
        self,
        init_rep_state: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
        init_action_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive k-step rollout over `actions[:, 0..L-2]`."""
        rep_state, aux = init_rep_state, init_aux
        pred_rep_states: list[torch.Tensor] = []
        pred_aux_states: list[torch.Tensor] = []
        K = self.dynamics.action_history_len
        A = self.dynamics.num_actions

        action_hist: torch.Tensor | None = None
        if K > 1:
            B = actions.shape[0]
            if init_action_hist is not None:
                action_hist = init_action_hist.reshape(B, K, A)
            else:
                action_hist = actions[:, 0:1, :].expand(B, K, A).clone()

        for k in range(actions.shape[1] - 1):
            if K > 1:
                assert action_hist is not None
                if k == 0 and init_action_hist is not None:
                    # init_action_hist already ends with pre-step or current action;
                    # shift in actions[:, 0] to form the exact K-frame window for step 0.
                    action_hist = roll_action_history(action_hist, actions[:, 0])
                elif k > 0:
                    action_hist = roll_action_history(action_hist, actions[:, k])
                dyn_action = action_hist
            else:
                dyn_action = actions[:, k]

            aux, rep_state = self.dynamics(rep_state, dyn_action, aux, sim_ctx)
            pred_rep_states.append(rep_state)
            pred_aux_states.append(aux)
        return torch.stack(pred_rep_states, dim=1), torch.stack(pred_aux_states, dim=1)

    def _compute_losses(
        self,
        pred_rep_states: torch.Tensor,
        pred_aux_states: torch.Tensor,
        gt_rep_states: torch.Tensor,
        gt_aux_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss_blocks = self.representation.loss_blocks
        pred_blocks = loss_blocks(pred_rep_states, pred_aux_states)
        gt_blocks = loss_blocks(gt_rep_states, gt_aux_states)
        sq_errs = {
            name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks
        }
        group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
        widths = torch.stack(
            [group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()]
        )
        weights = torch.stack(
            [group_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs]
        )
        loss_state = (group_mse * weights * widths).sum() / widths.sum()
        return loss_state, group_mse
