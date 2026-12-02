"""Policy learners using Backpropagation Through Time (BPTT) + Critic bootstrap.

Ported from HybridRobotics/supermimic (`src/supermimic/learners/policy_learner.py`,
Apache License 2.0).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from ..envs.world_model_env import WorldModelEnv
from .learner_utils import (
    CapturedUpdate,
    _optimize_step,
    build_optimizers,
    graph_state,
)


@dataclass
class BpttPolicyLearnerCfg:
    lr: float = 2e-4
    num_batches: int = 1
    batch_size: int = 4096
    horizon: int = 32
    gamma: float = 1.0
    survival_masking: bool = True
    beta2: float = 0.95  # faster Adam EMA recovery after gradient spikes
    grad_clip_value: float = 0.1  # per-parameter gradient element clipping
    # CAPS spatial smoothness regularization: penalizes sensitivity to sensor noise without
    # penalizing legitimate motion tracking (avoids straight-knee collapse from heavy action_rate).
    caps_spatial_weight: float = 0.0
    caps_noise_scale: float = 0.5


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
    gamma: float = 0.99
    lam: float = 0.95


def gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """GAE returns ``A_t + V(s_t)`` of a time-major rollout with soft done probabilities."""
    returns = torch.empty_like(values)
    advantage: torch.Tensor | float = 0.0
    next_value = last_value
    for t in reversed(range(values.shape[0])):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + not_done * gamma * next_value - values[t]
        advantage = delta + not_done * gamma * lam * advantage
        returns[t] = advantage + values[t]
        next_value = values[t]
    return returns


class BpttPolicyLearner:
    """Policy Learner using direct Backpropagation Through Time (BPTT)."""

    def __init__(
        self,
        policy: nn.Module,
        wm_env: WorldModelEnv,
        cfg: BpttPolicyLearnerCfg,
        device: str = "cpu",
    ):
        self.actor = policy
        self.wm_env = wm_env
        self.cfg = cfg
        self.actor_params = list(self.actor.parameters())
        self.actor_optimizers = build_optimizers(
            [self.actor], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device
        )
        self._rollout_actor = (
            torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
        )
        self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

    def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.actor.train()
        for module in (self.wm_env.dynamics, self.wm_env.representation):
            module.eval()
            module.requires_grad_(False)
        return self._captured_update(torch.stack(list(starts)))

    def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
        totals: dict[str, torch.Tensor] = {}
        for start in starts.unbind(0):
            for k, v in self._train_batch(start).items():
                totals[k] = totals[k] + v if k in totals else v
        n = starts.shape[0]
        reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
        return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

    def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret: torch.Tensor | float = 0.0
        aux_loss: torch.Tensor | float = 0.0
        caps_loss_acc: torch.Tensor | float = 0.0
        survival: torch.Tensor | float = 1.0
        rollout: list[TensorDict] = []
        term_prob = torch.zeros(start.shape[0], device=start.device)
        use_caps = cfg.caps_spatial_weight > 0.0
        caps_bounds = (
            getattr(self.wm_env.representation, "_proprio_noise_bounds", None)
            if use_caps
            else None
        )
        for t in range(cfg.horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                actions = self._rollout_actor(obs).float()
            # Capture actor auxiliary losses (latent BC + RMA priv_head) BEFORE any CAPS pass.
            step_aux = getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
            if use_caps:
                hist = obs["history"]
                if caps_bounds is not None:
                    eps = (
                        (torch.rand_like(hist) * 2.0 - 1.0)
                        * (caps_bounds * cfg.caps_noise_scale)
                    ).detach()
                else:
                    eps = (
                        (torch.rand_like(hist) * 2.0 - 1.0)
                        * (0.05 * cfg.caps_noise_scale)
                    ).detach()
                obs_tilde = obs.clone(recurse=False)
                obs_tilde["history"] = hist + eps
                with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                    actions_tilde = self._rollout_actor(obs_tilde).float()
                step_caps = cfg.caps_spatial_weight * (
                    actions - actions_tilde
                ).pow(2).mean(dim=-1)
                step_aux = step_aux + survival * step_caps
                caps_loss_acc = caps_loss_acc + step_caps.detach()
            next_obs, reward, term_prob = self.wm_env.step(actions)
            step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
            rollout.append(TensorDict(step, batch_size=reward.shape).detach())
            ret = ret + (cfg.gamma**t) * survival * reward
            aux_loss = aux_loss + step_aux
            if cfg.survival_masking:
                survival = survival * (1.0 - term_prob)
            obs = next_obs
        ret = ret + self._bootstrap(obs, survival, term_prob)
        loss = (-ret + aux_loss).mean()
        grad_norm = _optimize_step(
            self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
        )
        extra_stats: dict[str, torch.Tensor] = {}
        if use_caps and isinstance(caps_loss_acc, torch.Tensor):
            extra_stats["caps_loss"] = (caps_loss_acc / cfg.horizon).mean()
        return {
            "return": ret.mean().detach(),
            "grad_norm": grad_norm,
            **self._fit_critic(rollout, obs),
            **getattr(self.actor, "auxiliary_stats", lambda: {})(),
            **extra_stats,
        }

    def _bootstrap(
        self, obs: TensorDict, survival: torch.Tensor | float, term_prob: torch.Tensor
    ) -> torch.Tensor | float:
        del obs, survival, term_prob
        return 0.0

    def _fit_critic(
        self, rollout: list[TensorDict], last_obs: TensorDict
    ) -> dict[str, torch.Tensor]:
        del rollout, last_obs
        return {}

    def _graph_state(self) -> list[torch.Tensor]:
        wm = self.wm_env
        modules = [self.actor, wm.dynamics, wm.representation]
        return graph_state(modules, self.actor_optimizers)


class ActorCriticPolicyLearner(BpttPolicyLearner):
    """Actor-critic variant adding value bootstrapping beyond the BPTT horizon + GAE critic fit."""

    def __init__(
        self,
        policy: nn.Module,
        critic: nn.Module,
        wm_env: WorldModelEnv,
        cfg: ActorCriticPolicyLearnerCfg,
        device: str = "cpu",
    ):
        super().__init__(policy, wm_env, cfg, device)
        self.critic = critic
        self.critic_optimizers = build_optimizers([critic], self.cfg.lr, device=device)
        self._v_max = self.wm_env.max_step_reward / (1.0 - self.cfg.gamma)

    def _bootstrap(
        self, obs: TensorDict, survival: torch.Tensor | float, term_prob: torch.Tensor
    ) -> torch.Tensor:
        self.critic.requires_grad_(False)
        value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
        alive = survival if self.cfg.survival_masking else 1.0 - term_prob
        return (self.cfg.gamma**self.cfg.horizon) * value * alive

    def _fit_critic(
        self, rollout: list[TensorDict], last_obs: TensorDict
    ) -> dict[str, torch.Tensor]:
        steps = torch.stack(rollout)
        with torch.no_grad():
            values = self.critic(steps["critic"])
            last_value = self.critic(last_obs["critic"])
        returns = gae_returns(
            values,
            last_value,
            steps["reward"].unsqueeze(-1),
            steps["done"].unsqueeze(-1),
            self.cfg.gamma,
            self.cfg.lam,
        ).clamp(max=self._v_max)
        obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
        n_batches = min(4, len(returns))
        usable = (len(returns) // n_batches) * n_batches
        perm = torch.randperm(usable, device=returns.device)
        self.critic.requires_grad_(True)
        losses = []
        for _ in range(5):
            for idx in perm.view(n_batches, -1):
                loss = (returns[idx] - self.critic(obs[idx])).pow(2).mean()
                _optimize_step(
                    self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
                )
                losses.append(loss.detach())
        return {"value_function": torch.stack(losses).mean()}

    def _graph_state(self) -> list[torch.Tensor]:
        return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
