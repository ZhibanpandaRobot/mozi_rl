"""Strict sagittal symmetry for the walk velocity actor."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.models.mlp_model import _OnnxMLPModel, _TorchMLPModel
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import unpad_trajectories

from rl.tasks.walk.training.model import PERM

from ..checkpoint import mirror_action
from ..checkpoint import mirror_actor_obs as mirror_obs


class SymmetricMLPModel(MLPModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 63:
            raise ValueError(f"Expected the 63-D walk actor, got {self.obs_dim}")
        self.register_buffer(
            "mirror_obs_matrix", mirror_obs(torch.eye(self.obs_dim)), persistent=False
        )  # x @ M == mirror(x)
        self.register_buffer("mirror_action_matrix", mirror_action(torch.eye(18)), persistent=False)

    def equivariant_mean(self, raw):
        a = self.mlp(self.obs_normalizer(raw))
        b = self.mlp(self.obs_normalizer(raw @ self.mirror_obs_matrix))
        return 0.5 * (a + b @ self.mirror_action_matrix)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        out = self.equivariant_mean(torch.cat([obs[g] for g in self.obs_groups], dim=-1))
        if stochastic_output:
            self.distribution.update(out)
            return self.distribution.sample()
        return self.distribution.deterministic_output(out)

    def as_jit(self):
        return _TorchSymmetric(self)

    def as_onnx(self, verbose):
        return _OnnxSymmetric(self, verbose)


class _TorchSymmetric(_TorchMLPModel):
    def __init__(self, model):
        super().__init__(model)
        self.register_buffer("mirror_obs_matrix", model.mirror_obs_matrix.detach().clone())
        self.register_buffer("mirror_action_matrix", model.mirror_action_matrix.detach().clone())

    def forward(self, x):
        a = self.mlp(self.obs_normalizer(x))
        b = self.mlp(self.obs_normalizer(x @ self.mirror_obs_matrix))
        return self.deterministic_output(0.5 * (a + b @ self.mirror_action_matrix))


class _OnnxSymmetric(_OnnxMLPModel):
    def __init__(self, model, verbose):
        super().__init__(model, verbose)
        self.register_buffer("mirror_obs_matrix", model.mirror_obs_matrix.detach().clone())
        self.register_buffer("mirror_action_matrix", model.mirror_action_matrix.detach().clone())

    def forward(self, x):
        a = self.mlp(self.obs_normalizer(x))
        b = self.mlp(self.obs_normalizer(x @ self.mirror_obs_matrix))
        return self.deterministic_output(0.5 * (a + b @ self.mirror_action_matrix))


class MirroredGaussianDistribution(GaussianDistribution):
    """Left/right joint pairs share one exploration std (scalar std_type), matching the equivariant mean."""

    def update(self, mlp_output):
        p = self.std_param
        std = 0.5 * (p + p[torch.as_tensor(PERM, device=p.device)])
        if hasattr(self, "std_floor"):
            std = std.clamp(min=self.std_floor())
        self._distribution = torch.distributions.Normal(mlp_output, std.expand_as(mlp_output))


def with_strict_symmetry(acfg):
    """official.algorithm() cfg with the strictly symmetric actor (critic, PPO and everything else unchanged)."""
    acfg.actor.class_name = "rl.tasks.walk.training.official_symmetry:SymmetricMLPModel"
    acfg.actor.distribution_cfg = dict(
        acfg.actor.distribution_cfg, class_name="rl.tasks.walk.training.official_symmetry:MirroredGaussianDistribution"
    )
    assert acfg.actor.distribution_cfg.get("std_type", "scalar") == "scalar", acfg.actor.distribution_cfg
    return acfg
