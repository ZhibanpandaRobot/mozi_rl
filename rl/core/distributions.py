"""Exploration bounds prevent reward improvements from saturated random actions."""
import math
import torch
from torch.distributions import Normal
from rsl_rl.modules.distribution import GaussianDistribution


class BoundedGaussianDistribution(GaussianDistribution):
    def __init__(self, output_dim, init_std=.35, std_type='log', min_std=.03, max_std=.6):
        if std_type != 'log':
            raise ValueError('Mozi uses log standard deviation')
        super().__init__(output_dim, init_std, std_type)
        self.min_log_std = math.log(min_std)
        self.max_log_std = math.log(max_std)

    def update(self, mlp_output):
        # No in-place parameter mutation: safe across PPO/mirror forward graphs.
        std = self.log_std_param.clamp(self.min_log_std, self.max_log_std).exp()
        self._distribution = Normal(mlp_output, std.expand_as(mlp_output))


class MirroredBoundedGaussianDistribution(BoundedGaussianDistribution):
    """Left/right joint pairs share one exploration std, matching an equivariant mean."""

    def update(self, mlp_output):
        from .model import PERM
        log_std = self.log_std_param
        log_std = .5 * (log_std + log_std[torch.as_tensor(PERM, device=log_std.device)])
        std = log_std.clamp(self.min_log_std, self.max_log_std).exp()
        self._distribution = Normal(mlp_output, std.expand_as(mlp_output))
