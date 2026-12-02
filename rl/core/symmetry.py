"""Sagittal reflection for 18 joints, 65 actor / 72 privileged critic features."""
from dataclasses import dataclass
import torch
from tensordict import TensorDict
from mjlab.rl import RslRlPpoAlgorithmCfg
from rsl_rl.models import MLPModel
from rsl_rl.models.mlp_model import _OnnxMLPModel, _TorchMLPModel
from rsl_rl.utils import unpad_trajectories
from .model import PERM, SIGNS

@dataclass
class SymmetryPpoCfg(RslRlPpoAlgorithmCfg):
    symmetry_cfg: dict | None = None

def mirror_action(x):
    return x[...,torch.as_tensor(PERM,device=x.device)] * x.new_tensor(SIGNS)

def mirror_obs(x):
    y=x.clone()
    y[...,:3] *= x.new_tensor([-1,1,-1])  # angular velocity: axial vector
    y[...,3:6] *= x.new_tensor([1,-1,1])
    for start in (6,24,42): y[...,start:start+18]=mirror_action(x[...,start:start+18])
    y[...,60:63] *= x.new_tensor([1,-1,-1])
    y[...,63:65] *= -1  # half-cycle phase shift
    if x.shape[-1] == 72:
        y[...,65:68] *= x.new_tensor([1,-1,1])
        y[...,68:70] = x[...,[69,68]]
        y[...,70:72] = x[...,[71,70]]
    elif x.shape[-1] != 65: raise ValueError(f'Unknown observation contract {x.shape}')
    return y

def augment(env, obs=None, actions=None):
    out=None
    if obs is not None:
        out=TensorDict({k:torch.cat((v,mirror_obs(v)),0) for k,v in obs.items()},batch_size=[obs.batch_size[0]*2])
    return out, None if actions is None else torch.cat((actions,mirror_action(actions)),0)


class SymmetricMLPModel(MLPModel):
    """Exactly mirror-equivariant actor: pi(o) = (f(o) + M_a f(M_o o)) / 2.

    A mirror loss only penalizes asymmetry softly; this makes it impossible.
    Mirroring is applied to raw observations, before normalization, as fixed
    signed-permutation matrices so it exports to ONNX as two matmuls. No new
    parameters or persistent buffers: plain MLPModel checkpoints load strictly.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 65: raise ValueError(f'SymmetricMLPModel expects the 65D actor contract, got {self.obs_dim}')
        # x @ M == mirror(x): rows of M are the mirrored basis vectors.
        self.register_buffer('mirror_obs_matrix', mirror_obs(torch.eye(65)), persistent=False)
        self.register_buffer('mirror_action_matrix', mirror_action(torch.eye(18)), persistent=False)

    def equivariant_mean(self, raw):
        a = self.mlp(self.obs_normalizer(raw))
        b = self.mlp(self.obs_normalizer(raw @ self.mirror_obs_matrix))
        return .5 * (a + b @ self.mirror_action_matrix)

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
        self.register_buffer('mirror_obs_matrix', model.mirror_obs_matrix.detach().clone())
        self.register_buffer('mirror_action_matrix', model.mirror_action_matrix.detach().clone())

    def forward(self, x):
        a = self.mlp(self.obs_normalizer(x))
        b = self.mlp(self.obs_normalizer(x @ self.mirror_obs_matrix))
        return self.deterministic_output(.5 * (a + b @ self.mirror_action_matrix))


class _OnnxSymmetric(_OnnxMLPModel):
    def __init__(self, model, verbose):
        super().__init__(model, verbose)
        self.register_buffer('mirror_obs_matrix', model.mirror_obs_matrix.detach().clone())
        self.register_buffer('mirror_action_matrix', model.mirror_action_matrix.detach().clone())

    def forward(self, x):
        a = self.mlp(self.obs_normalizer(x))
        b = self.mlp(self.obs_normalizer(x @ self.mirror_obs_matrix))
        return self.deterministic_output(.5 * (a + b @ self.mirror_action_matrix))
