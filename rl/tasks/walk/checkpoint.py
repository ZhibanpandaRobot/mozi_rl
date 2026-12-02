"""CPU inference with the 63-input walk checkpoint and its mirror-symmetric actor."""

from dataclasses import dataclass
from pathlib import Path

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict


def mirror_action(actions):
    # Each side is shoulder pitch/roll, elbow, hip yaw/roll/pitch, knee, ankle pitch/roll.
    signs = actions.new_tensor((1, -1, -1, -1, -1, 1, 1, 1, -1) * 2)
    return actions.roll(9, dims=-1) * signs


def mirror_actor_obs(obs):
    gyro, gravity, pos, vel, action, command = obs.split((3, 3, 18, 18, 18, 3), dim=-1)
    return torch.cat(
        (
            gyro * obs.new_tensor((1, -1, -1)),
            gravity * obs.new_tensor((1, -1, 1)),
            mirror_action(pos),
            mirror_action(vel),
            mirror_action(action),
            command * obs.new_tensor((1, -1, -1)),
        ),
        dim=-1,
    )


@dataclass
class WalkCheckpoint:
    actor: MLPModel
    critic: MLPModel
    iteration: int

    @torch.inference_mode()
    def actions(self, obs):
        def predict(raw):
            return self.actor(TensorDict({"actor": raw}, batch_size=raw.shape[:-1]))

        return (predict(obs) + mirror_action(predict(mirror_actor_obs(obs)))) * 0.5

    @torch.inference_mode()
    def values(self, obs):
        return self.critic(TensorDict({"critic": obs}, batch_size=obs.shape[:-1]))


def load_checkpoint(path: Path) -> WalkCheckpoint:
    state = torch.load(path, map_location="cpu", weights_only=True)
    example = TensorDict({"actor": torch.zeros(1, 63), "critic": torch.zeros(1, 80)}, batch_size=[1])
    groups = {"actor": ["actor"], "critic": ["critic"]}
    config = dict(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True)
    actor = MLPModel(
        example,
        groups,
        "actor",
        18,
        **config,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "std_type": "scalar",
            "init_std": 1.0,
        },
    )
    critic = MLPModel(example, groups, "critic", 1, **config)
    actor.load_state_dict(state["actor_state_dict"], strict=True)
    critic.load_state_dict(state["critic_state_dict"], strict=True)
    return WalkCheckpoint(actor.eval(), critic.eval(), state["iter"])
