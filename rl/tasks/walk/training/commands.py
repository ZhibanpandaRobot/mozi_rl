"""Walk command sampling, heading hold, dead zone and acceleration limits."""

import math
from dataclasses import asdict, dataclass, field
import torch
from . import curriculum
from .official import VelocityCommandWithRotation, VelocityCommandWithRotationCfg
from .settings import WalkConfig


def uniform(lo, hi, shape, device):
    return lo + (hi - lo) * torch.rand(shape, device=device)


class SlowCommand(VelocityCommandWithRotation):
    def _resample_command(self, env_ids):
        """SlowCommand._resample_command with a two-band speed (U(LO, MID) w.p. LOWP, else U(MID, HI))."""
        import torch

        rotation = self.cfg.rel_rotation_envs
        hold = getattr(self, "hold_p", None)
        if self.cfg.settings.from_scratch:
            gain = curriculum.scale(self._env, "C")
            self.cfg.rel_rotation_envs = 0.1 + (rotation - 0.1) * gain
            if hold is not None:
                self.hold_p = hold * gain
        try:
            super()._resample_command(env_ids)
        finally:
            self.cfg.rel_rotation_envs = rotation
            if hold is not None:
                self.hold_p = hold
        c = self.cfg.slow
        dev = self.device
        fraction = (
            c["fraction"] if not self.cfg.settings.from_scratch else 0.15 + 0.15 * curriculum.scale(self._env, "E")
        )
        ids = env_ids[torch.rand(len(env_ids), device=dev) < fraction]
        if len(ids) == 0:
            return
        n = len(ids)
        u = torch.rand(n, device=dev)
        lo, hi = c["speed"]
        mid = c.get("low_mid", hi)
        lp = c.get("low_p", 0.0)
        low = torch.rand(n, device=dev) < lp
        speed = torch.where(low, uniform(lo, mid, (n,), dev), uniform(mid, hi, (n,), dev))
        lateral = uniform(*c["lateral_speed"], (n,), dev)
        side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        fwd, back = (u < c["forward"], (u >= c["forward"]) & (u < c["forward"] + c["backward"]))
        lat = ~(fwd | back)
        cmd = torch.zeros(n, 3, device=dev)
        cmd[:, 0] = torch.where(fwd, speed, torch.where(back, -speed, 0.0))
        cmd[:, 1] = torch.where(lat, side * lateral, 0.0)
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        for flag in ("is_standing_env", "is_heading_env", "is_world_env", "is_forward_env", "is_rotation_env"):
            if hasattr(self, flag):
                getattr(self, flag)[ids] = False


class LateralCommand(SlowCommand):
    def _resample_command(self, env_ids):
        """Sample pure lateral commands from the remaining regular-command population."""
        import torch

        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        f, lp, lo, mid, hi = self.cfg.settings.lateral.cmd
        dev = self.device
        c = self.vel_command_b[env_ids]
        slow_like = (c[:, 2] == 0) & ((c[:, 0] == 0) ^ (c[:, 1] == 0))
        strength = 1.0 if not self.cfg.settings.from_scratch else curriculum.scale(self._env, "E")
        p = strength * f / max(0.001, 1.0 - self.cfg.slow["fraction"])
        ids = env_ids[~slow_like & (torch.rand(len(env_ids), device=dev) < p)]
        if len(ids) == 0:
            return
        n = len(ids)
        low = torch.rand(n, device=dev) < lp
        speed = torch.where(low, uniform(lo, mid, (n,), dev), uniform(mid, hi, (n,), dev))
        side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        cmd = torch.zeros(n, 3, device=dev)
        cmd[:, 1] = side * speed
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        for flag in ("is_standing_env", "is_heading_env", "is_world_env", "is_forward_env", "is_rotation_env"):
            if hasattr(self, flag):
                getattr(self, flag)[ids] = False


class HeadingHoldCommand(LateralCommand):
    """SlowCommand + (a) heading-hold envs: yaw-rate command = clip(K wrap(target - heading), +-W) every step,
    target = heading at the first update after the resample + U(-offset, offset); (b) standstill starts: after a reset
    or a standing command, with probability start_p a straight 0.15-0.25 m/s command with heading hold (offset 0).
    hold_p / start_p are set by the curriculum (0 until then)."""

    def __init__(self, cfg, env):
        import torch

        super().__init__(cfg, env)
        n, dev = (self.num_envs, self.device)
        self.hold = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold_init = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold_offset = torch.zeros(n, device=dev)
        self.hold_target = torch.zeros(n, device=dev)
        self.hold_p = 0.0
        self.start_p = 0.0

    def _resample_command(self, env_ids):
        import torch

        h = self.cfg.hold
        dev = self.device
        prev_stand = (self.vel_command_b[env_ids].abs().sum(-1) < 0.001) | self.is_standing_env[env_ids]
        fresh = self._env.episode_length_buf[env_ids] == 0
        super()._resample_command(env_ids)
        n = len(env_ids)
        start = (fresh | prev_stand) & (torch.rand(n, device=dev) < self.start_p)
        movable = ~self.is_standing_env[env_ids] & ~self.is_rotation_env[env_ids]
        hold = start | movable & (torch.rand(n, device=dev) < self.hold_p)
        self.hold[env_ids] = hold
        self.hold_init[env_ids] = hold
        self.hold_offset[env_ids] = torch.where(start, 0.0, uniform(-h["offset"], h["offset"], (n,), dev))
        ids = env_ids[start]
        if len(ids):
            m = len(ids)
            sign = torch.where(torch.rand(m, device=dev) < h["start_forward"], 1.0, -1.0)
            cmd = torch.zeros(m, 3, device=dev)
            cmd[:, 0] = sign * uniform(*h["start_speed"], (m,), dev)
            self.vel_command_b[ids] = cmd
            self.vel_command_w[ids] = cmd
        ids = env_ids[hold]
        for flag in ("is_standing_env", "is_heading_env", "is_world_env", "is_forward_env", "is_rotation_env"):
            if hasattr(self, flag):
                getattr(self, flag)[ids] = False

    def _update_command(self):
        import torch

        super()._update_command()
        h = self.cfg.hold
        heading = self.robot.data.heading_w
        init = self.hold_init.nonzero(as_tuple=False).flatten()
        if len(init):
            self.hold_target[init] = heading[init] + self.hold_offset[init]
            self.hold_init[init] = False
        ids = self.hold.nonzero(as_tuple=False).flatten()
        if len(ids):
            err = torch.remainder(self.hold_target[ids] - heading[ids] + math.pi, 2 * math.pi) - math.pi
            self.vel_command_b[ids, 2] = (h["K"] * err).clamp(-h["W"], h["W"])

    def hold_error(self):
        import torch

        return torch.remainder(self.hold_target - self.robot.data.heading_w + math.pi, 2 * math.pi) - math.pi


class WalkCommand(HeadingHoldCommand):
    """Sample the final command mix and present its acceleration-limited value."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        lo, hi, _ = cfg.settings.posture.ramp
        self._ramped_command = torch.zeros_like(self.vel_command_b)
        self._linear_acceleration = lo + (hi - lo) * torch.rand(self.num_envs, device=self.device)

    @property
    def command(self):
        return self._ramped_command

    def compute(self, dt):
        super().compute(dt)
        yaw_acc = self.cfg.settings.posture.ramp[2]
        limit = torch.stack(
            (
                self._linear_acceleration * dt,
                self._linear_acceleration * dt,
                torch.full_like(self._linear_acceleration, yaw_acc * dt),
            ),
            1,
        )
        delta = self.vel_command_b - self._ramped_command
        self._ramped_command += torch.maximum(torch.minimum(delta, limit), -limit)

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        lo, hi, _ = self.cfg.settings.posture.ramp
        self._ramped_command[env_ids] = 0.0
        self._linear_acceleration[env_ids] = lo + (hi - lo) * torch.rand(
            self._linear_acceleration[env_ids].shape, device=self.device
        )
        return result

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.settings.from_scratch and curriculum.elapsed(self._env, "D") < 0:
            return
        command = self.vel_command_b[env_ids]
        small = (
            (command[:, :2].norm(dim=-1) < 1e-3)
            & (command[:, 2].abs() < self.cfg.settings.yaw.yaw_deadzone)
            & (command[:, 2].abs() > 0.0)
        )
        ids = env_ids[small]
        self.vel_command_b[ids, 2] = 0.0
        self.vel_command_w[ids, 2] = 0.0
        self._env.extras.setdefault("log", {})["Metrics/yaw_deadzone_fraction"] = small.float().mean()


@dataclass(kw_only=True)
class WalkCommandCfg(VelocityCommandWithRotationCfg):
    settings: WalkConfig = field(default_factory=WalkConfig)
    slow: dict = field(default_factory=dict)
    hold: dict = field(default_factory=dict)

    def __post_init__(self):
        self.slow = asdict(self.settings.slow_commands)
        heading = self.settings.heading
        self.hold = {name: getattr(heading, name) for name in ("K", "W", "offset", "start_speed", "start_forward")}

    def build(self, env):
        return WalkCommand(self, env)
