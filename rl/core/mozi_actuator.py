"""BAM API adapter. M6 physics lives in BAM, not in a parallel handwritten PD."""
from dataclasses import dataclass
import math
import torch
from bam.mjlab import BamActuator, BamActuatorCfg
from . import bam_hd1910m  # noqa: F401  registers the hd1910M actuator key

class MoziBam(BamActuator):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.friction_scale = torch.ones_like(self.kp_scale)
        self.initialize_current_monitor()
        # HD1910M target slew state is not initialized by the BAM mjlab adapter.
        self._bam_model.actuator.q_target_smooth = torch.zeros_like(self.current)
        self._slew_reset_pending = torch.ones(
            self.current.shape[0], 1, dtype=torch.bool, device=device
        )

    def initialize_current_monitor(self):
        self.current = torch.zeros_like(self._prev_motor_torque)
        self.current_squared_ema = torch.zeros_like(self.current)

    def compute(self, cmd):
        act = self._bam_model.actuator
        # Reset from the actual joint position after task reset randomization.
        act.q_target_smooth = torch.where(self._slew_reset_pending, cmd.pos, act.q_target_smooth)
        self._slew_reset_pending.fill_(False)
        torque = super().compute(cmd)
        self.current.copy_(torque / self._bam_model.kt.value)
        alpha = 1. - math.exp(-self._dt / 2.)
        self.current_squared_ema.lerp_(self.current.square(), alpha)
        return torque

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if hasattr(self, 'current'):
            ids = slice(None) if env_ids is None else env_ids
            self.current[ids] = 0.
            self.current_squared_ema[ids] = 0.
            self._slew_reset_pending[ids] = True

    def _compute_friction_budget(self, motor_torque, external_torque, stribeck_coeff):
        bam = self._bam_model
        if bam.load_dependent and bam.directional and bam.stribeck and bam.quadratic:
            motor = motor_torque.abs()
            external = external_torque.abs()
            budget = (bam.friction_base.value + stribeck_coeff * bam.friction_stribeck.value
                      + (external_torque * bam.load_friction_external.value
                         - motor_torque * bam.load_friction_motor.value).abs()
                      + stribeck_coeff * (external_torque * bam.load_friction_external_stribeck.value
                                         - motor_torque * bam.load_friction_motor_stribeck.value).abs())
            quadratic = torch.where(motor > external,
                                    bam.load_friction_external_quad.value * external.square(),
                                    bam.load_friction_motor_quad.value * motor.square())
            enabled = (external_torque.sign() != motor_torque.sign()) & (motor != external)
            budget = budget + stribeck_coeff * quadratic * enabled
        else:
            budget = super()._compute_friction_budget(motor_torque, external_torque, stribeck_coeff)
        return budget * self.friction_scale

@dataclass(kw_only=True)
class MoziBamCfg(BamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return MoziBam(self, entity, target_ids, target_names)


def randomize_friction(env, env_ids, low=.9, high=1.1):
    if env_ids is None: env_ids = slice(None)
    for act in env.scene['robot'].actuators:
        if isinstance(act, MoziBam):
            values = act.friction_scale[env_ids]
            act.friction_scale[env_ids] = torch.empty_like(values).uniform_(low, high)
