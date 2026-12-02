"""STS3215 BAM adapter with friction randomization and initialized goal slew state."""
from dataclasses import dataclass
import torch
from bam.mjlab import BamActuator, BamActuatorCfg


class Sts3215Bam(BamActuator):
    """Use BAM's STS3215 control law without adding a firmware current limiter."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.friction_scale = torch.ones_like(self.kp_scale)
        act = self._bam_model.actuator
        if not hasattr(act, 'q_target_smooth'):
            act.q_target_smooth = 0.0

    def _compute_friction_budget(self, motor_torque, external_torque, stribeck_coeff):
        budget = super()._compute_friction_budget(motor_torque, external_torque, stribeck_coeff)
        return budget * self.friction_scale


@dataclass(kw_only=True)
class Sts3215BamCfg(BamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return Sts3215Bam(self, entity, target_ids, target_names)


def sts3215_config(*, target_names_expr, randomize=True, **kwargs):
    """Build the velocity motor profile directly, before task-specific overrides."""
    from . import sts3215 as motor
    return Sts3215BamCfg(
        motor_name=None, model=None, json_path=str(motor.JSON), kp_fw=motor.KP_FW,
        target_names_expr=target_names_expr,
        vin_range=motor.VIN_RANGE if randomize else (motor.VIN_NOMINAL, motor.VIN_NOMINAL),
        vin_drop_gain_range=motor.SAG_RANGE if randomize else (motor.SAG_NOMINAL, motor.SAG_NOMINAL),
        vin_min=motor.VIN_MIN, **kwargs)


def randomize_friction(env, env_ids, low=.9, high=1.1):
    if env_ids is None: env_ids = slice(None)
    for act in env.scene['robot'].actuators:
        if isinstance(act, Sts3215Bam):
            values = act.friction_scale[env_ids]
            act.friction_scale[env_ids] = torch.empty_like(values).uniform_(low, high)
