"""HD1910M BAM adapter with friction randomization and initialized goal slew state."""
from dataclasses import dataclass
import torch
from bam.mjlab import BamActuator, BamActuatorCfg
from . import bam_hd1910m  # noqa: F401  registers the hd1910M actuator key


class Hd1910MBam(BamActuator):
    """Use BAM's HD1910M control law without adding a firmware current limiter."""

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
class Hd1910MBamCfg(BamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return Hd1910MBam(self, entity, target_ids, target_names)


def hd1910m_config(*, target_names_expr, randomize=True, **kwargs):
    """Build the velocity motor profile directly, before task-specific overrides."""
    from . import hd1910m as motor
    return Hd1910MBamCfg(
        motor_name=None, model=None, json_path=str(motor.JSON), kp_fw=motor.KP_FW,
        target_names_expr=target_names_expr,
        vin_range=motor.VIN_RANGE if randomize else (motor.VIN_NOMINAL, motor.VIN_NOMINAL),
        vin_drop_gain_range=motor.SAG_RANGE if randomize else (motor.SAG_NOMINAL, motor.SAG_NOMINAL),
        vin_min=motor.VIN_MIN, **kwargs)


def randomize_friction(env, env_ids, low=.9, high=1.1):
    if env_ids is None: env_ids = slice(None)
    for act in env.scene['robot'].actuators:
        if isinstance(act, Hd1910MBam):
            values = act.friction_scale[env_ids]
            act.friction_scale[env_ids] = torch.empty_like(values).uniform_(low, high)
