"""Resolve mjlab joint position actions in explicit policy order."""

from dataclasses import dataclass

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


class OrderedJointPositionAction(JointPositionAction):
    def _find_targets(self, cfg):
        _, actuated = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
        ids, names = self._entity.find_joints(cfg.actuator_names, preserve_order=True)
        if set(names) != set(actuated):
            raise ValueError("Ordered joint action contains non-actuated joints")
        return ids, names


@dataclass(kw_only=True)
class OrderedJointPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return OrderedJointPositionAction(self, env)
