"""Native BAM adapter: friction constraint IDs are DOF IDs, not joint IDs.

Keep BAM's firmware/voltage/current/torque API; correct only the external-load
input to its friction API. Floating bases make joint and DOF indices differ.
"""
import mujoco
import numpy as np
from bam.mujoco import MujocoController
from . import bam_hd1910m  # noqa: F401  registers the hd1910M actuator key


class NativeBamController(MujocoController):
    def sync_slew_to_position(self):
        """Reset Feetech's slew state after the final episode pose is set."""
        self.model.actuator.q_target_smooth = self.mujoco_data.qpos[self.qpos_indexes].copy()
        self.last_ts = self.mujoco_data.time
        self._prev_motor_torque[:] = 0.0

    def update(self):
        super().update()
        data = self.mujoco_data
        selector = ((data.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
                    & (np.asarray(self.dof_indexes)[:, None] == data.efc_id[None, :]))
        own_friction = (selector * data.efc_force[None, :]).sum(axis=1)
        external = (-data.qfrc_bias[self.dof_indexes]
                    + data.qfrc_constraint[self.dof_indexes] - own_friction)
        loss, damping = self.model.compute_frictions(
            data.qfrc_actuator[self.dof_indexes], external, data.qvel[self.dof_indexes])
        self.mujoco_model.dof_frictionloss[self.dof_indexes] = loss
        self.mujoco_model.dof_damping[self.dof_indexes] = damping
