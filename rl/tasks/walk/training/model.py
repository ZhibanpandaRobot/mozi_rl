"""Walk training geometry and policy-order bindings."""

from dataclasses import dataclass, fields

import mujoco

from rl.core.actuator import Sts3215Bam, Sts3215BamCfg, sts3215_config
from rl.core.ordered_action import OrderedJointPositionActionCfg

from .. import robot

XML = robot.ROOT / "model/mjcf/robot_walk.xml"
JOINTS = robot.ACTION_NAMES
PERM = tuple(range(9, 18)) + tuple(range(9))
SIGNS = (1, -1, -1, -1, -1, 1, 1, 1, -1) * 2
HOME = dict(zip(robot.MODEL_NAMES, robot.HOME.tolist(), strict=True))
POLICY_DT = 0.02
PERIOD = 0.8


class OrderedBam(Sts3215Bam):
    def edit_spec(self, spec, target_names):
        super().edit_spec(spec, target_names)
        by_name = {act.target: act for act in self._mjs_actuators}
        self._mjs_actuators[:] = [by_name[name] for name in target_names]


@dataclass(kw_only=True)
class OrderedBamCfg(Sts3215BamCfg):
    def build(self, entity, target_ids, target_names):
        return OrderedBam(self, entity, target_ids, target_names)


def servo_actuator(env):
    actuators = [act for act in env.scene["robot"].actuators if isinstance(act, OrderedBam)]
    if len(actuators) != 1:
        raise ValueError("walk requires exactly one STS3215 actuator group")
    return actuators[0]


def walk_actuator():
    base = sts3215_config(target_names_expr=(r".*",), delay_min_lag=3, delay_max_lag=6)
    return OrderedBamCfg(**{f.name: getattr(base, f.name) for f in fields(base) if f.init})


def home_height():
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    for name, position in HOME.items():
        data.joint(name).qpos[0] = position
    mujoco.mj_forward(model, data)
    return float(data.qpos[2] + 0.001 - min(data.site(n).xpos[2] for n in ("left_foot", "right_foot")))


def apply_policy_order(cfg):
    ent = cfg.scene.entities["robot"]
    ent.init_state.joint_pos = HOME.copy()
    ent.init_state.pos = (0.0, 0.0, home_height())
    act = cfg.actions["joint_pos"]
    act.actuator_names = JOINTS
    act.preserve_order = True
    cfg.actions["joint_pos"] = OrderedJointPositionActionCfg(
        **{f.name: getattr(act, f.name) for f in fields(act) if f.init}
    )
    for group in cfg.observations.values():
        for term in group.terms.values():
            asset = (term.params or {}).get("asset_cfg")
            if getattr(asset, "joint_names", None) == (r".*(?<!head)$",):
                asset.joint_names = JOINTS
                asset.preserve_order = True
    return cfg
