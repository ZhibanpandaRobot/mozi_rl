"""MOZI V1.0 + BAM STS3215 environment assembler for SuperMimic.

Assembles `ManagerBasedRlEnvCfg` by composing modular components:
- Asset contract     : `configs/asset_cfg.py` + `robot.py`
- Actuator & latency : `configs/actuator_cfg.py` + `actuator.py`
- Domain randomizers : `configs/randomization_cfg.py` + `randomization.py`
- Rewards            : `configs/reward_cfg.py` + `rewards.py`
- Training recipes   : `configs/train_cfg.py`

Re-exports `MoziSts3215Bam`, `MoziSts3215BamCfg`, and the DR callbacks for
backward compatibility with existing scripts and tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
import torch

from .. import robot
from ..actuator import MoziSts3215Bam, MoziSts3215BamCfg, build_bam_actuator_cfg
from ..command import OrderedJointPositionActionCfg, SuperMimicMotionCommandCfg
from ..configs.randomization_cfg import PROPRIO_NOISE_HALF_WIDTHS
from ..configs.train_cfg import DEFAULT_RECIPE, SuperMimicRecipe, get_recipe
from ..randomization import (
    build_dr_events,
    randomize_bam_kp_scale,
    randomize_foot_friction_bimodal,
    randomize_knee_ankle_slop,
)
from ..representations import (
    apply_loop_transform_to_aux,
    assemble_anchor_window,
    motion_anchor_window,
    motion_goal_window,
)
from ..rewards import apply_env_rewards

__all__ = [
    "MoziSts3215Bam",
    "MoziSts3215BamCfg",
    "gencoord_env_cfg",
    "joint_pos",
    "joint_vel",
    "motion_anchor_ori_b",
    "motion_anchor_pos_b",
    "motion_command_window",
    "randomize_bam_kp_scale",
    "randomize_foot_friction_bimodal",
    "randomize_knee_ankle_slop",
    "root_ang_vel",
    "root_lin_vel",
    "root_ori",
    "root_pos",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_POLICY_JOINTS_CFG = SceneEntityCfg(
    "robot", joint_names=robot.JOINTS, preserve_order=True
)


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
    def fn(
        env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        val = getattr(asset.data, attr_name)
        return val - env.scene.env_origins if subtract_origins else val

    return fn


root_pos = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
root_ori = _make_asset_obs_fn("root_link_quat_w")
root_lin_vel = _make_asset_obs_fn("root_link_lin_vel_w")
root_ang_vel = _make_asset_obs_fn("root_link_ang_vel_w")
joint_pos = _make_asset_obs_fn("joint_pos")
joint_vel = _make_asset_obs_fn("joint_vel")


def motion_command_window(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Future motion joint targets in 19-DoF Policy A-order (`head` + body)."""
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    return motion_goal_window(
        command.motion, command.time_steps, joint_indices=robot.POLICY_IN_TREE_IDX
    )


def _motion_anchor_rel(
    env: ManagerBasedRlEnv, command_name: str, *, yaw_align: str = "none"
) -> tuple[torch.Tensor, torch.Tensor]:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    target_pos, target_quat = motion_anchor_window(command.motion, command.time_steps)
    robot_pos = command.robot_anchor_pos_w - env.scene.env_origins
    robot_quat = command.robot_anchor_quat_w
    if getattr(command.motion, "cyclic", False) and hasattr(command, "loop_pos_offset"):
        aux0 = apply_loop_transform_to_aux(
            torch.cat([robot_pos, robot_quat], dim=-1),
            command.loop_pos_offset,
            command.loop_yaw_offset,
            inverse=True,
        )
        robot_pos, robot_quat = aux0[:, :3], aux0[:, 3:7]
    return assemble_anchor_window(
        robot_pos, robot_quat, target_pos, target_quat, yaw_align=yaw_align
    )


def motion_anchor_pos_b(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    return _motion_anchor_rel(env, command_name, yaw_align="none")[0]


def motion_anchor_ori_b(
    env: ManagerBasedRlEnv, command_name: str = "motion", yaw_align: str = "none"
) -> torch.Tensor:
    return _motion_anchor_rel(env, command_name, yaw_align=yaw_align)[1]


def joint_vel_encoder_fd(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _POLICY_JOINTS_CFG
) -> torch.Tensor:
    """20 ms encoder finite-difference velocity `(q[t] - q[t-1]) / step_dt` (idempotent per step).

    Matches the UNO Q 100 Hz position-derived 20 ms finite-difference velocity (`source="encoder_fd"`),
    eliminating Feetech 0x3A internal filter lag and scale attenuation.
    """
    q_cur = mdp.joint_pos_rel(env, biased=True, asset_cfg=asset_cfg)
    v_cur = mdp.joint_vel_rel(env, asset_cfg=asset_cfg)
    step_dt = float(env.step_dt)
    ep_zero = env.episode_length_buf == 0
    step_id = int(getattr(env, "common_step_counter", -1))

    state = getattr(env, "_supermimic_jvel_fd_state", None)
    if state is None or state["prev_q"].shape != q_cur.shape or state["prev_q"].device != q_cur.device:
        prev_q = (q_cur - v_cur * step_dt).clone()
        cached_v = v_cur.clone()
        env._supermimic_jvel_fd_state = {  # type: ignore[attr-defined]
            "step_id": step_id,
            "prev_q": prev_q,
            "cached_v": cached_v,
        }
        return cached_v

    if step_id != state["step_id"]:
        v_fd = (q_cur - state["prev_q"]) / step_dt
        v_out = torch.where(ep_zero.unsqueeze(-1), v_cur, v_fd)
        state["prev_q"] = torch.where(
            ep_zero.unsqueeze(-1), q_cur - v_cur * step_dt, q_cur
        ).clone()
        state["cached_v"] = v_out
        state["step_id"] = step_id
        return v_out

    if ep_zero.any():
        state["prev_q"] = torch.where(
            ep_zero.unsqueeze(-1), q_cur - v_cur * step_dt, state["prev_q"]
        )
        state["cached_v"] = torch.where(ep_zero.unsqueeze(-1), v_cur, state["cached_v"])
    return state["cached_v"]


def _add_term(
    terms: dict[str, ObservationTermCfg],
    name: str,
    func,
    noise_half_widths: dict[str, float],
    **params,
) -> None:
    half = noise_half_widths[name]
    kwargs: dict = {"func": func}
    if params:
        kwargs["params"] = params
    if half > 0:
        kwargs["noise"] = Unoise(n_min=-half, n_max=half)
    terms[name] = ObservationTermCfg(**kwargs)


def _sensor_actor_group(
    noise_half_widths: dict[str, float] = PROPRIO_NOISE_HALF_WIDTHS,
    *,
    joint_vel_source: str = "servo",
) -> ObservationGroupCfg:
    """Sensor-only proprio in exact 19-DoF Policy A-order (63 dims total).

    Layout: ``[projected_gravity(3), base_ang_vel(3), joint_pos_rel_A(19),
    joint_vel_A(19), actions_A(19)]``.
    """
    terms: dict[str, ObservationTermCfg] = {}
    _add_term(terms, "projected_gravity", mdp.projected_gravity, noise_half_widths)
    # Use trunk body-frame angular velocity so real env matches GenCoord WorldModelEnv `w_b`
    # (`imu` site in robot_moziv1.0.xml is rotated by quat=(0.5,-0.5,-0.5,0.5) relative to trunk).
    _add_term(terms, "base_ang_vel", mdp.base_ang_vel, noise_half_widths)
    _add_term(
        terms,
        "joint_pos",
        mdp.joint_pos_rel,
        noise_half_widths,
        biased=True,
        asset_cfg=_POLICY_JOINTS_CFG,
    )
    jvel_fn = joint_vel_encoder_fd if joint_vel_source == "encoder_fd" else mdp.joint_vel_rel
    _add_term(
        terms,
        "joint_vel",
        jvel_fn,
        noise_half_widths,
        asset_cfg=_POLICY_JOINTS_CFG,
    )
    _add_term(terms, "actions", mdp.last_action, noise_half_widths)
    return ObservationGroupCfg(
        terms=terms, concatenate_terms=True, enable_corruption=False
    )


def _goal_obs_group(*, yaw_align: str = "none") -> ObservationGroupCfg:
    """Goal group: ``[command_A(380), rel_pos_b(30), rel_ori_b(60)] = 470 dims``."""
    return ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(func=motion_command_window),
            "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
            "motion_anchor_ori_b": ObservationTermCfg(
                func=motion_anchor_ori_b,
                params={"yaw_align": yaw_align},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def gencoord_env_cfg(
    motion_file: str | Path,
    *,
    num_envs: int = 1024,
    recipe: str | SuperMimicRecipe = DEFAULT_RECIPE,
    randomize: bool = True,
    play: bool = False,
    cyclic: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build MOZI V1.0 generalized-coordinate SuperMimic environment config."""
    rec = get_recipe(recipe) if isinstance(recipe, str) else recipe
    physics_dr = rec.randomization.physics
    reset_dr = rec.randomization.reset

    cfg = make_tracking_env_cfg()

    # Flat terrain sized for MOZI V1.0.
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.extent = 1.0

    # BAM STS3215 actuator (per-joint nominal Kp split + battery/sag/delay DR).
    has_kp_dr = (
        randomize
        and not play
        and (
            physics_dr.kp_scale_legs_range is not None
            or physics_dr.kp_scale_others_range is not None
        )
    )
    bam = build_bam_actuator_cfg(
        rec.actuator,
        has_kp_dr=has_kp_dr,
        randomize=randomize,
        play=play,
        target_names=robot.TREE_JOINTS,
    )

    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=robot.robot_spec,
            init_state=EntityCfg.InitialStateCfg(
                pos=(0.0, 0.0, robot.home_height()),
                joint_pos=robot.HOME,
                joint_vel={".*": 0.0},
            ),
            collisions=(),
            articulation=EntityArticulationInfoCfg(
                actuators=(bam,),
                soft_joint_pos_limit_factor=robot.SOFT_JOINT_POS_LIMIT_FACTOR,
            ),
        )
    }
    cfg.scene.sensors = ()

    # Policy A-order 19-DoF joint position actions (`head` + body, zero offset for all-zero HOME).
    cfg.actions = {
        "joint_pos": OrderedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=robot.JOINTS,
            preserve_order=True,
            scale=dict(robot.ACTION_SCALE),
            offset=0.0,
            use_default_offset=False,
            clip=robot.policy_hard_limits(),
        )
    }

    # Multi-clip motion command with ReturnSampler external reset mode + optional cold-start fraction.
    cfg.commands = {
        "motion": SuperMimicMotionCommandCfg(
            entity_name="robot",
            motion_file=str(motion_file),
            anchor_body_name=robot.ROOT_BODY,
            body_names=robot.TRACKED_BODIES,
            resampling_time_range=(1.0e9, 1.0e9),
            sampling_mode="start" if play else "external",
            hold_final_frame=play and not cyclic,
            cyclic=cyclic,
            cold_start_prob=0.0 if play else reset_dr.cold_start_prob,
            pose_range={} if play else reset_dr.pose_range_dict(),
            velocity_range={} if play else reset_dr.velocity_range_dict(),
            joint_position_range=(0.0, 0.0) if play else reset_dr.joint_position_range,
        )
    }

    # Observations: actor (63, A-order), full_state (51, C-order), goal (470, A-order content).
    cfg.observations = {
        "actor": _sensor_actor_group(joint_vel_source=rec.algo.joint_vel_source),
        "full_state": ObservationGroupCfg(
            terms={
                "root_pos": ObservationTermCfg(func=root_pos),
                "root_ori": ObservationTermCfg(func=root_ori),
                "joint_pos": ObservationTermCfg(func=joint_pos),
                "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
                "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
                "joint_vel": ObservationTermCfg(func=joint_vel),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "goal": _goal_obs_group(yaw_align=rec.algo.anchor_ori_yaw_align),
    }

    # Align real-env rewards 1-to-1 with differentiable WM tracking_reward.
    apply_env_rewards(cfg, rec.reward)

    # Terminations matching WorldModelEnv soft termination thresholds.
    cfg.terminations.pop("ee_body_pos", None)
    cfg.terminations["anchor_pos"].params["threshold"] = rec.algo.anchor_pos_threshold
    cfg.terminations["anchor_ori"].params["threshold"] = rec.algo.anchor_ori_threshold

    # Domain randomization events matching SimContext.
    cfg.events = build_dr_events(
        physics_dr,
        randomize=randomize,
        play=play,
        root_body=robot.ROOT_BODY,
        tree_joints=robot.TREE_JOINTS,
    )

    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.episode_length_s = 10.0
    cfg.sim.mujoco.timestep = robot.DT
    cfg.decimation = robot.DECIMATION
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 10
    cfg.sim.nconmax = 192
    cfg.sim.njmax = 512
    cfg.viewer.body_name = robot.ROOT_BODY
    cfg.viewer.distance = 0.8
    cfg.viewer.elevation = -15.0
    return cfg
