
import math
from copy import deepcopy
from dataclasses import dataclass, fields

import mujoco
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.terminations import root_height_below_minimum
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from .model import XML, walk_actuator

# Straight-leg stand (upstream HOME_FRAME), radians.
HOME = {
    k: math.radians(v)
    for k, v in {
        "head": 0.0,
        "left_shoulder_roll": 10.0,
        "right_shoulder_roll": -10.0,
        "left_shoulder_pitch": 0.0,
        "right_shoulder_pitch": 0.0,
        "left_elbow": -20.0,
        "right_elbow": -20.0,
        "left_hip_roll": 5.0,
        "right_hip_roll": -5.0,
        "left_hip_pitch": -10.0,
        "right_hip_pitch": -10.0,
        "left_hip_yaw": 0.0,
        "right_hip_yaw": 0.0,
        "left_knee": 0.0,
        "right_knee": 0.0,
        "left_ankle_roll": -5.0,
        "right_ankle_roll": 5.0,
        "left_ankle_pitch": 0.0,
        "right_ankle_pitch": 0.0,
    }.items()
}
INIT_HEIGHT = 0.168
FOOT_SITES = ("left_foot", "right_foot")
WALKING_THRESHOLD = 0.01
ACTIONS = r".*(?<!head)$"  # every joint except the head


def robot():
    return EntityCfg(
        spec_fn=lambda: mujoco.MjSpec.from_file(str(XML)),
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, INIT_HEIGHT), joint_pos=HOME, joint_vel={r".*": 0.0}),
        # Verbatim upstream patterns. The foot geoms are named *_foot_collision_1..6, so the `$`
        # patterns match nothing: feet get condim 1 / priority 0 like every other geom, and MuJoCo
        # then uses max(foot, terrain=1.0) friction, i.e. foot_friction DR only spans 1.0-1.2.
        # "Fixing" the regex (priority 1) gives 0.3-1.2 friction; official_v1/s7 then got stuck tapping.
        collisions=(
            CollisionCfg(
                geom_names_expr=(r".*_collision",),
                condim={r"^(left|right)_foot_collision$": 3, r".*_collision": 1},
                priority={r"^(left|right)_foot_collision$": 1},
                friction={r"^(left|right)_foot_collision$": (1.0,)},
            ),
        ),
        articulation=EntityArticulationInfoCfg(actuators=(walk_actuator(),), soft_joint_pos_limit_factor=0.9),
    )


# ---- upstream task terms --------------------------------------------------------


class upright:
    """exp(-[(g_x - sin(pitch))^2 + g_y^2] / std^2): upright around a forward pitch target."""

    def __init__(self, cfg, env):
        pass

    def __call__(self, env, std, pitch=0.0, asset_cfg=SceneEntityCfg("robot")):
        asset = env.scene[asset_cfg.name]
        quat = (
            asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
            if asset_cfg.body_ids
            else asset.data.root_link_quat_w
        )
        g = quat_apply_inverse(quat, asset.data.gravity_vec_w)
        g = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.exp(-((g[:, 0] - math.sin(pitch)).square() + g[:, 1].square()) / std**2)

    def reset(self, env_ids):
        pass


def feet_distance_penalty(env, min_dist, asset_cfg=SceneEntityCfg("robot")):
    """clamp(min_dist - horizontal foot-site distance, 0): do not step on your own feet."""
    xy = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids, :2]
    return (min_dist - torch.norm(xy[:, 0] - xy[:, 1], dim=-1)).clamp(min=0.0)


def no_stepping_penalty(env, sensor_name, command_name="twist", command_threshold=0.01):
    """Airborne feet while the command is (near) zero: no marching in place."""
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=-1) + cmd[:, 2].abs()) < command_threshold
    found = env.scene.sensors[sensor_name].data.found
    if found.dim() == 3:
        found = found.any(dim=-1)
    return (~found.bool()).float().sum(-1) * standing.float()


class VelocityCommandWithRotation(UniformVelocityCommand):
    """A `rel_rotation_envs` fraction gets zero linear and |w| >= rotation_min_ang_vel commands."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.is_rotation_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.is_rotation_env[env_ids] = torch.rand(len(env_ids), device=self.device) <= self.cfg.rel_rotation_envs
        ids = env_ids[self.is_rotation_env[env_ids]]
        if len(ids) == 0:
            return
        self.vel_command_b[ids, :2] = 0.0
        ang = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.rotation_env_ang_vel_range)
        small = ang.abs() < self.cfg.rotation_min_ang_vel
        sign = torch.where(torch.rand(len(ids), device=self.device) > 0.5, 1.0, -1.0)
        self.vel_command_b[ids, 2] = torch.where(small, sign * self.cfg.rotation_min_ang_vel, ang)


@dataclass(kw_only=True)
class VelocityCommandWithRotationCfg(UniformVelocityCommandCfg):
    rel_rotation_envs: float = 0.0
    rotation_min_ang_vel: float = 0.3
    rotation_env_ang_vel_range: tuple[float, float] = (-1.0, 1.0)

    def build(self, env):
        return VelocityCommandWithRotation(self, env)


def harder_stage(env):
    """Upstream stage at 3000 iterations: faster commands, penalize stepping while standing."""
    cmd = env.command_manager.get_term_cfg("twist")
    cmd.ranges.lin_vel_x, cmd.ranges.ang_vel_z = (-0.7, 0.7), (-1.5, 1.5)
    cmd.rotation_env_ang_vel_range = (-3.0, 3.0)
    cmd.rel_standing_envs = cmd.rel_rotation_envs = 0.1
    env.reward_manager.get_term_cfg("air_time").weight = 3.0
    env.reward_manager.get_term_cfg("no_stepping").weight = -1.0


class step_curriculum:
    """Apply each stage once when env.common_step_counter reaches its step."""

    def __init__(self, cfg, env):
        self.current = 0

    def __call__(self, env, env_ids, stages):
        if self.current < len(stages) and env.common_step_counter >= stages[self.current]["step"]:
            stages[self.current]["apply"](env)
            self.current += 1
        return {"stage": torch.tensor(self.current)}


# ---- environment ----------------------------------------------------------------


def environment(num_envs=4096, play=False, randomize=True):
    cfg = make_velocity_env_cfg()
    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_BODY,
        entity_name="robot",
        body_name="trunk",
        distance=3.0,
        elevation=-15.0,
        azimuth=90.0,
    )
    cfg.sim = SimulationCfg(mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=100))
    cfg.scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane", terrain_generator=None, max_init_terrain_level=0),
        num_envs=num_envs,
        extent=2.0,
        entities={"robot": robot()},
    )

    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="subtree", pattern=r"^(foot|foot_2)$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    cfg.scene.sensors = (
        feet,
        TerrainHeightSensorCfg(
            name="foot_height_scan",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES),
            pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
            ray_alignment="yaw",
            max_distance=1.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
            debug_vis=False,
        ),
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    )

    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale, action.actuator_names = 1.0, (ACTIONS,)

    # Observations: no base linear velocity / height scan for the actor; IMU noise and lag.
    obs = cfg.observations
    del obs["actor"].terms["base_lin_vel"], obs["actor"].terms["height_scan"], obs["critic"].terms["height_scan"]
    joints = SceneEntityCfg("robot", joint_names=(ACTIONS,))
    obs["actor"].terms["joint_pos"] = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": joints},
        noise=Unoise(n_min=-0.001, n_max=0.001),
        delay_min_lag=0,
        delay_max_lag=0,
    )
    obs["actor"].terms["joint_vel"] = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": joints},
        noise=Unoise(n_min=-0.25, n_max=0.25),
        delay_min_lag=0,
        delay_max_lag=1,
    )
    for name, noise in (("projected_gravity", 0.01), ("base_ang_vel", 0.03)):
        term = obs["actor"].terms[name] = deepcopy(obs["actor"].terms[name])
        term.noise = Unoise(n_min=-noise, n_max=noise)
        term.delay_min_lag, term.delay_max_lag, term.delay_update_period = 0, 3, 64

    # Rewards: mjlab velocity defaults, tuned as upstream.
    r = cfg.rewards
    r["track_linear_velocity"].params["std"], r["track_linear_velocity"].weight = math.sqrt(0.1), 2.0
    r["track_angular_velocity"].params["std"], r["track_angular_velocity"].weight = math.sqrt(0.5), 2.0
    walking = {
        r".*head.*": 0.3,
        r".*shoulder_pitch.*": 0.4,
        r".*shoulder_roll.*": 0.2,
        r".*elbow.*": 0.2,
        r".*hip_roll.*": 0.2,
        r".*hip_pitch.*": 0.4,
        r".*hip_yaw.*": 0.2,
        r".*knee.*": 0.4,
        r".*ankle_pitch.*": 0.3,
        r".*ankle_roll.*": 0.2,
    }
    standing = {
        r".*head.*": 0.3,
        r".*shoulder_pitch.*": 0.1,
        r".*shoulder_roll.*": 0.1,
        r".*elbow.*": 0.1,
        r".*hip_roll.*": 0.1,
        r".*hip_pitch.*": 0.15,
        r".*hip_yaw.*": 0.1,
        r".*knee.*": 0.15,
        r".*ankle_pitch.*": 0.1,
        r".*ankle_roll.*": 0.1,
    }
    r["pose"].params.update(
        std_standing=standing, std_walking=walking, std_running=walking, walking_threshold=WALKING_THRESHOLD
    )
    r["pose"].weight = 1.0
    r["upright"].func = upright
    r["upright"].params["asset_cfg"].body_names = ("trunk",)
    r["upright"].params.update(pitch=math.radians(10.0), std=math.sqrt(0.1))  # lean 10 deg forward
    r["upright"].weight = 1.0
    r["body_ang_vel"].params["asset_cfg"].body_names = ("trunk",)
    r["body_ang_vel"].weight = -0.05
    r["angular_momentum"].weight = -0.02  # whole-body angular momentum -> natural arm swing
    for name in ("foot_clearance", "foot_slip"):
        r[name].params["asset_cfg"].site_names = FOOT_SITES
    for name in ("foot_clearance", "foot_swing_height"):
        r[name].params.update(command_threshold=WALKING_THRESHOLD, target_height=0.02)
    r["air_time"].params.update(command_threshold=WALKING_THRESHOLD, threshold_min=0.125, threshold_max=0.3)
    r["air_time"].weight = 3.0
    r["no_stepping"] = RewardTermCfg(
        func=no_stepping_penalty, weight=0.0, params={"sensor_name": feet.name, "command_threshold": WALKING_THRESHOLD}
    )
    del r["soft_landing"]
    r["foot_slip"].params["command_threshold"], r["foot_slip"].weight = WALKING_THRESHOLD, -1.0
    r["action_rate_l2"].weight = -0.1
    r["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"}
    )
    r["feet_distance"] = RewardTermCfg(
        func=feet_distance_penalty,
        weight=-1000.0,  # sites are 72 mm apart standing
        params={"min_dist": 0.08, "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
    )

    # Commands: all directions, 10% standing, 10% turning in place.
    base = cfg.commands["twist"]
    cmd = cfg.commands["twist"] = VelocityCommandWithRotationCfg(
        **{f.name: getattr(base, f.name) for f in fields(base)},
        rel_rotation_envs=0.1,
        rotation_min_ang_vel=0.5,
        rotation_env_ang_vel_range=(-1.5, 1.5),
    )
    cmd.rel_standing_envs, cmd.rel_heading_envs = 0.1, 0.0
    cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (-0.5, 0.5), (-0.3, 0.3), (-0.75, 0.75)
    cmd.viz.z_offset = 0.5

    # Events / domain randomization.
    e = cfg.events
    e["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
    e["push_robot"].params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
    e["foot_friction"].params["asset_cfg"].geom_names = (r".*left_foot_collision.*", r".*right_foot_collision.*")
    e["base_com"].params["ranges"] = {0: (-0.005, 0.005), 1: (-0.005, 0.005), 2: (-0.005, 0.005)}
    e["base_com"].params["asset_cfg"].body_names = ("trunk",)
    for name, func in (
        ("dof_armature_randomization", dr.joint_armature),
        ("dof_friction_randomization", dr.joint_friction),
    ):
        e[name] = EventTermCfg(
            mode="startup",
            func=func,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": (0.9, 1.1),
            },
        )
    if not randomize:
        for name in (
            "push_robot",
            "foot_friction",
            "encoder_bias",
            "base_com",
            "dof_armature_randomization",
            "dof_friction_randomization",
        ):
            e.pop(name, None)

    cfg.curriculum = {
        "staged_curriculum": CurriculumTermCfg(
            func=step_curriculum, params={"stages": [{"step": 3000 * 24, "apply": harder_stage}]}
        )
    }
    cfg.terminations["fell_over"] = TerminationTermCfg(func=root_height_below_minimum, params={"minimum_height": 0.064})

    if play:
        cfg.curriculum = {}
        cmd.rel_standing_envs = cmd.rel_rotation_envs = 0.0
        e["push_robot"].params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
        obs["actor"].enable_corruption = False
    return cfg


def algorithm():
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="mozi_official_velocity",
        logger="tensorboard",
        upload_model=False,
        save_interval=500,
        num_steps_per_env=24,
        max_iterations=15_000,
    )
