"""PyRoki spacetime optimizer merged with OmniRetarget Interaction Mesh for MOZI V1.0."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import jaxlie
import jaxls
import numpy as np
import pyroki as pk
from scipy.spatial.transform import Rotation, Slerp
import yourdfpy

from .interaction_mesh import RetargetTargets, _build_apa_single_stance_weights
from .robot_model import (
    ROBOT_LANDMARK_LINKS,
    SOLE_X_MAX,
    SOLE_X_MIN,
    SOLE_Y_HALF,
    SOLE_Z,
    VIRTUAL_LANDMARKS,
    MoziV1Model,
)


@dataclass(frozen=True)
class SolverWeights:
    interaction_mesh: float = 43.0
    landmark_pos: float = 1.15
    torso_ori: float = 15.0
    trunk_pitch_min_sin: float = -0.1908   # -11.0 deg heel-safe backward pitch ceiling (counterbalances +15mm real chest CoM)
    trunk_pitch_max_sin: float = 0.1392    # +8.0 deg forward pitch ceiling (prevents toe-tipping under +15mm real chest CoM)
    trunk_roll_max_sin: float = 0.0750     # +-4.3 deg lateral roll ceiling (prevents outer-sole-edge tipping)
    trunk_tilt_barrier: float = 210.0
    arm_dir: float = 4.0
    leg_dir: float = 2.0
    head_yaw: float = 2.8
    stance_foot_xy: float = 680.0
    stance_foot_z: float = 740.0
    stance_foot_ori_rp: float = 48.0
    stance_foot_ori_yaw: float = 200.0
    floor_corner_barrier: float = 950.0
    sole_center_floor_barrier: float = 1600.0
    foot_skating: float = 2400.0
    foot_skating_cap: float = 65.0
    foot_skating_vel_tol: float = 0.008
    foot_yaw_scrub: float = 520.0
    foot_yaw_cap: float = 22.0
    foot_yaw_vel_tol: float = 0.28
    obb_self_collision: float = 450.0
    self_collision: float = 100.0
    self_collision_margin: float = 0.004
    # Sole-centered CoM boxes accounting for real MOZI V1.0 +15mm forward battery/UNO-Q CoM shift:
    # sole_xy sits at +21.7mm ahead of ankle; -3.5mm bias places CAD CoM at +18.2mm (heel-safe under -22mm DR) -> real CoM at +33.2mm.
    double_box_x: float = 0.016
    double_box_y: float = 0.012
    single_box_x: float = 0.010
    single_box_y: float = 0.0035
    sole_ankle_bias_x: float = -0.0035
    single_outward_bias_y: float = -0.0065
    com_balance: float = 270.0
    com_single_stance: float = 620.0
    com_deadzone_m: float = 0.007
    zmp_double: float = 125.0
    zmp_single: float = 180.0
    cp_single: float = 65.0
    ballistic_flight: float = 2.60
    static_torque_barrier: float = 65.0
    static_torque_ratio: float = 0.60
    single_knee_max_rad: float = 0.56
    double_knee_max_rad: float = 1.52
    stance_knee_min_rad: float = 0.08
    single_knee_barrier: float = 155.0
    dyn_torque_barrier: float = 7.5
    dyn_torque_ratio: float = 0.78
    joint_vel_smooth: float = 3.2
    joint_acc_smooth: float = 17.0
    joint_jerk_smooth: float = 42.0
    head_smooth_mult: float = 3.2
    root_pos_vel_smooth: float = 20.0
    root_rot_vel_smooth: float = 6.5
    root_pos_acc_smooth: float = 65.0
    root_rot_acc_smooth: float = 16.0
    root_pos_jerk_smooth: float = 60.0
    root_rot_jerk_smooth: float = 15.0
    joint_vel_limit: float = 45.0
    max_joint_vel_rad_s: float = 3.6
    joint_acc_limit: float = 0.42
    max_leg_acc_rad_s2: float = 34.5
    max_arm_acc_rad_s2: float = 34.5
    root_lin_acc_limit: float = 0.55
    max_root_lin_acc_m_s2: float = 3.60
    root_ang_vel_limit: float = 78.0
    max_root_ang_vel_rad_s: float = 2.58
    max_single_stance_s: float = 3.50
    endpoint_settle: float = 14.0
    posture_rest: float = 0.14
    joint_limit: float = 250.0
    soft_joint_limit: float = 460.0
    max_iterations: int = 190


@dataclass
class SolveResult:
    root_pos: np.ndarray
    root_quat_wxyz: np.ndarray
    joint_pos: np.ndarray
    solve_time_s: float
    iterations: int


_TRUNK_BOX_CENTER = jnp.array([0.0245, 0.0, -0.0262], dtype=jnp.float32)
_TRUNK_BOX_HALF = jnp.array([0.0390, 0.0605, 0.0740], dtype=jnp.float32)
_HEAD_BOX_CENTER = jnp.array([0.0075, 0.0, 0.0235], dtype=jnp.float32)
_HEAD_BOX_HALF = jnp.array([0.0210, 0.0190, 0.0245], dtype=jnp.float32)
_HIP_ROLL_BOX_CENTER = jnp.array([-0.0145, 0.0, -0.0066], dtype=jnp.float32)
_HIP_ROLL_BOX_HALF = jnp.array([0.0180, 0.0140, 0.0160], dtype=jnp.float32)
_HIP_YAW_BOX_CENTER = jnp.array([0.0055, 0.0, -0.0225], dtype=jnp.float32)
_HIP_YAW_BOX_HALF = jnp.array([0.0215, 0.0151, 0.0260], dtype=jnp.float32)
_FOREARM_SAMPLES = jnp.array(
    [[-0.0145, 0.0, 0.002], [-0.0145, 0.0, -0.018], [-0.0145, 0.0, -0.040], [-0.0145, 0.0, -0.062], [-0.0145, 0.0, -0.082]],
    dtype=jnp.float32,
)
_FOREARM_RADIUS = jnp.float32(0.022)
_FOREARM_HIP_ROLL_RADIUS = jnp.float32(0.0210)
_FOREARM_HIP_YAW_RADIUS = jnp.float32(0.0235)
_FOOT_BOX_CENTER = jnp.array([0.0217, 0.0, -0.0068], dtype=jnp.float32)
_FOOT_BOX_HALF = jnp.array([0.0505, 0.0255, 0.0210], dtype=jnp.float32)
_FOOT_CLEARANCE = jnp.float32(0.023)


def _box_sdf(points: jax.Array, center: jax.Array, half_extents: jax.Array) -> jax.Array:
    d = jnp.abs(points - center[None, :]) - half_extents[None, :]
    return jnp.sqrt(jnp.sum(jnp.maximum(d, 0.0) ** 2, axis=-1) + 1e-10) + jnp.minimum(jnp.max(d, axis=-1), 0.0)


def build_filtered_robot_collision(
    urdf: yourdfpy.URDF,
    pk_robot: pk.Robot,
    robot_model: MoziV1Model,
) -> pk.collision.RobotCollision:
    base_coll = pk.collision.RobotCollision.from_urdf(urdf, ignore_immediate_adjacents=True)
    sdf_home = np.asarray(base_coll.compute_self_collision_distance(pk_robot, jnp.asarray(robot_model.home_q)))
    link_names = list(base_coll.link_names)
    ignore_pairs: set[tuple[str, str]] = {(v, o) for v in VIRTUAL_LANDMARKS for o in link_names if o != v}

    parent_of = {j.child: j.parent for j in urdf.robot.joints}
    for child, parent in parent_of.items():
        if (gp := parent_of.get(parent)) is not None:
            ignore_pairs.add((child, gp))
            if (ggp := parent_of.get(gp)) is not None and ("hip" in child or "shoulder" in child):
                ignore_pairs.add((child, ggp))

    must_keep = {
        tuple(sorted(p))
        for p in (
            ("right_elbow", "left_elbow"),
            ("right_elbow", "right_knee"), ("left_elbow", "left_knee"), ("right_knee", "left_knee"),
            ("right_ankle_pitch", "left_ankle_pitch"), ("foot", "foot_2"), ("foot", "left_knee"), ("foot_2", "right_knee"),
        )
    }
    for pair_idx, (i, j) in enumerate(zip(base_coll.active_idx_i, base_coll.active_idx_j)):
        pair = tuple(sorted((link_names[int(i)], link_names[int(j)])))
        if float(sdf_home[pair_idx]) < 0.004 and pair not in must_keep:
            ignore_pairs.add(pair)

    return pk.collision.RobotCollision.from_urdf(
        urdf,
        user_ignore_pairs=tuple(sorted({tuple(sorted(p)) for p in ignore_pairs})),
        ignore_immediate_adjacents=True,
    )


class MoziPyRokiRetargeter:
    """Reusable XLA-cached PyRoki + Interaction Mesh retargeter for MOZI V1.0."""

    def __init__(self, robot_model: MoziV1Model) -> None:
        self.robot_model = robot_model
        self.urdf = yourdfpy.URDF.load(io.BytesIO(robot_model.aligned_urdf_xml), load_collision_meshes=True)
        self.pk_robot = pk.Robot.from_urdf(self.urdf)
        self.pk_coll = build_filtered_robot_collision(self.urdf, self.pk_robot, robot_model)

        lnames = list(self.pk_robot.links.names)
        self.landmark_link_ids = jnp.array([lnames.index(n) for n in ROBOT_LANDMARK_LINKS], dtype=jnp.int32)
        self.body_link_ids = jnp.array([lnames.index(n) for n in robot_model.body_names], dtype=jnp.int32)
        self.bids = {k: lnames.index(k) for k in ("foot", "foot_2", "right_elbow", "left_elbow", "right_hip_roll", "left_hip_roll", "right_hip_yaw", "left_hip_yaw", "head")}
        self.r_sole_idx = ROBOT_LANDMARK_LINKS.index("right_foot_sole")
        self.l_sole_idx = ROBOT_LANDMARK_LINKS.index("left_foot_sole")

        lm_i = {n: i for i, n in enumerate(ROBOT_LANDMARK_LINKS)}
        self.arm_pairs = jnp.array(
            [[lm_i["right_shoulder_roll"], lm_i["right_elbow"]], [lm_i["right_elbow"], lm_i["right_wrist_tip"]],
             [lm_i["left_shoulder_roll"], lm_i["left_elbow"]], [lm_i["left_elbow"], lm_i["left_wrist_tip"]]],
            dtype=jnp.int32,
        )
        self.leg_pairs = jnp.array(
            [[lm_i["right_hip_roll"], lm_i["right_knee"]], [lm_i["right_knee"], lm_i["right_foot_sole"]],
             [lm_i["left_hip_roll"], lm_i["left_knee"]], [lm_i["left_knee"], lm_i["left_foot_sole"]]],
            dtype=jnp.int32,
        )
        self.arm_lm_indices = jnp.array([lm_i["right_elbow"], lm_i["right_wrist_tip"], lm_i["left_elbow"], lm_i["left_wrist_tip"]], dtype=jnp.int32)
        self.r_arm_jids = jnp.array([robot_model.joint_names.index(k) for k in ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow")], dtype=jnp.int32)
        self.l_arm_jids = jnp.array([robot_model.joint_names.index(k) for k in ("left_shoulder_pitch", "left_shoulder_roll", "left_elbow")], dtype=jnp.int32)
        self.r_knee_jid = int(robot_model.joint_names.index("right_knee"))
        self.l_knee_jid = int(robot_model.joint_names.index("left_knee"))
        self.r_hip_yaw_jid = int(robot_model.joint_names.index("right_hip_yaw"))
        self.l_hip_yaw_jid = int(robot_model.joint_names.index("left_hip_yaw"))
        self.r_hip_roll_jid = int(robot_model.joint_names.index("right_hip_roll"))
        self.l_hip_roll_jid = int(robot_model.joint_names.index("left_hip_roll"))
        self.q_guard_r = jnp.array([-0.32, -0.12, 0.25], dtype=jnp.float32)
        self.q_guard_l = jnp.array([-0.32, 0.12, -0.25], dtype=jnp.float32)
        # Lower wrist_tip landmark chasing (5.0 vs elbow 13.5) so MOZI V1.0's 3-DOF Y-X-X arms (no shoulder_yaw)
        # follow natural upper-arm direction + smooth elbow roll without chicken-wing shoulder_roll flare.
        self.per_landmark_weights = jnp.array([22.0, 14.0, 6.0, 8.0, 16.0, 35.0, 8.0, 16.0, 35.0, 8.0, 13.5, 8.5, 8.0, 13.5, 8.5], dtype=jnp.float32)
        self.r_sh_lm_idx = int(lm_i["right_shoulder_roll"])
        self.r_el_lm_idx = int(lm_i["right_elbow"])
        self.l_sh_lm_idx = int(lm_i["left_shoulder_roll"])
        self.l_el_lm_idx = int(lm_i["left_elbow"])
        # Hip Counter-Balance: keep Z height stiff (1.0) while relaxing pelvis/hip XY (0.32) so the solver
        # naturally shifts hips opposite to kicks or upper-body leans to keep CoM inside the support hull.
        # Whole-Upper-Body XY Compliance: keep Z height stiff (1.0) while relaxing XY (0.30) uniformly across ALL
        # torso/head/shoulder/arm landmarks (arm poses remain stiff via res_arm_dir + Interaction Mesh), so CoM balance
        # translates the upper body horizontally as an upright unit instead of pinning head/shoulders and seesawing trunk pitch.
        lm_ax = np.ones((len(ROBOT_LANDMARK_LINKS), 3), dtype=np.float32)
        for lm_n in (
            "trunk", "chest_anchor", "head_tip",
            "right_hip_roll", "left_hip_roll",
            "right_shoulder_roll", "left_shoulder_roll",
            "right_elbow", "right_wrist_tip",
            "left_elbow", "left_wrist_tip",
        ):
            lm_ax[lm_i[lm_n], :2] = 0.56
        self.lm_axis_scale = jnp.asarray(lm_ax)

        r_leg_jnames = ("right_hip_pitch", "right_hip_roll", "right_knee", "right_ankle_pitch", "right_ankle_roll")
        l_leg_jnames = ("left_hip_pitch", "left_hip_roll", "left_knee", "left_ankle_pitch", "left_ankle_roll")
        jmap = {j.name: j for j in self.urdf.robot.joints}
        self.r_leg_torque_bids = jnp.array([lnames.index(jmap[jn].child) for jn in r_leg_jnames], dtype=jnp.int32)
        self.l_leg_torque_bids = jnp.array([lnames.index(jmap[jn].child) for jn in l_leg_jnames], dtype=jnp.int32)
        self.r_leg_torque_jids = jnp.array([robot_model.joint_names.index(jn) for jn in r_leg_jnames], dtype=jnp.int32)
        self.l_leg_torque_jids = jnp.array([robot_model.joint_names.index(jn) for jn in l_leg_jnames], dtype=jnp.int32)
        self.r_leg_local_axes = jnp.array([jmap[jn].axis for jn in r_leg_jnames], dtype=jnp.float32)
        self.l_leg_local_axes = jnp.array([jmap[jn].axis for jn in l_leg_jnames], dtype=jnp.float32)

        self.sole_corners_local = jnp.array(
            [[SOLE_X_MIN, -SOLE_Y_HALF, SOLE_Z], [SOLE_X_MIN, SOLE_Y_HALF, SOLE_Z], [SOLE_X_MAX, -SOLE_Y_HALF, SOLE_Z], [SOLE_X_MAX, SOLE_Y_HALF, SOLE_Z]],
            dtype=jnp.float32,
        )
        mid_x = 0.5 * (SOLE_X_MIN + SOLE_X_MAX)
        self.sole_coll_pts_local = jnp.array(
            [[SOLE_X_MIN, -SOLE_Y_HALF, SOLE_Z], [SOLE_X_MIN, SOLE_Y_HALF, SOLE_Z],
             [mid_x, -SOLE_Y_HALF, SOLE_Z], [mid_x, SOLE_Y_HALF, SOLE_Z],
             [SOLE_X_MAX, -SOLE_Y_HALF, SOLE_Z], [SOLE_X_MAX, SOLE_Y_HALF, SOLE_Z]],
            dtype=jnp.float32,
        )

        self.body_masses = jnp.asarray(robot_model.body_masses, dtype=jnp.float32)
        self.body_local_coms = jnp.asarray(robot_model.body_local_coms, dtype=jnp.float32)
        self.total_mass = jnp.float32(robot_model.total_mass)

        rest_w = np.ones(len(robot_model.joint_names), dtype=np.float32)
        for jn in ("right_hip_yaw", "left_hip_yaw"):
            rest_w[robot_model.joint_names.index(jn)] = 5.0
        for jn in ("right_hip_roll", "left_hip_roll"):
            rest_w[robot_model.joint_names.index(jn)] = 2.2
        for jn in ("right_shoulder_roll", "left_shoulder_roll"):
            rest_w[robot_model.joint_names.index(jn)] = 3.0
        for jn in ("right_elbow", "left_elbow"):
            rest_w[robot_model.joint_names.index(jn)] = 2.4
        rest_w[robot_model.joint_names.index("head")] = 0.2
        self.per_joint_rest_weights = jnp.asarray(rest_w)

        vel_mult = np.ones(len(robot_model.joint_names), dtype=np.float32)
        smooth_mult = np.ones(len(robot_model.joint_names), dtype=np.float32)
        is_leg = np.zeros(len(robot_model.joint_names), dtype=bool)
        leg_acc_mult = np.ones(len(robot_model.joint_names), dtype=np.float32)
        for j_idx, jn in enumerate(robot_model.joint_names):
            if jn == "head":
                vel_mult[j_idx] = 0.80
            elif "shoulder" in jn or "elbow" in jn:
                # Smooth, expressive martial-arts & dance arm swings (~2.74 rad/s < 2.80 p99 ideal, velvety jerk).
                vel_mult[j_idx] = 0.76
                smooth_mult[j_idx] = 1.48
            elif "ankle" in jn:
                vel_mult[j_idx], smooth_mult[j_idx], leg_acc_mult[j_idx], is_leg[j_idx] = 0.78, 1.30, 0.92, True
            elif "hip_roll" in jn:
                vel_mult[j_idx], smooth_mult[j_idx], leg_acc_mult[j_idx], is_leg[j_idx] = 0.80, 1.35, 0.95, True
            elif "hip" in jn or "knee" in jn:
                vel_mult[j_idx], smooth_mult[j_idx], leg_acc_mult[j_idx], is_leg[j_idx] = 0.83, 1.32, 1.00, True
        self.per_joint_vel_mult = jnp.asarray(vel_mult)
        self.per_joint_smooth_mult = jnp.asarray(smooth_mult)
        self.is_leg_mask = jnp.asarray(is_leg)
        self.leg_acc_mult = jnp.asarray(leg_acc_mult)

        self.q_lo = jnp.asarray(robot_model.joint_limits[:, 0] + 1.5e-3, dtype=jnp.float32)
        self.q_hi = jnp.asarray(robot_model.joint_limits[:, 1] - 1.5e-3, dtype=jnp.float32)
        self.q_soft_lo = jnp.asarray(robot_model.soft_limits[:, 0] + 0.015, dtype=jnp.float32)
        self.q_soft_hi = jnp.asarray(robot_model.soft_limits[:, 1] - 0.015, dtype=jnp.float32)
        self.home_q = jnp.asarray(robot_model.home_q, dtype=jnp.float32)
        self.stand_q = jnp.asarray(robot_model.stand_q, dtype=jnp.float32)
        self._solver_cache: dict[tuple, object] = {}

    def _get_compiled_solver(self, t_len: int, dt: float, w: SolverWeights, has_cycle_seam: bool, verbose: bool):
        key = (t_len, round(dt, 6), w, has_cycle_seam, verbose)
        if key in self._solver_cache:
            return self._solver_cache[key]

        robot, robot_coll, bids = self.pk_robot, self.pk_coll, self.bids
        r_sole_idx, l_sole_idx = self.r_sole_idx, self.l_sole_idx

        @jax.jit
        def _solve_fn(
            tgt_lms: jax.Array,
            tgt_ground: jax.Array,
            L_mats: jax.Array,
            delta_tgts: jax.Array,
            tgt_root_pos: jax.Array,
            tgt_root_quat: jax.Array,
            tgt_rf_quat: jax.Array,
            tgt_lf_quat: jax.Array,
            tgt_head_q: jax.Array,
            contact_f: jax.Array,
            stance_w: jax.Array,
            jump_z_w: jax.Array,
            arm_conf: jax.Array,
            frame_boost: jax.Array,
            init_root_wxyz_xyz: jax.Array,
            init_joints: jax.Array,
            pin_root_pos: jax.Array,
            pin_root_quat: jax.Array,
            pin_joints: jax.Array,
            pin_w: jax.Array,
            end_settle_w: jax.Array,
            cycle_yaw_delta: jax.Array,
        ):
            var_joints = robot.joint_var_cls(jnp.arange(t_len))
            var_roots = jaxls.SE3Var(jnp.arange(t_len))
            initial_vals = jaxls.VarValues.make([var_roots.with_value(jaxlie.SE3(init_root_wxyz_xyz)), var_joints.with_value(init_joints)])

            def _whole_body_com(T_wr: jaxlie.SE3, q: jax.Array) -> tuple[jax.Array, jaxlie.SE3]:
                T_wl = T_wr @ jaxlie.SE3(robot.forward_kinematics(cfg=q))
                coms = jax.vmap(lambda T, p: T.apply(p))(jaxlie.SE3(T_wl.wxyz_xyz[self.body_link_ids]), self.body_local_coms)
                return jnp.sum(coms * self.body_masses[:, None], axis=0) / self.total_mass, T_wl

            def _sole_box_res(
                pt_xy: jax.Array, T_foot: jaxlie.SE3, sole_xy: jax.Array, active: jax.Array, lx: float, ly: float, weight: jax.Array | float, cx: float = 0.0, cy: float = 0.0
            ) -> jax.Array:
                fwd = jax.lax.stop_gradient(T_foot.rotation().as_matrix()[:2, 0])
                x_hat = fwd / jnp.sqrt(jnp.sum(fwd**2) + 1e-8)
                y_hat = jnp.array([-x_hat[1], x_hat[0]], dtype=jnp.float32)
                d = pt_xy - jax.lax.stop_gradient(sole_xy)
                dx, dy = jnp.dot(d, x_hat) - cx, jnp.dot(d, y_hat) - cy
                ex = jnp.maximum(0.0, dx - lx) - jnp.maximum(0.0, -dx - lx)
                ey = jnp.maximum(0.0, dy - ly) - jnp.maximum(0.0, -dy - ly)
                return active * jnp.array([ex, ey], dtype=jnp.float32) * weight

            def _double_hull_res(
                pt_xy: jax.Array, T_rf: jaxlie.SE3, T_lf: jaxlie.SE3, r_sole_xy: jax.Array, l_sole_xy: jax.Array, active: jax.Array, lx: float, ly: float, weight: jax.Array | float, cx: float = 0.0
            ) -> jax.Array:
                r_ref, l_ref = jax.lax.stop_gradient(r_sole_xy), jax.lax.stop_gradient(l_sole_xy)
                fwd_r = jax.lax.stop_gradient(T_rf.rotation().as_matrix()[:2, 0])
                fwd_l = jax.lax.stop_gradient(T_lf.rotation().as_matrix()[:2, 0])
                fwd_mid = 0.5 * (fwd_r + fwd_l)
                x_mid = fwd_mid / jnp.sqrt(jnp.sum(fwd_mid**2) + 1e-8)
                y_mid = jnp.array([-x_mid[1], x_mid[0]], dtype=jnp.float32)
                seg = l_ref - r_ref
                p_loc = jnp.array([jnp.dot(pt_xy - r_ref, x_mid) - cx, jnp.dot(pt_xy - r_ref, y_mid)], dtype=jnp.float32)
                s_loc = jnp.array([jnp.dot(seg, x_mid), jnp.dot(seg, y_mid)], dtype=jnp.float32)
                inv_l2 = jnp.array([1.0 / max(lx * lx, 1e-6), 1.0 / max(ly * ly, 1e-6)], dtype=jnp.float32)
                alpha = jax.lax.stop_gradient(jnp.clip(jnp.sum(p_loc * s_loc * inv_l2) / (jnp.sum(s_loc * s_loc * inv_l2) + 1e-8), 0.0, 1.0))
                fwd_mix = (1.0 - alpha) * fwd_r + alpha * fwd_l
                x_hat = fwd_mix / jnp.sqrt(jnp.sum(fwd_mix**2) + 1e-8)
                y_hat = jnp.array([-x_hat[1], x_hat[0]], dtype=jnp.float32)
                d = pt_xy - (r_ref + alpha * seg)
                dx, dy = jnp.dot(d, x_hat) - cx, jnp.dot(d, y_hat)
                ex = jnp.maximum(0.0, dx - lx) - jnp.maximum(0.0, -dx - lx)
                ey = jnp.maximum(0.0, dy - ly) - jnp.maximum(0.0, -dy - ly)
                return active * jnp.array([ex, ey], dtype=jnp.float32) * weight

            def _sts3215_tau_ceiling(qd_abs: jax.Array) -> jax.Array:
                # Exact STS3215 BAM M6 net shaft ceiling at 7.47 V under bus load.
                tau_m = jnp.maximum(0.05, (0.5644993 * 7.469 - (0.5644993**2) * qd_abs) / 2.9664762)
                return jnp.maximum(0.15, (1.0 - 0.3534653) * tau_m - 0.0119507)

            def _leg_grf_torques(
                T_wl: jaxlie.SE3, p_cop_xy: jax.Array, r_sole_3d: jax.Array, l_sole_3d: jax.Array, f_total: jax.Array, single_r: jax.Array, single_l: jax.Array, is_double: jax.Array
            ) -> jax.Array:
                r_ref3, l_ref3 = jax.lax.stop_gradient(r_sole_3d), jax.lax.stop_gradient(l_sole_3d)
                r_ref, l_ref = r_ref3[:2], l_ref3[:2]
                seg = l_ref - r_ref
                alpha = jax.lax.stop_gradient(jnp.clip(jnp.dot(p_cop_xy - r_ref, seg) / (jnp.sum(seg**2) + 1e-8), 0.0, 1.0))
                anchor_xy = (1.0 - alpha) * r_ref + alpha * l_ref
                cop_shift = jnp.clip(p_cop_xy - anchor_xy, -0.065, 0.065)
                p_cop_r = jnp.array([r_ref[0] + cop_shift[0], r_ref[1] + cop_shift[1], 0.0], dtype=jnp.float32)
                p_cop_l = jnp.array([l_ref[0] + cop_shift[0], l_ref[1] + cop_shift[1], 0.0], dtype=jnp.float32)
                f_r = (single_r + is_double * (1.0 - alpha)) * f_total
                f_l = (single_l + is_double * alpha) * f_total

                def _side_tau(bids_5: jax.Array, axes_5: jax.Array, sole_3d: jax.Array, sole_ref3: jax.Array, p_cop: jax.Array, f_leg: jax.Array) -> jax.Array:
                    T_j = jaxlie.SE3(T_wl.wxyz_xyz[bids_5])
                    # Gauge-invariant grounded joint position: exact p_j value, zero Jacobian wrt stance-foot sliding!
                    p_j = sole_ref3[None, :] + (T_j.translation() - sole_3d[None, :])
                    a_j = jax.vmap(lambda R, ax: jax.lax.stop_gradient(R).apply(ax))(T_j.rotation(), axes_5)
                    return jnp.sum(a_j * jnp.cross(p_cop[None, :] - p_j, jnp.broadcast_to(f_leg, (5, 3))), axis=-1)

                return jnp.concatenate(
                    [
                        _side_tau(self.r_leg_torque_bids, self.r_leg_local_axes, r_sole_3d, r_ref3, p_cop_r, f_r),
                        _side_tau(self.l_leg_torque_bids, self.l_leg_local_axes, l_sole_3d, l_ref3, p_cop_l, f_l),
                    ]
                )

            @jaxls.Cost.factory
            def frame_kinematics_and_mesh_cost(
                vals: jaxls.VarValues,
                v_root: jaxls.SE3Var,
                v_q: jaxls.Var[jax.Array],
                tgt_lm: jax.Array,
                tgt_gnd: jax.Array,
                L_mat: jax.Array,
                delta_tgt: jax.Array,
                r_root_tgt: jaxlie.SO3,
                r_rf_tgt: jaxlie.SO3,
                r_lf_tgt: jaxlie.SO3,
                head_q_tgt: jax.Array,
                c_rl: jax.Array,
                st_w: jax.Array,
                arm_c: jax.Array,
                f_boost: jax.Array,
            ) -> jax.Array:
                T_wr, q = vals[v_root], vals[v_q]
                T_rl = jaxlie.SE3(robot.forward_kinematics(cfg=q))
                T_wl = T_wr @ T_rl
                lm_pos = T_wl.translation()[self.landmark_link_ids]

                w_arm = 0.20 + 0.80 * arm_c
                # Balanced Interaction Mesh coupling on elbow (0.88) & wrist_tip (0.70) for fluid arm swings.
                im_arm_w = w_arm * jnp.array([0.88, 0.70, 0.88, 0.70], dtype=jnp.float32)
                im_scale = jnp.ones(17, dtype=jnp.float32).at[self.arm_lm_indices].set(im_arm_w)
                lm_w = self.per_landmark_weights.at[self.arm_lm_indices].multiply(w_arm)
                res_im = ((L_mat @ jnp.concatenate([lm_pos, tgt_gnd], axis=0) - delta_tgt) * (w.interaction_mesh * im_scale[:, None])).flatten()
                res_lm = ((lm_pos - tgt_lm) * self.lm_axis_scale * lm_w[:, None] * w.landmark_pos).flatten()
                s_tot = jnp.clip(st_w[0] + st_w[1], 0.0, 1.0)
                r_sole, l_sole = lm_pos[r_sole_idx], lm_pos[l_sole_idx]
                sep_feet = jnp.sqrt(jnp.sum((l_sole[:2] - r_sole[:2]) ** 2) + 1e-8)
                both_c = c_rl[0] * c_rl[1]
                wide_dbl_open = both_c * jnp.clip((sep_feet - 0.120) / 0.024, 0.0, 0.85)
                dbl_c = jnp.maximum(both_c * (1.0 - s_tot), wide_dbl_open)
                ori_scale = jnp.array([1.0 - 0.15 * s_tot + 0.55 * dbl_c, 1.0 - 0.10 * s_tot + 0.55 * dbl_c, 1.0 + 0.35 * dbl_c], dtype=jnp.float32) * w.torso_ori
                res_torso_ori = (T_wr.rotation().inverse() @ r_root_tgt).log() * ori_scale
                res_trunk_z = jnp.array([dbl_c * (T_wr.translation()[2] - tgt_lm[0, 2]) * 18.0], dtype=jnp.float32)
                # Stance-aware world gravity envelope in body frame (g_b[0]=sin(pitch), g_b[1]=-sin(roll)):
                # tight +-4.3 deg roll / +8 deg pitch on single leg; opens to +-15.0 deg roll / +16.5 deg pitch in double stance!
                g_body = T_wr.rotation().inverse().apply(jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32))
                eff_pitch_max_sin = w.trunk_pitch_max_sin + 0.145 * dbl_c
                eff_roll_max_sin = w.trunk_roll_max_sin + 0.184 * dbl_c
                res_trunk_tilt = jnp.array(
                    [
                        jnp.maximum(0.0, w.trunk_pitch_min_sin - g_body[0]),
                        jnp.maximum(0.0, g_body[0] - eff_pitch_max_sin),
                        jnp.maximum(0.0, jnp.abs(g_body[1]) - eff_roll_max_sin),
                    ],
                    dtype=jnp.float32,
                ) * (w.trunk_tilt_barrier * f_boost[2])

                def _dir_res(pairs: jax.Array, scale: jax.Array | float) -> jax.Array:
                    v_r = lm_pos[pairs[:, 1]] - lm_pos[pairs[:, 0]]
                    v_t = tgt_lm[pairs[:, 1]] - tgt_lm[pairs[:, 0]]
                    u_r = v_r / jnp.maximum(jnp.linalg.norm(v_r, axis=-1, keepdims=True), 1e-6)
                    u_t = v_t / jnp.maximum(jnp.linalg.norm(v_t, axis=-1, keepdims=True), 1e-6)
                    return ((u_r - u_t) * scale).flatten()

                # Track both upper-arm direction (1.28x) and dynamic forearm/elbow sweep (0.92x) on Y-X-X arms.
                arm_dir_w = w.arm_dir * jnp.array(
                    [1.28 * (0.4 + 0.6 * w_arm[0]), 0.92 * w_arm[1], 1.28 * (0.4 + 0.6 * w_arm[2]), 0.92 * w_arm[3]],
                    dtype=jnp.float32,
                )[:, None]
                res_arm_dir = _dir_res(self.arm_pairs, arm_dir_w)
                res_leg_dir = _dir_res(self.leg_pairs, w.leg_dir)
                res_head = jnp.array([(q[0] - head_q_tgt) * w.head_yaw])
                res_occ_arm = jnp.concatenate(
                    [
                        (q[self.r_arm_jids] - self.q_guard_r) * (2.2 * (1.0 - arm_c[1])),
                        (q[self.l_arm_jids] - self.q_guard_l) * (2.2 * (1.0 - arm_c[3])),
                    ]
                )
                # Suppress chicken-wing shoulder_roll ONLY when idle/hanging; open freely during lateral, elevated, or sagittal arm swings!
                R_wt_inv = T_wr.rotation().inverse()
                v_r_up_b = R_wt_inv.apply(tgt_lm[self.r_el_lm_idx] - tgt_lm[self.r_sh_lm_idx])
                v_l_up_b = R_wt_inv.apply(tgt_lm[self.l_el_lm_idx] - tgt_lm[self.l_sh_lm_idx])
                u_r_up_b = v_r_up_b / jnp.maximum(jnp.linalg.norm(v_r_up_b), 1e-6)
                u_l_up_b = v_l_up_b / jnp.maximum(jnp.linalg.norm(v_l_up_b), 1e-6)
                r_lat_out = jnp.maximum(0.0, -u_r_up_b[1])
                l_lat_out = jnp.maximum(0.0, u_l_up_b[1])
                r_elev_hi = jnp.clip((u_r_up_b[2] + 0.25) / 0.85, 0.0, 1.0)
                l_elev_hi = jnp.clip((u_l_up_b[2] + 0.25) / 0.85, 0.0, 1.0)
                r_sag_sw = jnp.clip((jnp.abs(u_r_up_b[0]) - 0.24) / 0.30, 0.0, 1.0)
                l_sag_sw = jnp.clip((jnp.abs(u_l_up_b[0]) - 0.24) / 0.30, 0.0, 1.0)
                r_sr_cap = 0.13 + 1.35 * jnp.maximum(0.0, r_lat_out - 0.06) + 0.95 * r_elev_hi + 0.35 * r_sag_sw
                l_sr_cap = 0.13 + 1.35 * jnp.maximum(0.0, l_lat_out - 0.06) + 0.95 * l_elev_hi + 0.35 * l_sag_sw
                res_arm_flare = jnp.array(
                    [
                        jnp.maximum(0.0, (-q[self.r_arm_jids[1]]) - r_sr_cap) * 22.0,
                        jnp.maximum(0.0, q[self.l_arm_jids[1]] - l_sr_cap) * 22.0,
                    ],
                    dtype=jnp.float32,
                )

                sw_r_single = (1.0 - c_rl[0]) * c_rl[1]
                sw_l_single = (1.0 - c_rl[1]) * c_rl[0]
                st_pin_boost = 1.0 + 0.55 * jnp.minimum(jnp.maximum(0.0, f_boost[1] - 1.0), 2.5)
                res_rf_xy = c_rl[0] * (r_sole[:2] - tgt_lm[r_sole_idx, :2]) * (w.stance_foot_xy * st_pin_boost) + sw_r_single * (r_sole[:2] - tgt_lm[r_sole_idx, :2]) * 125.0
                res_lf_xy = c_rl[1] * (l_sole[:2] - tgt_lm[l_sole_idx, :2]) * (w.stance_foot_xy * st_pin_boost) + sw_l_single * (l_sole[:2] - tgt_lm[l_sole_idx, :2]) * 125.0
                # Track swing-foot height ONLY during true single-stance steps (never during two-foot ballistic jumps!).
                res_rf_z = jnp.array([c_rl[0] * (r_sole[2] - 0.0003) * (w.stance_foot_z * st_pin_boost) + sw_r_single * (r_sole[2] - tgt_lm[r_sole_idx, 2]) * 175.0])
                res_lf_z = jnp.array([c_rl[1] * (l_sole[2] - 0.0003) * (w.stance_foot_z * st_pin_boost) + sw_l_single * (l_sole[2] - tgt_lm[l_sole_idx, 2]) * 175.0])

                T_rf = jaxlie.SE3(T_wl.wxyz_xyz[bids["foot"]])
                T_lf = jaxlie.SE3(T_wl.wxyz_xyz[bids["foot_2"]])
                ori_w = jnp.array([w.stance_foot_ori_rp, w.stance_foot_ori_rp, w.stance_foot_ori_yaw])
                res_rf_ori = c_rl[0] * (T_rf.rotation().inverse() @ r_rf_tgt).log() * ori_w
                res_lf_ori = c_rl[1] * (T_lf.rotation().inverse() @ r_lf_tgt).log() * ori_w

                res_floor_r = jnp.maximum(0.0, 0.0010 - jax.vmap(T_rf.apply)(self.sole_corners_local)[:, 2]) * (w.floor_corner_barrier * st_pin_boost)
                res_floor_l = jnp.maximum(0.0, 0.0010 - jax.vmap(T_lf.apply)(self.sole_corners_local)[:, 2]) * (w.floor_corner_barrier * st_pin_boost)
                res_sole_floor = jnp.array(
                    [
                        jnp.maximum(0.0, 0.0004 - r_sole[2]),
                        jnp.maximum(0.0, 0.0004 - l_sole[2]),
                    ],
                    dtype=jnp.float32,
                ) * (w.sole_center_floor_barrier * st_pin_boost)

                r_arm_pts = jax.vmap(jaxlie.SE3(T_rl.wxyz_xyz[bids["right_elbow"]]).apply)(_FOREARM_SAMPLES)
                l_arm_pts = jax.vmap(jaxlie.SE3(T_rl.wxyz_xyz[bids["left_elbow"]]).apply)(_FOREARM_SAMPLES)
                arm_arm_dists = jnp.sqrt(jnp.sum((r_arm_pts[:, None, :] - l_arm_pts[None, :, :]) ** 2, axis=-1) + 1e-10).flatten()

                def _arm_pen(pts: jax.Array, bid: int, c: jax.Array, h: jax.Array, rad: jax.Array) -> jax.Array:
                    T_inv = jaxlie.SE3(T_rl.wxyz_xyz[bid]).inverse()
                    return jnp.maximum(0.0, rad - _box_sdf(jax.vmap(T_inv.apply)(pts), c, h))

                T_rf_t, T_lf_t = jaxlie.SE3(T_rl.wxyz_xyz[bids["foot"]]), jaxlie.SE3(T_rl.wxyz_xyz[bids["foot_2"]])
                T_rf_obs = jaxlie.SE3(jnp.where(c_rl[0] > c_rl[1], jax.lax.stop_gradient(T_rf_t.wxyz_xyz), T_rf_t.wxyz_xyz))
                T_lf_obs = jaxlie.SE3(jnp.where(c_rl[1] > c_rl[0], jax.lax.stop_gradient(T_lf_t.wxyz_xyz), T_lf_t.wxyz_xyz))
                r_coll_t, l_coll_t = jax.vmap(T_rf_obs.apply)(self.sole_coll_pts_local), jax.vmap(T_lf_obs.apply)(self.sole_coll_pts_local)

                res_obb = (
                    jnp.concatenate(
                        [
                            jnp.maximum(0.0, _FOREARM_RADIUS - _box_sdf(r_arm_pts, _TRUNK_BOX_CENTER, _TRUNK_BOX_HALF)),
                            jnp.maximum(0.0, _FOREARM_RADIUS - _box_sdf(l_arm_pts, _TRUNK_BOX_CENTER, _TRUNK_BOX_HALF)),
                            _arm_pen(r_arm_pts, bids["head"], _HEAD_BOX_CENTER, _HEAD_BOX_HALF, _FOREARM_RADIUS),
                            _arm_pen(l_arm_pts, bids["head"], _HEAD_BOX_CENTER, _HEAD_BOX_HALF, _FOREARM_RADIUS),
                            jnp.maximum(0.0, 2.0 * _FOREARM_RADIUS - arm_arm_dists),
                            _arm_pen(r_arm_pts, bids["right_hip_roll"], _HIP_ROLL_BOX_CENTER, _HIP_ROLL_BOX_HALF, _FOREARM_HIP_ROLL_RADIUS),
                            _arm_pen(r_arm_pts, bids["left_hip_roll"], _HIP_ROLL_BOX_CENTER, _HIP_ROLL_BOX_HALF, _FOREARM_HIP_ROLL_RADIUS),
                            _arm_pen(l_arm_pts, bids["right_hip_roll"], _HIP_ROLL_BOX_CENTER, _HIP_ROLL_BOX_HALF, _FOREARM_HIP_ROLL_RADIUS),
                            _arm_pen(l_arm_pts, bids["left_hip_roll"], _HIP_ROLL_BOX_CENTER, _HIP_ROLL_BOX_HALF, _FOREARM_HIP_ROLL_RADIUS),
                            _arm_pen(r_arm_pts, bids["right_hip_yaw"], _HIP_YAW_BOX_CENTER, _HIP_YAW_BOX_HALF, _FOREARM_HIP_YAW_RADIUS),
                            _arm_pen(r_arm_pts, bids["left_hip_yaw"], _HIP_YAW_BOX_CENTER, _HIP_YAW_BOX_HALF, _FOREARM_HIP_YAW_RADIUS),
                            _arm_pen(l_arm_pts, bids["right_hip_yaw"], _HIP_YAW_BOX_CENTER, _HIP_YAW_BOX_HALF, _FOREARM_HIP_YAW_RADIUS),
                            _arm_pen(l_arm_pts, bids["left_hip_yaw"], _HIP_YAW_BOX_CENTER, _HIP_YAW_BOX_HALF, _FOREARM_HIP_YAW_RADIUS),
                            jnp.maximum(0.0, _FOOT_CLEARANCE - _box_sdf(jax.vmap(T_rf_obs.inverse().apply)(l_coll_t), _FOOT_BOX_CENTER, _FOOT_BOX_HALF)),
                            jnp.maximum(0.0, _FOOT_CLEARANCE - _box_sdf(jax.vmap(T_lf_obs.inverse().apply)(r_coll_t), _FOOT_BOX_CENTER, _FOOT_BOX_HALF)),
                        ]
                    )
                    * (w.obb_self_collision * f_boost[0])
                )

                coms_w = jax.vmap(lambda T, p: T.apply(p))(jaxlie.SE3(T_wl.wxyz_xyz[self.body_link_ids]), self.body_local_coms)
                com_xy = jnp.sum(coms_w[:, :2] * self.body_masses[:, None], axis=0) / self.total_mass
                single_r, single_l, is_double = st_w[0], st_w[1], st_w[2]
                is_air_f = jnp.clip(1.0 - single_r - single_l - is_double, 0.0, 1.0)

                wide_com_gate = 1.0 - both_c * jnp.clip((sep_feet - 0.112) / 0.026, 0.0, 0.88)
                eff_sr = single_r * wide_com_gate
                eff_sl = single_l * wide_com_gate
                eff_dbl = jnp.clip(is_double + (single_r + single_l) * (1.0 - wide_com_gate), 0.0, 1.0)

                bal_eff = jnp.minimum(f_boost[2], 1.65)
                res_com = _double_hull_res(com_xy, T_rf, T_lf, r_sole[:2], l_sole[:2], eff_dbl, w.double_box_x, w.double_box_y, w.com_balance * bal_eff, cx=w.sole_ankle_bias_x)
                res_com_single = jnp.concatenate(
                    [
                        _sole_box_res(com_xy, T_rf, r_sole[:2], eff_sr, w.single_box_x, w.single_box_y, w.com_single_stance * bal_eff, cx=w.sole_ankle_bias_x, cy=-w.single_outward_bias_y),
                        _sole_box_res(com_xy, T_lf, l_sole[:2], eff_sl, w.single_box_x, w.single_box_y, w.com_single_stance * bal_eff, cx=w.sole_ankle_bias_x, cy=+w.single_outward_bias_y),
                    ]
                )
                f_grav = (1.0 - is_air_f) * jnp.array([0.0, 0.0, self.total_mass * 9.81], dtype=jnp.float32)
                tau_stat = _leg_grf_torques(T_wl, com_xy, r_sole, l_sole, f_grav, eff_sr, eff_sl, eff_dbl)
                tau_ceil_0 = _sts3215_tau_ceiling(jnp.zeros(10, dtype=jnp.float32))
                res_tau_stat = jnp.maximum(0.0, jnp.abs(tau_stat) - w.static_torque_ratio * tau_ceil_0) * (w.static_torque_barrier * f_boost[2])
                # Smooth APA-weighted single-leg knee barrier (relaxed smoothly via eff_sr/eff_sl on wide two-foot lunges,
                # zero step-function liftoff shock for clean fluidity & zero stance skating!).
                rk_q, lk_q = q[self.r_knee_jid], q[self.l_knee_jid]
                res_stance_knee = jnp.array(
                    [
                        eff_sr * jnp.maximum(0.0, rk_q - w.single_knee_max_rad) * w.single_knee_barrier,
                        eff_sl * jnp.maximum(0.0, lk_q - w.single_knee_max_rad) * w.single_knee_barrier,
                        eff_dbl * jnp.maximum(0.0, rk_q - w.double_knee_max_rad) * 115.0,
                        eff_dbl * jnp.maximum(0.0, lk_q - w.double_knee_max_rad) * 115.0,
                        eff_sr * jnp.maximum(0.0, w.stance_knee_min_rad - rk_q) * 55.0,
                        eff_sl * jnp.maximum(0.0, w.stance_knee_min_rad - lk_q) * 55.0,
                    ],
                    dtype=jnp.float32,
                )

                res_lim = jnp.concatenate([jnp.maximum(0.0, self.q_lo - q), jnp.maximum(0.0, q - self.q_hi)]) * w.joint_limit
                res_soft_lim = jnp.concatenate([jnp.maximum(0.0, self.q_soft_lo - q), jnp.maximum(0.0, q - self.q_soft_hi)]) * w.soft_joint_limit
                # Differential anti-outward-splay ("防外八字") & asymmetric inward pigeon-toe guard:
                # Active strictly during double stance (both_c) so swinging feet during 360-deg spins are NEVER
                # wrenched against the planted stance foot! Individual |hip_yaw| opens cleanly to match legitimate
                # spin target twist (up to 64 deg, safely inside MOZI's 79 deg soft limit) while staying <=33 deg on grooves.
                r_hy_q, l_hy_q = q[self.r_hip_yaw_jid], q[self.l_hip_yaw_jid]
                r_hr_q, l_hr_q = q[self.r_hip_roll_jid], q[self.l_hip_roll_jid]
                hr_wide_cap = 0.22 + 3.4 * jnp.maximum(0.0, sep_feet - 0.100)
                splay_out = l_hy_q - r_hy_q
                tgt_hy_r = jnp.abs((r_root_tgt.inverse() @ r_rf_tgt).log()[2])
                tgt_hy_l = jnp.abs((r_root_tgt.inverse() @ r_lf_tgt).log()[2])
                hy_cap_r = jnp.maximum(0.58, jnp.minimum(1.12, tgt_hy_r + 0.08))
                hy_cap_l = jnp.maximum(0.58, jnp.minimum(1.12, tgt_hy_l + 0.08))
                tgt_splay_out = (r_root_tgt.inverse() @ r_lf_tgt).log()[2] - (r_root_tgt.inverse() @ r_rf_tgt).log()[2]
                splay_out_cap = jnp.maximum(0.26, jnp.minimum(0.65, tgt_splay_out + 0.05))
                splay_in_cap = jnp.maximum(0.16, jnp.minimum(0.24, -tgt_splay_out + 0.04))
                res_anti_splay = jnp.array(
                    [
                        both_c * jnp.maximum(0.0, splay_out - splay_out_cap) * 32.0,
                        both_c * jnp.maximum(0.0, -splay_out - splay_in_cap) * 38.0,
                        jnp.maximum(0.0, jnp.abs(r_hy_q) - hy_cap_r) * 30.0,
                        jnp.maximum(0.0, jnp.abs(l_hy_q) - hy_cap_l) * 30.0,
                        is_double * jnp.maximum(0.0, -hr_wide_cap - r_hr_q) * 32.0,
                        is_double * jnp.maximum(0.0, l_hr_q - hr_wide_cap) * 32.0,
                    ],
                    dtype=jnp.float32,
                )

                return jnp.concatenate(
                    [
                        res_im, res_lm, res_torso_ori, res_trunk_z, res_trunk_tilt, res_arm_dir, res_leg_dir, res_head, res_occ_arm,
                        res_arm_flare,
                        res_rf_xy, res_lf_xy, res_rf_z, res_lf_z, res_rf_ori, res_lf_ori,
                        res_floor_r, res_floor_l, res_sole_floor, res_obb, res_com, res_com_single, res_tau_stat, res_stance_knee,
                        res_anti_splay, res_lim, res_soft_lim,
                    ]
                )

            @jaxls.Cost.factory
            def foot_skating_cost(
                vals: jaxls.VarValues, v_rc: jaxls.SE3Var, v_qc: jaxls.Var[jax.Array], v_rp: jaxls.SE3Var, v_qp: jaxls.Var[jax.Array], c_both: jax.Array, skate_mult: jax.Array
            ) -> jax.Array:
                T_c = vals[v_rc] @ jaxlie.SE3(robot.forward_kinematics(cfg=vals[v_qc]))
                T_p = vals[v_rp] @ jaxlie.SE3(robot.forward_kinematics(cfg=vals[v_qp]))
                p_c, p_p = T_c.translation()[self.landmark_link_ids], T_p.translation()[self.landmark_link_ids]
                dr = p_c[r_sole_idx] - p_p[r_sole_idx]
                dl = p_c[l_sole_idx] - p_p[l_sole_idx]
                # Cap Pass-2/2c skating boost cleanly (<= 4.4x on localized stubborn frames) for strong polish without global CG blowup!
                sk_lin = jnp.minimum(skate_mult, 4.40)
                sk_cap = jnp.minimum(skate_mult, 5.20)
                res_pos = jnp.concatenate([c_both[0] * dr, c_both[1] * dl]) * (w.foot_skating * sk_lin)
                vr = jnp.sqrt(jnp.sum(dr**2) + 1e-12) / dt
                vl = jnp.sqrt(jnp.sum(dl**2) + 1e-12) / dt
                res_vel_cap = jnp.array(
                    [
                        c_both[0] * jnp.maximum(0.0, vr - w.foot_skating_vel_tol),
                        c_both[1] * jnp.maximum(0.0, vl - w.foot_skating_vel_tol),
                    ],
                    dtype=jnp.float32,
                ) * (w.foot_skating_cap * sk_cap)
                rot_r = (jaxlie.SE3(T_p.wxyz_xyz[bids["foot"]]).rotation().inverse() @ jaxlie.SE3(T_c.wxyz_xyz[bids["foot"]]).rotation()).log()
                rot_l = (jaxlie.SE3(T_p.wxyz_xyz[bids["foot_2"]]).rotation().inverse() @ jaxlie.SE3(T_c.wxyz_xyz[bids["foot_2"]]).rotation()).log()
                rot_w = jnp.array([0.35, 0.35, 1.0], dtype=jnp.float32) * (w.foot_yaw_scrub * sk_lin)
                res_yaw_cap = jnp.array(
                    [
                        c_both[0] * jnp.maximum(0.0, jnp.abs(rot_r[2]) / dt - w.foot_yaw_vel_tol),
                        c_both[1] * jnp.maximum(0.0, jnp.abs(rot_l[2]) / dt - w.foot_yaw_vel_tol),
                    ],
                    dtype=jnp.float32,
                ) * (w.foot_yaw_cap * sk_cap)
                return jnp.concatenate([res_pos, res_vel_cap, c_both[0] * rot_r * rot_w, c_both[1] * rot_l * rot_w, res_yaw_cap])

            @jaxls.Cost.factory
            def zmp_balance_cost(
                vals: jaxls.VarValues, v_rn: jaxls.SE3Var, v_qn: jaxls.Var[jax.Array], v_rc: jaxls.SE3Var, v_qc: jaxls.Var[jax.Array], v_rp: jaxls.SE3Var, v_qp: jaxls.Var[jax.Array], c_rl: jax.Array, st_w: jax.Array, bal_mult: jax.Array
            ) -> jax.Array:
                com_n, _ = _whole_body_com(vals[v_rn], vals[v_qn])
                com_c, T_wl_c = _whole_body_com(vals[v_rc], vals[v_qc])
                com_p, _ = _whole_body_com(vals[v_rp], vals[v_qp])

                com_acc = (com_n - 2.0 * com_c + com_p) / (dt * dt)
                com_vel = 0.5 * (com_n - com_p) / dt
                omega_c = jnp.sqrt(9.81 / jnp.maximum(com_c[2], 0.14))
                cp_xy = com_c[:2] + com_vel[:2] / omega_c
                R_n, R_c, R_p = vals[v_rn].rotation(), vals[v_rc].rotation(), vals[v_rp].rotation()
                alpha_w = (R_c.apply((R_c.inverse() @ R_n).log()) - R_p.apply((R_p.inverse() @ R_c).log())) / (dt * dt)
                tau_ang_xy = 0.012 * jnp.array([alpha_w[1], -alpha_w[0]], dtype=jnp.float32)
                zmp_xy = com_c[:2] - (jnp.maximum(com_c[2], 0.08) * com_acc[:2] + tau_ang_xy / self.total_mass) / 9.81
                lm_c = T_wl_c.translation()[self.landmark_link_ids]
                r_sole_c3, l_sole_c3 = lm_c[r_sole_idx], lm_c[l_sole_idx]
                r_sole_c, l_sole_c = r_sole_c3[:2], l_sole_c3[:2]
                T_rf_c, T_lf_c = jaxlie.SE3(T_wl_c.wxyz_xyz[bids["foot"]]), jaxlie.SE3(T_wl_c.wxyz_xyz[bids["foot_2"]])

                single_r, single_l, is_double = st_w[0], st_w[1], st_w[2]
                is_air = jnp.clip(1.0 - single_r - single_l - is_double, 0.0, 1.0)
                # Apply the same wide-double-stance reach gate to ZMP & CP so wide two-foot lunges (>11.2cm)
                # never fight leg reach by pulling dynamic ZMP/CP onto one foot while both feet are planted!
                sep_c = jnp.sqrt(jnp.sum((l_sole_c - r_sole_c) ** 2) + 1e-8)
                both_c_z = c_rl[0] * c_rl[1]
                wide_gate_z = 1.0 - both_c_z * jnp.clip((sep_c - 0.112) / 0.026, 0.0, 0.88)
                eff_sr_z = single_r * wide_gate_z
                eff_sl_z = single_l * wide_gate_z
                eff_dbl_z = jnp.clip(is_double + (single_r + single_l) * (1.0 - wide_gate_z), 0.0, 1.0)

                zmp_boost = jnp.minimum(bal_mult, 1.8)
                res_dbl = _double_hull_res(zmp_xy, T_rf_c, T_lf_c, r_sole_c, l_sole_c, eff_dbl_z, w.double_box_x + 0.009, w.double_box_y + 0.005, w.zmp_double * zmp_boost, cx=w.sole_ankle_bias_x)
                res_air = is_air * (com_acc - jnp.array([0.0, 0.0, -9.81], dtype=jnp.float32)) * w.ballistic_flight
                res_cp_r = _sole_box_res(cp_xy, T_rf_c, r_sole_c, eff_sr_z, w.single_box_x + 0.015, w.single_box_y + 0.011, w.cp_single * zmp_boost, cx=w.sole_ankle_bias_x, cy=-w.single_outward_bias_y)
                res_cp_l = _sole_box_res(cp_xy, T_lf_c, l_sole_c, eff_sl_z, w.single_box_x + 0.015, w.single_box_y + 0.011, w.cp_single * zmp_boost, cx=w.sole_ankle_bias_x, cy=+w.single_outward_bias_y)

                fz_dyn = jnp.maximum(0.0, self.total_mass * (com_acc[2] + 9.81))
                f_dyn = (1.0 - is_air) * jnp.array([self.total_mass * com_acc[0], self.total_mass * com_acc[1], fz_dyn], dtype=jnp.float32)
                tau_dyn = _leg_grf_torques(T_wl_c, zmp_xy, r_sole_c3, l_sole_c3, f_dyn, eff_sr_z, eff_sl_z, eff_dbl_z)
                qd_c = 0.5 * jnp.abs(vals[v_qn] - vals[v_qp]) / dt
                qd_legs = jnp.concatenate([qd_c[self.r_leg_torque_jids], qd_c[self.l_leg_torque_jids]])
                tau_ceil_dyn = _sts3215_tau_ceiling(qd_legs)
                res_tau_dyn = jnp.maximum(0.0, jnp.abs(tau_dyn) - w.dyn_torque_ratio * tau_ceil_dyn) * (w.dyn_torque_barrier * zmp_boost)
                return jnp.concatenate(
                    [
                        res_dbl,
                        _sole_box_res(zmp_xy, T_rf_c, r_sole_c, eff_sr_z, w.single_box_x + 0.011, w.single_box_y + 0.006, w.zmp_single * zmp_boost, cx=w.sole_ankle_bias_x, cy=-w.single_outward_bias_y),
                        _sole_box_res(zmp_xy, T_lf_c, l_sole_c, eff_sl_z, w.single_box_x + 0.011, w.single_box_y + 0.006, w.zmp_single * zmp_boost, cx=w.sole_ankle_bias_x, cy=+w.single_outward_bias_y),
                        res_cp_r,
                        res_cp_l,
                        res_air,
                        res_tau_dyn,
                    ]
                )

            j_smooth_scale = self.per_joint_smooth_mult.at[0].set(w.head_smooth_mult)
            j_vel_cap = w.max_joint_vel_rad_s * self.per_joint_vel_mult
            j_acc_cap = jnp.where(self.is_leg_mask, w.max_leg_acc_rad_s2 * self.leg_acc_mult, w.max_arm_acc_rad_s2)

            @jaxls.Cost.factory
            def root_vel_smooth_cost(vals: jaxls.VarValues, v_rc: jaxls.SE3Var, v_rp: jaxls.SE3Var, jump_z: jax.Array) -> jax.Array:
                T_c, T_p = vals[v_rc], vals[v_rp]
                pos_scale = jnp.array([1.0, 1.0, 1.0 - 0.65 * jump_z], dtype=jnp.float32)
                return jnp.concatenate([(T_c.translation() - T_p.translation()) * (w.root_pos_vel_smooth * pos_scale), (T_p.rotation().inverse() @ T_c.rotation()).log() * w.root_rot_vel_smooth])

            @jaxls.Cost.factory
            def root_acc_smooth_cost(vals: jaxls.VarValues, v_rn: jaxls.SE3Var, v_rc: jaxls.SE3Var, v_rp: jaxls.SE3Var, jump_z: jax.Array) -> jax.Array:
                T_n, T_c, T_p = vals[v_rn], vals[v_rc], vals[v_rp]
                dd_xyz = T_n.translation() - 2.0 * T_c.translation() + T_p.translation()
                acc_scale = jnp.array([1.0, 1.0, 1.0 - 0.85 * jump_z], dtype=jnp.float32)
                ddp = dd_xyz * (w.root_pos_acc_smooth * acc_scale)
                acc_xy = jnp.sqrt(jnp.sum((dd_xyz[:2] / (dt * dt)) ** 2) + 1e-10)
                cap_xy = jnp.array([jnp.maximum(0.0, acc_xy - w.max_root_lin_acc_m_s2) * w.root_lin_acc_limit])
                ddr = ((T_c.rotation().inverse() @ T_n.rotation()).log() - (T_p.rotation().inverse() @ T_c.rotation()).log()) * w.root_rot_acc_smooth
                return jnp.concatenate([ddp, cap_xy, ddr])

            @jaxls.Cost.factory
            def root_jerk_smooth_cost(vals: jaxls.VarValues, v_r3: jaxls.SE3Var, v_r2: jaxls.SE3Var, v_r1: jaxls.SE3Var, v_r0: jaxls.SE3Var, jump_z: jax.Array) -> jax.Array:
                T3, T2, T1, T0 = vals[v_r3], vals[v_r2], vals[v_r1], vals[v_r0]
                jerk_scale = jnp.array([1.0, 1.0, 1.0 - 0.75 * jump_z], dtype=jnp.float32)
                j_pos = (T3.translation() - 3.0 * T2.translation() + 3.0 * T1.translation() - T0.translation()) * (w.root_pos_jerk_smooth * jerk_scale)
                w01, w12, w23 = (T0.rotation().inverse() @ T1.rotation()).log(), (T1.rotation().inverse() @ T2.rotation()).log(), (T2.rotation().inverse() @ T3.rotation()).log()
                return jnp.concatenate([j_pos, (w23 - 2.0 * w12 + w01) * w.root_rot_jerk_smooth])

            @jaxls.Cost.factory
            def joint_acc_smooth_cost(vals: jaxls.VarValues, v_qn: jaxls.Var[jax.Array], v_qc: jaxls.Var[jax.Array], v_qp: jaxls.Var[jax.Array]) -> jax.Array:
                return (vals[v_qn] - 2.0 * vals[v_qc] + vals[v_qp]) * (w.joint_acc_smooth * j_smooth_scale)

            @jaxls.Cost.factory
            def joint_jerk_smooth_cost(vals: jaxls.VarValues, v_q3: jaxls.Var[jax.Array], v_q2: jaxls.Var[jax.Array], v_q1: jaxls.Var[jax.Array], v_q0: jaxls.Var[jax.Array]) -> jax.Array:
                return (vals[v_q3] - 3.0 * vals[v_q2] + 3.0 * vals[v_q1] - vals[v_q0]) * (w.joint_jerk_smooth * j_smooth_scale)

            @jaxls.Cost.factory
            def joint_vel_cap_cost(vals: jaxls.VarValues, v_qc: jaxls.Var[jax.Array], v_qp: jaxls.Var[jax.Array], jump_z: jax.Array) -> jax.Array:
                eff_cap = jnp.where(self.is_leg_mask, j_vel_cap * (1.0 + 0.04 * jump_z), j_vel_cap)
                return jnp.maximum(0.0, jnp.abs(vals[v_qc] - vals[v_qp]) / dt - eff_cap) * w.joint_vel_limit

            @jaxls.Cost.factory
            def joint_acc_cap_cost(vals: jaxls.VarValues, v_qn: jaxls.Var[jax.Array], v_qc: jaxls.Var[jax.Array], v_qp: jaxls.Var[jax.Array], jump_z: jax.Array) -> jax.Array:
                acc = jnp.abs(vals[v_qn] - 2.0 * vals[v_qc] + vals[v_qp]) / (dt * dt)
                eff_cap = jnp.where(self.is_leg_mask, j_acc_cap * (1.0 + 0.04 * jump_z), j_acc_cap)
                return jnp.maximum(0.0, acc - eff_cap) * w.joint_acc_limit

            @jaxls.Cost.factory
            def root_ang_vel_cap_cost(vals: jaxls.VarValues, v_rc: jaxls.SE3Var, v_rp: jaxls.SE3Var) -> jax.Array:
                w_vec = (vals[v_rp].rotation().inverse() @ vals[v_rc].rotation()).log()
                return jnp.array([jnp.maximum(0.0, jnp.sqrt(jnp.sum(w_vec**2) + 1e-10) / dt - w.max_root_ang_vel_rad_s) * w.root_ang_vel_limit])

            @jaxls.Cost.factory
            def endpoint_settle_cost(vals: jaxls.VarValues, v_ra: jaxls.SE3Var, v_rb: jaxls.SE3Var, v_qa: jaxls.Var[jax.Array], v_qb: jaxls.Var[jax.Array], ew: jax.Array) -> jax.Array:
                return ew * jnp.concatenate(
                    [
                        (vals[v_rb].translation() - vals[v_ra].translation()) * 25.0,
                        (vals[v_ra].rotation().inverse() @ vals[v_rb].rotation()).log() * 5.0,
                        (vals[v_qb] - vals[v_qa]) * w.endpoint_settle,
                    ]
                )

            @jaxls.Cost.factory
            def boundary_pin_cost(
                vals: jaxls.VarValues, v_r: jaxls.SE3Var, v_q: jaxls.Var[jax.Array], p_t: jax.Array, r_t: jaxlie.SO3, q_t: jax.Array, pw: jax.Array
            ) -> jax.Array:
                T_wr = vals[v_r]
                return pw * jnp.concatenate(
                    [
                        (vals[v_q] - q_t) * 220.0,
                        (T_wr.translation() - p_t) * 240.0,
                        (T_wr.rotation().inverse() @ r_t).log() * 200.0,
                    ]
                )

            r_prev, r_curr = jaxls.SE3Var(jnp.arange(0, t_len - 1)), jaxls.SE3Var(jnp.arange(1, t_len))
            q_prev, q_curr = robot.joint_var_cls(jnp.arange(0, t_len - 1)), robot.joint_var_cls(jnp.arange(1, t_len))
            ra0, ra1, ra2 = jaxls.SE3Var(jnp.arange(0, t_len - 2)), jaxls.SE3Var(jnp.arange(1, t_len - 1)), jaxls.SE3Var(jnp.arange(2, t_len))
            qa0, qa1, qa2 = robot.joint_var_cls(jnp.arange(0, t_len - 2)), robot.joint_var_cls(jnp.arange(1, t_len - 1)), robot.joint_var_cls(jnp.arange(2, t_len))
            rj0, rj1, rj2, rj3 = (jaxls.SE3Var(jnp.arange(k, t_len - 3 + k)) for k in range(4))
            qj0, qj1, qj2, qj3 = (robot.joint_var_cls(jnp.arange(k, t_len - 3 + k)) for k in range(4))

            jump_z_edge = 0.5 * (jump_z_w[:-1] + jump_z_w[1:])
            jump_z_jerk = 0.5 * (jump_z_w[1:-2] + jump_z_w[2:-1])
            costs: list[jaxls.Cost] = [
                frame_kinematics_and_mesh_cost(
                    var_roots, var_joints, tgt_lms, tgt_ground, L_mats, delta_tgts,
                    jaxlie.SO3(tgt_root_quat), jaxlie.SO3(tgt_rf_quat), jaxlie.SO3(tgt_lf_quat),
                    tgt_head_q, contact_f, stance_w, arm_conf, frame_boost,
                ),
                foot_skating_cost(r_curr, q_curr, r_prev, q_prev, contact_f[:-1] * contact_f[1:], 0.5 * (frame_boost[:-1, 1] + frame_boost[1:, 1])),
                zmp_balance_cost(ra2, qa2, ra1, qa1, ra0, qa0, contact_f[1:-1], stance_w[1:-1], frame_boost[1:-1, 2]),
                pk.costs.smoothness_cost(q_curr, q_prev, (w.joint_vel_smooth * j_smooth_scale)[None, :]),
                joint_acc_smooth_cost(qa2, qa1, qa0),
                joint_jerk_smooth_cost(qj3, qj2, qj1, qj0),
                joint_vel_cap_cost(q_curr, q_prev, jump_z_edge),
                joint_acc_cap_cost(qa2, qa1, qa0, jump_z_w[1:-1]),
                root_ang_vel_cap_cost(r_curr, r_prev),
                root_vel_smooth_cost(r_curr, r_prev, jump_z_edge),
                root_acc_smooth_cost(ra2, ra1, ra0, jump_z_w[1:-1]),
                root_jerk_smooth_cost(rj3, rj2, rj1, rj0, jump_z_jerk),
                pk.costs.rest_cost(var_joints, self.home_q[None, :], (self.per_joint_rest_weights * w.posture_rest)[None, :]),
                pk.costs.self_collision_cost(jax.tree.map(lambda x: x[None], robot), jax.tree.map(lambda x: x[None], robot_coll), var_joints, margin=w.self_collision_margin, weight=w.self_collision),
                endpoint_settle_cost(
                    jaxls.SE3Var(jnp.array([0, t_len - 2])), jaxls.SE3Var(jnp.array([1, t_len - 1])),
                    robot.joint_var_cls(jnp.array([0, t_len - 2])), robot.joint_var_cls(jnp.array([1, t_len - 1])),
                    end_settle_w,
                ),
                boundary_pin_cost(var_roots, var_joints, pin_root_pos, jaxlie.SO3(pin_root_quat), pin_joints, pin_w),
            ]

            if has_cycle_seam:
                @jaxls.Cost.factory
                def cyclic_seam_cost(
                    vals: jaxls.VarValues, v_r0: jaxls.SE3Var, v_r1: jaxls.SE3Var, v_rm2: jaxls.SE3Var, v_rm1: jaxls.SE3Var,
                    v_q0: jaxls.Var[jax.Array], v_q1: jaxls.Var[jax.Array], v_qm2: jaxls.Var[jax.Array], v_qm1: jaxls.Var[jax.Array],
                ) -> jax.Array:
                    R_dyaw = jaxlie.SO3.from_z_radians(cycle_yaw_delta)
                    T0, T1, Tm2, Tm1 = vals[v_r0], vals[v_r1], vals[v_rm2], vals[v_rm1]
                    q0, q1, qm2, qm1 = vals[v_q0], vals[v_q1], vals[v_qm2], vals[v_qm1]
                    v0, vm1 = T1.translation() - T0.translation(), R_dyaw.inverse().apply(Tm1.translation() - Tm2.translation())
                    w0, wm1 = (T0.rotation().inverse() @ T1.rotation()).log(), (Tm2.rotation().inverse() @ Tm1.rotation()).log()
                    return jnp.concatenate(
                        [
                            (qm1 - q0) * 200.0,
                            ((qm1 - qm2) - (q1 - q0)) * 100.0,
                            jnp.array([(Tm1.translation()[2] - T0.translation()[2]) * 220.0]),
                            (Tm1.rotation().inverse() @ (R_dyaw @ T0.rotation())).log() * 160.0,
                            (vm1 - v0) * 90.0,
                            (wm1 - w0) * 50.0,
                        ]
                    )

                costs.append(
                    cyclic_seam_cost(
                        jaxls.SE3Var(0), jaxls.SE3Var(1), jaxls.SE3Var(t_len - 2), jaxls.SE3Var(t_len - 1),
                        robot.joint_var_cls(0), robot.joint_var_cls(1), robot.joint_var_cls(t_len - 2), robot.joint_var_cls(t_len - 1),
                    )
                )

            problem = jaxls.LeastSquaresProblem(costs=costs, variables=[var_roots, var_joints]).analyze()
            solution, summary = problem.solve(
                initial_vals=initial_vals,
                linear_solver=jaxls.ConjugateGradientConfig(
                    tolerance_max=2e-3,
                    tolerance_min=1e-7,
                ),
                termination=jaxls.TerminationConfig(
                    max_iterations=w.max_iterations,
                    early_termination=True,
                    cost_tolerance=1e-5,
                    gradient_tolerance=1e-4,
                    parameter_tolerance=1e-6,
                ),
                verbose=verbose,
                return_summary=True,
            )
            return solution[var_roots].wxyz_xyz, solution[var_joints], summary.iterations

        self._solver_cache[key] = _solve_fn
        return _solve_fn

    def solve(
        self,
        targets: RetargetTargets,
        *,
        weights: SolverWeights | None = None,
        frame_boost: np.ndarray | None = None,
        init_solution: SolveResult | None = None,
        verbose: bool = False,
    ) -> SolveResult:
        w = weights or SolverWeights()
        if targets.head_mode == "zero":
            w = replace(w, head_yaw=120.0)
        t_len, dt = targets.num_frames, float(1.0 / targets.fps)

        tgt_head_np = np.asarray(targets.target_head_joint_rad, dtype=np.float32)
        if init_solution is not None and init_solution.joint_pos.shape[0] == t_len:
            init_rq_np = np.asarray(init_solution.root_quat_wxyz, dtype=np.float32).copy()
            init_rp_np = np.asarray(init_solution.root_pos, dtype=np.float32).copy()
            init_q_np = np.asarray(init_solution.joint_pos, dtype=np.float32).copy()
        else:
            init_rq_np = np.asarray(targets.target_root_quat_wxyz, dtype=np.float32).copy()
            init_rp_np = np.asarray(targets.target_root_pos, dtype=np.float32).copy()
            init_q_np = np.tile(np.asarray(self.home_q, dtype=np.float32)[None, :], (t_len, 1))
            init_q_np[:, 0] = tgt_head_np
            # Warm-initialize all 6 arm joints directly on MOZI V1.0's exact continuous 3-DOF Y-X-X arm manifold
            # so overhead/expressive arm swings never get trapped in wrong-elbow-sign local minima!
            jn_list = list(self.robot_model.joint_names)
            if getattr(targets, "target_arm_q", None) is not None and targets.target_arm_q.shape == (t_len, 6):
                arm_cols = [jn_list.index(k) for k in ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow", "left_shoulder_pitch", "left_shoulder_roll", "left_elbow")]
                init_q_np[:, arm_cols] = np.asarray(targets.target_arm_q, dtype=np.float32)
            # Break the q_knee=0 straight-leg Gauss-Newton Jacobian singularity (dz/dq_knee|_{0} = 0) on squats:
            # initialize (hip_pitch, knee, ankle_pitch) = (-alpha, +2*alpha, -alpha) from target hip->sole distance!
            lms0 = np.asarray(targets.target_landmarks, dtype=np.float64)
            d_home_leg = float(
                np.linalg.norm(
                    self.robot_model.home_landmarks["right_hip_roll"]
                    - self.robot_model.home_landmarks["right_foot_sole"]
                )
            )
            for side_s, h_lm, f_lm in (("right", "right_hip_roll", "right_foot_sole"), ("left", "left_hip_roll", "left_foot_sole")):
                hi_i = ROBOT_LANDMARK_LINKS.index(h_lm)
                fi_i = ROBOT_LANDMARK_LINKS.index(f_lm)
                d_leg = np.linalg.norm(lms0[:, fi_i] - lms0[:, hi_i], axis=-1)
                alpha_sq = np.where(
                    d_leg < d_home_leg * 0.985,
                    np.arccos(np.clip(d_leg / max(d_home_leg, 0.10), 0.45, 1.0)),
                    0.0,
                ).astype(np.float32)
                hp_j = jn_list.index(f"{side_s}_hip_pitch")
                kn_j = jn_list.index(f"{side_s}_knee")
                ap_j = jn_list.index(f"{side_s}_ankle_pitch")
                init_q_np[:, hp_j] = -alpha_sq
                init_q_np[:, kn_j] = 2.0 * alpha_sq
                init_q_np[:, ap_j] = -alpha_sq
            if targets.loop_mode == "stand" and targets.stand_hold_frames > 0:
                h = targets.stand_hold_frames
                stand_q_np = np.asarray(self.stand_q, dtype=np.float32)
                init_q_np[:h] = stand_q_np
                init_q_np[-h:] = stand_q_np

        fb_np = np.asarray(frame_boost, dtype=np.float32).copy() if (frame_boost is not None and frame_boost.shape == (t_len, 3)) else np.ones((t_len, 3), dtype=np.float32)
        # Gently boost stance-pinning right at contact touchdown/liftoff edges (df=1..2) where >70% of skating occurs.
        c_bool = np.asarray(targets.contact, dtype=bool)
        if t_len >= 4:
            flips = np.any(c_bool[1:] != c_bool[:-1], axis=1)
            edge_m = np.zeros(t_len, dtype=np.float32)
            for idx_f in np.flatnonzero(flips):
                for off_i, val_i in ((-1, 1.15), (0, 1.25), (1, 1.25), (2, 1.15)):
                    j_i = int(idx_f) + off_i
                    if 0 <= j_i < t_len:
                        edge_m[j_i] = max(edge_m[j_i], val_i)
            fb_np[:, 1] = np.maximum(fb_np[:, 1], np.where(edge_m > 0.0, edge_m, 1.0))

        c_np = targets.contact.astype(np.float32)
        air_raw = (1.0 - c_np[:, 0]) * (1.0 - c_np[:, 1])
        # APA pre-shifted single-stance weights: ramps CoM over the stance sole ~0.34s BEFORE liftoff
        # while both feet are still planted, smoothed lightly (5-frame kernel) for zero acceleration ringing.
        apa_s = _build_apa_single_stance_weights(targets.contact, targets.fps).astype(np.float32)
        d_raw = np.clip((1.0 - air_raw) - (apa_s[:, 0] + apa_s[:, 1]), 0.0, 1.0)
        win_rad = 2
        kern = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float32)
        s_smooth = np.column_stack([np.convolve(np.pad(apa_s[:, c], win_rad, mode="edge"), kern, mode="valid") for c in range(2)])
        d_smooth = np.convolve(np.pad(d_raw, win_rad, mode="edge"), kern, mode="valid")
        if targets.loop_mode == "stand" and targets.stand_hold_frames > 0:
            h = targets.stand_hold_frames
            s_smooth[:h] = s_smooth[-h:] = 0.0
            d_smooth[:h] = d_smooth[-h:] = 1.0
        stance_w = np.column_stack([s_smooth, d_smooth]).astype(np.float32)

        jump_z_w = np.zeros(t_len, dtype=np.float32)
        if np.any(air_raw > 0.5):
            jr = max(4, int(round(0.18 * targets.fps)))
            jk = np.hanning(2 * jr + 3)[1:-1].astype(np.float32)
            jk /= max(float(jk.max()), 1e-6)
            for idx in np.flatnonzero(air_raw > 0.5):
                lo_j, hi_j = max(0, int(idx) - jr), min(t_len, int(idx) + jr + 1)
                k0 = lo_j - (int(idx) - jr)
                jump_z_w[lo_j:hi_j] = np.maximum(jump_z_w[lo_j:hi_j], jk[k0 : k0 + (hi_j - lo_j)])
            if targets.loop_mode == "stand" and targets.stand_hold_frames > 0:
                h = targets.stand_hold_frames
                jump_z_w[:h] = jump_z_w[-h:] = 0.0

        tgt_lms_np = np.asarray(targets.target_landmarks, dtype=np.float32)
        tgt_gnd_np = np.asarray(targets.ground_anchors, dtype=np.float32)
        L_np = np.asarray(targets.laplacian_matrices, dtype=np.float32)
        delta_np = np.asarray(targets.target_laplacian_coords, dtype=np.float32)
        tgt_rp_np = np.asarray(targets.target_root_pos, dtype=np.float32)
        tgt_rq_np = np.asarray(targets.target_root_quat_wxyz, dtype=np.float32)
        tgt_rfq_np = np.asarray(targets.target_right_foot_quat_wxyz, dtype=np.float32)
        tgt_lfq_np = np.asarray(targets.target_left_foot_quat_wxyz, dtype=np.float32)
        arm_c_np = np.asarray(targets.arm_conf, dtype=np.float32)
        stand_q_np = np.asarray(self.stand_q, dtype=np.float32)

        base_pin_rp = tgt_rp_np.copy()
        base_pin_rq = tgt_rq_np.copy()
        base_pin_q = np.tile(stand_q_np[None, :], (t_len, 1))
        base_pin_w = np.zeros(t_len, dtype=np.float32)
        if targets.loop_mode == "stand" and targets.stand_hold_frames > 0:
            h = targets.stand_hold_frames
            base_pin_w[:h] = 1.0
            base_pin_w[-h:] = 1.0

        def _run_window(
            solve_fn,
            s: int,
            e: int,
            w_init_rq: np.ndarray,
            w_init_rp: np.ndarray,
            w_init_q: np.ndarray,
            w_pin_rp: np.ndarray,
            w_pin_rq: np.ndarray,
            w_pin_q: np.ndarray,
            w_pin_w: np.ndarray,
            end_settle: tuple[float, float],
        ) -> tuple[np.ndarray, np.ndarray, int]:
            init_se3 = np.concatenate([w_init_rq, w_init_rp], axis=-1).astype(np.float32)
            wxyz_xyz_j, q_sol_j, iters_j = solve_fn(
                jnp.asarray(tgt_lms_np[s:e]),
                jnp.asarray(tgt_gnd_np[s:e]),
                jnp.asarray(L_np[s:e]),
                jnp.asarray(delta_np[s:e]),
                jnp.asarray(tgt_rp_np[s:e]),
                jnp.asarray(tgt_rq_np[s:e]),
                jnp.asarray(tgt_rfq_np[s:e]),
                jnp.asarray(tgt_lfq_np[s:e]),
                jnp.asarray(tgt_head_np[s:e]),
                jnp.asarray(c_np[s:e]),
                jnp.asarray(stance_w[s:e]),
                jnp.asarray(jump_z_w[s:e]),
                jnp.asarray(arm_c_np[s:e]),
                jnp.asarray(fb_np[s:e]),
                jnp.asarray(init_se3),
                jnp.asarray(w_init_q, dtype=np.float32),
                jnp.asarray(w_pin_rp, dtype=np.float32),
                jnp.asarray(w_pin_rq, dtype=np.float32),
                jnp.asarray(w_pin_q, dtype=np.float32),
                jnp.asarray(w_pin_w, dtype=np.float32),
                jnp.asarray(end_settle, dtype=np.float32),
                jnp.float32(targets.cycle_yaw_delta_rad),
            )
            return np.asarray(wxyz_xyz_j, dtype=np.float64), np.asarray(q_sol_j, dtype=np.float64), int(iters_j)

        t0 = time.perf_counter()
        chunk_trigger, chunk_len, chunk_overlap, seam_pin = 1040, 900, 160, 16
        if t_len <= chunk_trigger:
            solve_fn = self._get_compiled_solver(t_len, dt, w, targets.loop_mode == "cycle", verbose)
            wxyz_xyz, q_sol, total_iters = _run_window(
                solve_fn, 0, t_len,
                init_rq_np, init_rp_np, init_q_np,
                base_pin_rp, base_pin_rq, base_pin_q, base_pin_w,
                (1.0, 1.0),
            )
        else:
            # Evenly-spaced overlapping fixed-length window solve (e.g. T=1382 -> 2 even chunks [0..780] & [602..1382]
            # with 178f overlap, placing the single seam on a calm double-stance frame instead of mid-jump!).
            stride = chunk_len - chunk_overlap
            n_chunks = max(2, int(np.ceil((t_len - chunk_overlap) / max(stride, 1))))
            last_s = t_len - chunk_len
            raw_starts = [int(round(i * last_s / max(n_chunks - 1, 1))) for i in range(n_chunks)]
            starts: list[int] = []
            for idx_s, s_nom in enumerate(raw_starts):
                if idx_s == 0:
                    starts.append(0)
                    continue
                prev_s = starts[-1]
                if idx_s == len(raw_starts) - 1:
                    # Also allow sliding the last chunk slightly left? No, last chunk must end at t_len -> keep last_s!
                    starts.append(last_s)
                    continue
                lo_c = max(prev_s + 140, s_nom - 40)
                hi_c = min(prev_s + chunk_len - 80, last_s - 60, s_nom + 40)
                if hi_c <= lo_c:
                    starts.append(min(s_nom, prev_s + chunk_len - 80))
                else:
                    s_best = max(
                        range(lo_c, hi_c + 1),
                        key=lambda c_i: float(np.mean(d_raw[c_i : c_i + seam_pin + 20])) - 3.0 * float(np.mean(air_raw[max(0, c_i - 10) : min(t_len, c_i + seam_pin + 30)])),
                    )
                    starts.append(int(s_best))
            solve_fn = self._get_compiled_solver(chunk_len, dt, w, False, verbose)

            wxyz_xyz = np.empty((t_len, 7), dtype=np.float64)
            q_sol = np.empty((t_len, len(self.robot_model.joint_names)), dtype=np.float64)
            total_iters = 0
            prev_end = 0

            for ci, s in enumerate(starts):
                e = s + chunk_len
                w_init_rq = init_rq_np[s:e].copy()
                w_init_rp = init_rp_np[s:e].copy()
                w_init_q = init_q_np[s:e].copy()
                w_pin_rp = base_pin_rp[s:e].copy()
                w_pin_rq = base_pin_rq[s:e].copy()
                w_pin_q = base_pin_q[s:e].copy()
                w_pin_w = base_pin_w[s:e].copy()

                if ci > 0:
                    ov = prev_end - s
                    w_init_rq[:ov] = wxyz_xyz[s:prev_end, :4].astype(np.float32)
                    w_init_rp[:ov] = wxyz_xyz[s:prev_end, 4:].astype(np.float32)
                    w_init_q[:ov] = q_sol[s:prev_end].astype(np.float32)
                    p_n = min(seam_pin, ov // 3)
                    w_pin_rq[:p_n] = wxyz_xyz[s : s + p_n, :4].astype(np.float32)
                    w_pin_rp[:p_n] = wxyz_xyz[s : s + p_n, 4:].astype(np.float32)
                    w_pin_q[:p_n] = q_sol[s : s + p_n].astype(np.float32)
                    w_pin_w[:p_n] = 1.0

                end_settle = (1.0 if s == 0 else 0.0, 1.0 if e == t_len else 0.0)
                c_se3, c_q, c_it = _run_window(
                    solve_fn, s, e,
                    w_init_rq, w_init_rp, w_init_q,
                    w_pin_rp, w_pin_rq, w_pin_q, w_pin_w,
                    end_settle,
                )
                total_iters += c_it

                if ci == 0:
                    wxyz_xyz[s:e] = c_se3
                    q_sol[s:e] = c_q
                else:
                    ov = prev_end - s
                    p_n = min(seam_pin, ov // 3)
                    b_len = min(44, max(8, ov - p_n - 8))
                    b0 = s + p_n
                    b1 = b0 + b_len
                    u = np.linspace(0.0, 1.0, b_len + 2)[1:-1]
                    alpha = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                    wxyz_xyz[b0:b1, 4:] = (1.0 - alpha[:, None]) * wxyz_xyz[b0:b1, 4:] + alpha[:, None] * c_se3[p_n : p_n + b_len, 4:]
                    q_sol[b0:b1] = (1.0 - alpha[:, None]) * q_sol[b0:b1] + alpha[:, None] * c_q[p_n : p_n + b_len]
                    for k_b in range(b_len):
                        qa = wxyz_xyz[b0 + k_b, :4]
                        qb = c_se3[p_n + k_b, :4]
                        if np.dot(qa, qb) < 0.0:
                            qb = -qb
                        slerp = Slerp([0.0, 1.0], Rotation.from_quat([[qa[1], qa[2], qa[3], qa[0]], [qb[1], qb[2], qb[3], qb[0]]]))
                        wxyz_xyz[b0 + k_b, :4] = slerp(float(alpha[k_b])).as_quat()[[3, 0, 1, 2]]
                    wxyz_xyz[b1:e] = c_se3[p_n + b_len :]
                    q_sol[b1:e] = c_q[p_n + b_len :]
                prev_end = e

            # Ensure global quaternion sign continuity across chunk seams.
            for t_i in range(1, t_len):
                if np.dot(wxyz_xyz[t_i, :4], wxyz_xyz[t_i - 1, :4]) < 0.0:
                    wxyz_xyz[t_i, :4] *= -1.0

        q_sol = np.clip(q_sol, self.robot_model.joint_limits[:, 0] + 1e-4, self.robot_model.joint_limits[:, 1] - 1e-4)
        solve_time = time.perf_counter() - t0
        if targets.head_mode == "zero":
            q_sol[:, 0] = 0.0

        return SolveResult(root_pos=wxyz_xyz[:, 4:], root_quat_wxyz=wxyz_xyz[:, :4], joint_pos=q_sol, solve_time_s=solve_time, iterations=int(total_iters))
