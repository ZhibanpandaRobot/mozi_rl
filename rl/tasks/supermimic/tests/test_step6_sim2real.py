"""Step 6 Sim2Real config, WorldModelEnv DR, stress-profile, and isolation tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from tensordict import TensorDict

from rl.tasks.supermimic import robot
from rl.tasks.supermimic.configs import (
    ACTUATOR,
    RANDOMIZATION,
    REWARD,
    get_recipe,
    min_action_history_len,
)
from rl.tasks.supermimic.envs.world_model_env import WorldModelEnv
from rl.tasks.supermimic.eval_sim2real import build_scenarios, resolve_stress_profile
from rl.tasks.supermimic.representations import create_representation, decompose_rep_state
from rl.tasks.supermimic.runners.run_config import load_runner_cfg
from rl.tasks.supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from rl.tasks.supermimic.tasks.task_spec import make_motion_task


class _DummyMotion:
    """Minimal motion library stub matching WorldModelEnv's interface."""

    def __init__(self, num_frames: int, num_bodies: int, num_joints: int) -> None:
        self.cyclic = False
        self.time_step_total = num_frames
        self.motion_ends = torch.tensor([num_frames], dtype=torch.long)
        self.body_pos_w = torch.zeros((num_frames, num_bodies, 3), dtype=torch.float32)
        self.body_pos_w[:, :, 2] = 0.25
        self.body_quat_w = torch.zeros((num_frames, num_bodies, 4), dtype=torch.float32)
        self.body_quat_w[:, :, 0] = 1.0
        self.body_lin_vel_w = torch.zeros((num_frames, num_bodies, 3), dtype=torch.float32)
        self.body_ang_vel_w = torch.zeros((num_frames, num_bodies, 3), dtype=torch.float32)
        self.joint_pos = torch.zeros((num_frames, num_joints), dtype=torch.float32)
        self.joint_vel = torch.zeros((num_frames, num_joints), dtype=torch.float32)


class _LinearStepDynamics(torch.nn.Module):
    """Differentiable stub dynamics that injects a known per-step delta into joint_vel."""

    def __init__(self, representation, action_history_len: int = 1) -> None:
        super().__init__()
        self.representation = representation
        self.action_history_len = action_history_len

    def forward(
        self,
        rep_state: torch.Tensor,
        dyn_action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del sim_ctx
        act = dyn_action[:, -1, :] if dyn_action.ndim == 3 else dyn_action
        z, g_b, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
        # Map Policy A-order action into Tree C-order joint velocity increment.
        dvj_tree = act[:, robot.TREE_IN_POLICY_IDX]
        next_vj = vj + dvj_tree
        next_qj = qj + 0.02 * next_vj
        next_rep = torch.cat([z, g_b, v_b, w_b, next_qj, next_vj], dim=-1)
        return aux_state, next_rep


def _build_wm_env(
    *,
    jvel_lag_max: int = 0,
    jvel_scale_range: tuple[float, float] = (1.0, 1.0),
    imu_lag_max: int = 0,
    gyro_gain_range: tuple[float, float] = (1.0, 1.0),
    action_history_len: int = 1,
    history_length: int = 1,
) -> tuple[WorldModelEnv, object]:
    num_joints = len(robot.TREE_JOINTS)
    full_state_dim = 13 + 2 * num_joints
    default_q = torch.zeros(num_joints, dtype=torch.float32)
    rep = create_representation(
        "gencoord",
        full_state_dim=full_state_dim,
        num_actions=len(robot.JOINTS),
        dt=robot.POLICY_DT,
        decimation=robot.DECIMATION,
        default_joint_pos=default_q,
        actor_obs_mode="proprio",
        obs_joint_indices=robot.POLICY_IN_TREE_IDX,
        proprio_noise_scale=0.0,
    )
    fk = robot.build_fk(device="cpu")
    sl_dict = robot.soft_limits(margin_deg=5.0, include_home=True)
    sl_tensor = torch.tensor([sl_dict[n] for n in robot.TREE_JOINTS], dtype=torch.float32)
    rep.bind_standalone(fk=fk, soft_joint_pos_limits=sl_tensor)

    motion = _DummyMotion(num_frames=32, num_bodies=len(robot.TREE_BODIES), num_joints=num_joints)
    dyn = _LinearStepDynamics(rep, action_history_len=action_history_len)
    num_goals = 10 * (2 * len(robot.JOINTS) + 3 + 6)
    task_specs = [make_motion_task(rep, num_goals)]

    wm_env = WorldModelEnv.from_components(
        dynamics=dyn,  # type: ignore[arg-type]
        representation=rep,
        motion=motion,
        task_specs=task_specs,
        history_length=history_length,
        termination_softness=0.10,
        max_step_reward=0.10,
        imu_lag_max=imu_lag_max,
        gyro_gain_range=gyro_gain_range,
        jvel_lag_max=jvel_lag_max,
        jvel_scale_range=jvel_scale_range,
    )
    return wm_env, rep


def _make_reset_batch(batch_size: int, initial_vj_tree: torch.Tensor) -> TensorDict:
    num_joints = len(robot.TREE_JOINTS)
    state = torch.zeros((batch_size, 13 + 2 * num_joints), dtype=torch.float32)
    state[:, 2] = 0.25  # root z
    state[:, 3] = 1.0  # identity quat w
    state[:, 13 + num_joints :] = initial_vj_tree
    return TensorDict(
        {
            "state": state,
            "prev_action": torch.zeros((batch_size, len(robot.JOINTS)), dtype=torch.float32),
            "sim_ctx": torch.zeros((batch_size, 4), dtype=torch.float32),
            "motion_time": torch.zeros((batch_size,), dtype=torch.long),
        },
        batch_size=[batch_size],
    )


def test_calibrated_sim2real_defaults() -> None:
    """Verify real-hardware-calibrated defaults (H=8, wm_horizon=12, heading-free, encoder_fd, CAPS, RMA, contact/inertia DR)."""
    assert ACTUATOR.delay_min_lag == 4
    assert ACTUATOR.delay_max_lag == 12
    assert ACTUATOR.delay_nominal_lag == 6
    assert ACTUATOR.delay_step_jitter_max == 1
    assert ACTUATOR.vin_nominal == pytest.approx(8.0)
    assert ACTUATOR.vin_range == (7.2, 8.5)
    assert ACTUATOR.kp_fw_legs == pytest.approx(16.0)
    assert ACTUATOR.kp_fw_others == pytest.approx(10.0)
    assert ACTUATOR.joint_kp_fw("left_hip_roll") == pytest.approx(20.0)
    assert ACTUATOR.joint_kp_fw("left_knee") == pytest.approx(16.0)
    assert ACTUATOR.joint_kp_fw("left_ankle_pitch") == pytest.approx(14.0)
    assert ACTUATOR.joint_kp_fw("head") == pytest.approx(8.0)

    assert robot.CONTACT_CONDIM == 4
    assert robot.CONTACT_SOLREF == (0.01, 0.7)

    assert REWARD.foot_pos_weight == pytest.approx(1.0)
    assert REWARD.foot_pos_std == pytest.approx(0.038)
    assert REWARD.joint_pos_weight == pytest.approx(0.90)
    assert REWARD.joint_pos_std == pytest.approx(0.25)
    assert REWARD.arm_joint_pos_weight == pytest.approx(0.22)
    assert REWARD.arm_joint_pos_std == pytest.approx(0.15)
    assert REWARD.action_rate_weight == pytest.approx(0.28)
    assert REWARD.action_accel_weight == pytest.approx(0.20)
    assert REWARD.foot_slip_height_thresh == pytest.approx(0.035)
    assert REWARD.torque_proxy_weight == pytest.approx(0.04)

    phys = RANDOMIZATION.physics
    assert phys.kp_scale_legs_range == (0.55, 1.20)
    assert phys.kp_scale_hip_roll_range == (0.65, 1.85)
    assert phys.body_mass_scale_range == (0.90, 1.20)
    assert phys.body_inertia_scale_range == (0.80, 2.20)
    assert phys.foot_solref_tc_range == (0.005, 0.020)
    assert phys.foot_solref_dr_range == (0.40, 1.00)
    assert phys.foot_friction.torsional_range == (0.002, 0.030)
    assert phys.base_com_range_m == (0.022, 0.015, 0.025)
    assert phys.slop.hip_roll_half_rad == pytest.approx(0.150)
    assert phys.slop.hip_yaw_half_rad == pytest.approx(0.075)
    assert phys.slop.ankle_roll_half_rad == pytest.approx(0.075)
    assert phys.push_vel_xy_m_s == pytest.approx(0.16)

    rst = RANDOMIZATION.reset
    assert rst.pose_roll == (-0.20, 0.20)
    assert rst.pose_pitch == (-0.20, 0.20)

    dep = RANDOMIZATION.deployment
    assert dep.wm_action_drop_prob == pytest.approx(0.12)
    assert dep.wm_frame_skip_prob == pytest.approx(0.05)
    assert dep.actor_imu_mount_tilt_deg == pytest.approx(3.0)
    assert dep.actor_gyro_bias_rad_s == pytest.approx(0.05)
    assert dep.actor_yaw_drift_rad == pytest.approx(0.35)
    assert dep.actor_jvel_lag_max == 0
    assert dep.actor_jvel_scale_range == (0.95, 1.05)

    rec = get_recipe()
    assert rec.algo.actor_history_len == 8
    assert rec.algo.wm_horizon == 12
    assert rec.algo.anchor_ori_yaw_align == "current"
    assert rec.algo.joint_vel_source == "encoder_fd"
    assert rec.algo.caps_spatial_weight == pytest.approx(0.35)
    assert rec.algo.history_encoder_dim == 128
    assert rec.algo.priv_aux_weight == pytest.approx(0.05)
    assert min_action_history_len(rec.delay_max_lag, robot.DECIMATION) == 4
    assert rec.action_history_len == 4

    serialized = rec.to_dict()
    assert serialized["action_history_len"] == 4
    assert serialized["actor_history_len"] == 8
    assert serialized["wm_horizon"] == 12
    assert serialized["anchor_ori_yaw_align"] == "current"
    assert serialized["joint_vel_source"] == "encoder_fd"
    assert serialized["delay_step_jitter_max"] == 1
    assert serialized["actor_imu_mount_tilt_deg"] == pytest.approx(3.0)
    assert serialized["actor_gyro_bias_rad_s"] == pytest.approx(0.05)

    runner_cfg = SuperMimicRunnerCfg.from_recipe(rec)
    assert runner_cfg.history_length == 8
    assert runner_cfg.wm.horizon == 12
    assert runner_cfg.action_history_len == 4
    assert runner_cfg.anchor_ori_yaw_align == "current"
    assert runner_cfg.joint_vel_source == "encoder_fd"
    assert runner_cfg.history_encoder_dim == 128
    assert runner_cfg.priv_aux_weight == pytest.approx(0.05)
    assert runner_cfg.policy.caps_spatial_weight == pytest.approx(0.35)
    assert runner_cfg.actor_imu_mount_tilt_deg == pytest.approx(3.0)
    assert runner_cfg.actor_gyro_bias_rad_s == pytest.approx(0.05)

    # Override validation & backward-compatible config deserialization.
    assert rec.with_overrides(actor_jvel_lag_max=1).actor_jvel_lag_max == 1
    with pytest.raises(ValueError, match="actor_jvel_lag_max"):
        rec.with_overrides(actor_jvel_lag_max=-1)

    legacy_cfg = load_runner_cfg({"run_name": "legacy", "actor_imu_lag_max": 1})
    assert legacy_cfg.anchor_ori_yaw_align == "none"
    assert legacy_cfg.joint_vel_source == "servo"
    assert legacy_cfg.history_encoder_dim == 0
    assert legacy_cfg.actor_jvel_lag_max == 0
    assert legacy_cfg.actor_jvel_scale_range == (1.0, 1.0)


def test_world_model_env_jvel_scale_and_isolation() -> None:
    """Actor jvel_scale distorts only Actor joint_vel, never WM dynamics or Critic state."""
    torch.manual_seed(0)
    B = 128
    J = len(robot.JOINTS)
    init_vj_tree = torch.linspace(0.5, 2.3, len(robot.TREE_JOINTS)).unsqueeze(0).expand(B, -1).clone()
    expected_vj_policy = init_vj_tree[:, robot.POLICY_IN_TREE_IDX]

    env_scaled, _ = _build_wm_env(jvel_lag_max=0, jvel_scale_range=(0.90, 0.90))
    env_clean, _ = _build_wm_env(jvel_lag_max=0, jvel_scale_range=(1.0, 1.0))

    batch = _make_reset_batch(B, init_vj_tree)
    obs_scaled = env_scaled.reset(batch)
    obs_clean = env_clean.reset(batch)

    latest_scaled = obs_scaled["history"][:, -1, :]
    latest_clean = obs_clean["history"][:, -1, :]

    # IMU (0:6), joint_pos (6:6+J), and last_action (6+2J:) must remain identical.
    assert torch.allclose(latest_scaled[:, : 6 + J], latest_clean[:, : 6 + J])
    assert torch.allclose(latest_scaled[:, 6 + 2 * J :], latest_clean[:, 6 + 2 * J :])

    # Joint_vel slice must be either 0.90x (80% distorted) or 1.0x (20% nominal anchor).
    jvel_obs = latest_scaled[:, 6 + J : 6 + 2 * J]
    ratios = jvel_obs[:, 0] / expected_vj_policy[:, 0]
    is_scaled = torch.isclose(ratios, torch.full_like(ratios, 0.90), atol=1e-5)
    is_nominal = torch.isclose(ratios, torch.ones_like(ratios), atol=1e-5)
    assert torch.all(is_scaled | is_nominal)
    assert is_scaled.sum().item() > 70
    assert is_nominal.sum().item() > 5

    # Stepping with identical actions must produce identical WM rep_state & Critic obs.
    act = torch.full((B, J), 0.25, dtype=torch.float32)
    next_scaled, rew_scaled, term_scaled = env_scaled.step(act)
    next_clean, rew_clean, term_clean = env_clean.step(act)
    assert torch.allclose(env_scaled.rep_state, env_clean.rep_state)
    assert torch.allclose(env_scaled.aux_state, env_clean.aux_state)
    assert torch.allclose(env_scaled.joint_state, env_clean.joint_state)
    assert torch.allclose(next_scaled["critic"], next_clean["critic"])
    assert torch.allclose(rew_scaled, rew_clean)
    assert torch.allclose(term_scaled, term_clean)


def test_world_model_env_jvel_lag_reset_and_bptt_grad() -> None:
    """Verify 1-step joint_vel lag semantics, clean reset isolation, and BPTT gradients."""
    torch.manual_seed(7)
    B = 128
    J = len(robot.JOINTS)
    env, _ = _build_wm_env(jvel_lag_max=1, jvel_scale_range=(0.85, 1.05))

    # Episode 1: start at vj = 1.0, step with action +0.5 -> true vj becomes 1.5, then +0.5 -> 2.0.
    init_vj_1 = torch.ones((B, len(robot.TREE_JOINTS)), dtype=torch.float32)
    env.reset(_make_reset_batch(B, init_vj_1))
    assert env._jvel_lag is not None and env._jvel_scale is not None
    lag1_mask = env._jvel_lag[:, 0, 0] > 0.5
    lag0_mask = env._jvel_lag[:, 1, 0] > 0.5
    assert lag1_mask.sum().item() > 25 and lag0_mask.sum().item() > 40

    act1 = torch.full((B, J), 0.5, dtype=torch.float32, requires_grad=True)
    obs1, rew1, _ = env.step(act1)
    jvel1 = obs1["history"][:, -1, 6 + J : 6 + 2 * J]
    scale = env._jvel_scale
    # After step 1: lag0 sees new vj=1.5*scale, lag1 still sees previous vj=1.0*scale.
    assert torch.allclose(jvel1[lag0_mask], 1.5 * scale[lag0_mask], atol=1e-5)
    assert torch.allclose(jvel1[lag1_mask], 1.0 * scale[lag1_mask], atol=1e-5)

    act2 = torch.full((B, J), 0.5, dtype=torch.float32, requires_grad=True)
    obs2, rew2, _ = env.step(act2)
    jvel2 = obs2["history"][:, -1, 6 + J : 6 + 2 * J]
    # After step 2: lag0 sees vj=2.0*scale, lag1 now sees step 1's vj=1.5*scale (differentiable wrt act1!).
    assert torch.allclose(jvel2[lag0_mask], 2.0 * scale[lag0_mask], atol=1e-5)
    assert torch.allclose(jvel2[lag1_mask], 1.5 * scale[lag1_mask], atol=1e-5)

    loss = jvel2.sum() + rew1.sum() + rew2.sum()
    loss.backward()
    assert act1.grad is not None and torch.isfinite(act1.grad).all()
    assert act2.grad is not None and torch.isfinite(act2.grad).all()
    # Gradient from lag1 observation at step 2 must reach act1!
    assert act1.grad[lag1_mask].abs().mean().item() > 0.0

    # Episode 2 reset: verify buffer clears completely (no stale vj=2.0 from episode 1).
    init_vj_2 = torch.full((B, len(robot.TREE_JOINTS)), -3.0, dtype=torch.float32)
    obs_reset = env.reset(_make_reset_batch(B, init_vj_2))
    assert env._jvel_scale is not None
    jvel_reset = obs_reset["history"][:, -1, 6 + J : 6 + 2 * J]
    assert torch.allclose(jvel_reset, -3.0 * env._jvel_scale, atol=1e-5)

    # Validation errors on bad arguments.
    with pytest.raises(ValueError, match="jvel_lag_max"):
        _build_wm_env(jvel_lag_max=-1)
    with pytest.raises(ValueError, match="jvel_scale_range"):
        _build_wm_env(jvel_scale_range=(1.1, 0.9))


def test_eval_sim2real_profile_and_real_jvel_scenario(tmp_path: Path) -> None:
    """Verify auto stress profile resolution and real STS3215 jvel/8.4V/yaw scenario."""
    rec = get_recipe()
    (tmp_path / "manifest.json").write_text(json.dumps({"recipe": rec.to_dict()}))
    fake_onnx = tmp_path / "policy.onnx"
    fake_onnx.write_bytes(b"")

    prof = resolve_stress_profile(fake_onnx, profile="auto")
    assert prof.min_delay_ms == pytest.approx(16.0)
    assert prof.nominal_delay_ms == pytest.approx(24.0)
    assert prof.typical_delay_ms == pytest.approx(28.0)
    assert prof.max_delay_ms == pytest.approx(40.0)
    assert prof.jitter_drop_prob == pytest.approx(0.12)
    assert prof.jitter_skip_prob == pytest.approx(0.05)
    assert prof.imu_lag_steps == 1

    scenarios = build_scenarios(prof)
    by_name = {sc.name: sc for sc in scenarios}
    assert "S3c_hardfloor_inertia_tilt" in by_name
    s3c = by_name["S3c_hardfloor_inertia_tilt"]
    assert s3c.foot_solref == (0.005, 0.4)
    assert s3c.inertia_scale == pytest.approx(1.8)
    assert s3c.imu_mount_tilt_deg == (2.5, -1.0)

    assert "S3d_real_combo_tilt" in by_name
    s3d = by_name["S3d_real_combo_tilt"]
    assert s3d.kp_legs == pytest.approx(8.0)
    assert s3d.mass_scale == pytest.approx(1.15)
    assert s3d.com_offset_m == (0.015, 0.0, 0.020)
    assert s3d.foot_solref == (0.005, 0.4)

    assert "S3e_real_hip_splay" in by_name
    s3e = by_name["S3e_real_hip_splay"]
    assert s3e.kp_legs == pytest.approx(9.0)
    assert s3e.kp_asymmetry is True
    assert s3e.hip_roll_bias_rad == (-0.113, 0.106)
    assert s3e.ankle_roll_bias_rad == pytest.approx(0.038)
    assert s3e.foot_solref == (0.005, 0.4)

    assert "S5b_real_jvel_8p4v_yaw25" in by_name
    s5b = by_name["S5b_real_jvel_8p4v_yaw25"]
    assert s5b.jvel_lag_steps == 1
    assert s5b.jvel_scale == pytest.approx(0.90)
    assert s5b.vin == pytest.approx(8.4)
    assert s5b.yaw_drift_deg == pytest.approx(25.0)
    assert s5b.com_offset_m == (0.012, 0.0, 0.0)


def test_heading_free_anchor_yaw_invariance_and_sim2sim_parity() -> None:
    """Heading-free `yaw_align='current'` is strictly yaw-invariant and matches tools/sim2sim.py."""
    import numpy as np
    from mjlab.utils.lab_api.math import quat_mul
    from rl.tasks.supermimic.representations import assemble_anchor_window, quat_from_yaw
    import tools.sim2sim as s2s

    torch.manual_seed(123)
    B, N = 16, 10
    root_pos = torch.randn((B, 3))
    q_raw = torch.randn((B, 4))
    q_raw[:, 0] = q_raw[:, 0].abs() + 1.5
    root_quat = q_raw / q_raw.norm(dim=-1, keepdim=True)

    tgt_pos = torch.randn((B, N, 3))
    tq_raw = torch.randn((B, N, 4))
    tq_raw[..., 0] = tq_raw[..., 0].abs() + 1.5
    tgt_quat = tq_raw / tq_raw.norm(dim=-1, keepdim=True)

    # Arbitrary large yaw drift (+-120 deg) on root must leave heading-free rel_ori completely unchanged!
    drift = torch.linspace(-2.1, 2.1, B)
    drifted_root_quat = quat_mul(quat_from_yaw(drift), root_quat)
    _, ori_base = assemble_anchor_window(root_pos, root_quat, tgt_pos, tgt_quat, yaw_align="current")
    _, ori_drifted = assemble_anchor_window(
        root_pos, drifted_root_quat, tgt_pos, tgt_quat, yaw_align="current"
    )
    assert torch.allclose(ori_base, ori_drifted, atol=1e-5)

    # Exact parity against tools/sim2sim.py NumPy relative_ori_rot6d(..., yaw_align='current').
    for i in range(B):
        R_root = s2s.quat_to_mat(root_quat[i].numpy())
        ori_np = s2s.relative_ori_rot6d(R_root, tgt_quat[i].numpy(), yaw_align="current")
        np.testing.assert_allclose(ori_base[i].numpy(), ori_np, atol=1e-5)


def test_world_model_env_encoder_fd_imu_tilt_bias_and_caps_rma(tmp_path: Path) -> None:
    """Verify encoder_fd differentiability, IMU tilt/gyro bias DR, CAPS loss, and RMA ONNX export."""
    from rl.tasks.supermimic.learners.policy_learner import BpttPolicyLearner, BpttPolicyLearnerCfg
    from rl.tasks.supermimic.models import MultiEncoderAE
    from rl.tasks.supermimic.motion import MotionLibrary, save_procedural_demo_motion
    from rl.tasks.supermimic.runners.exporter import export_actor_standalone

    torch.manual_seed(17)
    num_joints = len(robot.TREE_JOINTS)
    full_state_dim = 13 + 2 * num_joints
    default_q = torch.zeros(num_joints, dtype=torch.float32)
    rep = create_representation(
        "gencoord",
        full_state_dim=full_state_dim,
        num_actions=len(robot.JOINTS),
        dt=robot.POLICY_DT,
        decimation=robot.DECIMATION,
        default_joint_pos=default_q,
        actor_obs_mode="proprio",
        obs_joint_indices=robot.POLICY_IN_TREE_IDX,
        proprio_noise_scale=0.0,
        anchor_ori_yaw_align="current",
        joint_vel_source="encoder_fd",
    )
    fk = robot.build_fk(device="cpu")
    sl_dict = robot.soft_limits(margin_deg=5.0, include_home=True)
    sl_tensor = torch.tensor([sl_dict[n] for n in robot.TREE_JOINTS], dtype=torch.float32)
    rep.bind_standalone(fk=fk, soft_joint_pos_limits=sl_tensor)

    motion_stub = _DummyMotion(num_frames=32, num_bodies=len(robot.TREE_BODIES), num_joints=num_joints)
    dyn = _LinearStepDynamics(rep, action_history_len=1)
    num_goals = 10 * (2 * len(robot.JOINTS) + 3 + 6)
    task_specs = [make_motion_task(rep, num_goals)]

    wm_env = WorldModelEnv.from_components(
        dynamics=dyn,  # type: ignore[arg-type]
        representation=rep,
        motion=motion_stub,
        task_specs=task_specs,
        history_length=8,
        termination_softness=0.10,
        max_step_reward=0.10,
        imu_mount_tilt_deg=3.0,
        gyro_bias_rad_s=0.05,
        jvel_scale_range=(0.95, 1.05),
    )

    B = 16
    J = len(robot.JOINTS)
    init_vj = torch.ones((B, num_joints), dtype=torch.float32)
    batch = _make_reset_batch(B, init_vj)
    obs_dim = rep.proprio_obs_dim(J)
    batch = batch.set("sensor_window", torch.zeros((B, 8, obs_dim))).set(
        "pad_mask", torch.zeros((B, 8), dtype=torch.bool)
    )
    obs0 = wm_env.reset(batch)
    assert obs0["history"].shape == (B, 8, obs_dim)
    assert "sim_ctx" in obs0.keys()
    # Gravity must stay unit norm under IMU mount tilt rotation.
    g_norm = obs0["history"][:, -1, :3].norm(dim=-1)
    assert torch.allclose(g_norm, torch.ones_like(g_norm), atol=1e-5)

    # Actor with RMA history_encoder + priv_head + CAPS spatial smoothness BPTT step.
    actor = MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=J,
        task_specs=task_specs,
        slot_mix={"motion": 1.0},
        latent_dim=32,
        hidden_dims=(64, 64),
        latent_bc_weight=1.0,
        history_length=8,
        history_encoder_dim=64,
        sim_ctx_dim=4,
        priv_aux_weight=0.05,
    )
    learner = BpttPolicyLearner(
        actor,
        wm_env,
        BpttPolicyLearnerCfg(
            lr=1e-3,
            batch_size=B,
            horizon=4,
            caps_spatial_weight=0.15,
            caps_noise_scale=0.5,
        ),
        device="cpu",
    )
    stats = learner.update([batch])
    assert "Policy/caps_loss" in stats and torch.isfinite(stats["Policy/caps_loss"])
    assert "Policy/priv_loss" in stats and torch.isfinite(stats["Policy/priv_loss"])
    assert stats["Policy/priv_loss"].item() >= 0.0

    # ONNX export with history_encoder drops priv_head cleanly and meets < 1e-4 parity.
    demo_npz = save_procedural_demo_motion(tmp_path / "demo.npz", duration_s=0.6)
    motion_lib = MotionLibrary(demo_npz, device="cpu", cyclic=True)
    contract = export_actor_standalone(
        actor=actor,
        motion=motion_lib,
        path=tmp_path / "export",
        run_name="test_rma_hf",
        term_widths=rep.proprio_term_widths(J),
        kp_fw_legs=12.4,
        kp_fw_others=5.0,
        delay_min_lag=4,
        delay_max_lag=12,
        delay_nominal_lag=6,
        anchor_ori_yaw_align="current",
        joint_vel_source="encoder_fd",
    )
    assert contract["onnx_max_abs_error"] < 1e-4
    assert contract["anchor_ori_yaw_align"] == "current"
    assert contract["joint_vel_source"] == "encoder_fd"
    assert contract["history_length"] == "8"


def test_supermimic_isolation_from_legacy() -> None:
    """Subprocess check ensuring active SuperMimic imports never pull in legacy modules."""
    code = (
        "import sys; "
        "import rl.tasks.supermimic.configs, "
        "rl.tasks.supermimic.envs.world_model_env, "
        "rl.tasks.supermimic.runners.supermimic_runner, "
        "rl.tasks.supermimic.eval_sim2real; "
        "forbidden = ('rl.core.model', 'rl.core.servo', 'rl.core.config', "
        "'rl.core.mozi_actuator', 'rl.tasks.walk', 'rl.tasks.standup'); "
        "hits = [m for m in forbidden if m in sys.modules]; "
        "assert not hits, f'Forbidden legacy imports loaded: {hits}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(robot.ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
