# Actuator parameters

[中文](../docs/zh/执行器参数.md)

[`1910_hd1910A_sts3215.json`](1910_hd1910A_sts3215.json) provides the BAM M6 STS3215 calibration for walk, standup and SuperMimic. Training source snapshots include this file.

The [core URDF builder](../rl/core/urdf_builder.py) retains the initial damping, friction loss and armature from the original HLS1910 identification in `reference_joint_dynamics()`.
