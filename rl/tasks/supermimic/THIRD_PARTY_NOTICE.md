# Third-party notices

[中文](../../../docs/zh/动作模仿第三方来源.md)

This directory (`rl/tasks/supermimic/`) ports and adapts algorithms from the
following Apache-2.0 licensed open-source projects for the MOZI V1.0 humanoid
robot inside `mozi_rl`:

1. **SuperMimic** (`https://github.com/HybridRobotics/supermimic`)
   - Paper: *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model* (arXiv:2610.28480, CoRL 2026)
   - Copyright 2026 The SuperMimic Authors
   - License: Apache License 2.0
   - Upstream acknowledgements: ControlVAE (BSD-3-Clause), robotic_world_model (Apache-2.0), DreamerV3 (MIT)

2. **mjlab_research** (`https://github.com/HybridRobotics/mjlab_research`)
   - File adapted: `src/mjlab/utils/forward_kinematics.py` -> `rl/tasks/supermimic/utils/forward_kinematics.py`
   - License: Apache License 2.0

## Summary of Local Adaptations
- Adapted to `mjlab==1.3.0` + Python 3.12 (providing standalone differentiable
  `ForwardKinematics`, external reset sampling shim, and name-ordered action
  mapping).
- Adapted from Unitree G1 ideal-PD actuators to MOZI V1.0 (`model/`)
  with 19 DoF (19 actuated whole-body policy joints in A-order including `head`) and BAM M6
  `sts3215` actuator dynamics (`bam/1910_hd1910A_sts3215.json`).
- Decoupled offline experiment logging (`manifest.json`, TensorBoard, JSONL)
  from mandatory W&B connectivity.

[Apache-2.0 license text](../../../docs/licenses/Apache-2.0.txt)
