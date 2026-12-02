# Changelog

All notable milestones for `mozi_rl` are documented here.

> **Version note:** `pyproject.toml` currently carries internal development version `0.0.2` (see [docs/en/versioning.md](docs/en/versioning.md)). Package metadata numbers do not imply prior public releases; public releases are defined by annotated Git tags and GitHub Releases.

## [Unreleased] — Initial Public Release Preparation

### Scope
- **Training repository only:** `mozi_rl` provides MOZI V1.0 robot assets (`model/`), BAM STS3215 actuator profiles (`bam/`), motion retargeting (`tools/motion_retarget.py`), SuperMimic whole-body imitation training (`tools/train_supermimic.py`), walk training (`rl/tasks/walk/`), stand-up fall recovery (`rl/tasks/standup/`), and MuJoCo Sim2Sim replay & stress gating (`tools/sim2sim.py`).
- **Companion runtime:** Real-robot execution, web UI, STM32 firmware, built-in walking weights, and SSH policy publishing live in the separate `mozi_runtime` repository (`mozi_runtime/tools/deploy_policy.py`).

### Highlights
- **MOZI V1.0 (19-DoF) SuperMimic imitation pipeline:**
  - Multi-format retargeting (`.mp4`/`.mov`/`.avi`/`.mkv`/`.webm`, `.bvh`, `.pkl`, `.npz`) with PyRoki spatio-temporal IK, anti-splay constraints, surgical skate/spin slowdown, and independent MuJoCo scoring.
  - Differentiable world-model BPTT training with graded per-joint BAM STS3215 RAM gains (`kp_fw_per_joint`), 6-DoF upper-limb tracking, dead-stop escape, and calibrated Sim2Real domain randomization.
  - Self-contained ONNX + `mozi.policy/v2` export and 13-scenario BAM M6 Sim2Sim stress gate.
- **Walk and stand-up:** Final moziv2 walk PPO recipe with staged scratch curriculum, and online DAgger stand-up student with walking handoff; exported ONNX carries `recipe=walk` / `recipe=standup` for Sim2Sim replay.
- **Documentation & open-source readiness:** Complete bilingual guides, third-party notices ledger, safety guide, Quick Start, compatibility & testing matrices, GitHub templates, and CPU CI checks.

### Tested Matrix
| Dimension | Verified environment |
| --- | --- |
| OS | Ubuntu 22.04 / 24.04 LTS (x86_64) |
| Python | 3.12 (Conda `mozi_train`) |
| GPU / CUDA | NVIDIA RTX GPU with CUDA 12.8 (`torch 2.9.1+cu128`, `onnxruntime-gpu`) |
| Simulator & BAM | MuJoCo >= 3.8, `mjlab==1.3.0`, pinned BAM (`62bd8ce1`) |

### Known Limitations
- `standup` needs local teacher checkpoints and start libraries and runtime command gating; it is not verified end-to-end on real hardware.
- Dedicated running training recipes and validated running weights are not bundled in `mozi_rl`.
- Video-to-motion retargeting downloads GVHMR / ViTPose / HMR2 checkpoints locally under their respective upstream non-commercial/research terms.
