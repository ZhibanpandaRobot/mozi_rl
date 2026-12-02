# Third-Party Notices and Asset Provenance / 第三方许可与资产来源声明

[English](docs/en/licenses.md) | [中文](docs/zh/许可与来源.md)

Original MOZI RL code and documentation are distributed under the [MIT License](LICENSE). Third-party code, external dependencies, research models, and demonstration assets remain subject to their respective upstream terms.

> **External Motion / Video Takedown Notice（外部素材免责与删除说明）:**
> Sample motion clips (`tools/sample_motion/*.pkl`, `*.bvh`, `*.mp4`), retargeted reference trajectories & previews (`rl/tasks/supermimic/motion_reference/`), curated training exports (`rl/runs/`), and demonstration GIFs (`docs/media/*.gif`) derived from online dance footage are sourced from public datasets or the internet solely for **learning, research, and technical demonstration**. They are **not** covered by the repository's MIT License. **If you believe any motion, video, or model asset infringes your copyright or other rights, please open a [GitHub Issue](.github/ISSUE_TEMPLATE/takedown_request.md) and we will remove it promptly upon verification.**
>
> 仓库中的示例动作与源视频（`tools/sample_motion/`）、重定向轨迹与预览视频（`rl/tasks/supermimic/motion_reference/`）、精选训练导出产物（`rl/runs/`）以及演示动图（`docs/media/*.gif`）均来源于公开数据集或网络，**仅用于学习、研究与技术展示**，不属于本项目 MIT 授权范围。**如有侵权，请通过 [GitHub Issue](.github/ISSUE_TEMPLATE/takedown_request.md) 联系我们，核实后将第一时间删除。**

---

## 1. Upstream Code & Algorithm Components

| Component | Upstream repository | Pinned version / commit | Local path(s) | License (SPDX) | Local modifications | Distribution |
| --- | --- | --- | --- | --- | --- | --- |
| **SuperMimic** | [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) | arXiv:2610.28480 (CoRL 2026) | `rl/tasks/supermimic/` | `Apache-2.0` ([text](docs/licenses/Apache-2.0.txt)) | Adapted to MOZI V1.0 19-DoF, BAM STS3215 actuator dynamics, `mjlab==1.3.0`, offline logging, `mozi.policy/v2` export; see [task notice](rl/tasks/supermimic/THIRD_PARTY_NOTICE.md). | Bundled (adapted) |
| **mjlab_research** | [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) | Upstream FK port | `rl/tasks/supermimic/utils/forward_kinematics.py` | `Apache-2.0` ([text](docs/licenses/Apache-2.0.txt)) | Standalone differentiable FK compatible with `mjlab==1.3.0`. | Bundled (adapted) |
| **PyTorch3D rotation utils** | [facebookresearch/pytorch3d](https://github.com/facebookresearch/pytorch3d) | Rotation conversion helpers | `tools/retarget_core/motion_loader.py` | `BSD-3-Clause` ([text](docs/licenses/PyTorch3D-BSD.txt)) | Extracted quaternion/rotation-matrix helpers for retargeting loader. | Bundled (adapted) |
| **BAM (Better Actuator Models)** | [Rhoban/bam](https://github.com/Rhoban/bam/tree/62bd8ce12154340be97e06f7f41a0ca8f116d967) | `62bd8ce12154340be97e06f7f41a0ca8f116d967` | Installed into `mozi_train` via `tools/set_up.sh --bam-src` | `Apache-2.0` ([upstream LICENSE](https://github.com/Rhoban/bam/blob/62bd8ce12154340be97e06f7f41a0ca8f116d967/LICENSE)) | Not vendored in this repo; fetched by user during setup. | User-fetched at install |
| **GVHMR + ViTPose / HMR2 / YOLOX** | [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR) | Installed via `tools/set_up.sh` | Cached locally at runtime (not committed) | Non-commercial / educational / research ([GVHMR LICENSE](https://github.com/zju3dv/GVHMR/blob/main/LICENSE)) | Optional video-to-motion backend only; **not** MIT-licensed. Pretrained checkpoints & optional SMPL-X body models carry separate upstream terms. | Downloaded locally on demand |
| **Core Python / Sim stack** | PyTorch, MuJoCo, mjlab, JAX, PyRoki, ONNX Runtime, NumPy, SciPy | Pinned in `rl/requirements-training.txt` & `uv.lock` | External environment (`conda mozi_train`) | Respective upstream licenses (BSD / Apache-2.0 / MIT) | Unmodified third-party packages. | Installed externally |

Upstream acknowledgements retained from SuperMimic (`rl/tasks/supermimic/THIRD_PARTY_NOTICE.md`): **ControlVAE** (`BSD-3-Clause`), **robotic_world_model** (`Apache-2.0`), **DreamerV3** (`MIT`).

---

## 2. Repository Assets Ledger

| Asset / Path | Type | Source & Provenance | Redistribution / Notes |
| --- | --- | --- | --- |
| `model/urdf/`, `model/mjcf/`, `model/meshes/*.STL` | Robot geometry & physics | MOZI V1.0 team-designed CAD/URDF/MJCF assets | See [model/README.md](model/README.md) for historical CAD export names (`rright_hip_roll.STL`). |
| `bam/*.json` | Actuator system-ID parameters | Team-measured MOZI STS3215 / M6 bench parameters | See [bam/README.md](bam/README.md). |
| `tools/sample_motion/*.pkl`, `*.bvh`, `*.mp4` | Reference motion samples & source videos | Derived from public dance datasets / online reference clips | Research & demo only; **contact via GitHub Issue for removal if infringing**. |
| `rl/tasks/supermimic/motion_reference/*` | Retargeted 50 Hz `.npz` trajectories & `.mp4` previews | Generated from `tools/sample_motion/` via `tools/motion_retarget.py` | Research & demo only; **contact via GitHub Issue for removal if infringing**. |
| `rl/runs/*` (curated exports) | Trained SuperMimic ONNX weights, `policy.json`, stress reports | Trained from `motion_reference/` via `tools/train_supermimic.py` | Research & demo only; **contact via GitHub Issue for removal if infringing**. |
| `docs/media/mozi_pose_*.jpg`, `mozi_assemble.jpg`, `mozi_*.png` | Robot photos & training screenshots | Team-captured hardware photos and simulation plots | Documentation use. |
| `docs/media/mozi_{shanshenbu,sidewalk,standup,long_jump}.gif` | Robot demonstration GIFs | Team-recorded MOZI demos (dance reference choreography sourced online) | Research & demo only; **contact via GitHub Issue for removal if infringing**. |
