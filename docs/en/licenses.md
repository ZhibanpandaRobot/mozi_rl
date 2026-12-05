# Licenses and third-party provenance

[中文](../zh/许可与来源.md) · [Summary ledger](../../THIRD_PARTY_NOTICES.md)

Original MOZI project code and documentation are licensed under the [GNU GPL v3](../../LICENSE), copyright © 2026 MOZI contributors. Commercial use and sale are permitted under its terms. When distributing covered software, including modified versions, binaries or software bundled with a robot, distributors must comply with GPLv3, including providing the corresponding source code as required by the license. Private use alone does not require publication of source code. Third-party material retains its own terms and rights. Models and other assets require separate provenance and rights checks. The inventory below is **not** a complete transitive dependency license audit or confirmation that all assets may be redistributed.

## Third-party code included or adapted in this repository

| Component | Local use and source | Terms and outstanding checks |
| --- | --- | --- |
| [SuperMimic](https://github.com/HybridRobotics/supermimic) | `rl/tasks/supermimic/` ports and adapts upstream code for MOZI. | Apache-2.0 per the [task notice](../../rl/tasks/supermimic/THIRD_PARTY_NOTICE.md); [license text](../licenses/Apache-2.0.txt). Identify the exact upstream revision and check applicable upstream notices before release. |
| [mjlab_research](https://github.com/HybridRobotics/mjlab_research) | `rl/tasks/supermimic/utils/forward_kinematics.py` adapts its forward-kinematics implementation. | Apache-2.0 per the task notice. Identify the exact source revision and check applicable upstream notices. |
| PyTorch3D | Rotation conversions in `tools/retarget_core/motion_loader.py` are adapted from PyTorch3D. | Meta copyright and BSD terms are recorded in the file and [license text](../licenses/PyTorch3D-BSD.txt). Confirm the source revision against the retained notice. |

The SuperMimic notice also lists ControlVAE, robotic_world_model and DreamerV3 as **upstream acknowledgements**. Their appearance there alone does not establish which code was copied into this repository; check the relevant upstream history and notices when auditing the adaptations. Retain applicable copyright, license and NOTICE material and mark modifications where required; do not assume the root GPLv3 license replaces upstream terms.

## Software installed or used as dependencies

These packages are generally obtained separately through package managers or the installer rather than being vendored as source in this repository. Each package and its transitive dependencies have their own applicable licenses. The following is a functional inventory of major direct dependencies, not an exhaustive license list:

| Workflow | Components and where to find the resolved versions |
| --- | --- |
| Base tools and simulation | NumPy, ONNX Runtime, Placo, `pollen_bmi088_imu_library`, RustyPot, MuJoCo and Better Actuator Models (BAM); see [`pyproject.toml`](../../pyproject.toml) and [`uv.lock`](../../uv.lock). The uv environment does not establish that its BAM is the verified training implementation. |
| Training | PyTorch, torchvision, MuJoCo, MuJoCo Warp, Warp, mjlab, mjviser, RSL-RL, Gymnasium, ONNX, ONNX Runtime and supporting packages; see [`rl/requirements-training.txt`](../../rl/requirements-training.txt) and [`tools/set_up.sh`](../../tools/set_up.sh). These files have different scope and pins; inspect the installation actually used. |
| Motion retargeting | PyRoki, JAX/JAXlib, jaxls, yourdfpy, OpenCV, RTMLib, SMPL-X utilities and supporting packages; see the retargeting package list in `tools/set_up.sh`. The installer fetches PyRoki and jaxls from their upstream default branches when absent, not pinned commits. |
| Optional runtime tools | Some workflows refer to the separate `mozi_runtime` checkout and its dependencies; it is not distributed as part of this repository. Confirm its version and terms separately. |

For the documented training setup, [BAM is fetched](tools.md) from the official `Rhoban/bam` repository at commit `62bd8ce12154340be97e06f7f41a0ca8f116d967` (Apache-2.0); the local `bam/` directory contains parameter profiles, not that source package. Verify the license and redistribution rights for the actual BAM source, including its own upstream notices. Installing a dependency does not change its license.

### Additional acquisition and provenance details

- `tools/set_up.sh` installs [PyRoki](https://github.com/chungmin99/pyroki) and [jaxls](https://github.com/brentyi/jaxls) from GitHub if their modules are missing; if they are already installed, the existing installation is used. Record the actual commit or package version and check each project's own license and notices.
- The installer can download Miniconda from Anaconda or a mirror, and obtains PyTorch wheels from the selected PyTorch index. CUDA installations can include NVIDIA runtime packages. These are separately obtained distributions; review their respective terms for the actual artifacts, platforms and intended redistribution.
- For BAM, the fixed revision in the setup guide identifies the **containing repository snapshot**, not a completed audit of the vendored source's original authorship, licensing or any upstream changes.
- The package metadata additionally names `stable-baselines3` and `pytest` in its train group. Other direct and transitive packages are defined by `pyproject.toml`, `uv.lock`, `rl/requirements-training.txt` and `tools/set_up.sh`; these files are inventories of different environments, not a guarantee of a single fully pinned or fully audited stack.

## Video retargeting: downloaded and separately supplied resources

`tools/retarget_core/motion_loader.py` may clone [GVHMR](https://github.com/zju3dv/GVHMR) into the local cache and download the following when they are missing:

- GVHMR `gvhmr_siga24_release.ckpt`, HMR2 `epoch=10-step=25000.ckpt` and ViTPose `vitpose-h-multi-coco.pth` from [`ryanrudes/gvhmr`](https://huggingface.co/ryanrudes/gvhmr).
- An OpenMMLab-hosted YOLOX HumanArt detector archive via RTMLib; its exact URL is defined in `motion_loader.py`.
- An optional SMPL-X neutral body model may instead be supplied by the user; see `SMPLX_NEUTRAL_PATH` in the same file.

[GVHMR's license](https://github.com/zju3dv/GVHMR/blob/main/LICENSE) describes restrictions for education, research and non-profit use. **Do not assume that its source-code terms also license every downloaded checkpoint, detector, SMPL-X model or underlying dataset.** Check each resource's own source, version, license, intended-use and redistribution conditions before use or distribution. The code clone and downloads are not pinned to immutable revisions; record the actual revisions and hashes used. Load `.pkl` files and checkpoints only from trusted sources, since deserialization may execute code.

## Repository assets requiring confirmation

The repository tracks `tools/sample_motion/hiphop_dance.pkl`, `jazz_dance.pkl` and `waacking_dance.pkl`, robot meshes and URDF/MJCF under `model/`, actuator parameter files under `bam/`, and images and videos under `docs/media/`. Their presence does **not** prove that their sources, ownership, licenses or public redistribution rights have been established. Trained weights and reference motions, if distributed separately, need their own review. A motion input supplied by a user may also involve rights in the recording and underlying content.

Before public release, maintainers must record the source, author or rights holder, version, license or written permission, attribution and permitted use for every distributed asset. Resolve these questions, or remove or replace the affected material and review Git history before publication. The present document is not a blanket license grant for these assets.

> **External motion / video takedown notice:** Sample motions and source videos (`tools/sample_motion/`), retargeted trajectories and previews (`rl/tasks/supermimic/motion_reference/`), curated run exports (`rl/runs/`), and demonstration dance videos (`docs/media/`) derived from public datasets or online footage are provided solely for **learning, research, and demonstration**. If any material infringes your copyright or other rights, please open a [GitHub Issue](../../.github/ISSUE_TEMPLATE/takedown_request.md) and maintainers will remove it promptly upon verification.

## Mixed files and license scope

For files combining MOZI contributions with independently licensed third-party work, identify the upstream work, source revision, modifications, contributors and applicable rights. Preserve upstream license texts, copyright and required notices. The root `LICENSE`, `pyproject.toml`, contribution terms and per-file identifiers must be read together; the project goal of non-commercial exploration does not override their actual license terms.

## Release review

- Inventory direct and transitive dependencies for the **actual** installed and distributed versions, including source and binary packages, CUDA-related components and optional workflows; check each package's license and notices. The lock file does not cover every installer download.
- Confirm exact upstream revisions for adapted code, preserve required license texts and notices, and document modifications as required by the applicable terms.
- Verify all model, sample, media, calibration and checkpoint rights separately. Do not distribute material with unresolved rights merely because it is already tracked in Git.
