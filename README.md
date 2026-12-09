# MOZI · Reinforcement Learning

[English](README.md) | [中文](docs/zh/索引.md)

[MOZI official website](https://www.zhibanpanda.com/mozi)

## About MOZI

MOZI is a desktop-sized bipedal humanoid robot that brings together multi-joint motion, posture sensing, intelligent policies and web-based debugging. Its compact body and integrated hardware and software architecture bring the development process from robot models and simulation to real-world operation onto the desktop, supporting technical exploration, algorithm development, education and maker projects.

The robot has 19 controllable servo joints and uses a layered Linux + MCU control architecture. Together with a local web workspace and companion simulation research project, it supports joint control, state monitoring, data collection and compatible policy execution, providing a practical foundation for kinematics, dynamics, reinforcement learning and imitation learning.

<p>
  <img src="docs/media/mozi_pose_1.jpg" alt="MOZI robot pose 1" width="32%">
  <img src="docs/media/mozi_pose_2.jpg" alt="MOZI robot pose 2" width="32%">
  <img src="docs/media/mozi_pose_3.jpg" alt="MOZI robot pose 3" width="32%">
</p>

## Training examples

**Reinforcement-learning walking:** MOZI learns a walking policy through reinforcement learning, providing an example for observing bipedal gait and studying policy training and validation.

![MOZI reinforcement-learning walking training](docs/media/mozi_rl_training.png)

**“Wandering Hero Kicks a Ball” motion imitation:** MOZI learns and performs the motion, illustrating motion imitation and tracking.

![MOZI motion imitation of Wandering Hero Kicks a Ball](docs/media/mozi_mimic_dance.png)

## Robot demos

| Walking | Stand-up |
| :---: | :---: |
| ![Walking](docs/media/mozi_walk.gif) | ![Stand-up](docs/media/mozi_standup.gif) |
| MOZI demonstrating its walking gait | MOZI getting up from the ground |

| Running | Standing long jump |
| :---: | :---: |
| <img src="docs/media/mozi_run.gif" alt="Running" width="270"> | <img src="docs/media/mozi_long_jump.gif" alt="Standing long jump" width="270"> |
| MOZI running at speed | MOZI jumping forward from a standstill |

| Side flip | Backflip |
| :---: | :---: |
| <img src="docs/media/mozi_side_flip.gif" alt="Side flip" width="270"> | <img src="docs/media/mozi_backflip.gif" alt="Backflip" width="270"> |
| MOZI performing a side flip | MOZI performing a backflip |

| Horizontal bar hang | Kick |
| :---: | :---: |
| <img src="docs/media/mozi_bar_hang.gif" alt="Horizontal bar hang" width="270"> | <img src="docs/media/mozi_leg_kick.gif" alt="Kick" width="270"> |
| MOZI hanging from a horizontal bar | MOZI demonstrating a kick |

> **External media & sample motion notice:** Sample motions (`tools/sample_motion/`), retargeted clips (`rl/tasks/supermimic/motion_reference/`), and curated run exports (`rl/runs/`) are sourced from public datasets or the internet for learning, research, and demonstration only. If any material infringes your rights, please open a [GitHub Issue](.github/ISSUE_TEMPLATE/takedown_request.md) for prompt removal.

## Quick start

> **Safety first:** Before powering a physical MOZI robot or loading external `.pkl`/checkpoint files, read the [Safety Guide](docs/en/safety.md).

### Path A: Minimal local verification (CPU, no GPU required)

Verified on **Ubuntu 22.04 / 24.04 LTS** (x86_64) + Python 3.12. Verify the MOZI V1.1 model, actuator profiles, and environment from the `mozi_rl/` root:

```bash
conda activate mozi_train   # or Python 3.12 with numpy, mujoco, pytest installed
python -m rl.scripts.doctor
python -m pytest -q rl/tasks/walk/tests/test_contract.py
```

Expected result: `doctor.py` prints JSON with `"model_id": "moziv1.1-1128"`, `"dof": 19`, `"action_dof": 19`, `"policy_dt": 0.02`, and pytest reports all tests passed.

### Path B: GPU SuperMimic training (Ubuntu 22.04 / 24.04 + NVIDIA CUDA)

Requires Linux (**Ubuntu 22.04 / 24.04 LTS** recommended and verified), Python 3.12, an NVIDIA GPU (>= 6 GB free VRAM), and the pinned BAM source (`62bd8ce1`; full install steps in [Tool Reference](docs/en/tools.md)):

```bash
conda activate mozi_train
python -m rl.scripts.doctor --require-bam
python tools/motion_retarget.py tools/sample_motion/hiphop_dance.pkl --motion_name hiphop_demo
python tools/train_supermimic.py --motion_name hiphop_demo
```

Training outputs `policy.onnx` and `policy.json` under `rl/runs/hiphop_demo/<timestamp>/`, which can then be verified with `tools/sim2sim.py --policy "$POLICY_JSON" --stress`.

## This repository

This repository (`mozi_rl`) is the **offline simulation, retargeting, and RL training repository** for MOZI. Real-robot execution, web UI, STM32 firmware, the built-in walking weights (`python/mozi/models/walk/`), and SSH policy publishing (`tools/deploy_policy.py`) live in the separate companion **`mozi_runtime`** repository (placed side by side at `../mozi_runtime/`).

### Task maturity & compatibility matrix

| Task | Robot model | Actuator / BAM | Training | Sim2Sim | Real hardware | Guide |
| --- | --- | --- | --- | --- | --- | --- |
| **SuperMimic dance / imitation** | MOZI V1.1 (19-DoF) | HD1910M (`bam/hd1910M.json`, pinned `62bd8ce1`) | Verified (GPU) | Verified (13-scenario stress) | Verified via `mozi_runtime` | [Dance](docs/en/tasks/dance.md) |
| **Walk** | MOZI V1.1 | HD1910M (`bam/hd1910M.json`) | PPO from scratch or continuation (GPU) | `recipe=walk` replay | Export to `mozi_runtime` | [Walk](docs/en/tasks/walk.md) |
| **Run** | MOZI V1.1 | External / custom | No dedicated recipe bundled | Evaluation supported | Separate `run.onnx` in `mozi_runtime` | [Run](docs/en/tasks/run.md) |
| **Stand-up** | MOZI V1.1 | HD1910M (`bam/hd1910M.json`) | Online DAgger with walk and get-up teachers (GPU) | `recipe=standup` replay | Requires runtime command gating | [Stand-up](docs/en/tasks/standup.md) |

### Entry points overview

| Goal | Recommended entry point | Status | GPU required |
| --- | --- | --- | --- |
| Environment & model preflight | `python -m rl.scripts.doctor` | Primary | No (reports GPU if present) |
| Motion retargeting (video / BVH / PKL / NPZ) | `python tools/motion_retarget.py` | Primary | Recommended for `.mp4` (GVHMR) |
| SuperMimic imitation training | `python tools/train_supermimic.py` | Primary | Yes |
| Walk / stand-up training | `python -m rl.scripts.train --task walk --train` / `--task standup` | Primary | Yes |
| MuJoCo Sim2Sim replay & stress gate | `python tools/sim2sim.py --policy "$POLICY_JSON"` | Primary | No (CPU MuJoCo) |
| Training shell wrappers | `rl/run.sh`, `rl/scripts/run.sh` | Task wrappers | Yes |

See the [Tool reference](docs/en/tools.md), [Robot model & policy contract](model/README.md), [Safety guide](docs/en/safety.md), [Third-party notices](THIRD_PARTY_NOTICES.md), and [Training dependencies](rl/requirements-training.txt).

[Documentation index](docs/en/index.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Versioning](docs/en/versioning.md) · [Contributing](CONTRIBUTING.md)

## Repository layout

```text
mozi_rl/
├── .github/                 Issue/PR templates and CI workflow
├── bam/                     Actuator parameter profiles
├── docs/
│   ├── en/                  English guides (tasks, tools, safety, licenses)
│   ├── zh/                  Chinese guides
│   ├── licenses/            Third-party license texts
│   └── media/               Documentation images and videos
├── model/                   MOZI V1.1 MJCF, URDF, meshes and contract README
├── rl/
│   ├── core/                Shared reinforcement-learning components
│   ├── scripts/             Preflight (`doctor.py`), training and evaluation scripts
│   └── tasks/               SuperMimic, walk and stand-up tasks
├── tools/                   Setup, retargeting, training and Sim2Sim CLI tools
├── CHANGELOG.md             Release notes and tested matrix
├── SECURITY.md              Vulnerability reporting and input security
├── THIRD_PARTY_NOTICES.md   Upstream code and asset provenance ledger
├── pyproject.toml           Project metadata, base dependencies and Ruff config
└── uv.lock                  Locked base dependencies
```

## Licensing

Original MOZI project code and documentation are licensed under the [GNU GPL v3](LICENSE), copyright © 2026 MOZI contributors. Commercial use and sale are permitted under its terms. When distributing covered software, including modified versions, binaries or software bundled with a robot, distributors must comply with GPLv3, including providing the corresponding source code as required by the license. Private use alone does not require publication of source code.

**Original 3D models are for non-commercial use only.** Selling model files, commercial manufacturing, paid printing, and selling printed parts or robot kits require prior written permission from the rights holders.

Third-party software, models and other material retain their own licenses or permissions; MOZI does not add restrictions to rights already granted by their respective rights holders. Robot models, motions, media and weights require separate provenance and rights checks. Do not assume an asset can be redistributed or used commercially merely because it is present in this repository. See [licenses and third-party provenance](docs/en/licenses.md) for sources and applicable checks.

Hardware users must independently verify the configuration and safety conditions. See [contributing](CONTRIBUTING.md) and the [security policy](SECURITY.md).
