# Tool reference

[中文](../zh/工具手册.md) · [Documentation index](index.md)

This guide covers environment installation for `mozi_rl` and the complete CLI reference for every tool under **`mozi_rl/tools/`** and **`mozi_runtime/`**.

---

## 1. Installation options and scope

The project supports **Python 3.12 only**. Using the **`mozi_train` Conda environment** is recommended—it serves training, retargeting, Sim2Sim, and sibling `mozi_runtime` packaging/testing without creating a separate `.venv`:

1. **Conda full environment (recommended)**: `tools/set_up.sh` installs the pinned CUDA PyTorch, mjlab, MuJoCo, MuJoCo Warp, PyRoki / JAX / GVHMR, BAM, and sibling `mozi_runtime` dependencies (`ahrs`, `fastapi`, `httpx`).
2. **uv base environment (lightweight tooling only)**: Installs only base dependencies locked in `uv.lock`; excludes GPU training and motion retargeting. BAM is not installed by default; the optional `sim` group (`uv sync --group sim`) installs `better-actuator-models` 1.0.2 from PyPI, not the pinned BAM commit verified for training. Keep both environments separate:
   ```bash
   uv venv --python 3.12
   uv sync --locked --no-install-project
   source .venv/bin/activate
   ```

### First-time `mozi_train` setup

Run from `mozi_rl/` on Linux (**Ubuntu 22.04 / 24.04 LTS** recommended and verified). GPU training requires an NVIDIA GPU and working `nvidia-smi`. For URDF conversion, CPU replay, and unit tests only, pass `--cuda cpu --skip-retarget`.

If `curl` (or an H.264-capable MP4 player for retargeting previews) is not yet installed on your Linux system, install the base prerequisites first:

```bash
# Ubuntu / Debian: install curl and base archive tools (plus optional mpv for playing preview .mp4 files)
sudo apt-get update && sudo apt-get install -y curl git tar mpv
```

*(On other distros, install `curl` via your package manager, e.g. Fedora/RHEL: `sudo dnf install -y curl`; Arch: `sudo pacman -S curl`.)*

Fetch the pinned BAM source from the official [Rhoban/bam](https://github.com/Rhoban/bam/tree/62bd8ce12154340be97e06f7f41a0ca8f116d967) repository with `curl` (verified for SuperMimic, walk and standup):

```bash
BAM_REV=62bd8ce12154340be97e06f7f41a0ca8f116d967
BAM_CACHE="$HOME/.cache/mozi"
mkdir -p "$BAM_CACHE"
curl --fail --location --retry 2 "https://codeload.github.com/Rhoban/bam/tar.gz/$BAM_REV" -o "$BAM_CACHE/bam-$BAM_REV.tar.gz"
tar -xzf "$BAM_CACHE/bam-$BAM_REV.tar.gz" -C "$BAM_CACHE"
export BAM_SRC="$BAM_CACHE/bam-$BAM_REV"

bash tools/set_up.sh --bam-src "$BAM_SRC"
conda activate mozi_train
python -m rl.scripts.doctor --require-bam
```

### Environment files — source-of-truth boundary

| File | Role | Included scope |
| --- | --- | --- |
| `tools/set_up.sh` | **Primary full-environment installer** (`conda mozi_train`) | CUDA PyTorch, `mjlab`, MuJoCo, MuJoCo Warp, PyRoki/JAX/GVHMR, pinned BAM (`--bam-src`), and sibling `mozi_runtime` runtime deps. |
| `rl/requirements-training.txt` | **Pinned GPU training dependency list** | Version manifest consumed/verified alongside `set_up.sh`. |
| `pyproject.toml` + `uv.lock` | **Lightweight base package & dev lockfile** | Base Python 3.12 tooling/CI metadata; excludes GPU training and GVHMR retargeting. The optional `sim` group locks `better-actuator-models` 1.0.2 from PyPI, not the pinned BAM commit verified for training. |

---

## 2. Tool overview

### `mozi_rl/tools/` & preflight (run from `mozi_rl/` with `mozi_train` active)

| Tool | Purpose | Input → Output |
| --- | --- | --- |
| `python -m rl.scripts.doctor` | Read-only environment & MOZI V1.1 MJCF preflight (`--require-bam`, `--walk-standup`) | Local env → JSON summary (mass, 19 DoF, BAM/CUDA versions) |
| `tools/set_up.sh` | Install or verify the `mozi_train` Conda environment (incl. `mozi_runtime` deps) | `--bam-src` → Conda environment + activation hooks |
| `tools/urdf2xml.py` | Convert robot URDF to MuJoCo MJCF with BAM joint dynamics and floor scene | `model/urdf/*.urdf` → `rl/exports/urdf2xml/robot_*.xml` + `scene_*.xml` |
| `tools/motion_retarget.py` | Multi-format motion retargeting (implemented under `tools/retarget_core/`) | `.mp4`/`.bvh`/`.pkl`/`.npz` → `rl/tasks/supermimic/motion_reference/<name>/` |
| `tools/train_supermimic.py` | Launch SuperMimic GPU imitation training and ONNX export | `motion_reference/<name>/<name>.npz` → `rl/runs/<name>/<timestamp>/` |
| `python -m rl.scripts.train --task walk --train` | Walk PPO scratch/continuation training; omit `--train` for checkpoint checks/export | Checkpoint or random initialization → run directory, `checkpoint.pt`, `export/policy.json` |
| `python -m rl.tasks.walk.accept` | CPU walk acceptance: 20 graded cases × latency profiles × ankle gaps, plus a kick test | Walk ONNX → `report.md`, `summary.md`, `kick.md` |
| `python -m rl.scripts.train --task standup` | Standup DAgger training, batch evaluation and student export | Teachers, student initialization and pose libraries → `standup.pt`, `standup.onnx` or evaluation JSON |
| `tools/sim2sim.py` | Native MuJoCo + BAM replay and Sim2Real perturbation stress gate | `policy.json` / `--motion_name` → 3D viewer or JSON reports |
| `tools/sysid_capture.py` | Offline actuator response comparison using UNO Q capture JSONL | UNO Q `capture_*.jsonl` → residual telemetry |

*(Note: `tools/_run_picker.py` and `tools/_sim_policy.py` are internal helper modules imported by the CLIs above.)*

### `mozi_runtime/` toolchain (run from `mozi_runtime/` with `mozi_train` active)

| Tool | Purpose | Input → Output |
| --- | --- | --- |
| `tools/deploy_policy.py` | Verify training/stress reports, stage `golden.npz` bundles, upload atomically over SSH, and hot-reload | `policy.json` / run dir / motion name → board `python/mozi/models/<name>/` |
| `python -m mozi.capture_analysis.first_policy` | Replay the first recorded policy tick offline | Diagnostics JSON / capture JSONL + `walk.onnx` → comparison report |
| `python -m mozi.capture_analysis.latency` | Analyze host/MCU timing, jitter, and dropped frames offline | `latency`-profile capture JSONL → summary / JSON |
| `sketch/support/prepare-bridge.py` | Locate and patch pinned Arduino RouterBridge & RPClite libraries (with `bridge_patch.py`) | Arduino verbose build log or library dirs → patched headers + `.original` backups |
| `sketch/support/router-2m.sh` | Board provisioning only: configure UNO Q internal router serial link to 2 Mbps | UNO Q router service config → backed up & switched to 2 Mbps |

---

## 3. `mozi_rl/tools/` detailed usage

### 1. `tools/set_up.sh` — Environment setup and dry-run

```bash
bash tools/set_up.sh --dry-run                       # Inspect Conda, GPU/CUDA, BAM, and plan only
bash tools/set_up.sh --bam-src "$BAM_SRC"            # Full installation (auto CUDA + fastest PyPI mirror)
bash tools/set_up.sh --cuda cpu --skip-retarget --skip-bam   # CPU utilities and unit tests only
```

Key options: `-n/--env-name` (default `mozi_train`), `--cuda auto|cu128|cu126|cu130|cpu`, `--bam-src <path>`, `--skip-bam`, `--skip-retarget`, `--recreate`, `--pip-mirror auto|official|<url>`, `--dry-run`.

### 2. `tools/urdf2xml.py` — URDF to MuJoCo MJCF converter

Converts CAD URDF + STL meshes into verified MJCF with BAM joint dynamics (`armature`, `damping`, `frictionloss`), total-mass calibration, and preview scene:

```bash
# Rebuild MOZI V1.1 using top-level defaults (model/urdf → rl/exports/urdf2xml, 1.111 kg mass calibration)
python tools/urdf2xml.py

# Explicit URDF and output directory
python tools/urdf2xml.py --urdf "$URDF" --out-dir "$OUT" --preset mozi --mass 1.111 --bam-json bam/hd1910M.json
```

Key options: `--urdf`, `--mesh-dir`, `--out-dir`, `--out-name`, `--preset mozi|generic` (`generic` preserves third-party joint names), `--floating-base` / `--fixed-base`, `--mass <kg>` / `--no-mass-scale`, `--center-trunk-y auto|false|<m>`, `--bam-json` / `--no-bam-json`, `--no-scene`.

### 3. `tools/motion_retarget.py` — Multi-format motion retargeting

Supports `.mp4`/`.mov`/`.avi`/`.mkv`/`.webm` (GVHMR video pose estimation), `.bvh` (mocap skeleton), `.pkl` (AIST++ COCO-17 3D keypoints), and `.npz` (3D keypoint arrays). Writes outputs to `rl/tasks/supermimic/motion_reference/<motion_name>/` (`<name>.npz`, `<name>.mp4` preview, and `<name>.report.json`):

```bash
# Retarget an explicit source file
python tools/motion_retarget.py "$INPUT_MOTION" --motion_name demo

# Pick interactively from tools/sample_motion/
python tools/motion_retarget.py --dir tools/sample_motion

# Crop clip, tune speed, and configure endpoint transitions
python tools/motion_retarget.py "$INPUT_MOTION" --motion_name demo \
  --start 1.5 --duration 8.0 --speed 0.80 --loop-mode stand --pad-s 0.8 --arm-boost 1.0
```

Key options: `--motion_name / -n`, `--dir`, `--out-root`, `--start / -s`, `--duration / -d`, `--min-duration` (tiles clips < 3 s, default `10.5` s), `--speed` (default `0.85`), `--head-mode track|zero`, `--loop-mode stand|cycle|none`, `--pad-s`, `--arm-boost`, `--fps` (default `50.0`), `--device auto|cuda|cpu`, `--moving-cam`, `--no-auto-repair`, `--no-preview`.

### 4. `tools/train_supermimic.py` — SuperMimic training and ONNX export

Reads `rl/tasks/supermimic/motion_reference/<motion_name>/<motion_name>.npz` and writes checkpoints, `policy.onnx`, and `policy.json` to `rl/runs/<motion_name>/<YYYYMMDD_HHMMSS>/`:

```bash
python tools/train_supermimic.py --motion_name demo --dry-run          # Resolve config without allocating a GPU
python tools/train_supermimic.py --motion_name demo                    # Foreground run
python tools/train_supermimic.py --motion_name demo --tmux             # Check VRAM and launch in tmux
python tools/train_supermimic.py --motion_name demo --iterations 4000 --num-envs 2048 --no-cyclic
```

Key options: `--motion_name / -n`, `--motion` (explicit `.npz` path), `--run-dir`, `--iterations`, `--num-envs`, `--save-interval`, `--cyclic` / `--no-cyclic` (default `--cyclic`), `--kp-legs`, `--kp-others`, `--delay-min-lag` / `--delay-max-lag` / `--delay-nominal-lag` (1 substep = 4 ms), `--resume <dir>`, `--load-world-model <ckpt>`, `--tmux`, `--min-free-vram-gb` (default `6.0`), `--dry-run`.

### 5. `tools/sim2sim.py` — MuJoCo replay and Sim2Real stress gate

Unified simulation entry dispatching both `playback` and `velocity` actors from `--policy "$POLICY_JSON"`:

```bash
# SuperMimic motion: 3D viewer / headless replay / full stress gate
python tools/sim2sim.py --policy "$POLICY_JSON"
python tools/sim2sim.py --policy "$POLICY_JSON" --headless
python tools/sim2sim.py --policy "$POLICY_JSON" --stress

# Resolve latest run by motion name (pin timestamp with --run)
python tools/sim2sim.py --motion_name demo --stress

# Velocity actor (walk / standup, selected by ONNX recipe metadata): replay command and write report for --strict deployment
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 600 --command 0.1 0 0 --report "$RUN/velocity_sim2sim_report.json"
```

Key options: `--policy`, `--motion_name / -n`, `--run`, `--onnx`, `--xml`, `--bam-json`, `--headless`, `--steps`, `--speed`, `--loop-mode seamless|reset|hold`, `--delay-ms`, `--kp-legs` / `--kp-others`, `--stress`, `--stress-profile auto|lowdelay|highdelay`, `--stress-steps` (default `1050`), `--no-save-report`, `--command VX VY YAW`, `--recipe`, `--report`.

#### Walk / standup replay options

The shared CLI supports different options for different model families. The following apply to walk/standup; training and batch evaluation options are covered in the [walk](tasks/walk.md#commands-and-training-options) and [standup](tasks/standup.md#commands-and-options) guides.

| Option | Walk / standup default | Meaning |
|---|---|---|
| `--policy FILE.json` | None | Select a description bound to its ONNX; walk training writes `$RUN/export/policy.json` |
| `--onnx FILE.onnx` | None | Select ONNX directly; standup currently writes `$RUN/standup.onnx`, without a description bundle |
| `--recipe walk\|standup` | Read from ONNX | Assert the expected family; does not convert the policy |
| `--headless` | Off | Disable the 3D viewer for server replay |
| `--steps N` | `0` selects automatically | Velocity replay defaults to `600` headless steps or `10000` viewer steps; each policy step is 20 ms |
| `--command VX VY YAW` | `0.1 0 0` | Forward/lateral velocity in m/s and yaw rate in rad/s; all zeros requests standing |
| `--start home\|four-point` | `home` | HOME or four-point start; four-point requires standup |
| `--delay-ms MS` | `10` ms | Fixed native-replay transport delay, rounded to 5 ms physics ticks; separate from the measured GPU-training distribution |
| `--speed FACTOR` | `1.0` | Viewer playback speed; does not change physics dt or throttle headless replay |
| `--report FILE.json` | Print only | Also save velocity measurements to a separate `.json` file |

`--policy` cannot be combined with `--onnx`, `--motion_name` or `--run`. Walk/standup use their task-defined models, BAM and Kp: shared `--xml`, `--bam-json`, `--kp-legs` and `--kp-others` currently do not override this branch. Motion-loop options such as `--loop-mode` do not apply to velocity replay. `--stress` and its related options support SuperMimic only.

Reports contain `onnx_sha256`, `recipe`, `command`, `requested_steps`, `completed_steps`, `mean_velocity`, `mean_absolute_error`, `fell`, `recovery_steps`, `start` and `delay_ms`. These are single-robot measurements, without a full stress-gate verdict. Use standup's `--eval` reports for batch recovery success rates.

### 6. `tools/sysid_capture.py` — Offline actuator system identification

Compares recorded UNO Q `capture_*.jsonl` traces against MuJoCo/BAM actuator responses offline:

```bash
python tools/sysid_capture.py "$CAPTURE" --steps 80
python tools/sysid_capture.py "$CAPTURE" --gen 2 --steps 120
```

### 7. `python -m rl.scripts.train --task walk` — Walking training, checks and export

```bash
WALK_INPUTS="$PWD/rl/runs/walk_inputs"
RUN="rl/runs/walk_$(date +%Y%m%d_%H%M%S)"

# CPU configuration preview / GPU scratch training
python -m rl.scripts.train --task walk --train --config-only --run-dir "${RUN}_config"
python -m rl.scripts.train --task walk --train --run-dir "$RUN" --iterations 25000 --num-envs 4096

# Continue from a released checkpoint into a new directory
python -m rl.scripts.train --task walk --train --resume "$WALK_INPUTS/walk.pt" --run-dir "${RUN}_continue" --iterations 3000

# CPU checkpoint check / export into a new directory
python -m rl.scripts.train --task walk --checkpoint "$WALK_INPUTS/walk.pt" --reference-onnx "$WALK_INPUTS/walk.onnx"
python -m rl.scripts.train --task walk --checkpoint "$WALK_INPUTS/walk.pt" --export-dir "rl/exports/walk_$(date +%Y%m%d_%H%M%S)"
```

Training options: `--train`, `--run-dir`, `--resume`, `--iterations`, `--num-envs`, `--save-interval`, `--seed`, `--device`, `--fresh-optimizer`, `--config-only`. Check/export options (without `--train`): `--checkpoint`, `--reference-onnx`, `--export-dir`, `--replay-trace`, `--steps`. See the [walk guide](tasks/walk.md) for defaults, outputs and replay examples. Help is available through `--task walk --train --help` and `--task walk --help`, respectively.

### 8. `python -m rl.scripts.train --task standup` — Recovery training and evaluation

```bash
export MOZI_STANDUP_INPUTS="$PWD/rl/runs/standup_inputs"
RUN="rl/runs/standup_$(date +%Y%m%d_%H%M%S)"

# GPU DAgger training: no --train flag, and iterations are named --iters
python -m rl.scripts.train --task standup --run-dir "$RUN" --iters 1500 --num-envs 4096

# GPU mixed-recovery evaluation / walking regression without pushes
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case mixed
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case walk

# Native CPU recovery replay, walking handoff and measurements
python tools/sim2sim.py --onnx "$RUN/standup.onnx" --recipe standup --start four-point --headless --steps 600 --command 0.1 0 0 --report "$RUN/velocity_sim2sim_report.json"
```

Common options: `--run-dir`, `--init`, `--iters`, `--num-envs`, `--steps`, `--replay`, `--lr`, `--lr-end`, `--save-interval`, `--seed`, `--eval`, `--eval-case`, `--eval-seconds`, `--eval-out`, `--export`. `--init` restarts optimization rather than behaving like walk's `--resume`; `--steps` is rollout length per iteration, unlike `sim2sim.py` total replay steps. See the [standup guide](tasks/standup.md) for inputs, full defaults, loss/push settings and standalone export. Run `python -m rl.scripts.train --task standup --help` for CLI help.

---

## 4. `mozi_runtime/` tools detailed usage

Run from `mozi_runtime/` with `mozi_train` active (no `.venv` required).

### 1. `tools/deploy_policy.py` — Validate, stage, and publish policies

Accepts `policy.json`, an export directory, a motion name, or `motion/timestamp` entries (atomically replacing same-name bundles under both local and board `python/mozi/models/<name>/`):

```bash
# List locally eligible runs (add --host to also inspect board registry)
python tools/deploy_policy.py --list --dry-run

# Offline validation and staging self-test (no board connection)
python tools/deploy_policy.py "$POLICY_JSON" --strict --dry-run

# Atomic replacement locally + SSH upload to UNO Q (default user arduino, port 1024) + hot reload
python tools/deploy_policy.py "$POLICY_JSON" --strict --host "$MOZI_BOARD_HOST"

# Cyclic loop mode / multi-policy batch deployment
python tools/deploy_policy.py "$POLICY_JSON" --strict --loop --host "$MOZI_BOARD_HOST"
python tools/deploy_policy.py demo_a/20261125_100000 demo_b --host "$MOZI_BOARD_HOST"
```

Key options: `--host / --ip` (or `MOZI_BOARD_HOST`), `--user` (default `arduino`), `--password` (leave empty with SSH keys), `--port` (default `1024`), `--app-dir` (default `ArduinoApps/mozi_runtime`), `--app-id` (default `user:mozi_runtime`), `--loop` / `--no-loop`, `--strict`, `--dry-run`, `--no-restart`, `--force-restart`, `--legacy-runtime`, `--list`.

### 2. Offline capture analysis (`mozi.capture_analysis`)

```bash
# Replay first policy tick offline (63-dim walk capture + matching ONNX)
PYTHONPATH=python python -m mozi.capture_analysis.first_policy "$DIAGNOSTICS" --model python/mozi/models/walk/walk.onnx

# Host/MCU timing, latency, and drop analysis (requires latency-profile JSONL)
PYTHONPATH=python python -m mozi.capture_analysis.latency "$CAPTURE" --out latency.json
```

### 3. Firmware and serial bridge utilities (`sketch/support/`)

```bash
# 1. Locate and patch RouterBridge / RPClite from Arduino CLI verbose build log (--check verifies read-only)
python sketch/support/prepare-bridge.py --build-log /tmp/mozi-build.log
python sketch/support/prepare-bridge.py --build-log /tmp/mozi-build.log --check

# 2. On UNO Q app root only: switch internal Linux/MCU router serial link to 2 Mbps
sudo bash sketch/support/router-2m.sh
```

For full firmware flashing, IMU/servo calibration, and live web UI operation, see `mozi_runtime/docs/en/deployment.md`.
