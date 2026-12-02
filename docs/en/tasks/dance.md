# Dance with SuperMimic

[中文](../../zh/tasks/舞蹈.md) · [Documentation index](../index.md)

This guide covers the complete workflow from any supported reference motion file (video, BVH mocap, or 3D keypoint PKL/NPZ) through **retargeting → preview inspection → SuperMimic training → Sim2Sim replay and stress gating → UNO Q deployment → live robot playback**.

```mermaid
flowchart LR
    Src["Reference motion<br>.mp4 / .bvh / .pkl / .npz"] --> Retarget["1. Retargeting<br>tools/motion_retarget.py"]
    Retarget --> Ref["motion_reference/&lt;name&gt;/<br>.npz + .mp4 preview + .report.json"]
    Ref --> Train["2. SuperMimic training<br>tools/train_supermimic.py"]
    Train --> Run["rl/runs/&lt;name&gt;/&lt;timestamp&gt;/<br>policy.onnx + policy.json"]
    Run --> Sim["3. Sim2Sim & stress gate<br>tools/sim2sim.py --stress"]
    Sim --> Deploy["4. Package & publish<br>mozi_runtime/tools/deploy_policy.py"]
    Deploy --> Board["5. Run on UNO Q<br>Web UI :1024 Playback"]
```

---

## 1. Prepare the environment

Start at the `mozi_rl/` repository root on Linux (**Ubuntu 22.04 / 24.04 LTS** recommended and verified). For first-time setup, fetch the pinned BAM source and create the `mozi_train` Conda environment as documented in the [tool reference](../tools.md) (it already includes training, retargeting, and sibling `mozi_runtime` deployment dependencies—no separate `.venv` is required):

```bash
bash tools/set_up.sh --bam-src "$BAM_SRC"
conda activate mozi_train
```

For subsequent sessions, simply run `conda activate mozi_train`.

---

## 2. Prepare a reference motion (supported file formats)

`tools/motion_retarget.py` dispatches inputs automatically via `tools/retarget_core/loaders.py` and supports four source formats:

| Format | Extensions | Notes and prerequisites |
| --- | --- | --- |
| **Monocular human video** | `.mp4` `.mov` `.avi` `.mkv` `.webm` | GVHMR estimates 3D human motion and foot contacts before PyRoki retargets to MOZI. First run requires network access or a local cache (`MOZI_GVHMR_DIR` and `MOZI_GVHMR_CKPT_DIR`). Pass `--moving-cam` if the camera tracks or pans. |
| **BVH mocap skeleton** | `.bvh` | Parses joint hierarchies, detects units (mm / cm / m), and auto-maps common naming schemes (Mixamo / CMU / standard English joint names) to the 18 canonical human landmarks. |
| **3D keypoint Pickle** | `.pkl` | AIST++-style dictionary containing `keypoints3d_optim` or `keypoints3d` with `(T, 17, 3)` COCO-17 3D keypoints (default 60 Hz). Ready-to-use samples are bundled under `tools/sample_motion/` (`hiphop_dance.pkl`, `jazz_dance.pkl`, `waacking_dance.pkl`). |
| **3D keypoint NPZ** | `.npz` | NumPy archive containing `keypoints3d_optim`, `keypoints3d`, `joints3d`, or `positions` (`(T, 17, 3)` COCO-17 or `(T, 18, 3)` canonical landmarks), plus optional `fps` (default 30 Hz). |

You can pass any absolute/relative file path directly or place files under `tools/sample_motion/` (running with no positional path opens an interactive selector over `tools/sample_motion/`).

> **Safety & provenance note:**
> - **Untrusted inputs:** `.pkl` files use Python `pickle` and video retargeting loads upstream GVHMR checkpoints with `weights_only=False`; only load files from trusted sources (see [Safety Guide](../safety.md)).
> - **External sample attribution:** Bundled `.pkl` samples (`tools/sample_motion/*.pkl`) and online video references are sourced from public datasets or the internet for learning, research, and demonstration only. If any material infringes your rights, please open a [GitHub Issue](../../../.github/ISSUE_TEMPLATE/takedown_request.md) for prompt removal.

---

## 3. Retarget and inspect the outputs

### Run retargeting

Test immediately with a bundled sample (copy-paste ready):

```bash
MOTION=hiphop_demo
python tools/motion_retarget.py tools/sample_motion/hiphop_dance.pkl --motion_name "$MOTION"
```

Or retarget your own `.mp4` / `.bvh` / `.npz` / `.pkl` file:

```bash
MOTION=my_dance
python tools/motion_retarget.py /path/to/my_dance.mp4 --motion_name "$MOTION"
```

Common tuning options (full list in the [tool reference](../tools.md)):

- `--start 2.0 --duration 8.0`: Crop an 8 s window starting at 2 s (`--duration <= 0` keeps through the end).
- `--speed 0.85`: Tempo multiplier (default `0.85`; lower e.g. to `0.75` if torque utilization is tight).
- `--loop-mode stand|cycle|none`: Endpoint transition mode; default `stand` adds `--pad-s 0.8` s standing ramps at both ends; use `cycle` for continuous loops.
- `--min-duration 12.8`: Automatically tiles clips shorter than 3 s to at least this length (`0` disables tiling).
- `--head-mode track|zero`: Track source head yaw (default `track`) or lock to zero (`zero`).
- `--arm-boost 1.0`: Scale upper-body/head expressiveness.
- `--moving-cam`: Enable moving-camera recovery in GVHMR for panning/tracking videos.
- `--no-preview`: Export `.npz` only without rendering the preview MP4.

### Where to inspect retargeting outputs

Outputs are written by default to **`rl/tasks/supermimic/motion_reference/<motion_name>/`** (override with `--out-root`):

| File | Purpose |
| --- | --- |
| `<motion_name>.npz` | 50 Hz 19-DoF MOZI V1.0 reference trajectory read during training. |
| `<motion_name>.mp4` | **Visual comparison preview** showing the source motion alongside the retargeted MOZI V1.0 MuJoCo render and quality overlay. |
| `<motion_name>.report.json` | Detailed quality report (overall score, red-line violations, foot slip, joint speeds, torque utilization, foot-lift heights). |

Review the preview and report (default Linux desktop players often lack H.264 codecs and may fail to play `.mp4` files; installing `mpv`, `vlc`, or `ffmpeg` is recommended):

```bash
# 1) If your system cannot play .mp4 directly, install a player (Ubuntu / Debian, pick one)
sudo apt-get update && sudo apt-get install -y mpv      # Lightweight & recommended (supports loop + frame stepping)
# sudo apt-get install -y vlc                           # Full GUI player with bundled codecs
# sudo apt-get install -y ffmpeg                        # Includes ffplay and transcoding tools

# 2) Inspect outputs and play the retargeting preview
REF="rl/tasks/supermimic/motion_reference/$MOTION"
ls -lh "$REF"
mpv --loop "$REF/$MOTION.mp4"       # Space to pause; '.' and ',' step frame-by-frame to inspect foot slip
# vlc "$REF/$MOTION.mp4"            # Using VLC
# ffplay -loop 0 "$REF/$MOTION.mp4" # Using ffplay
# xdg-open "$REF/$MOTION.mp4"       # System default player (requires H.264 codecs)
```

> **Headless server & codec troubleshooting:**
> - On headless machines, copy the file to your local desktop (`scp <user>@<host>:~/mozi/mozi_rl/rl/tasks/supermimic/motion_reference/$MOTION/$MOTION.mp4 .`) and open it with [VLC](https://www.videolan.org/vlc/), or download it via VS Code Remote.
> - If a player opens a black screen or reports an unsupported pixel format, transcode to universal `yuv420p` H.264: `ffmpeg -i "$REF/$MOTION.mp4" -c:v libx264 -pix_fmt yuv420p "$REF/${MOTION}_compat.mp4"`.

**What to verify**: check for (1) stance-foot slip, (2) arm/leg self-collisions or torso penetration, (3) foot-lift clearance matching the source while maintaining balance, (4) clean start/end standing or loop transitions, and (5) zero red-line flags in the terminal summary / `.report.json`. Automatic two-pass and Froude tempo repair are enabled by default; adjust `--speed`, `--start`, `--duration`, `--loop-mode`, or `--arm-boost` and re-check if needed.

---

## 4. Train with SuperMimic and inspect artifacts

### Dry-run and launch training

Verify the resolved configuration and motion path first without allocating a GPU:

```bash
python tools/train_supermimic.py --motion_name "$MOTION" --dry-run
```

Start a fresh run directory (omitting `--run-dir` automatically creates `rl/runs/<motion_name>/<YYYYMMDD_HHMMSS>/`):

```bash
RUN="$PWD/rl/runs/$MOTION/$(date +%Y%m%d_%H%M%S)"
python tools/train_supermimic.py --motion_name "$MOTION" --run-dir "$RUN"
POLICY_JSON="$RUN/policy.json"
```

For long runs over SSH, pass `--tmux` to check free VRAM (default `>= 6.0 GiB`) and launch inside a detached tmux session:

```bash
python tools/train_supermimic.py --motion_name "$MOTION" --tmux
```

Key flags and config locations:

- `--iterations` / `--num-envs`: Override training iterations and vectorized environment count.
- `--cyclic` / `--no-cyclic`: Enable or disable seamless cyclic looping metadata (default `--cyclic`).
- `--kp-legs` / `--kp-others`: Override BAM firmware Kp for the 12 leg joints vs. 7 arm+head joints.
- `--resume <dir>` / `--load-world-model <ckpt>`: Resume a run or reuse a pretrained world model.
- Modular configuration files: recipes live in `rl/tasks/supermimic/recipes.py`; detailed configs live under `rl/tasks/supermimic/configs/` (`train_cfg.py`, `asset_cfg.py`, `actuator_cfg.py`, `randomization_cfg.py`, `reward_cfg.py`).

### Where training outputs live

Each run writes to **`rl/runs/<motion_name>/<timestamp>/`**:

- `policy.onnx` and `policy.json`: Exported ONNX weights and `mozi.policy/v2` descriptor (single entry point for Sim2Sim and deployment).
- `policy_contract.json`, `manifest.json`, `motor.json`, `status.json`: Export contract, source hashes, actuator metadata, and training status.
- `metrics.jsonl` and TensorBoard event files: Inspect curves with `tensorboard --logdir "rl/runs/$MOTION"`.

### Reference training baseline

| Item | Typical value (MOZI V1.0 SuperMimic) |
| --- | --- |
| Robot / actuator | MOZI V1.0 (19-DoF), STS3215 (`bam/1910_hd1910A_sts3215.json`, graded per-joint RAM Kp) |
| Hardware & VRAM | Single NVIDIA GPU (>= 6 GiB free VRAM; validated on RTX 5090 / RTX 4090 class) |
| Iterations | Quick smoke test: `--iterations 200`; full deployable run: `4500`–`5000` iterations |
| Acceptance target | `tools/sim2sim.py --policy "$POLICY_JSON" --stress` passing `13/13` scenarios (0 falls) |

---

## 5. Run Sim2Sim replay and Sim2Real stress tests

Use native MuJoCo + BAM to replay and stress-test `POLICY_JSON` (or pass `--motion_name "$MOTION"` to auto-pick the latest run, and `--run <timestamp>` for a specific historical run):

```bash
# 1. Desktop 3D viewer to visually verify motion fidelity and balance
python tools/sim2sim.py --policy "$POLICY_JSON"

# 2. Headless nominal replay across the full clip
python tools/sim2sim.py --policy "$POLICY_JSON" --headless

# 3. Pre-hardware Sim2Real perturbation stress gate (required for --strict deployment)
python tools/sim2sim.py --policy "$POLICY_JSON" --stress
```

`--stress` evaluates actuator delay jitter, dropped commands, low battery voltage, hard floor contact, inertia mismatch, and IMU tilt/bias perturbations—checking falls, joint MAE, high-frequency command chatter (`HF4`, `ddq95`), and foot lift. It writes `sim2real_stress_report.json` and `.provenance.json` (bound to the ONNX hash and iteration) beside the policy.

---

## 6. Deploy to the UNO Q robot

Keep `mozi_rl/` and `mozi_runtime/` side by side and run the publisher directly in the active `mozi_train` Conda environment (no `.venv` required). Set `MOZI_BOARD_HOST` to the UNO Q hostname or IP:

```bash
export MOZI_BOARD_HOST="<UNO-Q-host-or-IP>"

# 1. Offline validation and packaging check (verifies stress report, digests, and golden.npz parity)
python ../mozi_runtime/tools/deploy_policy.py "$POLICY_JSON" --strict --dry-run

# 2. Disarm the robot in the web UI, then upload atomically over SSH and hot-reload
python ../mozi_runtime/tools/deploy_policy.py "$POLICY_JSON" --strict --host "$MOZI_BOARD_HOST"
```

Useful deployment options:

- `--loop`: Build a repeating bundle for a policy trained with `--cyclic` (default is safe single-pass playback).
- `--list --dry-run`: List all locally eligible motion runs ready for deployment.
- `--no-restart`: Upload only; reload later from the board UI.
- `--legacy-runtime`: Generate a bundle compatible with older board policy readers.

The publisher atomically replaces the same-name bundle under both local `mozi_runtime/python/mozi/models/<name>/` and board `python/mozi/models/<name>/` (folding actuator gains and delays into `policy.json` without copying redundant training files), triggers `POST /api/policies/reload` for zero-downtime hot reload, and verifies registration via `/api/status`.

---

## 7. Run the policy on the physical robot

> **Safety:** Support or suspend the robot and keep an independent hardware emergency power cutoff ready before energizing motors or starting motion. Software disarm is not a hardware emergency stop.

1. **Open the control studio**: Navigate to `http://<UNO-Q-host-or-IP>:1024` in a browser (for first-time firmware flashing and IMU/servo calibration, see `mozi_runtime/docs/en/deployment.md`).
2. **Check readiness (Tab `01` Overview / `04` Diagnostics)**: Confirm `19 / 19` servos online, fresh feedback, loaded IMU calibrations (`complete` or `loaded`), and passing MCU preflight.
3. **Enter neutral pose (Tab `02` Motion Control → `01 / ARM & POLICY`)**:
   - Support the robot upright and click **Neutral / Arm (`① 默认姿态 / 使能`)**. Wait for the 2 s ramp to complete with zero `play_blockers`.
4. **Start motion playback (`03 / POLICY PLAYBACK`)**:
   - Choose the deployed policy from the motion dropdown (if uploaded with `--no-restart`, disarm and click Hot Reload first).
   - Click **Start Playback (`▶ 开始播放`)**:
     - The robot smoothly ramps from its measured joint pose to frame 0, settles briefly, applies any split RAM gains declared by the policy over `MZG1` (zero EEPROM wear), and executes at 50 Hz.
     - Sustained attitude violations abort playback into safe hold (`HOLD`).
     - Non-cyclic clips hold their final pose upon completion; cyclic clips continue until you click **Stop & Hold**. Explicitly select **Neutral** to return to the standing pose.
5. **Emergency stop**: Press **`Esc`** or click **Disarm (`立即卸力`)** at any time to cut torque immediately and restore EEPROM default servo gains.
