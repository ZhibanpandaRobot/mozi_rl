# Walk

[中文](../../zh/tasks/行走.md) · [Documentation index](../index.md)

This page is for users who have just cloned the repository. It covers how to replay the bundled walk policy, train your own policy and replay it, and finally export it for deployment.

The walk actor takes 63 inputs, the critic takes 80, and the policy outputs 18 joint actions mapped by joint name. The head stays at HOME.

## 1. Setup

Run every command from the repository root `mozi_rl/` with the training environment active (see [Quick start](../../../README.md#quick-start) for installation):

```bash
conda activate mozi_train
WALK_INPUTS="$PWD/rl/runs/walk_inputs"
```

The repository ships the released walk policy in `rl/runs/walk_inputs/`, so it is ready to use after cloning:

| File | Content |
|---|---|
| `walk.pt` | Released walk checkpoint (actor, critic and optimizer state), used for export and continuation |
| `walk.onnx` | Original reference export of the same checkpoint, used to check new exports |

Walk training, replay and `sim2sim.py` all use the MOZI V1.1 body `model/mjcf/robot_moziv1.1.xml` (total mass 1.111 kg).

Where to run:

| Operation | Device |
|---|---|
| Export, checkpoint checks, MuJoCo replay, unit tests | CPU |
| PPO training | NVIDIA GPU (Linux) |

## 2. Replay the bundled policy

`tools/sim2sim.py` reads the `policy.json` in an export bundle. The bundled `walk.onnx` uses an older format without the replay metadata, so export once from `walk.pt` first:

```bash
OUT="$PWD/rl/exports/walk_$(date +%Y%m%d_%H%M%S)"
python -m rl.scripts.train --task walk --checkpoint "$WALK_INPUTS/walk.pt" --reference-onnx "$WALK_INPUTS/walk.onnx" --export-dir "$OUT"
POLICY_JSON="$OUT/policy.json"
```

The export compares the new ONNX against the reference ONNX and requires a maximum absolute action error below `1e-4`. On success, `$OUT/` contains `walk.onnx`, `policy.json` and `policy_contract.json`.

Then replay it. `--command vx vy yaw_rate` sets forward velocity (m/s), lateral velocity (m/s) and yaw rate (rad/s):

```bash
# 3D viewer: walk forward at 0.1 m/s
python tools/sim2sim.py --policy "$POLICY_JSON" --recipe walk --command 0.1 0 0

# Headless (no window, suitable for servers): forward with a report / standing still
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 600 --command 0.1 0 0 --report "$OUT/velocity_sim2sim_report.json"
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 600 --command 0 0 0

# Lateral / turning
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 600 --command 0 0.1 0
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 600 --command 0 0 0.3
```

`--recipe walk` confirms that a walk policy was loaded and can be omitted. Each step is 20 ms, so 600 steps is about 12 seconds. See [walk / standup replay options](../tools.md#walk--standup-replay-options) for delay, playback speed, report fields and other options.

To check the weights quickly without an export bundle, run the CPU trace replay instead:

```bash
python -m rl.scripts.train --task walk --checkpoint "$WALK_INPUTS/walk.pt" --reference-onnx "$WALK_INPUTS/walk.onnx" --replay-trace "$(mktemp -d)/walk.npz"
```

## 3. Train your own policy

Training requires a GPU. Each run needs a `--run-dir` that **does not exist yet**. Choose one of the following:

```bash
RUN="rl/runs/walk_$(date +%Y%m%d_%H%M%S)"

# Option 1: continue from the released policy (adds 3000 iterations by default; faster)
python -m rl.scripts.train --task walk --train --resume "$WALK_INPUTS/walk.pt" --run-dir "$RUN" --iterations 3000

# Option 2: train from scratch (25000 iterations by default)
python -m rl.scripts.train --task walk --train --run-dir "$RUN" --num-envs 4096 --iterations 25000 --seed 42
```

- **Continuation** loads the actor, critic and Adam state. When continuing from the released checkpoint for the first time, the exploration standard deviation is set to 0.07, as in the original recipe. Add `--fresh-optimizer` to keep the networks and start with a new optimizer.
- **Scratch training** uses the gated gait curriculum and adds features in stages A–E:
  - A (from iteration 0): basic gait
  - B (from 11,000): gait refinement and ankle clearance
  - C (from 14,000): turning and stance-foot terms
  - D (from 17,000): smoothing and stance width
  - E (from 20,000): slow and pure lateral commands
- Reduce `--num-envs` if you run out of GPU memory.
- Add `--config-only` to write the configuration and source snapshots without creating a simulation environment, so you can check the configuration before training. The full training dependencies are still required.

After training, the run directory contains:

| Path | Content |
|---|---|
| `$RUN/checkpoint.pt` | Final weights; can be passed to `--resume` again |
| `$RUN/export/` | Final export bundle (`walk.onnx`, `policy.json`, …), ready to replay or deploy |
| `$RUN/manifest.json`, `env.yaml`, `agent.yaml` | Resolved configuration, source snapshots and asset hashes for the run |
| Intermediate checkpoints | Saved every `--save-interval` iterations |

### Training options

| Option | Default | Meaning |
|---|---|---|
| `--train` | Must be given | Enter PPO training; without it, the export/check entry runs |
| `--run-dir PATH` | Required | New output directory; must not exist |
| `--resume FILE.pt` | None | Starting checkpoint; newer checkpoints also restore curriculum progress |
| `--iterations N` | Scratch `25000`; continuation `3000` | Iterations in this invocation; added on top when continuing |
| `--num-envs N` | `4096` | Parallel simulation environments |
| `--save-interval N` | `250` | Checkpoint interval in iterations |
| `--seed N` | `42` | Random seed |
| `--device DEVICE` | `cuda:0` | Training device, for example `cuda:1` |
| `--fresh-optimizer` | Off | Create new Adam state when continuing |
| `--config-only` | Off | Write configuration and snapshots, then exit |

Reward weights, command sampling and randomization are not CLI flags. They are defined in `WalkConfig` in `rl/tasks/walk/training/settings.py`, and `training/official.py:algorithm()` builds the PPO network and optimizer configuration. Edit the source to change them.

## 4. Replay your own policy

Training writes an export bundle automatically, so you can replay it directly. Set `$RUN` to the completed run directory:

```bash
POLICY_JSON="$RUN/export/policy.json"
python tools/sim2sim.py --policy "$POLICY_JSON" --recipe walk --command 0.1 0 0
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 600 --command 0.1 0 0 --report "$RUN/velocity_sim2sim_report.json"
```

To replay an intermediate checkpoint, export it to a new directory as in section 2 (`--reference-onnx` can be omitted here):

```bash
python -m rl.scripts.train --task walk --checkpoint "$RUN/model_<iteration>.pt" --export-dir "$RUN/export_mid"
python tools/sim2sim.py --policy "$RUN/export_mid/policy.json" --command 0.1 0 0
```

### Export and check options (without `--train`)

| Option | Default | Meaning |
|---|---|---|
| `--checkpoint FILE.pt` | Required | Walk checkpoint (63-input actor, 80-input critic) |
| `--reference-onnx FILE.onnx` | None | Compare with a reference ONNX from the same checkpoint; error must be below `1e-4` |
| `--export-dir PATH` | No export | Export into a new directory |
| `--replay-trace FILE.npz` | No replay | Record standing and forward CPU replays; also requires `--reference-onnx` |
| `--steps N` | `250` | Steps per case for the trace replay |

`--export-dir` and `--replay-trace` cannot be used together. Output directories and trace files must be new paths.

### Acceptance suite (CPU)

Before deploying, grade the policy against a fixed specification in native MuJoCo + BAM HD1910M. The suite takes any walk ONNX (bundled or exported) and needs no GPU:

```bash
python -m rl.tasks.walk.accept "$WALK_INPUTS/walk.onnx" --out rl/runs/accept_walk --workers 8
python -m rl.tasks.walk.accept --summary rl/runs/accept_walk [other output ...]
```

It runs 20 graded cases per latency and seed: 8 forward speeds from 0.03 to 0.4 m/s, standing for 20 s, stopping, backward / lateral / turning commands, leg Kp ×0.85 / ×1.5, and lateral / forward kicks while walking. Speeds must track within ±max(0.03 m/s, 20 %), directions within ±30 %, the robot must stand still with both feet down and settle within 2 s of a stop, and any fall fails the case. Seed 0 is the nominal robot; other seeds randomize mass, friction, battery, encoder bias and observation noise.

Each case runs under two latency profiles (the measured `fw1130` board trace, and fixed 12 / 16 / 20 ms) and three ankle-pitch backlash settings (`rigid`, `gap3` = 3° per side, `gap51` = 5° right / 1.5° left). A standing kick test follows. The full run (552 cases) takes about one minute on 8 cores.

| Output | Content |
|---|---|
| `<trace\|fixed>_<gap>/report.md` | Pass count, per-case metrics and failure reasons, plus ungraded diagnostics (start / reversal timing, stance knee, arm swing, reversal penalties, 4–12 Hz content) |
| `<trace\|fixed>_<gap>/cases.jsonl`, `summary.json` | Per-case results and the pass summary |
| `kick.md` | Trunk pitch / roll peak-to-peak in 2 s windows after a standing kick |
| `summary.md` | Pass / fall table across all six combinations and speed tracking per case |

Options: `--seeds N` (default 2), `--lats 12,16,20`, `--profiles trace,fixed`, `--gaps rigid,gap3,gap51`, `--kinds speed,stand,...`, `--quick`, `--no-kick`, `--raw` (seed-0 time series under `raw/`). The specification lives in `SPEC` in `rl/tasks/walk/accept/suite.py`.

## 5. Deploy to the robot

Deployment tools live in the companion `mozi_runtime` repository (recommended location: `../mozi_runtime/`). Generate a headless report first, then run the pre-deployment check:

```bash
python tools/sim2sim.py --policy "$POLICY_JSON" --headless --steps 300 --command 0.1 0 0 --report "$(dirname "$POLICY_JSON")/velocity_sim2sim_report.json"
python ../mozi_runtime/tools/deploy_policy.py "$POLICY_JSON" --name walk --dry-run --strict
```

`policy.json` records the ONNX hash. Runtime packaging checks the hash and runs a golden observation self-test with the ONNX actor.

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `sim2sim.py` reports `No native simulation adapter` or a metadata mismatch | The ONNX uses an older format or was exported before the training refactor. Re-export from the `.pt` with the current code (section 2) |
| `--recipe walk differs from the policy recipe` | A standup or dance policy was loaded; check the `--policy` path |
| `--run-dir` / `--export-dir` already exists | Output directories are never overwritten; use a new path |
| Export fails the action-error check | `--reference-onnx` does not belong to `--checkpoint`; use the matching reference or omit it |
| GPU out of memory during training | Reduce `--num-envs`, for example to `2048` |
| `--stress` rejects walk | `--stress` is the dance stress gate; use the `--report` velocity replay above for walk |

## 7. Training code layout (for developers)

All final parameters are configuration objects in `rl/tasks/walk/training/settings.py`. `recipe.py` creates a separate context for each environment configuration and assembles it explicitly; importing it does not parse command-line arguments or replace other modules' functions.

| Module | Responsibility |
|---|---|
| `tracking.py`, `gait.py`, `posture.py`, `regularization.py` | Velocity tracking, stepping, posture and smoothness rewards |
| `commands.py` | Slow, turning and lateral commands, heading hold, yaw dead zone and acceleration limits |
| `randomization.py`, `latency.py` | Encoder/IMU bias, friction, strength, mass, ankle play and measured transport latency |
| `stages.py`, `curriculum.py` | Gated gait curriculum, checkpointable progress and A–E reward activation |
| `action_bound.py` | Clip actions before history storage; compute raw-action and arm excess penalties |
| `diagnostics.py` | Contact checks, action saturation and slow-walking metrics |
| `assembly.py`, `recipe.py` | Build the final environment and restore the final rewards after curriculum stages |

The latency model uses the chronological board trace from startup, with stochastic rounding to the 5 ms physics clock, FIFO arrival and newest-command semantics. Legacy fixed-delay, drop/burst and other experiment switches have been removed. Resuming from a checkpoint keeps the original curriculum progress fields and gate timing.

CPU regression tests compare the initial settings and stage updates with the recorded pre-refactor final recipe, and check action history, command handling and measured latency:

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q rl/tasks/walk/tests
```

[Walk provenance](../../../rl/tasks/walk/THIRD_PARTY_NOTICE.md)
