# Fall recovery and walking handoff

[中文](../../zh/tasks/起身.md) · [Documentation index](../index.md)

Standup trains a student policy with online DAgger. A 63-input, 18-output student learns from the walk policy during locomotion, from the get-up teacher during recovery, and from the stand teacher once the standing phase latches. Both MLP branches are initialized from the standup initialization checkpoint and updated independently.

Standup training, evaluation and replay use the MOZI V1.1 body `model/mjcf/robot_moziv1.1.xml` (total mass 1.111 kg). The four-point start pose is in `rl/tasks/standup/assets/robot_standup.json`; after changing the MJCF, regenerate it with `python -m rl.tasks.standup.calibrate`.

From the repository root, activate the training environment. The repository ships the following inputs in `rl/runs/standup_inputs/`, so training works right after cloning. Set `MOZI_STANDUP_INPUTS` to use another directory with the same filenames.

| Local filename | Content | Experiment source |
|---|---|---|
| `walk.onnx` | 63-input walk teacher | Walk export |
| `getup_teacher.pt` | 60-input get-up teacher | `runs/dg_a/model_1250.pt` |
| `stand_teacher.pt` | 60-input stand teacher | `runs/slow_a_200/model_2500.pt` |
| `standup_init.pt` | Student initialization | `runs/wg_b/model_1500.pt` |
| `standup_pools.npz` | Pushed, limp and recorded real fall poses | `walkgetup_1126/out/wg_pools.npz` |
| `getup_ref.npz`, `getup_rsi.npz`, `real_fallen.npz`, `real_dead.npz` | Get-up references and start libraries | Original recovery experiment's `standup/model/` |
| `standup.pt`, `standup.onnx` | Released standup student and its older-format export, for trying replay directly | `wg_c` experiment |

See [Export and replay](#export-and-replay) below for replay.

```bash
RUN="rl/runs/standup_$(date +%Y%m%d_%H%M%S)"
python -m rl.scripts.train --task standup --run-dir "$RUN"
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case mixed
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case walk
```

### Commands and options

Run training and batch evaluation on a GPU server. The current implementation uses `cuda:0`; set `CUDA_VISIBLE_DEVICES` before launching to select another physical GPU. Native `sim2sim.py` replay and standalone export can run on CPU.
For evaluation and replay, set `$RUN` to the actual completed run, including the `_small` or `_next` suffix when using those examples.

```bash
export MOZI_STANDUP_INPUTS="$PWD/rl/runs/standup_inputs"
RUN="rl/runs/standup_$(date +%Y%m%d_%H%M%S)"
python -m rl.scripts.train --task standup --help

# Default training / an explicit training size (choose one)
python -m rl.scripts.train --task standup --run-dir "$RUN"
python -m rl.scripts.train --task standup --run-dir "${RUN}_small" --num-envs 1024 --iters 1500 --steps 24 --replay 4 --seed 11

# Initialize a new run from student weights; optimizer and replay window restart
python -m rl.scripts.train --task standup --init "$RUN/standup.pt" --run-dir "${RUN}_next" --iters 500

# Mixed recovery / walking regression without pushes / composite-teacher baseline
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case mixed
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case walk
python -m rl.scripts.train --task standup --eval teacher --eval-case mixed --eval-out "$RUN/teacher_mixed.json"

# Smaller diagnostic evaluation; does not replace the default-size evaluation
python -m rl.scripts.train --task standup --eval "$RUN/standup.pt" --eval-case mixed --num-envs 64 --eval-seconds 20 --eval-out "$RUN/mixed_small.json"
```

#### Training and inputs

| Option | Default | Meaning |
|---|---|---|
| `--task standup` | Select this task | Enter DAgger directly; no `--train` flag |
| `--run-dir PATH` | Required for training | Output directory; may be absent or empty, but cannot contain existing files |
| `--num-envs N` | Training `4096` | Parallel environments; evaluation defaults are listed below |
| `--iters N` | `1500` | Training iterations, plus iteration-zero teacher sampling; walk uses `--iterations` |
| `--steps N` | `24` | Rollout steps per environment per iteration, at 20 ms per step; not total replay steps |
| `--episode-s S` | `30.0` | Episode duration in seconds |
| `--replay N` | `4` | Number of recent rollout iterations aggregated by DAgger |
| `--epochs N` | `4` | Optimization passes over aggregated data per iteration |
| `--mini-batches N` | `4` | Base minibatch count per rollout iteration; multiplied by the current aggregation-window length |
| `--lr` / `--lr-end` | `1e-4` / `2e-5` | Initial/final Adam learning rates, with cosine decay |
| `--init FILE.pt` | Input directory's `standup_init.pt` | Load student parameters and normalization/mirror buffers, then restart optimization; no `--resume` option |
| `--walk-onnx FILE` | Input directory's `walk.onnx` | Walking teacher |
| `--getup-teacher FILE` | Input directory's `getup_teacher.pt` | Recovery teacher |
| `--stand-teacher FILE` | Input directory's `stand_teacher.pt` | Teacher after entering the standing phase |
| `--pools FILE.npz` | Input directory's `standup_pools.npz` | Pushed, limp and recorded real fall poses |
| `--starts SPEC` | Final mixed-start recipe | Comma-separated `category:relative_weight`, e.g. `stand:0.3,supine0:0.35,prone0:0.35`; sampling normalizes weights |
| `--explore` | `0.03` | Gaussian student-action exploration standard deviation during training rollouts |
| `--smooth` | `0.005` | Loss weight on deviation from the previous action |
| `--lip W,SIGMA` | `0.2,0.1` | Consistency regularization weight and noise standard deviation for previous-action observations; `0` disables it |
| `--mode-share` | `0.4` | Threshold for upweighting an underrepresented mode, capped at ×3; not the start-state sampling ratio |
| `--handoff-hold S` | `0.2` | Continuous upright duration required before walking handoff |
| `--push-every LO,HI` | `2,6` | Walking-push interval range in seconds |
| `--push-big P` | `0.45` | Probability of choosing a larger walking push |
| `--no-push` | Off | Disable walking pushes and the recovery environment's small pushes |
| `--arm-kp` / `--arm-kp-dr LO,HI` | `10.2` / `0.75,1.3` | Nominal arm firmware gain and randomization multipliers |
| `--pool-noise-deg` | `3.0` | Joint-angle noise when sampling the pose pools, in degrees |
| `--save-interval N` | `250` | Student checkpoint and ONNX interval, in training iterations |
| `--seed N` | `11` | Random seed; evaluation internally adds `1000` |

The input directory is `MOZI_STANDUP_INPUTS`, or `rl/runs/standup_inputs/` when unset. Reference files still come from this directory when individual teacher/pool paths are overridden. Student evaluation also needs the pose pools and reference libraries; `--eval teacher` additionally needs all three teachers. See [`recipe.py`](../../../rl/tasks/standup/recipe.py) for the complete default `--starts` and categories, including standing, reference-chain, supine, prone, side, sitting and recorded real fall starts.

#### Evaluation and standalone export

| Option | Default | Meaning |
|---|---|---|
| `--eval FILE.pt` / `--eval teacher` | No evaluation | Evaluate a student checkpoint or composite teachers without updating a student |
| `--eval-case mixed\|walk` | `mixed` | Mixed starts with pushes, or walking regression that forces `stand:1` and disables pushes; `walk` requires `--eval` |
| `--num-envs N` | Mixed `2048`; walk `1024` | Parallel evaluation environments; overridable |
| `--eval-seconds S` | Mixed `40`; walk `30` | Evaluation duration per environment, separate from `--episode-s` |
| `--eval-out FILE.json` | `<checkpoint_stem>_<case>.json` beside the checkpoint | Report destination; teacher evaluation defaults to `eval_teacher.json` in the input directory |
| `--export FILE.pt` | No standalone export | Load a student and write `standup.onnx` beside that checkpoint; fails if that ONNX already exists |

Standup currently has no `--config-only`, `--fresh-optimizer`, `--device` or `--export-dir`; those are walk options. See [Export and replay](#export-and-replay) for standalone export.

### Output files

| Path | Content |
|---|---|
| `$RUN/model_<N>.pt`, `model_<N>.onnx` | Periodic student checkpoints and exports |
| `$RUN/standup.pt`, `standup.onnx` | Final outputs after normal training completion |
| `$RUN/args.json`, `standup.log`, TensorBoard events, `status.json` | Arguments, logs, metrics and termination status |
| `<checkpoint_stem>_mixed.json`, `<checkpoint_stem>_walk.json` | Batch evaluation reports, unless overridden by `--eval-out` |

Creating a `STOP` file in the run directory saves a checkpoint and exits early, without creating the final `standup.pt`/`standup.onnx` aliases. Current student export writes ONNX only, without a walk-style `policy.json` bundle; use `--onnx` for replay.

Training uses 4096 environments, 24 steps per iteration and a four-iteration replay window. Every 250 iterations the trainer saves student weights and an ONNX export. A completed run also writes `standup.pt` and `standup.onnx`. During recovery the environment zeros the student's command. Handoff requires tilt below 15°, height above 85% of standing height and roll/pitch angular speed below 1 rad/s continuously for 0.2 s. Deployment needs the same command gating and joint target bounds.

Mixed evaluation runs 2048 environments for 40 s with pushes. The JSON field `result.getup_success_15s` measures handoff among non-standing starts. The printed all-episode breakdown includes standing starts. Walking regression uses 1024 environments for 30 s with standing starts and pushes disabled. Reports use the suffixes `_mixed.json` and `_walk.json`. For a smaller local run, override `--num-envs`.

## Export and replay

Export and replay run on CPU. `tools/sim2sim.py` recognizes a standup model by `recipe=standup` in the ONNX metadata, and standup export writes no `policy.json`, so replay uses `--onnx`.

- `$RUN/standup.onnx` and `$RUN/model_<N>.onnx` from training can be replayed directly.
- The bundled `standup.onnx`, the last `model_<N>.pt` of a run stopped with `STOP`, and models exported by older code must be re-exported first.

`--export X.pt` writes `standup.onnx` next to `X.pt` and fails if that file exists, so copy the `.pt` into a new directory first:

```bash
OUT="rl/exports/standup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
cp rl/runs/standup_inputs/standup.pt "$OUT/standup.pt"   # or cp "$RUN/model_<N>.pt" "$OUT/standup.pt"
python -m rl.scripts.train --task standup --export "$OUT/standup.pt"
ONNX="$OUT/standup.onnx"                           # or "$RUN/standup.onnx" for your own run
```

```bash
# 3D viewer: get up from four-point support, then walk forward at 0.1 m/s
python tools/sim2sim.py --onnx "$ONNX" --recipe standup --start four-point --command 0.1 0 0

# Headless with a report (20 ms per step; 600 steps is about 12 s)
python tools/sim2sim.py --onnx "$ONNX" --start four-point --headless --steps 600 --command 0.1 0 0 --report "$OUT/velocity_sim2sim_report.json"

# Walk directly from the HOME pose
python tools/sim2sim.py --onnx "$ONNX" --start home --headless --steps 600 --command 0.1 0 0
```

`--command vx vy yaw_rate` is zeroed during recovery and takes effect after handoff to walking. See [walk / standup replay options](../tools.md#walk--standup-replay-options) for other options. Replay reports do not replace `--eval` batch evaluation; `--stress` does not support standup.

| Error | Fix |
|---|---|
| `No native simulation adapter for contract None` | The ONNX lacks `recipe` metadata; re-export from the `.pt` |
| `FileExistsError: Export already exists` | Copy the `.pt` into a new directory and export there |
| `--start four-point requires a standup policy` | A walk model was loaded; check the `--onnx` path |
