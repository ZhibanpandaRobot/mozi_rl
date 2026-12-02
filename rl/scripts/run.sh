#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
default_python=python
if [[ -x .venv/bin/python ]]; then default_python="$PWD/.venv/bin/python"; fi
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mozi_mpl}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/mozi_cache}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MJLAB_WARP_QUIET=1
exec "${MOZI_TRAIN_PYTHON:-$default_python}" -u -m "rl.scripts.${1:-train}" "${@:2}"
