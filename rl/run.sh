#!/usr/bin/env bash
# Compatibility dispatcher; canonical CLI scripts are in scripts/.
set -euo pipefail
exec "$(dirname "$(realpath "$0")")/scripts/run.sh" "$@"
