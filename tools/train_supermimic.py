#!/usr/bin/env python3
"""Short CLI entry for SuperMimic training on MOZI V1.0.

Usage:
    python tools/train_supermimic.py --motion_name=popping_c01
    python tools/train_supermimic.py --motion_name=popping_c01 --tmux
    python tools/train_supermimic.py    # interactive motion selector

Outputs are stored under:
    rl/runs/<motion_name>/<YYYYMMDD_HHMMSS>/
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.tasks.supermimic.train import main

if __name__ == "__main__":
    main()
