"""Run core, walk, standup and SuperMimic tests from any working directory."""

import sys
from pathlib import Path


def main():
    import pytest

    root = Path(__file__).resolve().parents[1]
    paths = [root / "core/tests", *(root / "tasks" / task / "tests" for task in ("walk", "standup", "supermimic"))]
    raise SystemExit(pytest.main(["-q", *map(str, paths), *sys.argv[1:]]))


if __name__ == "__main__":
    main()
