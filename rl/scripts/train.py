"""Select the walk or standup training workflow."""

import argparse


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--task", choices=("walk", "standup"), default="walk")
    args, _ = selector.parse_known_args()
    if args.task == "standup":
        from ..tasks.standup.dagger import main as run
    else:
        from ..tasks.walk.cli import main as run
    run()


if __name__ == "__main__":
    main()
