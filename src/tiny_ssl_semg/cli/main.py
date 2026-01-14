"""Single entrypoint for train / eval / report / plan."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="mlexp CLI")
    parser.add_argument("--profile", default="dev", help="config profile name")
    parser.add_argument("--plan", default=None, help="plan name")
    args = parser.parse_args()

    # Placeholder orchestration; real logic lives in modules under src/mlexp.
    print(f"mlexp placeholder; profile={args.profile} plan={args.plan}")


if __name__ == "__main__":
    main()
