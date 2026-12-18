"""Command-line entry point, ``rl-inventory``.

Every subcommand is a stub in this release: it logs that it is not implemented and
exits with :data:`EXIT_NOT_IMPLEMENTED`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from rl_inventory import __version__

logger = logging.getLogger(__name__)

EXIT_NOT_IMPLEMENTED = 2

SUBCOMMANDS: dict[str, str] = {
    "data": "Download and prepare the M5 dataset (plan 1.3, 4.1).",
    "decensor": "Estimate demand hidden by stockouts (plan 1.4, 4.1).",
    "train": "Train the shared PPO policy in the simulator (plan 3.3, 4.2).",
    "evaluate": "Compare PPO with the baselines at the validation gate (plan 4.3).",
    "deploy": "Deploy the trained policy to a SageMaker endpoint.",
    "teardown": "Delete SageMaker endpoints and other billable AWS resources.",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one sub-parser per subcommand."""
    parser = argparse.ArgumentParser(
        prog="rl-inventory",
        description="RL inventory replenishment for a multi-store retail chain.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: INFO)",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help="override YAML merged on top of configs/base.yaml",
    )
    common.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted override applied last, e.g. env.floor=0.95 (repeatable)",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, summary in SUBCOMMANDS.items():
        subparsers.add_parser(name, parents=[common], help=summary, description=summary)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logger.error("'%s' is not implemented yet", args.command)
    return EXIT_NOT_IMPLEMENTED


if __name__ == "__main__":
    raise SystemExit(main())
