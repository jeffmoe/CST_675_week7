"""Command-line entry point, ``rl-inventory``.

``rl-inventory data download | prepare | validate | sample`` run the M5 data pipeline.
The other subcommands are still stubs: they log that they are not implemented and
exit with :data:`EXIT_NOT_IMPLEMENTED`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import ValidationError

from rl_inventory import __version__
from rl_inventory.config import Config, ConfigError, load_config
from rl_inventory.data.download import DownloadError, download_m5
from rl_inventory.data.prepare import PrepareError, prepare
from rl_inventory.data.sample import SampleError, run_sample
from rl_inventory.data.validate import DataValidationError, validate_processed

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_NOT_IMPLEMENTED = 2

SUBCOMMANDS: dict[str, str] = {
    "data": "Download and prepare the M5 dataset (plan 1.3, 4.1).",
    "decensor": "Estimate demand hidden by stockouts (plan 1.4, 4.1).",
    "train": "Train the shared PPO policy in the simulator (plan 3.3, 4.2).",
    "evaluate": "Compare PPO with the baselines at the validation gate (plan 4.3).",
    "deploy": "Deploy the trained policy to a SageMaker endpoint.",
    "teardown": "Delete SageMaker endpoints and other billable AWS resources.",
}

DATA_ACTIONS: dict[str, str] = {
    "download": "Download the M5 CSVs from Kaggle into data.raw_dir (skips verified files).",
    "prepare": "Melt, join calendar and prices, and write partitioned Parquet.",
    "validate": "Check the processed table's schema and invariants.",
    "sample": "Segment items by velocity and draw the stratified sample.",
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
        if name == "data":
            data = subparsers.add_parser(name, help=summary, description=summary)
            actions = data.add_subparsers(dest="action", metavar="ACTION", required=True)
            for action, action_summary in DATA_ACTIONS.items():
                actions.add_parser(
                    action, parents=[common], help=action_summary, description=action_summary
                )
            continue
        subparsers.add_parser(name, parents=[common], help=summary, description=summary)
    return parser


def _data_download(config: Config) -> None:
    kaggle = config.data.kaggle
    report = download_m5(
        config.data.raw_dir, kaggle.competition, kaggle.files, rules_url=kaggle.rules_url
    )
    logger.info(
        "download complete: %d fetched, %d already up to date",
        len(report.downloaded),
        len(report.skipped),
    )


def _data_prepare(config: Config) -> None:
    prepare(
        config.data.raw_dir,
        config.data.processed_dir,
        config.data.supplier_level,
        config.data.price_change_window_weeks,
    )


def _data_validate(config: Config) -> None:
    validate_processed(config.data.processed_dir)


def _data_sample(config: Config) -> None:
    run_sample(config.data)


DATA_HANDLERS: dict[str, Callable[[Config], None]] = {
    "download": _data_download,
    "prepare": _data_prepare,
    "validate": _data_validate,
    "sample": _data_sample,
}

_DATA_ERRORS = (
    ConfigError,
    ValidationError,
    DownloadError,
    PrepareError,
    DataValidationError,
    SampleError,
)


def run_data(args: argparse.Namespace) -> int:
    """Load the config and run one ``data`` action; errors are logged, not raised."""
    try:
        config = load_config(args.config, args.overrides)
        DATA_HANDLERS[args.action](config)
    except _DATA_ERRORS as exc:
        logger.error("data %s failed: %s", args.action, exc)
        return EXIT_FAILURE
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.command == "data":
        return run_data(args)
    logger.error("'%s' is not implemented yet", args.command)
    return EXIT_NOT_IMPLEMENTED


if __name__ == "__main__":
    raise SystemExit(main())
