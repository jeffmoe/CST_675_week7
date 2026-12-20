"""Command-line entry point, ``rl-inventory``.

``rl-inventory data download | prepare | validate | sample`` run the M5 data pipeline;
``rl-inventory decensor``, ``demand fit`` and ``demand gate-a`` build and check the demand
model; ``rl-inventory baselines calibrate-k | tune | simulate`` calibrate K, tune and run
the baseline policies; ``rl-inventory train`` trains the shared policy and
``rl-inventory plot-training`` draws its curves; ``rl-inventory evaluate`` runs the
holdout evaluation, stress tests and Gate B; ``rl-inventory experiments compare`` picks a
sweep's winner; ``rl-inventory report build`` renders the implementation report;
``rl-inventory aws train | monitor | fetch``
run and follow SageMaker training jobs; ``rl-inventory teardown`` is
``scripts/deprovision.sh``. The other subcommands are still
stubs: they log that they are not implemented and exit with :data:`EXIT_NOT_IMPLEMENTED`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import ValidationError

from rl_inventory import __version__
from rl_inventory.aws.cli import main as aws_main
from rl_inventory.aws.common import make_session
from rl_inventory.aws.monitor import fetch as fetch_job
from rl_inventory.aws.teardown import main as teardown_main
from rl_inventory.aws.training_job import load_job_env
from rl_inventory.config import Config, ConfigError, load_config
from rl_inventory.data.download import DownloadError, download_m5
from rl_inventory.data.prepare import PrepareError, prepare
from rl_inventory.data.sample import SampleError, run_sample
from rl_inventory.data.validate import DataValidationError, validate_processed
from rl_inventory.demand.censoring import CensoringError
from rl_inventory.demand.forecast import ForecastError
from rl_inventory.demand.gate_a import GateAError
from rl_inventory.demand.impute import ImputeError
from rl_inventory.demand.pipeline import DemandPipelineError, run_decensor, run_fit, run_gate_a
from rl_inventory.env.engine import EngineError
from rl_inventory.env.scenario import ScenarioError
from rl_inventory.evaluation.pipeline import evaluate
from rl_inventory.evaluation.runner import EvaluationError
from rl_inventory.experiments.compare import CompareArgs, compare
from rl_inventory.experiments.spec import ExperimentError, load_sweep
from rl_inventory.policies.base import PolicyError
from rl_inventory.policies.calibrate_k import CalibrationError
from rl_inventory.policies.pipeline import POLICIES, run_calibrate_k, run_simulate, run_tune
from rl_inventory.policies.simulate import SimulationError
from rl_inventory.policies.tuning import TuningError
from rl_inventory.report.build import build as build_report
from rl_inventory.report.render import ReportError
from rl_inventory.training.plots import PlotError, find_history, plot_reward_history
from rl_inventory.training.train import RunPaths, TrainArgs, TrainingError, train

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_NOT_IMPLEMENTED = 2
EXIT_GATE_FAILED = 3
"""``demand gate-a`` ran but the simulator did not match the held-out year."""

SUBCOMMANDS: dict[str, str] = {
    "data": "Download and prepare the M5 dataset (plan 1.3, 4.1).",
    "decensor": "Flag likely stockouts and estimate the demand they hid (plan 1.4, 4.1).",
    "demand": "Fit the probabilistic demand model and run Gate A (plan 4.1, 8).",
    "baselines": "Calibrate K, tune and simulate the baseline policies (plan 2.7, 3.4).",
    "train": "Train the shared PPO policy in the simulator (plan 3.3, 4.2).",
    "plot-training": "Plot reward, cost and fill rate per episode of a training run.",
    "evaluate": "Evaluate PPO against the baselines on the holdout year; Gate B (plan 4.3).",
    "experiments": "Compare a sweep's runs on the validation slice and pick the winner.",
    "report": "Render the implementation report from the saved results (docs/report/).",
    "aws": (
        "SageMaker training jobs and endpoint runs: train, monitor, fetch, deploy-eval "
        "(`rl-inventory aws --help`; docs/aws.md)."
    ),
    "deploy": (
        "Not provided on purpose: `rl-inventory aws deploy-eval` deploys, evaluates and "
        "deletes the endpoint in one run."
    ),
    "teardown": (
        "Remove every billable AWS resource (same as scripts/deprovision.sh; "
        "`rl-inventory teardown --help`)."
    ),
}

DATA_ACTIONS: dict[str, str] = {
    "download": "Download the M5 CSVs from Kaggle into data.raw_dir (skips verified files).",
    "prepare": "Melt, join calendar and prices, and write partitioned Parquet.",
    "validate": "Check the processed table's schema and invariants.",
    "sample": "Segment items by velocity and draw the stratified sample.",
}

DEMAND_ACTIONS: dict[str, str] = {
    "fit": "Fit the LightGBM demand model, export demand paths and holdout metrics.",
    "gate-a": "Compare simulated with held-out demand; exit 3 if Gate A fails.",
}

BASELINE_ACTIONS: dict[str, str] = {
    "calibrate-k": "Bisect the fixed order cost K so tuned (s,S) orders ~2x/week.",
    "tune": "Tune base-stock, (s,S) and capped base-stock per store-item (cached).",
    "simulate": "Simulate one baseline over the train or holdout period.",
}

EXPERIMENT_ACTIONS: dict[str, str] = {
    "compare": (
        "Write <experiments.results_dir>/<sweep>/comparison.md and the reward curves; pick "
        "the winner on validation (never the holdout)."
    ),
}

REPORT_ACTIONS: dict[str, str] = {
    "build": (
        "Render docs/report/report.md from the results, copy its figures; fail on any "
        "missing number or figure (--config configs/report.yaml)."
    ),
}

NESTED_ACTIONS: dict[str, dict[str, str]] = {
    "data": DATA_ACTIONS,
    "demand": DEMAND_ACTIONS,
    "baselines": BASELINE_ACTIONS,
    "experiments": EXPERIMENT_ACTIONS,
    "report": REPORT_ACTIONS,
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
        if name in NESTED_ACTIONS:
            group = subparsers.add_parser(name, help=summary, description=summary)
            actions = group.add_subparsers(dest="action", metavar="ACTION", required=True)
            for action, action_summary in NESTED_ACTIONS[name].items():
                sub = actions.add_parser(
                    action, parents=[common], help=action_summary, description=action_summary
                )
                if (name, action) == ("baselines", "simulate"):
                    sub.add_argument("--policy", required=True, choices=POLICIES)
                    sub.add_argument("--period", required=True, choices=["train", "holdout"])
                if (name, action) == ("experiments", "compare"):
                    _compare_arguments(sub)
                if (name, action) == ("report", "build"):
                    sub.add_argument(
                        "--docx",
                        action="store_true",
                        help="also write report.docx (pandoc if installed, else python-docx)",
                    )
            continue
        sub = subparsers.add_parser(name, parents=[common], help=summary, description=summary)
        if name == "train":
            for flag in ("--data-dir", "--model-dir", "--output-dir", "--checkpoint-dir"):
                sub.add_argument(flag, type=Path, default=None, help="default: from the config")
        if name == "evaluate":
            sub.add_argument(
                "--model",
                type=Path,
                required=True,
                help="model folder (best_model.zip) or a model .zip",
            )
            sub.add_argument("--run-id", required=True, help="results/eval/<run-id>/")
            sub.add_argument("--stress", action="store_true", help="also run the stress scenarios")
            sub.add_argument(
                "--replications",
                type=_positive_int,
                default=None,
                help="default: evaluation.replications",
            )
        if name == "plot-training":
            sub.add_argument("run_dir", type=Path, help="run folder with reward_history.csv")
            sub.add_argument("--out", type=Path, default=None, help="default: figures_dir")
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


def _demand_gate_a(config: Config) -> int:
    result = run_gate_a(config)
    return EXIT_OK if result.passed else EXIT_GATE_FAILED


def _train(config: Config, args: argparse.Namespace) -> int:
    config.require_training()
    train_args = TrainArgs(
        config_path=None,
        overrides=(),
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    train(config, RunPaths.resolve(config, train_args))
    return EXIT_OK


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        msg = f"must be at least 1, got {value}"
        raise argparse.ArgumentTypeError(msg)
    return number


def _evaluate(config: Config, args: argparse.Namespace) -> int:
    out = evaluate(
        config, args.model, args.run_id, stress=args.stress, replications=args.replications
    )
    logger.info("summary: %s", out / "summary.md")
    return EXIT_OK


def _plot_training(config: Config, args: argparse.Namespace) -> int:
    t = config.training
    out = args.out or (t.figures_dir if t is not None else Path("results") / "figures")
    window = t.plot_rolling_window if t is not None else 10
    plot_reward_history(find_history(args.run_dir), out, window=window)
    return EXIT_OK


def _compare_arguments(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--dir", type=Path, required=True, help="sweep folder of experiment files")
    sub.add_argument("--reference-job", required=True, help="the current best training job")
    sub.add_argument(
        "--before-eval", type=Path, default=None, help="final check: results/eval/<reference>"
    )
    sub.add_argument(
        "--after-eval", type=Path, default=None, help="final check: results/eval/<winner job>"
    )
    sub.add_argument(
        "--fetch", action="store_true", help="download jobs not yet in sagemaker.results_dir"
    )
    sub.add_argument("--env-file", type=Path, default=Path(".env.aws"), help="for --fetch")


def _experiments_compare(config: Config, args: argparse.Namespace) -> int:
    specs = load_sweep(args.dir, config.require_experiments().max_runs)
    base = load_config(specs[0].base_config, args.overrides)
    training = base.require_training()
    results = base.require_sagemaker().results_dir
    fetch = None
    if args.fetch:
        env = load_job_env(args.env_file)
        session = make_session(env.profile, env.region)
        sm, s3 = session.client("sagemaker"), session.client("s3")

        def fetch(job: str) -> None:
            fetch_job(sm, s3, job, results)

    compare(
        CompareArgs(args.dir, args.reference_job, args.before_eval, args.after_eval),
        training_results=results,
        experiments_results=config.require_experiments().results_dir,
        fill_tolerance=training.evaluation.fill_rate_tolerance,
        window=config.require_experiments().rolling_window,
        expected_seeds=len(specs[0].seeds),
        fetch=fetch,
    )
    return EXIT_OK


def _report_build(config: Config, args: argparse.Namespace) -> int:
    build_report(config, docx=args.docx)
    return EXIT_OK


def _baselines_simulate(config: Config, args: argparse.Namespace) -> int:
    run_simulate(config, args.policy, args.period)
    return EXIT_OK


Handler = Callable[[Config, argparse.Namespace], int]


def _ok(handler: Callable[[Config], object]) -> Handler:
    def run(config: Config, args: argparse.Namespace) -> int:
        del args
        handler(config)
        return EXIT_OK

    return run


def _code(handler: Callable[[Config], int]) -> Handler:
    def run(config: Config, args: argparse.Namespace) -> int:
        del args
        return handler(config)

    return run


HANDLERS: dict[tuple[str, str | None], Handler] = {
    ("data", "download"): _ok(_data_download),
    ("data", "prepare"): _ok(_data_prepare),
    ("data", "validate"): _ok(_data_validate),
    ("data", "sample"): _ok(_data_sample),
    ("decensor", None): _ok(run_decensor),
    ("demand", "fit"): _ok(run_fit),
    ("demand", "gate-a"): _code(_demand_gate_a),
    ("baselines", "calibrate-k"): _ok(run_calibrate_k),
    ("baselines", "tune"): _ok(run_tune),
    ("baselines", "simulate"): _baselines_simulate,
    ("train", None): _train,
    ("plot-training", None): _plot_training,
    ("evaluate", None): _evaluate,
    ("experiments", "compare"): _experiments_compare,
    ("report", "build"): _report_build,
}
"""Implemented ``(command, action)`` pairs; ``action`` is None for a flat command."""

_HANDLED_ERRORS = (
    ConfigError,
    ValidationError,
    DownloadError,
    PrepareError,
    DataValidationError,
    SampleError,
    CensoringError,
    ImputeError,
    ForecastError,
    GateAError,
    DemandPipelineError,
    TuningError,
    CalibrationError,
    SimulationError,
    ScenarioError,
    PolicyError,
    EngineError,
    TrainingError,
    PlotError,
    EvaluationError,
    ExperimentError,
    ReportError,
)


def run_command(args: argparse.Namespace) -> int:
    """Load the config and run one implemented command; errors are logged, not raised."""
    action: str | None = getattr(args, "action", None)
    label = args.command if action is None else f"{args.command} {action}"
    try:
        config = load_config(args.config, args.overrides)
        return HANDLERS[args.command, action](config, args)
    except _HANDLED_ERRORS as exc:
        logger.error("%s failed: %s", label, exc)
        return EXIT_FAILURE


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens[:1] == ["teardown"]:
        # Same options as scripts/deprovision.sh (no config needed).
        return teardown_main(tokens[1:])
    if tokens[:1] == ["aws"]:
        return aws_main(tokens[1:])
    args = build_parser().parse_args(tokens)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if (args.command, getattr(args, "action", None)) in HANDLERS:
        return run_command(args)
    logger.error("'%s' is not implemented yet", args.command)
    return EXIT_NOT_IMPLEMENTED


if __name__ == "__main__":
    raise SystemExit(main())
