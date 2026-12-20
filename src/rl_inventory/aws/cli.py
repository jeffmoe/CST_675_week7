"""``rl-inventory aws train | monitor | fetch``: SageMaker training jobs (docs/aws.md).

* ``train --config configs/smoke.yaml|configs/ppo.yaml [--no-wait] [--instance-type T]
  [--set key=value ...] [--dry-run]`` uploads the data and starts a job
  (:mod:`rl_inventory.aws.training_job`).
* ``monitor --job NAME`` logs the status and spot saving, then saves and plots the
  CloudWatch metrics (:mod:`rl_inventory.aws.monitor`).
* ``fetch --job NAME`` downloads the model and outputs to ``results/training/<job>/``.
* ``sweep --dir configs/experiments/<sweep> [--max-parallel N] [--only NAME ...]
  [--dry-run]`` starts one spot job per experiment and seed, at most N at once
  (:mod:`rl_inventory.experiments.sweep`).
* ``deploy-eval --job NAME | --model-data s3://... --config <yaml> [--samples N]`` deploys
  the policy to a real-time endpoint, checks its answers against the local model and
  deletes the endpoint, its config and the model before returning
  (:mod:`rl_inventory.aws.endpoint`). No command leaves an endpoint running.

Each reads the profile, region and bucket from ``.env.aws`` (``--env-file``).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from rl_inventory.aws import endpoint as ep
from rl_inventory.aws import monitor as mon
from rl_inventory.aws.common import DEFAULT_REGION, ENV_FILE, AwsError, make_session, read_env_file
from rl_inventory.aws.training_job import LaunchArgs, launch, sagemaker_session
from rl_inventory.config import ConfigError, load_config
from rl_inventory.evaluation.runner import EvaluationError
from rl_inventory.experiments.spec import ExperimentError
from rl_inventory.experiments.sweep import SweepArgs, sweep
from rl_inventory.training.train import TrainingError

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``rl-inventory aws``."""
    parser = argparse.ArgumentParser(
        prog="rl-inventory aws", description="SageMaker training jobs (docs/aws.md)."
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--env-file", type=Path, default=ENV_FILE, help="default: .env.aws")
    common.add_argument("--profile", default=None, help="default: AWS_PROFILE in the env file")
    common.add_argument("--region", default=None, help="default: AWS_REGION in the env file")
    actions = parser.add_subparsers(dest="action", metavar="ACTION", required=True)

    train = actions.add_parser(
        "train", parents=[common], help="Upload the data and start a training job."
    )
    train.add_argument("--config", type=Path, required=True, help="configs/smoke.yaml or ppo.yaml")
    train.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="hyperparameter (short name or dotted path), e.g. ent_coef=0.005 (repeatable)",
    )
    train.add_argument("--instance-type", default=None, help="default: sagemaker.instance_type")
    train.add_argument(
        "--no-wait", dest="wait", action="store_false", help="return once the job has started"
    )
    train.add_argument("--dataset-version", default=None, help="default: <mode>-<content hash>")
    train.add_argument(
        "--data-uri", default=None, help="use this s3:// training channel; upload nothing"
    )
    train.add_argument(
        "--dry-run", action="store_true", help="build everything, upload and start nothing"
    )

    for name, text in (
        ("monitor", "Status, spot saving, CloudWatch metrics and the reward plot of a job."),
        ("fetch", "Download and extract a job's model and outputs."),
    ):
        sub = actions.add_parser(name, parents=[common], help=text, description=text)
        sub.add_argument("--job", required=True, help="training job name")
        sub.add_argument("--config", type=Path, default=None, help="for sagemaker.results_dir")
        if name == "monitor":
            sub.add_argument("--no-plot", dest="plot", action="store_false")

    text = "Start a sweep folder's experiments as spot jobs, at most --max-parallel at once."
    sw = actions.add_parser("sweep", parents=[common], help=text, description=text)
    sw.add_argument(
        "--dir", type=Path, required=True, help="sweep folder, e.g. configs/experiments/round2"
    )
    sw.add_argument(
        "--max-parallel", type=int, default=None, help="default: experiments.max_parallel"
    )
    sw.add_argument(
        "--only", action="append", default=[], metavar="NAME", help="run only this experiment"
    )
    sw.add_argument("--dry-run", action="store_true", help="list the jobs; start nothing")

    text = "Deploy the policy to an endpoint, check it against the local model, and delete it."
    de = actions.add_parser(
        "deploy-eval", parents=[common], help=text, description=f"{text} Nothing is left running."
    )
    source = de.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", help="completed training job whose model to serve")
    source.add_argument("--model-data", help="s3://.../model.tar.gz to serve")
    de.add_argument("--config", type=Path, required=True, help="config of the local holdout data")
    de.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    de.add_argument("--samples", type=int, default=None, help="default: endpoint.eval_samples")
    de.add_argument("--instance-type", default=None, help="default: endpoint.instance_type")
    de.add_argument("--run-id", default=None, help="results/endpoint/<run-id>/")
    return parser


def _run(ns: argparse.Namespace) -> int:
    if ns.action == "train":
        result = launch(
            LaunchArgs(
                config_path=ns.config,
                settings=tuple(ns.settings),
                instance_type=ns.instance_type,
                wait=ns.wait,
                dataset_version=ns.dataset_version,
                data_uri=ns.data_uri,
                dry_run=ns.dry_run,
                env_file=ns.env_file,
            )
        )
        logger.info("job name: %s", result.job_name)
        return EXIT_OK
    if ns.action == "sweep":
        if ns.max_parallel is not None and ns.max_parallel < 1:
            msg = "--max-parallel must be at least 1"
            raise ExperimentError(msg)
        jobs = sweep(
            SweepArgs(
                folder=ns.dir,
                max_parallel=ns.max_parallel,
                dry_run=ns.dry_run,
                env_file=ns.env_file,
                only=tuple(ns.only),
            )
        )
        logger.info("%d job(s) %s", len(jobs), "planned" if ns.dry_run else "started")
        return EXIT_OK
    if ns.action == "deploy-eval":
        evaluation = ep.deploy_eval(
            ep.DeployEvalArgs(
                config_path=ns.config,
                overrides=tuple(ns.overrides),
                job=ns.job,
                model_data=ns.model_data,
                samples=ns.samples,
                instance_type=ns.instance_type,
                run_id=ns.run_id,
                env_file=ns.env_file,
                profile=ns.profile,
                region=ns.region,
            )
        )
        return EXIT_OK if evaluation.parity else EXIT_FAILURE
    values = read_env_file(ns.env_file)
    region = ns.region or values.get("AWS_REGION") or DEFAULT_REGION
    profile = ns.profile or values.get("AWS_PROFILE") or None
    sm_config = load_config(ns.config).require_sagemaker()
    boto = make_session(profile, region)
    sm, s3 = boto.client("sagemaker"), boto.client("s3")
    if ns.action == "fetch":
        mon.fetch(sm, s3, ns.job, sm_config.results_dir)
        return EXIT_OK
    analytics = mon.training_job_analytics(sagemaker_session(boto, values.get("RL_BUCKET")))
    mon.monitor(
        sm,
        s3,
        analytics,
        ns.job,
        sm_config.results_dir,
        region=region,
        period=sm_config.metrics_period_seconds,
        plot=ns.plot,
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``rl-inventory aws``; returns the exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    ns = build_parser().parse_args(argv)
    try:
        return _run(ns)
    except (
        AwsError,
        ConfigError,
        TrainingError,
        ValidationError,
        EvaluationError,
        ExperimentError,
        FileNotFoundError,
    ) as exc:
        logger.error("aws %s failed: %s", ns.action, exc)
        return EXIT_FAILURE
