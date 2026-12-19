"""The notebook's run context: the ``DRY_RUN`` switch, the repository, AWS and the data.

``DRY_RUN`` decides whether the notebook talks to AWS:

* set to ``1``/``true``/``yes``/``on``: every AWS call is replaced by a local
  equivalent (local training, local evaluation, the inference handlers called
  directly), on synthetic demand paths (:mod:`rl_inventory.data.synthetic`);
* set to ``0``/``false``/``no``/``off``: the real SageMaker run;
* unset: off on a SageMaker notebook instance (it has
  ``/opt/ml/metadata/resource-metadata.json``), on everywhere else, so a laptop or CI
  never reaches AWS by accident.

Outside a dry run the bucket, execution role and region come from ``.env.aws`` when it
exists (a laptop after ``scripts/provision.sh``). On the notebook instance, which has no
``.env.aws``, they are read from the stack outputs, or derived from the account and
region with the names ``infra/stack.yaml`` uses when the role may not read the stack.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import os
import platform
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from rl_inventory.aws.common import (
    DEFAULT_PROJECT,
    DEFAULT_REGION,
    ENV_FILE,
    AwsError,
    ProjectNames,
    stack_outputs,
)
from rl_inventory.aws.training_job import (
    DATA_PREFIX,
    MANIFEST_FILE,
    JobEnv,
    file_sha256,
    load_job_env,
)
from rl_inventory.config import Config, load_config
from rl_inventory.data import schema
from rl_inventory.data.sample import sample_dir
from rl_inventory.data.synthetic import HOLDOUT_START, grid_paths, split_overrides
from rl_inventory.demand.pipeline import DEMAND_PATHS_FILE
from rl_inventory.policies.pipeline import run_calibrate_k, run_tune
from rl_inventory.training.train import CALIBRATED_FILE

logger = logging.getLogger(__name__)

DRY_RUN_VAR = "DRY_RUN"
SAGEMAKER_METADATA = Path("/opt/ml/metadata/resource-metadata.json")
"""Present on every SageMaker notebook instance."""
TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
FALSE_WORDS = frozenset({"0", "false", "no", "off"})
NOTEBOOK_RESULTS = Path("results") / "notebook"
DRY_RUN_DIR = "dry_run"
DRY_RUN_ITEMS = 3
DRY_RUN_STORES = 10
DRY_RUN_HOLDOUT_DAYS = 28
DRY_RUN_SETTINGS = (
    "training.world.n_worlds=1",
    "training.world.items_per_world=3",
    "training.total_timesteps=7680",
    "training.ppo.batch_size=480",
    "training.evaluation.eval_freq_timesteps=3840",
    "training.checkpoint_freq_timesteps=3840",
    "evaluation.replications=2",
    "sagemaker.endpoint.eval_samples=40",
    "sagemaker.endpoint.eval_batch_size=20",
)
"""Run sizes of a dry run (not modelling assumptions): two PPO updates, two replications."""
PACKAGES = (
    "rl-inventory",
    "sagemaker",
    "boto3",
    "stable-baselines3",
    "gymnasium",
    "torch",
    "numpy",
    "pandas",
)


class NotebookError(RuntimeError):
    """Raised when the notebook cannot find its repository or inputs."""


# --- the switch -------------------------------------------------------------------------


def on_sagemaker_notebook(marker: Path = SAGEMAKER_METADATA) -> bool:
    """Whether this kernel runs on a SageMaker notebook instance."""
    return marker.is_file()


def dry_run_enabled(
    environ: Mapping[str, str] | None = None, marker: Path = SAGEMAKER_METADATA
) -> bool:
    """The ``DRY_RUN`` switch (module notes).

    Raises:
        NotebookError: If ``DRY_RUN`` holds anything but a yes/no word.
    """
    env = os.environ if environ is None else environ
    value = env.get(DRY_RUN_VAR)
    if value is None or not value.strip():
        return not on_sagemaker_notebook(marker)
    word = value.strip().lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    msg = f"{DRY_RUN_VAR}={value!r}: use 1 or 0 (or true/false, yes/no, on/off)"
    raise NotebookError(msg)


# --- the context ------------------------------------------------------------------------


def find_repo(start: Path) -> Path:
    """The repository root at or above ``start`` (it holds ``src/rl_inventory``).

    Raises:
        NotebookError: If there is none.
    """
    here = start.resolve()
    for directory in (here, *here.parents):
        if (directory / "src" / "rl_inventory").is_dir() and (
            directory / "configs" / "base.yaml"
        ).is_file():
            return directory
    msg = f"no rl-inventory checkout at or above {here}; clone the repository first"
    raise NotebookError(msg)


def dry_run_overrides(work: Path) -> tuple[str, ...]:
    """Dotted overrides of a dry run: synthetic dates, folders under ``work``, small runs."""
    holdout_end = HOLDOUT_START + dt.timedelta(days=DRY_RUN_HOLDOUT_DAYS - 1)
    data = work / "data"
    return (
        *split_overrides(),
        f"data.split.holdout_end={holdout_end.isoformat()}",
        f"data.processed_dir={data.as_posix()}",
        f"baselines.calibrated_path={(data / CALIBRATED_FILE).as_posix()}",
        f"baselines.results_dir={(work / 'baselines').as_posix()}",
        f"evaluation.results_dir={(work / 'eval').as_posix()}",
        f"training.run_dir={(work / 'training').as_posix()}",
        f"training.figures_dir={(work / 'figures').as_posix()}",
        f"sagemaker.results_dir={(work / 'jobs').as_posix()}",
        f"sagemaker.endpoint.results_dir={(work / 'endpoint').as_posix()}",
        *DRY_RUN_SETTINGS,
    )


@dataclasses.dataclass(frozen=True)
class NotebookContext:
    """Where the notebook runs and what it may touch.

    Attributes:
        repo: Repository root; the notebook works from there.
        dry_run: Whether AWS calls are replaced by local ones.
        work_dir: ``results/notebook`` (``results/notebook/dry_run`` in a dry run).
        overrides: Dotted overrides added to every config (empty outside a dry run).
        job_env: Bucket, execution role, region and project.
        session: boto3 session, or None in a dry run.
    """

    repo: Path
    dry_run: bool
    work_dir: Path
    overrides: tuple[str, ...]
    job_env: JobEnv
    session: Any | None

    def config(self, config_path: str | Path, *settings: str) -> Config:
        """``configs/base.yaml`` + ``config_path`` + the context's overrides + ``settings``."""
        path = Path(config_path)
        if not path.is_absolute():
            path = self.repo / path
        return load_config(
            path, [*self.overrides, *settings], base_path=self.repo / "configs" / "base.yaml"
        )

    def client(self, name: str) -> Any:
        """A boto3 client of the session.

        Raises:
            NotebookError: In a dry run, which has no AWS session.
        """
        if self.session is None:
            msg = f"dry run: no {name} client (AWS calls are replaced by local ones)"
            raise NotebookError(msg)
        return self.session.client(name)


def resolve_job_env(
    session: Any, *, env_file: Path = ENV_FILE, project: str = DEFAULT_PROJECT
) -> JobEnv:
    """Bucket, role and region: ``.env.aws``, else the stack outputs, else derived names.

    Raises:
        AwsError: If the credentials do not work.
    """
    if env_file.is_file():
        logger.info("reading the bucket and role from %s", env_file)
        return load_job_env(env_file)
    region = session.region_name or os.environ.get("AWS_REGION") or DEFAULT_REGION
    outputs: dict[str, str] = {}
    try:
        outputs = stack_outputs(session.client("cloudformation"), project)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "error")
        logger.warning("cannot read the %s stack outputs (%s); deriving the names", project, code)
    if outputs.get("BucketName") and outputs.get("ExecutionRoleArn"):
        logger.info("read the bucket and role from the %s stack outputs", project)
        return JobEnv(outputs["BucketName"], outputs["ExecutionRoleArn"], region, None, project)
    try:
        identity = session.client("sts").get_caller_identity()
    except ClientError as exc:
        msg = f"cannot verify the caller identity: {exc}"
        raise AwsError(msg) from exc
    account = identity["Account"]
    partition = identity["Arn"].split(":")[1]
    names = ProjectNames(project, account, region)
    role = f"arn:{partition}:iam::{account}:role/{names.execution_role}"
    logger.info("using the stack's naming rule: bucket %s, role %s", names.bucket, role)
    return JobEnv(names.bucket, role, region, None, project)


def setup(
    *,
    start: Path | None = None,
    dry_run: bool | None = None,
    env_file: Path | None = None,
    project: str = DEFAULT_PROJECT,
    session: Any | None = None,
    work_dir: Path | None = None,
) -> NotebookContext:
    """Find the repository, change to it, and build the context.

    A dry run also writes the synthetic demand paths (once).

    Args:
        start: Where to look for the repository (default: the working folder).
        dry_run: Override of the ``DRY_RUN`` switch.
        env_file: ``.env.aws`` to read (default: the repository's).
        project: Project prefix of the stack.
        session: boto3 session to use outside a dry run (default: the default chain).
        work_dir: Output folder (default: ``results/notebook``, ``/dry_run`` in a dry run).
    """
    repo = find_repo(start or Path.cwd())
    os.chdir(repo)
    dry = dry_run_enabled() if dry_run is None else dry_run
    if dry:
        work = work_dir or repo / NOTEBOOK_RESULTS / DRY_RUN_DIR
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        names = ProjectNames(project, "000000000000", region or DEFAULT_REGION)
        env = JobEnv(
            bucket=names.bucket,
            role_arn=f"arn:aws:iam::000000000000:role/{names.execution_role}",
            region=names.region,
            profile=None,
            project=project,
        )
        context = NotebookContext(repo, True, work, dry_run_overrides(work), env, None)
        write_dry_run_data(context.config("configs/smoke.yaml"))
        logger.info("DRY RUN: no AWS calls; outputs under %s", work)
        return context
    boto = session if session is not None else boto3.Session()
    env = resolve_job_env(boto, env_file=env_file or repo / ENV_FILE, project=project)
    logger.info("region %s, bucket %s, role %s", env.region, env.bucket, env.role_arn)
    return NotebookContext(repo, False, work_dir or repo / NOTEBOOK_RESULTS, (), env, boto)


def versions(context: NotebookContext, packages: Sequence[str] = PACKAGES) -> dict[str, str]:
    """Python, package versions, region and mode, for the setup cell."""
    out = {"python": platform.python_version()}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    out["region"] = context.job_env.region
    out["mode"] = "dry run (local)" if context.dry_run else "SageMaker"
    return out


# --- the data ---------------------------------------------------------------------------


def write_dry_run_data(config: Config) -> Path:
    """Synthetic demand paths of every item at every store (written once)."""
    path = config.data.processed_dir / DEMAND_PATHS_FILE
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        paths = grid_paths(n_items=DRY_RUN_ITEMS, n_stores=DRY_RUN_STORES, seed=config.seed)
        paths.to_parquet(path, index=False)
        logger.info("wrote synthetic demand paths to %s", path)
    return path


def channel_destinations(config: Config) -> dict[str, Path]:
    """Where each file of the training channel lives locally."""
    data = config.data
    return {
        DEMAND_PATHS_FILE: data.processed_dir / DEMAND_PATHS_FILE,
        CALIBRATED_FILE: config.baselines.calibrated_path,
        f"sample/{schema.SAMPLE_ITEMS_FILE}": sample_dir(data.processed_dir, data.sample.mode)
        / schema.SAMPLE_ITEMS_FILE,
    }


def latest_dataset(s3: Any, bucket: str) -> str | None:
    """Version of the newest ``data/<version>/MANIFEST.json`` in the bucket, if any."""
    newest: tuple[dt.datetime, str] | None = None
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=DATA_PREFIX):
        for item in page.get("Contents", []):
            key = item["Key"]
            parts = key.split("/")
            if len(parts) == 3 and parts[2] == MANIFEST_FILE:  # noqa: PLR2004 - data/<v>/file
                stamp = item["LastModified"]
                if newest is None or stamp > newest[0]:
                    newest = (stamp, parts[1])
    return None if newest is None else newest[1]


def download_dataset(s3: Any, bucket: str, version: str, config: Config) -> list[Path]:
    """Download a stored dataset to the config's local paths and check every hash.

    Raises:
        NotebookError: If the manifest names an unknown file or a hash does not match.
    """
    prefix = f"{DATA_PREFIX}/{version}"
    body = s3.get_object(Bucket=bucket, Key=f"{prefix}/{MANIFEST_FILE}")["Body"].read()
    files: dict[str, str] = json.loads(body)["files"]
    where = channel_destinations(config)
    written: list[Path] = []
    for name, sha in files.items():
        if name not in where:
            msg = f"{prefix}/{MANIFEST_FILE} lists {name}, which this code does not know"
            raise NotebookError(msg)
        dest = where[name]
        dest.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, f"{prefix}/{name}", str(dest))
        if file_sha256(dest) != sha:
            msg = f"{dest} does not match the sha256 in the manifest; download it again"
            raise NotebookError(msg)
        logger.info("downloaded s3://%s/%s/%s to %s", bucket, prefix, name, dest)
        written.append(dest)
    return written


def ensure_data(context: NotebookContext, config: Config, version: str | None = None) -> Path:
    """The demand paths locally: present, synthetic (dry run) or downloaded from S3.

    Raises:
        NotebookError: If they are neither here nor in the bucket.
    """
    path = config.data.processed_dir / DEMAND_PATHS_FILE
    if context.dry_run:
        return write_dry_run_data(config)
    if path.is_file() and version is None:
        logger.info("using the local demand paths %s", path)
        return path
    s3 = context.client("s3")
    chosen = version or latest_dataset(s3, context.job_env.bucket)
    if chosen is None:
        msg = (
            f"{path} not found and s3://{context.job_env.bucket}/{DATA_PREFIX}/ holds no "
            "dataset. Run the data pipeline (docs/data.md) and upload it with "
            "`rl-inventory aws train --dry-run` from a laptop, or copy data/processed here"
        )
        raise NotebookError(msg)
    download_dataset(s3, context.job_env.bucket, chosen, config)
    return path


def prepare_baselines(config: Config) -> None:
    """Calibrate K if nothing sets it, then tune the baselines (cached; plan 3.4)."""
    if config.costs.fixed_order_cost is None and not config.baselines.calibrated_path.is_file():
        run_calibrate_k(config)
    run_tune(config)
