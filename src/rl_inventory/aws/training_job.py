"""Launch the PPO training run as a SageMaker training job (brief Step 2).

``rl-inventory aws train --config configs/smoke.yaml`` does, in order:

1. Reads the bucket, execution role and region from ``.env.aws`` (written by
   ``scripts/provision.sh``) and refuses to go on without it.
2. Uploads the training inputs to ``s3://<bucket>/data/<dataset_version>/``:
   ``demand_paths.parquet``, ``calibrated.yaml`` (K) and the item sample
   (``sample/items.parquet``). A file whose SHA-256 is already stored there is skipped.
3. Builds a code bundle: ``train.py`` (:mod:`rl_inventory.aws.sagemaker_entry`),
   ``src/rl_inventory``, ``configs/*.yaml`` and a container ``requirements.txt``
   pinned from ``requirements/runtime.txt``. torch is left out, because the image has it.
4. Builds a ``sagemaker.pytorch.PyTorch`` estimator on the AWS-managed PyTorch CPU image
   (script mode, managed spot, checkpoints in S3, CloudWatch metric definitions) and
   calls ``estimator.fit({"training": s3_uri}, wait=..., logs=...)``.

Why PyTorch and not ``sagemaker.rl.RLEstimator``: see ADR-041 in
``docs/design/decisions.md`` and the Training section of ``docs/aws.md``.

The S3 prefixes match ``infra/stack.yaml``: ``checkpoints/`` expires after 14 days, and
the GitHub role may write only under ``code/``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from botocore.exceptions import ClientError
from packaging.requirements import InvalidRequirement, Requirement

from rl_inventory.aws.common import (
    DEFAULT_PROJECT,
    ENV_FILE,
    TAG_KEY,
    AwsError,
    make_session,
    read_env_file,
)
from rl_inventory.config import Config, load_config
from rl_inventory.data import schema
from rl_inventory.data.sample import sample_dir
from rl_inventory.demand.pipeline import DEMAND_PATHS_FILE
from rl_inventory.training.callbacks import METRIC_DEFINITIONS
from rl_inventory.training.train import (
    ALGO_HYPERPARAMETERS,
    CALIBRATED_FILE,
    HYPERPARAMETER_ALIASES,
    git_sha,
    hyperparameter_overrides,
)

if TYPE_CHECKING:
    import boto3
    from mypy_boto3_s3 import S3Client
    from sagemaker.estimator import Framework

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
"""The source checkout (the CLI runs from the repository, like ``infra/stack.yaml``)."""
RUNTIME_LOCK = REPO_ROOT / "requirements" / "runtime.txt"
ENTRY_POINT = "train.py"
TRAINING_CHANNEL = "training"
CHECKPOINT_LOCAL_PATH = "/opt/ml/checkpoints"
CODE_PREFIX = "code"
DATA_PREFIX = "data"
CHECKPOINT_PREFIX = "checkpoints"
OUTPUT_PREFIX = "output"
MANIFEST_FILE = "MANIFEST.json"
HASH_METADATA = "sha256"
SAGEMAKER_TRAINING_MODULE = "sagemaker_pytorch_container.training:main"
"""The training toolkit entry of the AWS PyTorch images (set explicitly, as AWS's docs do)."""
CONTAINER_PACKAGES = (
    "stable-baselines3",
    "gymnasium",
    "pandas",
    "pyarrow",
    "pyyaml",
    "pydantic",
    "scipy",
    "joblib",
    "lightgbm",
    "matplotlib",
    "tensorboard",
)
"""Runtime packages installed in the container, at the versions of ``runtime.txt``.

torch is not listed: the image ships it and reinstalling it would download about 1 GB.
numpy and boto3 come with the image too.
"""
EXCLUDED_CONFIGS = frozenset({"calibrated.yaml"})
"""K travels with the data channel (so the dataset version covers it), not the code."""
BUNDLE_IGNORE = ("__pycache__", "*.pyc", "*.pyo", "*.egg-info", ".mypy_cache", ".pytest_cache")


# --- .env.aws ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class JobEnv:
    """What a training job needs from ``.env.aws``."""

    bucket: str
    role_arn: str
    region: str
    profile: str | None
    project: str


def load_job_env(path: Path = ENV_FILE) -> JobEnv:
    """Read ``.env.aws``.

    Raises:
        AwsError: If the file is missing or lacks the bucket, role or region.
    """
    if not path.is_file():
        msg = (
            f"{path} not found. Run scripts/provision.sh first (it writes the bucket and "
            "execution role there), or pass --env-file"
        )
        raise AwsError(msg)
    values = read_env_file(path)
    missing = [k for k in ("RL_BUCKET", "RL_EXECUTION_ROLE_ARN", "AWS_REGION") if not values.get(k)]
    if missing:
        msg = f"{path} lacks {', '.join(missing)}; run scripts/provision.sh again"
        raise AwsError(msg)
    return JobEnv(
        bucket=values["RL_BUCKET"],
        role_arn=values["RL_EXECUTION_ROLE_ARN"],
        region=values["AWS_REGION"],
        profile=values.get("AWS_PROFILE") or None,
        project=values.get("RL_PROJECT") or DEFAULT_PROJECT,
    )


# --- the dataset ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DatasetFile:
    """One training input: its name in the channel, local path and SHA-256."""

    name: str
    path: Path
    sha256: str


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_files(config: Config) -> list[DatasetFile]:
    """The channel's files: demand paths, K and the item sample.

    Raises:
        AwsError: If the demand paths are missing, or K is needed but not calibrated.
    """
    data = config.data
    demand = data.processed_dir / DEMAND_PATHS_FILE
    if not demand.is_file():
        msg = f"{demand} not found; run `rl-inventory demand fit` first"
        raise AwsError(msg)
    files = [(DEMAND_PATHS_FILE, demand)]
    calibrated = config.baselines.calibrated_path
    if calibrated.is_file():
        files.append((CALIBRATED_FILE, calibrated))
    elif config.costs.fixed_order_cost is None:
        msg = f"{calibrated} not found; run `rl-inventory baselines calibrate-k` first"
        raise AwsError(msg)
    items = sample_dir(data.processed_dir, data.sample.mode) / schema.SAMPLE_ITEMS_FILE
    if items.is_file():
        files.append((f"sample/{schema.SAMPLE_ITEMS_FILE}", items))
    else:
        logger.warning(
            "%s not found; the sample is not uploaded (training does not read it)", items
        )
    return [DatasetFile(name, path, file_sha256(path)) for name, path in files]


def manifest(files: Sequence[DatasetFile]) -> dict[str, str]:
    """``name -> sha256``, sorted by name."""
    return {f.name: f.sha256 for f in sorted(files, key=lambda f: f.name)}


def dataset_version(files: Sequence[DatasetFile], sample_mode: str) -> str:
    """``<sample mode>-<first 12 hex digits of the manifest's hash>``."""
    text = json.dumps(manifest(files), sort_keys=True).encode()
    return f"{sample_mode}-{hashlib.sha256(text).hexdigest()[:12]}"


def dataset_uri(bucket: str, version: str) -> str:
    """``s3://<bucket>/data/<version>/``."""
    return f"s3://{bucket}/{DATA_PREFIX}/{version}/"


@dataclasses.dataclass(frozen=True)
class UploadResult:
    """Where the dataset is and which files were sent or skipped."""

    uri: str
    uploaded: tuple[str, ...]
    skipped: tuple[str, ...]


def _stored_hash(s3: S3Client, bucket: str, key: str) -> str | None:
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    return head.get("Metadata", {}).get(HASH_METADATA)


def upload_dataset(
    s3: S3Client, bucket: str, version: str, files: Sequence[DatasetFile]
) -> UploadResult:
    """Upload each file unless S3 already holds the same content hash; then the manifest."""
    prefix = f"{DATA_PREFIX}/{version}"
    uploaded: list[str] = []
    skipped: list[str] = []
    for f in files:
        key = f"{prefix}/{f.name}"
        if _stored_hash(s3, bucket, key) == f.sha256:
            logger.info("s3://%s/%s is up to date (sha256 %s...)", bucket, key, f.sha256[:12])
            skipped.append(f.name)
            continue
        logger.info("uploading %s to s3://%s/%s", f.path, bucket, key)
        s3.upload_file(str(f.path), bucket, key, ExtraArgs={"Metadata": {HASH_METADATA: f.sha256}})
        uploaded.append(f.name)
    body = json.dumps({"version": version, "files": manifest(files)}, indent=2).encode()
    body_hash = hashlib.sha256(body).hexdigest()
    key = f"{prefix}/{MANIFEST_FILE}"
    if _stored_hash(s3, bucket, key) == body_hash:
        skipped.append(MANIFEST_FILE)
    else:
        s3.put_object(Bucket=bucket, Key=key, Body=body, Metadata={HASH_METADATA: body_hash})
        uploaded.append(MANIFEST_FILE)
    logger.info(
        "dataset %s: %d file(s) uploaded, %d already there", version, len(uploaded), len(skipped)
    )
    return UploadResult(dataset_uri(bucket, version), tuple(uploaded), tuple(skipped))


# --- the code bundle --------------------------------------------------------------------


def container_requirements(
    lock_text: str, python_version: str, packages: Sequence[str] = CONTAINER_PACKAGES
) -> str:
    """``requirements.txt`` for the container: ``packages`` pinned as in the lock file.

    Lock lines whose environment marker does not hold on Linux with ``python_version``
    are skipped, so the pins match the image's Python.

    Raises:
        AwsError: If a package has no pin for that Python.
    """
    env = {
        "python_version": python_version,
        "python_full_version": f"{python_version}.0",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "os_name": "posix",
    }
    pins: dict[str, str] = {}
    for raw in lock_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        if req.marker is not None and not req.marker.evaluate(env):
            continue
        pins[req.name.lower()] = f"{req.name}{req.specifier}"
    missing = [p for p in packages if p.lower() not in pins]
    if missing:
        msg = f"no pin for {missing} in the lock file for Python {python_version}"
        raise AwsError(msg)
    header = [
        "# Installed by the SageMaker training toolkit before train.py runs.",
        "# Pinned from requirements/runtime.txt; torch comes with the image.",
    ]
    return "\n".join([*header, *(pins[p.lower()] for p in packages)]) + "\n"


@dataclasses.dataclass(frozen=True)
class SourceBundle:
    """The ``source_dir`` given to the estimator, and the config path inside it."""

    root: Path
    config: str


def copy_code(
    dest: Path,
    entry: str,
    entry_name: str,
    python_version: str,
    *,
    repo_root: Path = REPO_ROOT,
    packages: Sequence[str] = CONTAINER_PACKAGES,
) -> None:
    """Write ``src/rl_inventory``, the entry script and a pinned ``requirements.txt``.

    Args:
        dest: The bundle folder (created).
        entry: Module file under ``src/rl_inventory/aws`` to copy as ``entry_name``.
        entry_name: ``train.py`` or ``inference.py``.
        python_version: The image's Python, for the lock's markers.
        repo_root: The source checkout.
        packages: Packages to pin from ``requirements/runtime.txt``.

    Raises:
        AwsError: If the package source or the lock file is missing.
    """
    package = repo_root / "src" / "rl_inventory"
    lock = repo_root / "requirements" / "runtime.txt"
    if not package.is_dir() or not lock.is_file():
        msg = f"{repo_root} is not a source checkout (needs src/rl_inventory and {lock.name})"
        raise AwsError(msg)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        package, dest / "src" / "rl_inventory", ignore=shutil.ignore_patterns(*BUNDLE_IGNORE)
    )
    shutil.copy2(package / "aws" / entry, dest / entry_name)
    (dest / "requirements.txt").write_text(
        container_requirements(lock.read_text(encoding="utf-8"), python_version, packages),
        encoding="utf-8",
        newline="\n",
    )


def package_source(
    dest: Path,
    config_path: Path,
    python_version: str,
    repo_root: Path = REPO_ROOT,
) -> SourceBundle:
    """Write ``train.py``, ``src/rl_inventory``, ``configs/*.yaml`` and ``requirements.txt``.

    Nothing else goes in: no data, results, tests or notebooks. A config file from outside
    ``configs/`` is copied in under its own name.

    Raises:
        AwsError: If the package source or the lock file is missing.
    """
    copy_code(dest, "sagemaker_entry.py", ENTRY_POINT, python_version, repo_root=repo_root)
    configs = dest / "configs"
    configs.mkdir()
    for path in sorted((repo_root / "configs").glob("*.yaml")):
        if path.name not in EXCLUDED_CONFIGS:
            shutil.copy2(path, configs / path.name)
    if not (configs / config_path.name).is_file() or (
        config_path.resolve() != (repo_root / "configs" / config_path.name).resolve()
    ):
        shutil.copy2(config_path, configs / config_path.name)
    return SourceBundle(dest, f"configs/{config_path.name}")


def bundle_files(root: Path) -> list[str]:
    """Every file in a bundle, as sorted POSIX paths relative to ``root``."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


# --- config and hyperparameters ---------------------------------------------------------


def resolve_training_config(
    config_path: Path, settings: Sequence[str] = ()
) -> tuple[Config, list[str]]:
    """Load the config with ``key=value`` overrides (short names or dotted paths).

    Returns:
        The config, and the overrides as dotted ``path=value`` strings.

    Raises:
        TrainingError: On an unknown short name.
        ConfigError: If there is no training or sagemaker section, or a value is invalid.
    """
    base = load_config(config_path)
    algo = base.require_training().algo
    tokens = [f"--{s}" for s in settings]
    dotted = hyperparameter_overrides(tokens, algo)
    config = load_config(config_path, dotted) if dotted else base
    config.require_training()
    config.require_sagemaker()
    return config, dotted


def hyperparameter_text(value: Any) -> str:
    """A value as YAML that :func:`rl_inventory.training.train.hyperparameter_overrides` parses.

    Floats keep a decimal point (``1.0e-05``): YAML 1.1 reads ``1e-05`` as a string.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        text = repr(value)
        if "e" in text and "." not in text.split("e")[0]:
            mantissa, exponent = text.split("e")
            text = f"{mantissa}.0e{exponent}"
        return text
    return json.dumps(value)


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    node: Any = values
    for key in path.split("."):
        node = node[key]
    return node


def hyperparameters(config: Config, config_file: str, overrides: Sequence[str]) -> dict[str, str]:
    """The job's hyperparameters, all strings, as SageMaker passes them to ``train.py``.

    ``config`` names the YAML in the bundle. Then come the brief's knobs (learning rate,
    discount, steps) and every other short name of the chosen algorithm, with the
    values of the resolved config, so the SageMaker console shows what the run used.
    Last come dotted overrides that no short name covers. ``sagemaker.*`` settings stay
    local: the container does not need them.
    """
    t = config.require_training()
    other = "dqn" if t.algo == "ppo" else "ppo"
    values = config.model_dump(mode="json")
    out = {"config": config_file}
    seen: set[str] = set()
    for name in ALGO_HYPERPARAMETERS:
        path = f"training.{t.algo}.{name}"
        out[name] = hyperparameter_text(_lookup(values, path))
        seen.add(path)
    for alias, path in HYPERPARAMETER_ALIASES.items():
        if path in seen or path.startswith(f"training.{other}."):
            continue
        out[alias] = hyperparameter_text(_lookup(values, path))
        seen.add(path)
    for item in overrides:
        path, value = item.split("=", 1)
        if path not in seen and not path.startswith("sagemaker."):
            out[path] = value
            seen.add(path)
    return out


# --- the estimator ----------------------------------------------------------------------


def job_name(project: str, algo: str, now: dt.datetime) -> str:
    """``<project>-<algo>-YYYYmmdd-HHMMSS`` (UTC); the prefix matches the IAM policies."""
    return f"{project}-{algo}-{now.astimezone(dt.timezone.utc):%Y%m%d-%H%M%S}"


def metric_definitions() -> list[dict[str, str]]:
    """The estimator's ``metric_definitions``: the regexes of the ``METRIC``/``EVAL`` lines."""
    return [dict(d) for d in METRIC_DEFINITIONS]


def estimator_kwargs(
    config: Config,
    env: JobEnv,
    bundle: SourceBundle,
    job: str,
    hyper: Mapping[str, str],
    *,
    sha: str | None = None,
    tags: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Keyword arguments of ``sagemaker.pytorch.PyTorch`` (script mode on the AWS image).

    The job always carries the project tag; ``tags`` adds more (a sweep's experiment).
    """
    sm = config.require_sagemaker()
    algo = config.require_training().algo
    environment = {"SAGEMAKER_TRAINING_MODULE": SAGEMAKER_TRAINING_MODULE}
    if sha:
        environment["GIT_SHA"] = sha
    kwargs: dict[str, Any] = {
        "entry_point": ENTRY_POINT,
        "source_dir": str(bundle.root),
        "role": env.role_arn,
        "image_uri": sm.image_uri(env.region),
        "framework_version": sm.framework_version,
        "py_version": sm.py_version,
        "instance_type": sm.instance_type,
        "instance_count": sm.instance_count,
        "volume_size": sm.volume_size_gb,
        "use_spot_instances": sm.use_spot_instances,
        "max_run": sm.max_run_seconds,
        "checkpoint_s3_uri": f"s3://{env.bucket}/{CHECKPOINT_PREFIX}/{job}",
        "checkpoint_local_path": CHECKPOINT_LOCAL_PATH,
        "output_path": f"s3://{env.bucket}/{OUTPUT_PREFIX}",
        "code_location": f"s3://{env.bucket}/{CODE_PREFIX}",
        "base_job_name": f"{env.project}-{algo}",
        "tags": [
            {"Key": TAG_KEY, "Value": env.project},
            *({"Key": k, "Value": v} for k, v in tags if k != TAG_KEY),
        ],
        "hyperparameters": dict(hyper),
        "metric_definitions": metric_definitions(),
        "environment": environment,
        "disable_profiler": True,
        "debugger_hook_config": False,
    }
    if sm.use_spot_instances:
        kwargs["max_wait"] = sm.max_wait_seconds
    return kwargs


def sagemaker_session(boto_session: boto3.Session, bucket: str | None) -> Any:
    """A ``sagemaker.Session`` on ``boto_session``, with the project bucket as default."""
    os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")  # v2 is pinned on purpose
    from sagemaker.session import Session  # noqa: PLC0415 - slow import, only when launching

    return Session(boto_session=boto_session, default_bucket=bucket)


def build_estimator(kwargs: Mapping[str, Any], session: Any) -> Framework:
    """The PyTorch estimator."""
    os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")
    from sagemaker.pytorch.estimator import PyTorch  # noqa: PLC0415

    return PyTorch(sagemaker_session=session, **kwargs)


# --- launch -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LaunchArgs:
    """Options of ``rl-inventory aws train``."""

    config_path: Path
    settings: tuple[str, ...] = ()
    instance_type: str | None = None
    wait: bool = True
    dataset_version: str | None = None
    data_uri: str | None = None
    dry_run: bool = False
    env_file: Path = ENV_FILE
    job_env: JobEnv | None = None
    """Bucket, role and region to use instead of reading ``env_file`` (the notebook)."""
    job_name: str | None = None
    """Fixed job name (a sweep's); default ``<project>-<algo>-<UTC time>``."""
    tags: tuple[tuple[str, str], ...] = ()
    """Tags besides the project tag."""


@dataclasses.dataclass(frozen=True)
class PreparedJob:
    """A training job ready to start: inputs uploaded, code packaged, estimator built.

    ``estimator`` is None in a dry run. ``kwargs["source_dir"]`` exists only inside
    :func:`prepared_job`, so call ``estimator.fit`` there.
    """

    job_name: str
    data_uri: str
    kwargs: dict[str, Any]
    config: Config
    estimator: Any | None


@dataclasses.dataclass(frozen=True)
class LaunchResult:
    """The job that was (or, in a dry run, would have been) started."""

    job_name: str
    data_uri: str
    kwargs: dict[str, Any]
    started: bool


@contextlib.contextmanager
def prepared_job(
    args: LaunchArgs,
    *,
    session_factory: Any = make_session,
    estimator_factory: Any = build_estimator,
    sagemaker_session_factory: Any = sagemaker_session,
    now: dt.datetime | None = None,
) -> Iterator[PreparedJob]:
    """Upload the data, package the code and build the estimator, without starting it.

    The code bundle lives in a temporary folder that is removed when the block ends.
    A dry run uploads nothing and builds no estimator.

    Raises:
        AwsError: If ``.env.aws`` or the inputs are missing.
        TrainingError, ConfigError: On a bad config or override.
    """
    env = args.job_env or load_job_env(args.env_file)
    settings = list(args.settings)
    if args.instance_type:
        settings.append(f"sagemaker.instance_type={args.instance_type}")
    config, overrides = resolve_training_config(args.config_path, settings)
    sm = config.require_sagemaker()
    algo = config.require_training().algo
    job = args.job_name or job_name(env.project, algo, now or dt.datetime.now(dt.timezone.utc))
    boto = None if args.dry_run else session_factory(env.profile, env.region)
    if args.data_uri:
        data_uri = args.data_uri
        logger.info("using the dataset at %s (no upload)", data_uri)
    else:
        files = dataset_files(config)
        version = args.dataset_version or dataset_version(files, config.data.sample.mode)
        if boto is None:
            data_uri = dataset_uri(env.bucket, version)
            logger.info("dry run: would upload %d file(s) to %s", len(files), data_uri)
        else:
            data_uri = upload_dataset(boto.client("s3"), env.bucket, version, files).uri
    with tempfile.TemporaryDirectory(prefix="rl-inventory-bundle-") as tmp:
        bundle = package_source(Path(tmp) / "source", args.config_path, sm.python_version)
        hyper = hyperparameters(config, bundle.config, overrides)
        kwargs = estimator_kwargs(config, env, bundle, job, hyper, sha=git_sha(), tags=args.tags)
        logger.info(
            "job %s on %s (spot %s, max_run %d s), image %s",
            job,
            sm.instance_type,
            sm.use_spot_instances,
            sm.max_run_seconds,
            kwargs["image_uri"],
        )
        logger.info("hyperparameters: %s", json.dumps(hyper, sort_keys=True))
        logger.info("bundle: %d files", len(bundle_files(bundle.root)))
        estimator = (
            None
            if boto is None
            else estimator_factory(kwargs, sagemaker_session_factory(boto, env.bucket))
        )
        yield PreparedJob(job, data_uri, kwargs, config, estimator)


def launch(
    args: LaunchArgs,
    *,
    session_factory: Any = make_session,
    estimator_factory: Any = build_estimator,
    sagemaker_session_factory: Any = sagemaker_session,
    now: dt.datetime | None = None,
) -> LaunchResult:
    """Upload the data, package the code and start the training job.

    A dry run uploads nothing and starts nothing; it logs what would happen.

    Raises:
        AwsError: If ``.env.aws`` or the inputs are missing.
        TrainingError, ConfigError: On a bad config or override.
    """
    with prepared_job(
        args,
        session_factory=session_factory,
        estimator_factory=estimator_factory,
        sagemaker_session_factory=sagemaker_session_factory,
        now=now,
    ) as job:
        if job.estimator is None:
            logger.info("dry run: no job started")
            return LaunchResult(job.job_name, job.data_uri, job.kwargs, started=False)
        job.estimator.fit(
            {TRAINING_CHANNEL: job.data_uri},
            wait=args.wait,
            logs=args.wait,
            job_name=job.job_name,
        )
    logger.info(
        "started %s; follow it with `rl-inventory aws monitor --job %s`", job.job_name, job.job_name
    )
    if not args.wait:
        logger.warning("the job runs and bills until it ends; check with scripts/aws_status.sh")
    return LaunchResult(job.job_name, job.data_uri, job.kwargs, started=True)
