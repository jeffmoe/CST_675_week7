"""Launch a sweep folder's experiments as SageMaker spot jobs (``rl-inventory aws sweep``).

Each experiment runs once per seed. Jobs are named
``<project>-<sweep>-<experiment>-s<n>-<YYYYmmdd-HHMMSS>`` (UTC time of the sweep), which
keeps the ``<project>`` prefix the IAM policies allow, and are tagged with ``project``,
``sweep``, ``experiment`` and ``seed``. At most ``max_parallel`` sweep jobs run at once:
before each launch the sweep counts its jobs still in progress and waits while the limit
is reached. Every started job is recorded in
``<experiments.results_dir>/<sweep>/sweep.json``, which ``experiments compare`` reads.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rl_inventory.aws.common import DEFAULT_PROJECT, ENV_FILE, TAG_KEY, make_session
from rl_inventory.aws.training_job import LaunchArgs, launch, load_job_env
from rl_inventory.config import Config, load_config
from rl_inventory.experiments.spec import ExperimentError, ExperimentSpec, load_sweep, sweep_name

logger = logging.getLogger(__name__)

MANIFEST_FILE = "sweep.json"
MAX_JOB_NAME = 63
JOB_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")
"""SageMaker's training-job name rule."""


@dataclasses.dataclass(frozen=True)
class SweepJob:
    """One training job of a sweep."""

    experiment: str
    seed: int
    seed_index: int
    job_name: str
    base_config: Path
    settings: tuple[str, ...]
    tags: tuple[tuple[str, str], ...]

    def record(self) -> dict[str, Any]:
        """The manifest entry."""
        return {
            "experiment": self.experiment,
            "seed": self.seed,
            "seed_index": self.seed_index,
            "job_name": self.job_name,
            "base_config": self.base_config.as_posix(),
            "settings": list(self.settings),
        }


def sweep_job_name(
    project: str, sweep: str, experiment: str, seed_index: int, at: dt.datetime
) -> str:
    """``<project>-<sweep>-<experiment>-s<seed_index>-<YYYYmmdd-HHMMSS>`` (UTC).

    Raises:
        ExperimentError: If the name breaks SageMaker's rule (at most 63 characters).
    """
    stamp = at.astimezone(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"{project}-{sweep}-{experiment}-s{seed_index}-{stamp}"
    if len(name) > MAX_JOB_NAME or not JOB_NAME_PATTERN.match(name):
        msg = f"job name {name!r} is not a valid SageMaker job name (<= 63 characters)"
        raise ExperimentError(msg)
    return name


def sweep_tags(project: str, sweep: str, experiment: str, seed: int) -> tuple[tuple[str, str], ...]:
    """The job's tags: project, sweep, experiment and seed."""
    return (
        (TAG_KEY, project),
        ("sweep", sweep),
        ("experiment", experiment),
        ("seed", str(seed)),
    )


def plan_sweep(
    specs: Sequence[ExperimentSpec], project: str, sweep: str, at: dt.datetime
) -> list[SweepJob]:
    """Every job of the sweep: experiments in name order, then seeds in file order."""
    jobs: list[SweepJob] = []
    for spec in specs:
        for index, seed in enumerate(spec.seeds, start=1):
            jobs.append(
                SweepJob(
                    experiment=spec.name,
                    seed=seed,
                    seed_index=index,
                    job_name=sweep_job_name(project, sweep, spec.name, index, at),
                    base_config=spec.base_config,
                    settings=tuple(spec.seed_settings(seed)),
                    tags=sweep_tags(project, sweep, spec.name, seed),
                )
            )
    return jobs


def job_prefix(project: str, sweep: str) -> str:
    """Name prefix shared by every job of a sweep."""
    return f"{project}-{sweep}-"


def count_running(sm: Any, prefix: str) -> int:
    """Training jobs whose name contains ``prefix`` and that are still in progress."""
    paginator = sm.get_paginator("list_training_jobs")
    pages = paginator.paginate(NameContains=prefix, StatusEquals="InProgress")
    return sum(
        1
        for page in pages
        for job in page.get("TrainingJobSummaries", [])
        if str(job["TrainingJobName"]).startswith(prefix)
    )


def manifest_path(results_dir: Path, sweep: str) -> Path:
    """Where the sweep's job list is kept."""
    return results_dir / sweep / MANIFEST_FILE


def read_manifest(path: Path) -> dict[str, Any]:
    """The manifest, or an empty one when the file does not exist.

    Raises:
        ExperimentError: If the file exists but is not a sweep manifest.
    """
    if not path.is_file():
        return {"jobs": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"cannot read sweep manifest {path}: {exc}"
        raise ExperimentError(msg) from exc
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        msg = f"{path} is not a sweep manifest (no 'jobs' list)"
        raise ExperimentError(msg)
    return data


def append_manifest(path: Path, sweep: str, job: SweepJob) -> None:
    """Add a started job to the manifest (written after every launch)."""
    data = read_manifest(path)
    data["sweep"] = sweep
    data["jobs"] = [*data["jobs"], job.record()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_sweep(
    jobs: Sequence[SweepJob],
    launch: Callable[[SweepJob], None],
    running: Callable[[], int],
    *,
    max_parallel: int,
    poll_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
    on_launch: Callable[[SweepJob], None] | None = None,
) -> list[SweepJob]:
    """Start ``jobs`` in order, never more than ``max_parallel`` running at once.

    Args:
        jobs: The plan.
        launch: Starts one job and returns once SageMaker accepted it.
        running: How many of the sweep's jobs are in progress now.
        max_parallel: The limit.
        poll_seconds: Wait between checks while the limit is reached.
        sleep: Injected for tests.
        on_launch: Called after each start (records the manifest).

    Returns:
        The jobs started.
    """
    started: list[SweepJob] = []
    for n, job in enumerate(jobs, start=1):
        while (busy := running()) >= max_parallel:
            logger.info(
                "%d of %d sweep jobs running; waiting %.0f s", busy, max_parallel, poll_seconds
            )
            sleep(poll_seconds)
        launch(job)
        started.append(job)
        if on_launch is not None:
            on_launch(job)
        logger.info("started %d of %d: %s", n, len(jobs), job.job_name)
    return started


@dataclasses.dataclass(frozen=True)
class SweepArgs:
    """Options of ``rl-inventory aws sweep``."""

    folder: Path
    max_parallel: int | None = None
    dry_run: bool = False
    env_file: Path = ENV_FILE
    only: tuple[str, ...] = ()
    """Run only these experiments (all when empty)."""


def sweep_settings(specs: Sequence[ExperimentSpec]) -> Config:
    """The base config of the sweep's experiments (for project-wide sweep settings)."""
    return load_config(specs[0].base_config)


def select(specs: Sequence[ExperimentSpec], only: Sequence[str]) -> list[ExperimentSpec]:
    """The experiments named in ``only``, or all of them.

    Raises:
        ExperimentError: If ``only`` names an unknown experiment.
    """
    if not only:
        return list(specs)
    known = {s.name for s in specs}
    unknown = sorted(set(only) - known)
    if unknown:
        msg = f"unknown experiment(s): {', '.join(unknown)}; the folder has {sorted(known)}"
        raise ExperimentError(msg)
    return [s for s in specs if s.name in set(only)]


def describe_plan(jobs: Sequence[SweepJob], instance_type: str, spot: bool) -> list[str]:
    """Human-readable lines: the job count and one line per job."""
    experiments = sorted({j.experiment for j in jobs})
    lines = [
        f"{len(jobs)} job(s): {len(experiments)} experiment(s) x "
        f"{len(jobs) // max(len(experiments), 1)} seed(s) on {instance_type} (spot {spot})"
    ]
    lines += [f"  {j.job_name}  {' '.join(j.settings)}" for j in jobs]
    return lines


def _launch_job(job: SweepJob, env_file: Path, job_env: Any) -> None:
    launch(
        LaunchArgs(
            config_path=job.base_config,
            settings=job.settings,
            wait=False,
            env_file=env_file,
            job_env=job_env,
            job_name=job.job_name,
            tags=job.tags,
        )
    )


def sweep(
    args: SweepArgs,
    *,
    session_factory: Callable[[str | None, str], Any] | None = None,
    launch_job: Callable[[SweepJob], None] | None = None,
    now: dt.datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[SweepJob]:
    """Validate the sweep folder, then start its jobs (or, in a dry run, list them).

    Returns:
        The planned jobs in a dry run, else the jobs started.

    Raises:
        ExperimentError: If the folder or an experiment file is invalid.
        AwsError: If ``.env.aws`` is missing (not in a dry run).
    """
    settings = load_config().require_experiments()
    specs = select(load_sweep(args.folder, settings.max_runs), args.only)
    base = sweep_settings(specs)
    sm_settings = base.require_sagemaker()
    name = sweep_name(args.folder)
    project = DEFAULT_PROJECT
    job_env = None
    if not args.dry_run:
        job_env = load_job_env(args.env_file)
        project = job_env.project
    jobs = plan_sweep(specs, project, name, now or dt.datetime.now(dt.timezone.utc))
    for line in describe_plan(jobs, sm_settings.instance_type, sm_settings.use_spot_instances):
        logger.info("%s", line)
    if args.dry_run or job_env is None:
        logger.info("dry run: no job started")
        return jobs
    factory = session_factory or make_session
    sm = factory(job_env.profile, job_env.region).client("sagemaker")
    prefix = job_prefix(project, name)
    record = manifest_path(base.require_experiments().results_dir, name)

    def start(job: SweepJob) -> None:
        if launch_job is not None:
            launch_job(job)
        else:
            _launch_job(job, args.env_file, job_env)

    return run_sweep(
        jobs,
        start,
        lambda: count_running(sm, prefix),
        max_parallel=args.max_parallel or settings.max_parallel,
        poll_seconds=settings.poll_seconds,
        sleep=sleep,
        on_launch=lambda job: append_manifest(record, name, job),
    )
