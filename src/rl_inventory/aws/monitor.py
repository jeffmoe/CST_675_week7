"""Follow and fetch a SageMaker training job (brief Step 2, "Monitor training performance").

``rl-inventory aws monitor --job <name>``:

* logs the job's status and, for spot jobs, the saving: ``1 - billable / training``
  seconds from ``DescribeTrainingJob``;
* reads the ``train:*`` and ``validation:*`` series that SageMaker extracted from the
  ``METRIC`` and ``EVAL`` log lines into CloudWatch (``sagemaker.analytics.
  TrainingJobAnalytics``). It saves them to ``<results_dir>/<job>/cloudwatch_metrics.csv``;
* plots CloudWatch's reward over wall-clock time next to ``reward_history.csv`` per
  episode, from the job's ``output.tar.gz``, into ``<results_dir>/<job>/figures/``;
* logs the CloudWatch log group and the console links.

``rl-inventory aws fetch --job <name>`` downloads ``model.tar.gz`` and ``output.tar.gz``
and extracts them to ``<results_dir>/<job>/model`` and ``<results_dir>/<job>/output``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

import pandas as pd
from matplotlib.figure import Figure

from rl_inventory.aws.common import TRAINING_LOG_GROUP, AwsError
from rl_inventory.figure_style import BLUE_RAMP, DPI, INK_SECONDARY, style_axes
from rl_inventory.training.callbacks import HISTORY_FILE, METRIC_DEFINITIONS

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client
    from mypy_boto3_sagemaker import SageMakerClient

logger = logging.getLogger(__name__)

METRICS_FILE = "cloudwatch_metrics.csv"
FIGURE_FILE = "reward_cloudwatch_vs_history.png"
REWARD_METRIC = "train:reward"
METRIC_NAMES = tuple(d["Name"] for d in METRIC_DEFINITIONS)
MODEL_ARCHIVE = "model.tar.gz"
OUTPUT_ARCHIVE = "output.tar.gz"
JOB_SUMMARY_FILE = "job_summary.json"
ROLLING_EPISODES = 10
SECONDS_PER_MINUTE = 60.0

Analytics = Callable[[str, Sequence[str], int], pd.DataFrame]
"""``(job, metric names, period seconds) -> frame`` with timestamp, metric_name, value."""


# --- describe ---------------------------------------------------------------------------


def spot_savings(training_seconds: int | None, billable_seconds: int | None) -> float | None:
    """Share of training time not billed (managed spot), or None before it is known."""
    if not training_seconds or billable_seconds is None:
        return None
    return 1.0 - billable_seconds / training_seconds


@dataclasses.dataclass(frozen=True)
class JobSummary:
    """The fields of ``DescribeTrainingJob`` that monitoring needs."""

    name: str
    status: str
    secondary_status: str
    failure_reason: str | None
    instance_type: str
    spot: bool
    training_seconds: int | None
    billable_seconds: int | None
    model_uri: str | None
    output_uri: str | None

    @property
    def savings(self) -> float | None:
        """Spot saving as a share of training time."""
        return spot_savings(self.training_seconds, self.billable_seconds)

    @property
    def finished(self) -> bool:
        """Whether the job has stopped running."""
        return self.status in {"Completed", "Failed", "Stopped"}


def summarize(desc: Mapping[str, Any]) -> JobSummary:
    """A :class:`JobSummary` from a ``DescribeTrainingJob`` response."""
    name = str(desc["TrainingJobName"])
    output_path = desc.get("OutputDataConfig", {}).get("S3OutputPath")
    output_uri = (
        f"{str(output_path).rstrip('/')}/{name}/output/{OUTPUT_ARCHIVE}" if output_path else None
    )
    return JobSummary(
        name=name,
        status=str(desc.get("TrainingJobStatus", "Unknown")),
        secondary_status=str(desc.get("SecondaryStatus", "")),
        failure_reason=desc.get("FailureReason"),
        instance_type=str(desc.get("ResourceConfig", {}).get("InstanceType", "")),
        spot=bool(desc.get("EnableManagedSpotTraining", False)),
        training_seconds=desc.get("TrainingTimeInSeconds"),
        billable_seconds=desc.get("BillableTimeInSeconds"),
        model_uri=desc.get("ModelArtifacts", {}).get("S3ModelArtifacts"),
        output_uri=output_uri,
    )


def describe(sm: SageMakerClient, job: str) -> JobSummary:
    """Describe ``job``.

    Raises:
        AwsError: If the job does not exist or cannot be read.
    """
    from botocore.exceptions import ClientError  # noqa: PLC0415

    try:
        return summarize(sm.describe_training_job(TrainingJobName=job))
    except ClientError as exc:
        msg = f"cannot describe training job {job}: {exc}"
        raise AwsError(msg) from exc


def console_url(region: str, job: str) -> str:
    """The job's page in the SageMaker console."""
    return f"https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/jobs/{job}"


def logs_url(region: str, job: str) -> str:
    """The job's log streams in the CloudWatch console (URL-encoded the console's way)."""

    def enc(text: str) -> str:
        return quote(quote(text, safe=""), safe="").replace("%", "$")

    group = enc(TRAINING_LOG_GROUP)
    query = enc(f"?logStreamNameFilter={job}")
    return (
        f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}"
        f"#logsV2:log-groups/log-group/{group}/log-events{query}"
    )


def summary_lines(summary: JobSummary, region: str) -> list[str]:
    """Human-readable status lines."""
    lines = [
        f"job {summary.name}: {summary.status} ({summary.secondary_status})",
        f"instance {summary.instance_type}, managed spot {'on' if summary.spot else 'off'}",
    ]
    if summary.failure_reason:
        lines.append(f"failure reason: {summary.failure_reason}")
    if summary.training_seconds is not None:
        billable = summary.billable_seconds
        lines.append(f"training time {summary.training_seconds} s, billable {billable} s")
    if summary.savings is not None:
        lines.append(f"spot saving: {summary.savings:.0%} of training time not billed")
    lines += [
        f"CloudWatch log group: {TRAINING_LOG_GROUP} (streams {summary.name}/algo-1-*)",
        f"logs: {logs_url(region, summary.name)}",
        f"console: {console_url(region, summary.name)}",
    ]
    return lines


# --- metrics and plots ------------------------------------------------------------------


def training_job_analytics(session: Any) -> Analytics:
    """An :data:`Analytics` backed by ``sagemaker.analytics.TrainingJobAnalytics``."""

    def read(job: str, names: Sequence[str], period: int) -> pd.DataFrame:
        from sagemaker.analytics import TrainingJobAnalytics  # noqa: PLC0415

        analytics: Any = TrainingJobAnalytics  # the v2 SDK is untyped
        frame = analytics(
            training_job_name=job,
            metric_names=list(names),
            sagemaker_session=session,
            period=period,
        ).dataframe()
        return cast("pd.DataFrame", frame)

    return read


def tidy_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns ``timestamp`` (seconds since the job started), ``metric_name``, ``value``."""
    columns = ["timestamp", "metric_name", "value"]
    if frame.empty:
        empty: pd.DataFrame = pd.DataFrame({c: [] for c in columns})
        return empty
    out = frame.loc[:, columns].sort_values(["metric_name", "timestamp"], kind="stable")
    return cast("pd.DataFrame", out.reset_index(drop=True))


def plot_reward(metrics: pd.DataFrame, history: Path | None, out: Path) -> Path:
    """Reward from CloudWatch over time next to ``reward_history.csv`` per episode."""
    fig = Figure(figsize=(11, 4.2))
    cw_ax, hist_ax = fig.subplots(1, 2)
    reward = metrics[metrics["metric_name"] == REWARD_METRIC]
    if reward.empty:
        cw_ax.text(0.5, 0.5, "no CloudWatch reward yet", ha="center", color=INK_SECONDARY)
    else:
        minutes = reward["timestamp"].astype(float) / SECONDS_PER_MINUTE
        cw_ax.plot(minutes, reward["value"], color=BLUE_RAMP[4], linewidth=2)
    cw_ax.set_xlabel("Minutes since the job started")
    cw_ax.set_ylabel("Reward (per-minute average)")
    cw_ax.set_title("CloudWatch train:reward")
    style_axes(cw_ax, grid_axis="both")
    if history is not None and history.is_file():
        frame = pd.read_csv(history).sort_values("episode", kind="stable")
        rolling = frame["reward"].rolling(ROLLING_EPISODES, min_periods=1).mean()
        hist_ax.plot(frame["episode"], frame["reward"], color=BLUE_RAMP[1], linewidth=1)
        hist_ax.plot(frame["episode"], rolling, color=BLUE_RAMP[4], linewidth=2)
    else:
        hist_ax.text(0.5, 0.5, "reward_history.csv not fetched", ha="center", color=INK_SECONDARY)
    hist_ax.set_xlabel("Episodes")
    hist_ax.set_ylabel(f"Reward (rolling mean of {ROLLING_EPISODES} in dark)")
    hist_ax.set_title("reward_history.csv from output.tar.gz")
    style_axes(hist_ax, grid_axis="both")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    logger.info("wrote %s", out)
    return out


# --- archives ---------------------------------------------------------------------------


def split_s3_uri(uri: str) -> tuple[str, str]:
    """``s3://bucket/key`` as ``(bucket, key)``.

    Raises:
        AwsError: If ``uri`` is not an S3 URI.
    """
    if not uri.startswith("s3://") or "/" not in uri[5:]:
        msg = f"not an s3://bucket/key URI: {uri}"
        raise AwsError(msg)
    bucket, key = uri[5:].split("/", 1)
    return bucket, key


def safe_extract(archive: Path, dest: Path) -> list[Path]:
    """Extract regular files and folders only, refusing paths that leave ``dest``.

    Raises:
        AwsError: On an absolute path, ``..``, a link or a device in the archive.
    """
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    written: list[Path] = []
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            name = PurePosixPath(member.name)
            target = (root / name).resolve()
            if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                msg = f"refusing to extract {member.name!r} from {archive}"
                raise AwsError(msg)
            if root not in (target, *target.parents):
                msg = f"refusing to extract {member.name!r} outside {dest}"
                raise AwsError(msg)
        for member in members:
            target = root / PurePosixPath(member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:  # pragma: no cover - regular files always have data
                continue
            with source, target.open("wb") as handle:
                handle.write(source.read())
            written.append(target)
    return written


def download_archive(s3: S3Client, uri: str, archive: Path, dest: Path) -> list[Path]:
    """Download ``uri`` to ``archive`` and extract it into ``dest``.

    Raises:
        AwsError: If the object cannot be downloaded.
    """
    from botocore.exceptions import ClientError  # noqa: PLC0415

    bucket, key = split_s3_uri(uri)
    archive.parent.mkdir(parents=True, exist_ok=True)
    try:
        s3.download_file(bucket, key, str(archive))
    except ClientError as exc:
        msg = f"cannot download {uri}: {exc}"
        raise AwsError(msg) from exc
    files = safe_extract(archive, dest)
    logger.info("extracted %d file(s) from %s into %s", len(files), uri, dest)
    return files


def job_dir(results_dir: Path, job: str) -> Path:
    """``<results_dir>/<job>``."""
    return results_dir / job


def fetch(sm: SageMakerClient, s3: S3Client, job: str, results_dir: Path) -> dict[str, Path]:
    """Download and extract the job's model and outputs, and save the job's summary.

    The summary (``job_summary.json``: status, instance, spot, training and billable
    seconds) is what the implementation report reads for the job's cost.

    Returns:
        ``{"model": <dir>, "output": <dir>, "summary": <job_summary.json>}``.

    Raises:
        AwsError: If the job has not completed or its archives are missing.
    """
    summary = describe(sm, job)
    if summary.status != "Completed":
        msg = f"{job} is {summary.status}; fetch works once it has completed"
        raise AwsError(msg)
    if not summary.model_uri or not summary.output_uri:
        msg = f"{job} reports no model or output location"
        raise AwsError(msg)
    base = job_dir(results_dir, job)
    download_archive(s3, summary.model_uri, base / MODEL_ARCHIVE, base / "model")
    download_archive(s3, summary.output_uri, base / OUTPUT_ARCHIVE, base / "output")
    summary_path = base / JOB_SUMMARY_FILE
    summary_path.write_text(
        json.dumps(dataclasses.asdict(summary), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("plot it again with `rl-inventory plot-training %s`", base)
    return {"model": base / "model", "output": base / "output", "summary": summary_path}


@dataclasses.dataclass(frozen=True)
class MonitorResult:
    """What ``monitor`` found and wrote."""

    summary: JobSummary
    metrics_csv: Path | None
    figure: Path | None


def monitor(
    sm: SageMakerClient,
    s3: S3Client,
    analytics: Analytics,
    job: str,
    results_dir: Path,
    *,
    region: str,
    period: int,
    plot: bool = True,
) -> MonitorResult:
    """Log the status, save the CloudWatch metrics and plot them (see the module notes)."""
    summary = describe(sm, job)
    for line in summary_lines(summary, region):
        logger.info("%s", line)
    base = job_dir(results_dir, job)
    try:
        metrics = tidy_metrics(analytics(job, METRIC_NAMES, period))
    except Exception as exc:
        logger.warning("no CloudWatch metrics for %s yet: %s", job, exc)
        metrics = tidy_metrics(pd.DataFrame())
    metrics_csv: Path | None = None
    if not metrics.empty:
        base.mkdir(parents=True, exist_ok=True)
        metrics_csv = base / METRICS_FILE
        metrics.to_csv(metrics_csv, index=False)
        logger.info("wrote %d metric points to %s", len(metrics), metrics_csv)
        for name, group in metrics.groupby("metric_name"):
            logger.info("%s: last %.4f (%d points)", name, group["value"].iloc[-1], len(group))
    history = base / "output" / HISTORY_FILE
    if summary.status == "Completed" and summary.output_uri and not history.is_file():
        download_archive(s3, summary.output_uri, base / OUTPUT_ARCHIVE, base / "output")
    figure = None
    if plot and (not metrics.empty or history.is_file()):
        figure = plot_reward(metrics, history, base / "figures" / FIGURE_FILE)
    if not summary.finished:
        logger.warning("%s is still running and billing; run monitor again later", job)
    return MonitorResult(summary, metrics_csv, figure)
