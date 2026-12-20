"""Monitoring and fetching a training job, and the ``rl-inventory aws`` CLI (no real AWS)."""

from __future__ import annotations

import io
import json
import logging
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pandas as pd
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from fixtures import aws_factory as af
from rl_inventory import cli
from rl_inventory.aws import cli as aws_cli
from rl_inventory.aws import monitor as mon
from rl_inventory.aws.common import AwsError, write_env_file

JOB = "rl-inventory-ppo-20261219-093005"
OUTPUT = f"s3://{af.BUCKET}/output"
MODEL_KEY = f"output/{JOB}/output/model.tar.gz"
OUTPUT_KEY = f"output/{JOB}/output/output.tar.gz"
HISTORY = "timestep,episode,world,reward\n640,1,0,-0.5\n1280,2,1,-0.4\n1920,3,0,-0.3\n"


def describe_response(status: str = "Completed", **extra: Any) -> dict[str, Any]:
    return {
        "TrainingJobName": JOB,
        "TrainingJobStatus": status,
        "SecondaryStatus": "Completed" if status == "Completed" else "Training",
        "ResourceConfig": {"InstanceType": "ml.c5.xlarge"},
        "EnableManagedSpotTraining": True,
        "TrainingTimeInSeconds": 400,
        "BillableTimeInSeconds": 120,
        "ModelArtifacts": {"S3ModelArtifacts": f"s3://{af.BUCKET}/{MODEL_KEY}"},
        "OutputDataConfig": {"S3OutputPath": OUTPUT},
        **extra,
    }


def tar_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def metrics_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [120.0, 60.0, 60.0],
            "metric_name": ["train:reward", "train:reward", "train:cost"],
            "value": [-0.3, -0.5, 900.0],
        }
    )


@pytest.fixture
def sess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[boto3.Session]:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        s = af.session()
        s3 = s.client("s3")
        s3.create_bucket(Bucket=af.BUCKET)
        s3.put_object(
            Bucket=af.BUCKET,
            Key=MODEL_KEY,
            Body=tar_bytes({"model.zip": b"zip", "run_info.json": b"{}"}),
        )
        s3.put_object(
            Bucket=af.BUCKET,
            Key=OUTPUT_KEY,
            Body=tar_bytes({"reward_history.csv": HISTORY.encode(), "figures/a.png": b"png"}),
        )
        yield s


def sm_client(status: str = "Completed", **extra: Any) -> MagicMock:
    sm = MagicMock()
    sm.describe_training_job.return_value = describe_response(status, **extra)
    return sm


# --- describe ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("training", "billable", "saving"),
    [(400, 120, 0.7), (100, 100, 0.0), (None, 10, None), (0, 0, None), (100, None, None)],
)
def test_spot_savings(training: int | None, billable: int | None, saving: float | None) -> None:
    result = mon.spot_savings(training, billable)
    assert result == (None if saving is None else pytest.approx(saving))


def test_summary_and_lines() -> None:
    summary = mon.summarize(describe_response(FailureReason="out of memory"))
    assert summary.output_uri == f"{OUTPUT}/{JOB}/output/output.tar.gz"
    assert summary.savings == pytest.approx(0.7)
    assert summary.finished
    text = "\n".join(mon.summary_lines(summary, af.REGION))
    assert "spot saving: 70%" in text
    assert "out of memory" in text
    assert "/aws/sagemaker/TrainingJobs" in text
    assert mon.console_url(af.REGION, JOB) in text
    assert "logStreamNameFilter" in mon.logs_url(af.REGION, JOB)
    assert "$252Faws$252Fsagemaker$252FTrainingJobs" in mon.logs_url(af.REGION, JOB)


def test_summary_of_a_job_just_started() -> None:
    summary = mon.summarize({"TrainingJobName": JOB, "TrainingJobStatus": "InProgress"})
    assert summary.output_uri is None
    assert summary.savings is None
    assert not summary.finished
    assert len(mon.summary_lines(summary, af.REGION)) == 5


def test_describe_errors_are_aws_errors() -> None:
    sm = MagicMock()
    sm.describe_training_job.side_effect = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "not found"}}, "Describe"
    )
    with pytest.raises(AwsError, match="cannot describe"):
        mon.describe(sm, JOB)


# --- archives ---------------------------------------------------------------------------


def test_split_s3_uri() -> None:
    assert mon.split_s3_uri("s3://b/k/x.tar.gz") == ("b", "k/x.tar.gz")
    with pytest.raises(AwsError):
        mon.split_s3_uri("https://b/k")


@pytest.mark.parametrize("name", ["../evil.txt", "/etc/evil", "a/../../evil"])
def test_safe_extract_refuses_escaping_paths(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "x.tar.gz"
    archive.write_bytes(tar_bytes({name: b"x"}))
    with pytest.raises(AwsError, match="refusing"):
        mon.safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_safe_extract_refuses_links(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    archive = tmp_path / "x.tar.gz"
    archive.write_bytes(buffer.getvalue())
    with pytest.raises(AwsError, match="refusing"):
        mon.safe_extract(archive, tmp_path / "out")


def test_safe_extract_writes_folders_and_files(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        folder = tarfile.TarInfo("figures")
        folder.type = tarfile.DIRTYPE
        tar.addfile(folder)
        info = tarfile.TarInfo("figures/a.png")
        info.size = 3
        tar.addfile(info, io.BytesIO(b"png"))
    archive = tmp_path / "x.tar.gz"
    archive.write_bytes(buffer.getvalue())
    written = mon.safe_extract(archive, tmp_path / "out")
    assert written == [(tmp_path / "out" / "figures" / "a.png").resolve()]


def test_fetch_extracts_model_and_outputs(sess: boto3.Session, tmp_path: Path) -> None:
    out = mon.fetch(sm_client(), sess.client("s3"), JOB, tmp_path / "results")
    assert (out["model"] / "model.zip").read_bytes() == b"zip"
    assert (out["output"] / "reward_history.csv").read_text(encoding="utf-8") == HISTORY
    assert (out["output"] / "figures" / "a.png").is_file()
    saved = json.loads(out["summary"].read_text(encoding="utf-8"))
    assert saved["name"] == JOB
    assert saved["status"] == "Completed"
    assert {"instance_type", "spot", "training_seconds", "billable_seconds"} <= set(saved)


def test_fetch_needs_a_completed_job(sess: boto3.Session, tmp_path: Path) -> None:
    with pytest.raises(AwsError, match="InProgress"):
        mon.fetch(sm_client("InProgress"), sess.client("s3"), JOB, tmp_path)
    no_model = sm_client(ModelArtifacts={})
    with pytest.raises(AwsError, match="no model"):
        mon.fetch(no_model, sess.client("s3"), JOB, tmp_path)


def test_fetch_reports_a_missing_archive(sess: boto3.Session, tmp_path: Path) -> None:
    sess.client("s3").delete_object(Bucket=af.BUCKET, Key=OUTPUT_KEY)
    with pytest.raises(AwsError, match="cannot download"):
        mon.fetch(sm_client(), sess.client("s3"), JOB, tmp_path)


# --- monitor ----------------------------------------------------------------------------


def test_monitor_saves_metrics_fetches_history_and_plots(
    sess: boto3.Session, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[tuple[str, tuple[str, ...], int]] = []

    def analytics(job: str, names: Any, period: int) -> pd.DataFrame:
        calls.append((job, tuple(names), period))
        return metrics_frame()

    with caplog.at_level(logging.INFO):
        result = mon.monitor(
            sm_client(), sess.client("s3"), analytics, JOB, tmp_path, region=af.REGION, period=60
        )
    assert calls == [(JOB, mon.METRIC_NAMES, 60)]
    assert "train:reward" in mon.METRIC_NAMES
    assert result.metrics_csv == tmp_path / JOB / "cloudwatch_metrics.csv"
    saved = pd.read_csv(result.metrics_csv)
    assert list(saved.columns) == ["timestamp", "metric_name", "value"]
    assert list(saved[saved["metric_name"] == "train:reward"]["timestamp"]) == [60.0, 120.0]
    assert (tmp_path / JOB / "output" / "reward_history.csv").is_file()
    assert result.figure is not None
    assert result.figure.stat().st_size > 0
    assert "spot saving: 70%" in caplog.text
    assert "/aws/sagemaker/TrainingJobs" in caplog.text


def test_monitor_of_a_running_job_without_metrics(
    sess: boto3.Session, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def analytics(job: str, names: Any, period: int) -> pd.DataFrame:
        msg = "No metrics"
        raise RuntimeError(msg)

    with caplog.at_level(logging.INFO):
        result = mon.monitor(
            sm_client("InProgress"),
            sess.client("s3"),
            analytics,
            JOB,
            tmp_path,
            region=af.REGION,
            period=60,
        )
    assert result.metrics_csv is None
    assert result.figure is None
    assert "still running" in caplog.text
    assert "no CloudWatch metrics" in caplog.text


def test_plot_without_any_data(tmp_path: Path) -> None:
    out = mon.plot_reward(mon.tidy_metrics(pd.DataFrame()), None, tmp_path / "f.png")
    assert out.is_file()


def test_training_job_analytics_wraps_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    import sagemaker.analytics

    fake = MagicMock()
    fake.return_value.dataframe.return_value = metrics_frame()
    monkeypatch.setattr(sagemaker.analytics, "TrainingJobAnalytics", fake)
    frame = mon.training_job_analytics("session")(JOB, ["train:reward"], 60)
    assert len(frame) == 3
    fake.assert_called_once_with(
        training_job_name=JOB, metric_names=["train:reward"], sagemaker_session="session", period=60
    )


# --- CLI --------------------------------------------------------------------------------


def write_env(tmp_path: Path) -> Path:
    path = tmp_path / ".env.aws"
    write_env_file(
        path,
        {
            "AWS_REGION": af.REGION,
            "RL_BUCKET": af.BUCKET,
            "RL_EXECUTION_ROLE_ARN": af.ROLE_ARN,
        },
    )
    return path


def test_cli_train_dry_run(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    argv = [
        "aws",
        "train",
        "--config",
        "configs/smoke.yaml",
        "--env-file",
        str(write_env(tmp_path)),
        "--data-uri",
        "s3://b/data/v1/",
        "--set",
        "ent_coef=0.004",
        "--no-wait",
        "--dry-run",
    ]
    with caplog.at_level(logging.INFO):
        assert cli.main(argv) == 0
    assert "dry run: no job started" in caplog.text
    assert '"ent_coef": "0.004"' in caplog.text


def test_cli_train_without_env_file_fails(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    argv = ["train", "--config", "configs/smoke.yaml", "--env-file", str(tmp_path / "none")]
    assert aws_cli.main(argv) == 1
    assert "provision.sh" in caplog.text


@pytest.mark.parametrize("action", ["monitor", "fetch"])
def test_cli_monitor_and_fetch(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boto = MagicMock()
    sessions: list[tuple[Any, Any]] = []
    monkeypatch.setattr(aws_cli, "make_session", lambda p, r: sessions.append((p, r)) or boto)
    monkeypatch.setattr(aws_cli, "sagemaker_session", lambda b, bucket: ("sm", bucket))
    monitor = MagicMock()
    fetch = MagicMock()
    monkeypatch.setattr(mon, "monitor", monitor)
    monkeypatch.setattr(mon, "fetch", fetch)
    env = write_env(tmp_path)
    argv = [action, "--job", JOB, "--env-file", str(env), "--profile", "dev"]
    assert aws_cli.main(argv) == 0
    assert sessions == [("dev", af.REGION)]
    if action == "fetch":
        fetch.assert_called_once()
        assert fetch.call_args.args[2:] == (JOB, Path("results/training"))
        monitor.assert_not_called()
    else:
        monitor.assert_called_once()
        assert monitor.call_args.kwargs == {"region": af.REGION, "period": 60, "plot": True}


def test_cli_fetch_failure_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aws_cli, "make_session", lambda p, r: MagicMock())
    monkeypatch.setattr(mon, "fetch", MagicMock(side_effect=AwsError("not completed")))
    argv = ["fetch", "--job", JOB, "--env-file", str(tmp_path / "none"), "--region", "eu-west-1"]
    assert aws_cli.main(argv) == 1


def test_cli_aws_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["aws", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert all(word in out for word in ("train", "monitor", "fetch"))
