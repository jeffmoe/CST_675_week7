"""The notebook's run context: DRY_RUN, the repository, AWS names and the data (no real AWS)."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from fixtures import aws_factory as af
from fixtures.panel_factory import grid_paths
from rl_inventory.aws.common import write_env_file
from rl_inventory.aws.training_job import dataset_files, upload_dataset
from rl_inventory.config import ConfigError
from rl_inventory.notebook import runtime as rt

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("value", "marker", "expected"),
    [
        ("1", False, True),
        ("TRUE", True, True),
        (" yes ", True, True),
        ("on", True, True),
        ("0", False, False),
        ("false", False, False),
        ("no", True, False),
        (None, True, False),  # unset on a SageMaker notebook instance: off
        (None, False, True),  # unset elsewhere: on
        ("", False, True),
    ],
)
def test_dry_run_switch(tmp_path: Path, value: str | None, marker: bool, expected: bool) -> None:
    path = tmp_path / "resource-metadata.json"
    if marker:
        path.write_text("{}", encoding="utf-8")
    env = {} if value is None else {rt.DRY_RUN_VAR: value}
    assert rt.dry_run_enabled(env, path) is expected
    assert rt.on_sagemaker_notebook(path) is marker


def test_dry_run_switch_rejects_other_words(tmp_path: Path) -> None:
    with pytest.raises(rt.NotebookError, match="DRY_RUN='maybe'"):
        rt.dry_run_enabled({rt.DRY_RUN_VAR: "maybe"}, tmp_path / "none")


def test_find_repo(tmp_path: Path) -> None:
    assert rt.find_repo(REPO / "notebooks") == REPO
    with pytest.raises(rt.NotebookError, match="clone"):
        rt.find_repo(tmp_path)


def test_dry_run_overrides_make_a_valid_config(tmp_path: Path) -> None:
    ctx = rt.NotebookContext(REPO, True, tmp_path, rt.dry_run_overrides(tmp_path), None, None)
    config = ctx.config("configs/smoke.yaml")
    assert config.data.processed_dir == tmp_path / "data"
    assert config.baselines.calibrated_path == tmp_path / "data" / "calibrated.yaml"
    assert config.require_training().run_dir == tmp_path / "training"
    assert config.require_sagemaker().endpoint.results_dir == tmp_path / "endpoint"
    split = config.data.split
    assert (split.holdout_end - split.holdout_start).days + 1 == rt.DRY_RUN_HOLDOUT_DAYS
    assert config.evaluation.replications == 2
    with pytest.raises(ConfigError):
        ctx.config(tmp_path / "missing.yaml")


def test_setup_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    ctx = rt.setup(start=REPO / "notebooks", dry_run=True, work_dir=tmp_path / "nb")
    assert Path.cwd() == REPO
    assert ctx.dry_run
    assert ctx.session is None
    assert ctx.job_env.region == "eu-west-1"
    assert ctx.job_env.bucket == "rl-inventory-000000000000-eu-west-1"
    paths = tmp_path / "nb" / "data" / "demand_paths.parquet"
    assert paths.is_file()
    assert rt.ensure_data(ctx, ctx.config("configs/smoke.yaml")) == paths
    with pytest.raises(rt.NotebookError, match="dry run"):
        ctx.client("s3")
    versions = rt.versions(ctx, ("rl-inventory", "no-such-package-x"))
    assert versions["no-such-package-x"] == "not installed"
    assert versions["mode"] == "dry run (local)"


def test_setup_reads_env_aws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env.aws"
    write_env_file(
        env,
        {"AWS_REGION": af.REGION, "RL_BUCKET": af.BUCKET, "RL_EXECUTION_ROLE_ARN": af.ROLE_ARN},
    )
    session = MagicMock()
    ctx = rt.setup(start=REPO, dry_run=False, env_file=env, session=session, work_dir=tmp_path)
    monkeypatch.chdir(tmp_path)
    assert not ctx.dry_run
    assert (ctx.job_env.bucket, ctx.job_env.role_arn) == (af.BUCKET, af.ROLE_ARN)
    assert ctx.overrides == ()
    ctx.client("s3")
    session.client.assert_called_with("s3")
    assert rt.versions(ctx)["mode"] == "SageMaker"


def _session(outputs: list[dict[str, str]] | None, *, denied: bool = False) -> MagicMock:
    session = MagicMock()
    session.region_name = "us-west-2"
    cfn, sts = MagicMock(), MagicMock()
    if denied:
        cfn.describe_stacks.side_effect = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "no"}}, "DescribeStacks"
        )
    else:
        cfn.describe_stacks.return_value = {
            "Stacks": [{"StackStatus": "CREATE_COMPLETE", "Outputs": outputs or []}]
        }
    sts.get_caller_identity.return_value = {
        "Account": "123456789012",
        "Arn": "arn:aws:sts::123456789012:assumed-role/rl-inventory-sagemaker-execution/nb",
    }
    session.client.side_effect = lambda name: {"cloudformation": cfn, "sts": sts}[name]
    return session


def test_job_env_from_stack_outputs(tmp_path: Path) -> None:
    outputs = [
        {"OutputKey": "BucketName", "OutputValue": "b"},
        {"OutputKey": "ExecutionRoleArn", "OutputValue": "arn:aws:iam::1:role/r"},
    ]
    env = rt.resolve_job_env(_session(outputs), env_file=tmp_path / "none")
    assert (env.bucket, env.role_arn, env.region) == ("b", "arn:aws:iam::1:role/r", "us-west-2")


@pytest.mark.parametrize("denied", [True, False])
def test_job_env_from_naming_rule(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, denied: bool
) -> None:
    env = rt.resolve_job_env(_session(None, denied=denied), env_file=tmp_path / "none")
    assert env.bucket == "rl-inventory-123456789012-us-west-2"
    assert env.role_arn == "arn:aws:iam::123456789012:role/rl-inventory-sagemaker-execution"
    assert ("AccessDenied" in caplog.text) is denied


def test_job_env_needs_working_credentials(tmp_path: Path) -> None:
    session = _session(None, denied=True)
    sts = session.client("sts")
    sts.get_caller_identity.side_effect = ClientError(
        {"Error": {"Code": "ExpiredToken", "Message": "x"}}, "GetCallerIdentity"
    )
    with pytest.raises(rt.AwsError, match="caller identity"):
        rt.resolve_job_env(session, env_file=tmp_path / "none")


# --- the dataset in S3 ------------------------------------------------------------------


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        s3 = boto3.client("s3", region_name=af.REGION)
        s3.create_bucket(Bucket=af.BUCKET)
        source = rt.NotebookContext(
            REPO, True, tmp_path / "src", rt.dry_run_overrides(tmp_path / "src"), None, None
        ).config("configs/smoke.yaml", "costs.fixed_order_cost=0.2")
        source.data.processed_dir.mkdir(parents=True)
        grid_paths(n_items=2, n_stores=2).to_parquet(
            source.data.processed_dir / "demand_paths.parquet", index=False
        )
        source.baselines.calibrated_path.write_text("fixed_order_cost: 0.2\n", encoding="utf-8")
        files = dataset_files(source)
        upload_dataset(s3, af.BUCKET, "smoke-old", files[:1])
        upload_dataset(s3, af.BUCKET, "smoke-new", files)
        yield s3, files


def _dest_context(tmp_path: Path, s3: Any) -> tuple[rt.NotebookContext, Any]:
    session = MagicMock()
    session.client.return_value = s3
    env = rt.JobEnv(af.BUCKET, af.ROLE_ARN, af.REGION, None, "rl-inventory")
    ctx = rt.NotebookContext(REPO, False, tmp_path, (), env, session)
    work = tmp_path / "dest"
    config = rt.NotebookContext(REPO, True, work, rt.dry_run_overrides(work), env, None).config(
        "configs/smoke.yaml"
    )
    return ctx, config


def test_latest_dataset_and_download(stored: Any, tmp_path: Path) -> None:
    s3, files = stored
    assert rt.latest_dataset(s3, af.BUCKET) in {"smoke-new", "smoke-old"}
    ctx, config = _dest_context(tmp_path, s3)
    path = rt.ensure_data(ctx, config, version="smoke-new")
    assert path == config.data.processed_dir / "demand_paths.parquet"
    assert path.read_bytes() == files[0].path.read_bytes()
    assert config.baselines.calibrated_path.read_text(encoding="utf-8").startswith("fixed")
    assert rt.ensure_data(ctx, config) == path  # now local: no download


def test_ensure_data_uses_the_newest_dataset(stored: Any, tmp_path: Path) -> None:
    s3, _ = stored
    ctx, config = _dest_context(tmp_path, s3)
    newest = rt.latest_dataset(s3, af.BUCKET)
    rt.ensure_data(ctx, config)
    if newest == "smoke-new":
        assert config.baselines.calibrated_path.is_file()


def test_download_checks_hashes_and_names(stored: Any, tmp_path: Path) -> None:
    s3, _ = stored
    _, config = _dest_context(tmp_path, s3)
    key = "data/smoke-new/MANIFEST.json"
    s3.put_object(
        Bucket=af.BUCKET,
        Key=key,
        Body=b'{"files": {"demand_paths.parquet": "' + b"0" * 64 + b'"}}',
    )
    with pytest.raises(rt.NotebookError, match="sha256"):
        rt.download_dataset(s3, af.BUCKET, "smoke-new", config)
    s3.put_object(Bucket=af.BUCKET, Key=key, Body=b'{"files": {"other.csv": "x"}}')
    with pytest.raises(rt.NotebookError, match=r"other\.csv"):
        rt.download_dataset(s3, af.BUCKET, "smoke-new", config)


def test_no_dataset_anywhere(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        s3 = boto3.client("s3", region_name=af.REGION)
        s3.create_bucket(Bucket=af.BUCKET)
        assert rt.latest_dataset(s3, af.BUCKET) is None
        ctx, config = _dest_context(tmp_path, s3)
        with pytest.raises(rt.NotebookError, match="data pipeline"):
            rt.ensure_data(ctx, config)


def test_prepare_baselines_calibrates_only_when_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(rt, "run_calibrate_k", lambda c: calls.append("calibrate"))
    monkeypatch.setattr(rt, "run_tune", lambda c: calls.append("tune"))
    ctx = rt.NotebookContext(REPO, True, tmp_path, rt.dry_run_overrides(tmp_path), None, None)
    rt.prepare_baselines(ctx.config("configs/smoke.yaml"))
    assert calls == ["calibrate", "tune"]
    calls.clear()
    rt.prepare_baselines(ctx.config("configs/smoke.yaml", "costs.fixed_order_cost=0.2"))
    assert calls == ["tune"]


def test_dry_run_data_is_written_once(tmp_path: Path) -> None:
    ctx = rt.NotebookContext(REPO, True, tmp_path, rt.dry_run_overrides(tmp_path), None, None)
    config = ctx.config("configs/smoke.yaml")
    path = rt.write_dry_run_data(config)
    stamp = os.stat(path).st_mtime_ns
    assert rt.write_dry_run_data(config) == path
    assert os.stat(path).st_mtime_ns == stamp
    assert dt.date(2011, 1, 29) < config.data.split.holdout_start
