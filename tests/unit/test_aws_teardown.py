"""Teardown against a moto account: complete, dry run, idempotent, --keep-data, logs."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from fixtures import aws_factory as af
from rl_inventory.aws import teardown as td
from rl_inventory.aws.common import ProjectNames


@pytest.fixture
def sess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[boto3.Session]:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        yield af.session()


def _run(sess: boto3.Session, **kwargs: Any) -> int:
    args = td.TeardownArgs(yes=True, **kwargs)
    return td.teardown(args, td.Clients.from_session(sess), af.ACCOUNT)


def _state(sess: boto3.Session) -> dict[str, Any]:
    sm, s3 = sess.client("sagemaker"), sess.client("s3")
    buckets = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
    stacks = [
        s["StackName"]
        for s in sess.client("cloudformation").list_stacks()["StackSummaries"]
        if s["StackStatus"] != "DELETE_COMPLETE"
    ]
    return {
        "endpoints": [e["EndpointName"] for e in sm.list_endpoints()["Endpoints"]],
        "configs": [c["EndpointConfigName"] for c in sm.list_endpoint_configs()["EndpointConfigs"]],
        "models": [m["ModelName"] for m in sm.list_models()["Models"]],
        "notebooks": {
            n["NotebookInstanceName"]: n["NotebookInstanceStatus"]
            for n in sm.list_notebook_instances()["NotebookInstances"]
        },
        "buckets": buckets,
        "stacks": stacks,
        "objects": (
            s3.list_objects_v2(Bucket=af.BUCKET).get("KeyCount", 0) if af.BUCKET in buckets else 0
        ),
    }


EMPTY = {
    "endpoints": [],
    "configs": [],
    "models": [],
    "notebooks": {},
    "buckets": [],
    "stacks": [],
    "objects": 0,
}


def test_removes_everything_and_second_run_is_a_noop(
    sess: boto3.Session, caplog: pytest.LogCaptureFixture
) -> None:
    af.everything(sess, n_objects=9)
    before = _state(sess)
    assert before["objects"] == 9
    assert before["notebooks"] == {"rl-inventory-notebook": "InService"}
    caplog.set_level(logging.INFO, logger="rl_inventory.aws.teardown")
    assert _run(sess) == 0
    assert _state(sess) == EMPTY
    text = caplog.text
    for line in (
        "deleted endpoint rl-inventory-policy",
        "deleted endpoint config rl-inventory-policy",
        "deleted model rl-inventory-policy",
        "notebook rl-inventory-notebook stopped",
        "emptied bucket rl-inventory-123456789012-us-east-1 (9 objects/versions)",
        "deleted stack rl-inventory",
        "verified: no billable project resources remain",
    ):
        assert line in text, line
    caplog.clear()
    assert _run(sess) == 0
    assert "nothing to do for project rl-inventory" in caplog.text
    assert "deleted" not in caplog.text


def test_dry_run_removes_nothing(sess: boto3.Session, caplog: pytest.LogCaptureFixture) -> None:
    af.everything(sess)
    before = _state(sess)
    caplog.set_level(logging.INFO, logger="rl_inventory.aws.teardown")
    assert _run(sess, dry_run=True) == 0
    assert _state(sess) == before
    assert "found: endpoint rl-inventory-policy: delete" in caplog.text
    assert "found: notebook rl-inventory-notebook (InService): stop" in caplog.text
    assert "found: stack rl-inventory (CREATE_COMPLETE): delete" in caplog.text
    assert "dry run: nothing was changed" in caplog.text


def test_keep_data_keeps_the_bucket_and_stack_but_removes_compute(sess: boto3.Session) -> None:
    af.everything(sess, n_objects=4)
    assert _run(sess, keep_data=True) == 0
    after = _state(sess)
    assert after["endpoints"] == []
    assert after["configs"] == []
    assert after["models"] == []
    assert after["notebooks"] == {"rl-inventory-notebook": "Stopped"}
    assert after["buckets"] == [af.BUCKET]
    assert after["objects"] == 4
    assert after["stacks"] == ["rl-inventory"]
    # a later full teardown still finishes the job
    assert _run(sess) == 0
    assert _state(sess) == EMPTY


def test_versions_delete_markers_and_uploads_are_removed(sess: boto3.Session) -> None:
    af.stack(sess)
    s3 = sess.client("s3")
    s3.put_bucket_versioning(Bucket=af.BUCKET, VersioningConfiguration={"Status": "Enabled"})
    for body in (b"a", b"b", b"c"):
        s3.put_object(Bucket=af.BUCKET, Key="output/model.tar.gz", Body=body)
    s3.delete_object(Bucket=af.BUCKET, Key="output/model.tar.gz")  # a delete marker
    s3.create_multipart_upload(Bucket=af.BUCKET, Key="checkpoints/big.bin")
    usage = td.bucket_usage(s3, af.BUCKET)
    assert (usage.objects, usage.versions, usage.uploads) == (0, 4, 1)
    assert not usage.empty
    assert _run(sess) == 0
    assert _state(sess) == EMPTY


def test_bucket_without_stack_is_deleted(sess: boto3.Session) -> None:
    sess.client("s3").create_bucket(Bucket=af.BUCKET)
    af.objects(sess, 3)
    af.notebook(sess)
    assert _run(sess) == 0
    assert _state(sess) == EMPTY


def test_matches_by_prefix_or_tag_only(sess: boto3.Session) -> None:
    af.serving(sess, "policy-tagged", tags=True)
    af.serving(sess, "someone-else")
    assert _run(sess) == 0
    after = _state(sess)
    assert after["endpoints"] == ["someone-else"]
    assert after["configs"] == ["someone-else"]
    assert after["models"] == ["someone-else"]


def test_delete_logs(sess: boto3.Session) -> None:
    logs = sess.client("logs")
    logs.create_log_group(logGroupName="/aws/sagemaker/TrainingJobs")
    for stream in ("rl-inventory-2026-12-19/algo-1", "other-job/algo-1"):
        logs.create_log_stream(logGroupName="/aws/sagemaker/TrainingJobs", logStreamName=stream)
    logs.create_log_group(logGroupName="/aws/sagemaker/Endpoints/rl-inventory-policy")
    logs.create_log_group(logGroupName="/aws/sagemaker/Endpoints/other")
    assert _run(sess) == 0  # without --delete-logs nothing is touched
    assert len(logs.describe_log_groups()["logGroups"]) == 3
    assert _run(sess, delete_logs=True) == 0
    streams = logs.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs")["logStreams"]
    assert [s["logStreamName"] for s in streams] == ["other-job/algo-1"]
    groups = sorted(g["logGroupName"] for g in logs.describe_log_groups()["logGroups"])
    assert groups == ["/aws/sagemaker/Endpoints/other", "/aws/sagemaker/TrainingJobs"]


def test_a_failed_step_is_reported_and_exits_non_zero(
    sess: boto3.Session, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    af.serving(sess)
    clients = td.Clients.from_session(sess)

    def refuse(**_kwargs: Any) -> None:
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "no"}}, "DeleteEndpoint")

    monkeypatch.setattr(clients.sagemaker, "delete_endpoint", refuse)
    rc = td.teardown(td.TeardownArgs(yes=True), clients, af.ACCOUNT)
    assert rc == 1
    assert "delete endpoint rl-inventory-policy failed" in caplog.text
    assert "still there: endpoint rl-inventory-policy" in caplog.text
    # the rest still ran
    assert _state(sess)["models"] == []


def test_confirmation(sess: boto3.Session, monkeypatch: pytest.MonkeyPatch) -> None:
    af.serving(sess)
    clients = td.Clients.from_session(sess)
    ask = td.TeardownArgs()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert td.teardown(ask, clients, af.ACCOUNT) == 1
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    assert td.teardown(ask, clients, af.ACCOUNT) == 1
    assert _state(sess)["endpoints"] == ["rl-inventory-policy"]
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    assert td.teardown(ask, clients, af.ACCOUNT) == 0
    assert _state(sess)["endpoints"] == []


def test_running_jobs_are_stopped() -> None:
    sm = MagicMock()
    report = td.Report()
    inv = td.Inventory(training_jobs=["rl-inventory-a"], tuning_jobs=["rl-inventory-t"])
    td.stop_jobs(sm, inv, report)
    sm.stop_training_job.assert_called_once_with(TrainingJobName="rl-inventory-a")
    sm.stop_hyper_parameter_tuning_job.assert_called_once_with(
        HyperParameterTuningJobName="rl-inventory-t"
    )
    assert report.failures == []
    assert td.remaining(inv, keep_data=True) == [
        "training job rl-inventory-a (InProgress)",
        "tuning job rl-inventory-t (InProgress)",
    ]


def test_job_discovery_by_prefix_and_tag() -> None:
    sm = MagicMock()
    pages = {
        "list_training_jobs": [
            {
                "TrainingJobSummaries": [
                    {"TrainingJobName": "rl-inventory-1", "TrainingJobArn": "arn:1"},
                    {"TrainingJobName": "tagged", "TrainingJobArn": "arn:2"},
                    {"TrainingJobName": "foreign", "TrainingJobArn": "arn:3"},
                ]
            }
        ],
        "list_hyper_parameter_tuning_jobs": [
            {
                "HyperParameterTuningJobSummaries": [
                    {
                        "HyperParameterTuningJobName": "rl-inventory-hpo",
                        "HyperParameterTuningJobArn": "arn:4",
                    }
                ]
            }
        ],
    }
    sm.get_paginator.side_effect = lambda op: MagicMock(paginate=lambda **_kw: pages[op])

    def tags(ResourceArn: str) -> dict[str, Any]:  # noqa: N803 - boto3 keyword
        if ResourceArn == "arn:3":
            raise ClientError({"Error": {"Code": "ValidationException"}}, "ListTags")
        return {"Tags": af.TAG if ResourceArn == "arn:2" else []}

    sm.list_tags.side_effect = tags
    names = ProjectNames(af.PROJECT, af.ACCOUNT, af.REGION)
    assert td.training_jobs(sm, names) == ["rl-inventory-1", "tagged"]
    assert td.tuning_jobs(sm, names) == ["rl-inventory-hpo"]


def test_inventory_lines_and_remaining() -> None:
    inv = td.Inventory(
        notebooks={"rl-inventory-notebook": "Stopped"},
        bucket="b",
        bucket_usage=td.BucketUsage(0, 0, 0, 0),
        stack="rl-inventory",
        stack_status=None,
        logs=[("/g", "s"), ("/g2", None)],
    )
    lines = inv.lines(keep_data=False)
    assert "notebook rl-inventory-notebook (Stopped): delete" in lines
    assert "bucket b (no stack): delete" in lines
    assert "log /g / s: delete" in lines
    assert "log /g2: delete" in lines
    assert inv.lines(keep_data=True) == ["log /g / s: delete", "log /g2: delete"]
    assert td.remaining(inv, keep_data=False) == [
        "notebook rl-inventory-notebook (Stopped, stored volume bills)",
        "bucket b",
    ]
    assert td.remaining(inv, keep_data=True) == []


def test_main_uses_the_profile_session(
    sess: boto3.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    af.everything(sess)
    seen: list[tuple[str | None, str]] = []

    def fake_session(profile: str | None, region: str) -> boto3.Session:
        seen.append((profile, region))
        return sess

    monkeypatch.setattr(td, "make_session", fake_session)
    assert td.main(["--profile", "dev", "--dry-run"]) == 0
    assert seen == [("dev", "us-east-1")]
    assert _state(sess)["endpoints"] == ["rl-inventory-policy"]
    assert td.main(["--profile", "dev", "--yes", "--delete-logs"]) == 0
    assert _state(sess) == EMPTY


def test_main_reports_bad_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    session = MagicMock()
    session.client.return_value.get_caller_identity.side_effect = ClientError(
        {"Error": {"Code": "InvalidClientTokenId", "Message": "bad"}}, "GetCallerIdentity"
    )
    monkeypatch.setattr(td, "make_session", lambda _p, _r: session)
    assert td.main(["--yes"]) == 1
