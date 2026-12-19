"""Provision: deploy arguments per flag combination, the deploy paths, .env.aws, logs."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.exceptions import ClientError, WaiterError
from moto import mock_aws

from fixtures import aws_factory as af
from rl_inventory.aws import provision as pv
from rl_inventory.aws.common import TEMPLATE, AwsError, read_env_file, write_env_file


def _params(args: pv.ProvisionArgs) -> dict[str, str]:
    return {p["ParameterKey"]: p["ParameterValue"] for p in pv.stack_parameters(args)}


DEFAULTS = {
    "ProjectName": "rl-inventory",
    "NotebookInstanceType": "ml.t3.medium",
    "CreateNotebook": "true",
    "NotebookIdleMinutes": "60",
    "CreateGithubOidcRole": "false",
    "GithubOwnerRepo": "",
    "ExistingOidcProviderArn": "",
    "BudgetEmail": "",
    "BudgetLimitUsd": "25",
}


@pytest.mark.parametrize(
    ("argv", "changes"),
    [
        ([], {}),
        (["--no-notebook"], {"CreateNotebook": "false"}),
        (["--budget-email", "ops@example.com"], {"BudgetEmail": "ops@example.com"}),
        (
            ["--budget-email", "ops@example.com", "--budget-limit", "10"],
            {"BudgetEmail": "ops@example.com", "BudgetLimitUsd": "10"},
        ),
        (
            ["--oidc", "--github-repo", "octo/rl"],
            {"CreateGithubOidcRole": "true", "GithubOwnerRepo": "octo/rl"},
        ),
        (
            ["--oidc", "--github-repo", "octo/rl", "--oidc-provider-arn", "arn:p"],
            {
                "CreateGithubOidcRole": "true",
                "GithubOwnerRepo": "octo/rl",
                "ExistingOidcProviderArn": "arn:p",
            },
        ),
        # repository settings are ignored without --oidc
        (["--github-repo", "octo/rl", "--oidc-provider-arn", "arn:p"], {}),
        (
            ["--no-notebook", "--oidc", "--github-repo", "o/r", "--budget-email", "a@b.co"],
            {
                "CreateNotebook": "false",
                "CreateGithubOidcRole": "true",
                "GithubOwnerRepo": "o/r",
                "BudgetEmail": "a@b.co",
            },
        ),
        (
            ["--project", "rl-test", "--notebook-type", "ml.t3.large", "--idle-minutes", "30"],
            {
                "ProjectName": "rl-test",
                "NotebookInstanceType": "ml.t3.large",
                "NotebookIdleMinutes": "30",
            },
        ),
    ],
)
def test_parameters_per_flag_combination(argv: list[str], changes: dict[str, str]) -> None:
    args = pv.parse_args(argv)
    assert _params(args) == {**DEFAULTS, **changes}
    request = pv.deploy_request(args, "body")
    assert request.stack_name == args.project
    assert request.tags == [{"Key": "project", "Value": args.project}]


def test_parameters_cover_every_template_parameter() -> None:
    from cfnlint.decode import decode

    tpl, _ = decode(str(TEMPLATE))
    assert tpl is not None
    assert set(_params(pv.ProvisionArgs())) == set(tpl["Parameters"])


def test_oidc_needs_a_repository() -> None:
    with pytest.raises(SystemExit):
        pv.parse_args(["--oidc"])


def _cfn(status: str | None) -> MagicMock:
    cfn = MagicMock()
    if status is None:
        cfn.describe_stacks.side_effect = ClientError(
            {"Error": {"Code": "ValidationError", "Message": "Stack with id x does not exist"}},
            "DescribeStacks",
        )
    else:
        cfn.describe_stacks.return_value = {"Stacks": [{"StackStatus": status}]}
    return cfn


REQUEST = pv.deploy_request(pv.ProvisionArgs(), "Resources: {}")


def test_create_when_missing() -> None:
    cfn = _cfn(None)
    assert pv.deploy(cfn, REQUEST) == "created"
    kwargs = cfn.create_stack.call_args.kwargs
    assert kwargs["StackName"] == "rl-inventory"
    assert kwargs["Capabilities"] == ["CAPABILITY_NAMED_IAM"]
    assert kwargs["Tags"] == [{"Key": "project", "Value": "rl-inventory"}]
    assert kwargs["TemplateBody"] == "Resources: {}"
    assert {"ParameterKey": "CreateNotebook", "ParameterValue": "true"} in kwargs["Parameters"]
    cfn.get_waiter.assert_called_with("stack_create_complete")
    cfn.update_stack.assert_not_called()


def test_update_when_present_and_unchanged() -> None:
    cfn = _cfn("CREATE_COMPLETE")
    assert pv.deploy(cfn, REQUEST) == "updated"
    assert cfn.update_stack.call_args.kwargs["Capabilities"] == ["CAPABILITY_NAMED_IAM"]
    cfn.get_waiter.assert_called_with("stack_update_complete")
    cfn = _cfn("UPDATE_COMPLETE")
    cfn.update_stack.side_effect = ClientError(
        {"Error": {"Code": "ValidationError", "Message": "No updates are to be performed."}},
        "UpdateStack",
    )
    assert pv.deploy(cfn, REQUEST) == "unchanged"
    cfn.get_waiter.assert_not_called()


def test_rollback_complete_is_replaced() -> None:
    cfn = _cfn("ROLLBACK_COMPLETE")
    assert pv.deploy(cfn, REQUEST) == "created"
    cfn.delete_stack.assert_called_once_with(StackName="rl-inventory")
    cfn.create_stack.assert_called_once()


@pytest.mark.parametrize(
    "status", ["CREATE_IN_PROGRESS", "DELETE_FAILED", "UPDATE_ROLLBACK_FAILED"]
)
def test_busy_or_broken_stack_is_refused(status: str) -> None:
    with pytest.raises(AwsError, match=status):
        pv.deploy(_cfn(status), REQUEST)


def test_failed_calls_and_waits_raise() -> None:
    cfn = _cfn(None)
    cfn.create_stack.side_effect = ClientError(
        {"Error": {"Code": "InsufficientCapabilities", "Message": "nope"}}, "CreateStack"
    )
    with pytest.raises(AwsError, match="stack call failed"):
        pv.deploy(cfn, REQUEST)
    cfn = _cfn(None)
    cfn.get_waiter.return_value.wait.side_effect = WaiterError(
        "StackCreateComplete", "Waiter encountered a terminal failure state", {}
    )
    with pytest.raises(AwsError, match="did not finish"):
        pv.deploy(cfn, REQUEST)


def test_cfn_lint_failure_stops(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "Resources:\n  B:\n    Type: AWS::S3::Bucket\n    Properties:\n      Nope: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(AwsError, match="cfn-lint found 1 problem"):
        pv.run_cfn_lint(bad)


def test_env_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / ".env.aws"
    values = pv.env_values(
        pv.ProvisionArgs(profile="dev"),
        {"BucketName": "b", "ExecutionRoleArn": "arn:aws:iam::1:role/r", "NotebookName": "n"},
    )
    write_env_file(path, values)
    assert read_env_file(path) == values
    assert values["RL_OIDC_ROLE_ARN"] == ""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Written by scripts/provision.sh")
    assert "RL_OIDC_ROLE_ARN=''" in text
    assert read_env_file(tmp_path / "missing") == {}


@pytest.fixture
def sess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[boto3.Session]:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        yield af.session()


def test_log_retention(sess: boto3.Session) -> None:
    logs = sess.client("logs")
    assert pv.set_log_retention(logs, af.PROJECT) == []
    for group in (
        "/aws/sagemaker/TrainingJobs",
        "/aws/sagemaker/Endpoints/rl-inventory-policy",
        "/aws/sagemaker/Endpoints/someone-else",
        "/aws/sagemaker/NotebookInstances",
    ):
        logs.create_log_group(logGroupName=group)
    changed = pv.set_log_retention(logs, af.PROJECT)
    assert changed == [
        "/aws/sagemaker/TrainingJobs",
        "/aws/sagemaker/Endpoints/rl-inventory-policy",
    ]
    retention = {
        g["logGroupName"]: g.get("retentionInDays") for g in logs.describe_log_groups()["logGroups"]
    }
    assert retention["/aws/sagemaker/TrainingJobs"] == 14
    assert retention["/aws/sagemaker/Endpoints/rl-inventory-policy"] == 14
    assert retention["/aws/sagemaker/Endpoints/someone-else"] is None


def _fake_session(cfn: MagicMock) -> MagicMock:
    sts = MagicMock()
    sts.get_caller_identity.return_value = {
        "Account": af.ACCOUNT,
        "Arn": f"arn:aws:iam::{af.ACCOUNT}:user/dev",
    }
    logs = MagicMock()
    logs.get_paginator.return_value.paginate.return_value = [{"logGroups": []}]
    clients = {"sts": sts, "cloudformation": cfn, "logs": logs}
    session = MagicMock()
    session.client.side_effect = lambda name: clients[name]
    return session


def test_provision_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfn = MagicMock()
    outputs = [
        {"OutputKey": "BucketName", "OutputValue": af.BUCKET},
        {"OutputKey": "ExecutionRoleArn", "OutputValue": af.ROLE_ARN},
        {"OutputKey": "NotebookName", "OutputValue": "rl-inventory-notebook"},
    ]
    missing = ClientError(
        {"Error": {"Code": "ValidationError", "Message": "Stack rl-inventory does not exist"}},
        "DescribeStacks",
    )
    done = {"Stacks": [{"StackStatus": "CREATE_COMPLETE", "Outputs": outputs}]}
    cfn.describe_stacks.side_effect = [missing, done, done]
    seen: list[tuple[str | None, str]] = []

    def factory(profile: str | None, region: str) -> MagicMock:
        seen.append((profile, region))
        return _fake_session(cfn)

    monkeypatch.setattr(pv, "make_session", factory)
    caplog.set_level(logging.INFO, logger="rl_inventory.aws")
    env = tmp_path / ".env.aws"
    rc = pv.main(["--profile", "dev", "--region", "eu-west-1", "--env-file", str(env)])
    assert rc == 0
    assert seen == [("dev", "eu-west-1")]
    assert cfn.create_stack.call_args.kwargs["Capabilities"] == ["CAPABILITY_NAMED_IAM"]
    values = read_env_file(env)
    assert values["RL_BUCKET"] == af.BUCKET
    assert values["RL_NOTEBOOK"] == "rl-inventory-notebook"
    assert values["AWS_REGION"] == "eu-west-1"
    assert "bills by the hour" in caplog.text
    assert "cfn-lint: " in caplog.text


def test_provision_reports_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfn = _cfn("CREATE_IN_PROGRESS")
    monkeypatch.setattr(pv, "make_session", lambda _p, _r: _fake_session(cfn))
    assert pv.main(["--env-file", str(tmp_path / "e"), "--no-notebook"]) == 1
    assert not (tmp_path / "e").exists()


def test_root_user_is_warned(caplog: pytest.LogCaptureFixture) -> None:
    from rl_inventory.aws.common import caller_account

    session: Any = MagicMock()
    session.client.return_value.get_caller_identity.return_value = {
        "Account": af.ACCOUNT,
        "Arn": f"arn:aws:iam::{af.ACCOUNT}:root",
    }
    assert caller_account(session) == af.ACCOUNT
    assert "root user" in caplog.text
