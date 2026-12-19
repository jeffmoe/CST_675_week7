"""infra/stack.yaml: lint, least privilege, bucket safety, tags and the auto-stop script."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from cfnlint.decode import decode

from rl_inventory.aws.common import TEMPLATE
from rl_inventory.aws.provision import run_cfn_lint

# Actions with no resource-level permissions: AWS only accepts Resource "*" for them.
#  - cloudwatch:PutMetricData: limited instead by a cloudwatch:namespace condition.
#  - ecr:GetAuthorizationToken: returns a registry token; the image pulls themselves are
#    limited to the AWS Deep Learning Containers account.
#  - sagemaker:ListEndpoints: the notebook's clean-up check; names and states only.
STAR_RESOURCE_ALLOWED = {
    "cloudwatch:PutMetricData",
    "ecr:GetAuthorizationToken",
    "sagemaker:ListEndpoints",
}
# Resources that do not support tags.
UNTAGGABLE = {"AWS::S3::BucketPolicy", "AWS::SageMaker::NotebookInstanceLifecycleConfig"}


@pytest.fixture(scope="module")
def template() -> dict[str, Any]:
    tpl, matches = decode(str(TEMPLATE))
    assert not matches
    assert tpl is not None
    return dict(tpl)


def _resources(template: dict[str, Any], kind: str) -> dict[str, Any]:
    return {k: v for k, v in template["Resources"].items() if v["Type"] == kind}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _statements(role: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for p in role["Properties"]["Policies"] for s in p["PolicyDocument"]["Statement"]]


def test_cfn_lint_passes() -> None:
    run_cfn_lint(TEMPLATE)


def test_parameters_and_outputs(template: dict[str, Any]) -> None:
    params = template["Parameters"]
    assert params["ProjectName"]["Default"] == "rl-inventory"
    assert params["NotebookInstanceType"]["Default"] == "ml.t3.medium"
    assert params["NotebookIdleMinutes"]["Default"] == 60
    assert params["CreateGithubOidcRole"]["Default"] == "false"
    assert params["BudgetEmail"]["Default"] == ""
    assert params["BudgetLimitUsd"]["Default"] == 25
    assert set(template["Outputs"]) == {
        "BucketName",
        "ExecutionRoleArn",
        "NotebookName",
        "OidcRoleArn",
    }


def test_no_wildcard_actions_and_star_resources_only_where_required(
    template: dict[str, Any],
) -> None:
    roles = _resources(template, "AWS::IAM::Role")
    assert set(roles) == {"ExecutionRole", "GithubTrainingRole"}
    for name, role in roles.items():
        assert "ManagedPolicyArns" not in role["Properties"], name
        for st in _statements(role):
            assert st["Effect"] == "Allow"
            actions = _as_list(st["Action"])
            assert not any("*" in a for a in actions), (name, actions)
            if "*" in _as_list(st["Resource"]):
                assert set(actions) <= STAR_RESOURCE_ALLOWED, (name, actions)
    metrics = next(
        s for s in _statements(roles["ExecutionRole"]) if s["Action"] == "cloudwatch:PutMetricData"
    )
    assert metrics["Condition"]["StringLike"]["cloudwatch:namespace"] == "/aws/sagemaker/*"


def test_execution_role_scope(template: dict[str, Any]) -> None:
    role = template["Resources"]["ExecutionRole"]
    trust = role["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
    assert trust["Principal"] == {"Service": "sagemaker.amazonaws.com"}
    by_sid = {s["Sid"]: s for s in _statements(role)}
    sm = by_sid["ProjectJobsModelsEndpoints"]
    assert all("${ProjectName}*" in str(r) for r in sm["Resource"])
    for action in ("CreateTrainingJob", "StopTrainingJob", "DeleteEndpoint", "InvokeEndpoint"):
        assert f"sagemaker:{action}" in sm["Action"]
    pass_role = by_sid["PassOnlyThisRole"]
    assert "role/${ProjectName}-sagemaker-execution" in str(pass_role["Resource"])
    assert pass_role["Condition"]["StringEquals"]["iam:PassedToService"] == (
        "sagemaker.amazonaws.com"
    )
    logs = by_sid["SageMakerLogGroups"]
    assert all("log-group:/aws/sagemaker/" in str(r) for r in logs["Resource"])
    s3 = [by_sid["ListProjectBucket"], by_sid["ReadWriteProjectObjects"]]
    assert all("Bucket" in str(s["Resource"]) for s in s3)
    assert s3[1]["Resource"] == {"Fn::Sub": "${Bucket.Arn}/*"}


def test_notebook_read_permissions(template: dict[str, Any]) -> None:
    by_sid = {s["Sid"]: s for s in _statements(template["Resources"]["ExecutionRole"])}
    stack = by_sid["ReadOwnStack"]
    assert stack["Action"] == "cloudformation:DescribeStacks"
    assert ":stack/${ProjectName}/*" in str(stack["Resource"])
    assert by_sid["ListEndpoints"]["Action"] == "sagemaker:ListEndpoints"


def test_github_role_is_environment_scoped(template: dict[str, Any]) -> None:
    role = template["Resources"]["GithubTrainingRole"]
    assert role["Condition"] == "CreateOidcRole"
    trust = role["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
    cond = trust["Condition"]["StringEquals"]
    assert cond["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
    assert cond["token.actions.githubusercontent.com:sub"] == {
        "Fn::Sub": "repo:${GithubOwnerRepo}:environment:aws-training"
    }
    actions = {a for s in _statements(role) for a in _as_list(s["Action"])}
    assert actions == {
        "s3:PutObject",
        "s3:AbortMultipartUpload",
        "sagemaker:CreateTrainingJob",
        "sagemaker:DescribeTrainingJob",
        "sagemaker:AddTags",
        "iam:PassRole",
    }
    upload = next(s for s in _statements(role) if s["Sid"] == "UploadCode")
    assert upload["Resource"] == {"Fn::Sub": "${Bucket.Arn}/code/*"}
    provider = template["Resources"]["GithubOidcProvider"]
    assert provider["Condition"] == "CreateOidcProvider"


def test_bucket_is_private_encrypted_and_expires_checkpoints(template: dict[str, Any]) -> None:
    props = template["Resources"]["Bucket"]["Properties"]
    assert props["BucketName"] == {"Fn::Sub": "${ProjectName}-${AWS::AccountId}-${AWS::Region}"}
    assert all(props["PublicAccessBlockConfiguration"].values())
    assert len(props["PublicAccessBlockConfiguration"]) == 4
    sse = props["BucketEncryption"]["ServerSideEncryptionConfiguration"][0]
    assert sse["ServerSideEncryptionByDefault"]["SSEAlgorithm"] == "AES256"
    assert "VersioningConfiguration" not in props
    rules = {r["Id"]: r for r in props["LifecycleConfiguration"]["Rules"]}
    assert rules["expire-checkpoints"]["Prefix"] == "checkpoints/"
    assert rules["expire-checkpoints"]["ExpirationInDays"] == 14
    abort = rules["abort-incomplete-multipart-uploads"]["AbortIncompleteMultipartUpload"]
    assert abort["DaysAfterInitiation"] == 7
    policy = template["Resources"]["BucketPolicy"]["Properties"]["PolicyDocument"]
    deny = policy["Statement"][0]
    assert deny["Effect"] == "Deny"
    assert deny["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}


def test_every_taggable_resource_has_the_project_tag(template: dict[str, Any]) -> None:
    for name, res in template["Resources"].items():
        if res["Type"] in UNTAGGABLE:
            continue
        props = res["Properties"]
        tags = props.get("Tags", props.get("ResourceTags"))
        assert {"Key": "project", "Value": {"Ref": "ProjectName"}} in tags, name


def test_notebook_settings_and_budget(template: dict[str, Any]) -> None:
    nb = template["Resources"]["Notebook"]
    assert nb["Condition"] == "CreateNotebookCond"
    assert nb["Properties"]["RootAccess"] == "Disabled"
    assert nb["Properties"]["DirectInternetAccess"] == "Enabled"
    budget = template["Resources"]["MonthlyBudget"]
    assert budget["Condition"] == "CreateBudget"
    notes = [n["Notification"] for n in budget["Properties"]["NotificationsWithSubscribers"]]
    assert {(n["NotificationType"], n["Threshold"]) for n in notes} == {
        ("ACTUAL", 80),
        ("FORECASTED", 100),
    }
    assert budget["Properties"]["Budget"]["TimeUnit"] == "MONTHLY"


# --- the notebook's on-start script -------------------------------------------------------


@pytest.fixture(scope="module")
def on_start(template: dict[str, Any]) -> str:
    content = template["Resources"]["NotebookLifecycle"]["Properties"]["OnStart"][0]["Content"]
    script = str(content["Fn::Base64"]["Fn::Sub"])
    script = script.replace("${NotebookIdleMinutes}", "60").replace("${AWS::Region}", "us-east-1")
    assert "${" not in script
    return script


@pytest.fixture(scope="module")
def autostop(on_start: str, tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    match = re.search(r"<<'PYEOF'\n(.*?)\nPYEOF\n", on_start, re.DOTALL)
    assert match is not None
    path = tmp_path_factory.mktemp("autostop") / "autostop.py"
    path.write_text(match.group(1), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("autostop", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_on_start_script_passes_shellcheck(on_start: str, tmp_path: Path) -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck not installed (it comes with the dev dependencies)")
    path = tmp_path / "on_start.sh"
    path.write_text(on_start, encoding="utf-8", newline="\n")
    result = subprocess.run(  # noqa: S603 - fixed argv, a file this test wrote
        [shellcheck, str(path)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
    assert on_start.startswith("#!/bin/bash\n")
    assert "set -euo pipefail" in on_start
    assert "--idle-minutes $IDLE_MINUTES" in on_start


def _stamp(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S.123456Z")


def test_autostop_idle_time(autostop: ModuleType) -> None:
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    started = {"started": _stamp(now - timedelta(hours=3))}
    idle = {"execution_state": "idle", "last_activity": _stamp(now - timedelta(minutes=70))}
    recent = {"execution_state": "idle", "last_activity": _stamp(now - timedelta(minutes=5))}
    busy = {"execution_state": "busy", "last_activity": _stamp(now - timedelta(hours=2))}
    assert autostop.idle_seconds(started, [idle], now) == pytest.approx(70 * 60)
    assert autostop.idle_seconds(started, [idle, recent], now) == pytest.approx(5 * 60)
    assert autostop.idle_seconds(started, [idle, busy], now) == 0.0
    # no kernels: idle since the server started
    assert autostop.idle_seconds(started, [], now) == pytest.approx(3 * 3600)
    assert autostop.idle_seconds({}, [], now) == 0.0
    assert autostop.idle_seconds({}, [{"execution_state": "idle"}], now) == 0.0


def test_autostop_check_stops_only_when_idle(
    autostop: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old = _stamp(datetime.now(timezone.utc) - timedelta(hours=2))
    state = {
        "/status": {"started": old},
        "/kernels": [{"execution_state": "idle", "last_activity": old}],
    }
    calls: list[list[str]] = []
    monkeypatch.setattr(autostop, "get", lambda path: state[path])
    monkeypatch.setattr(autostop.subprocess, "run", lambda cmd, check: calls.append(cmd))
    metadata = tmp_path / "resource-metadata.json"
    metadata.write_text('{"ResourceName": "rl-inventory-notebook"}', encoding="utf-8")
    monkeypatch.setattr(autostop, "METADATA", str(metadata))
    assert not autostop.check(180, "us-east-1")
    assert calls == []
    assert autostop.check(60, "us-east-1")
    assert calls == [
        [
            "aws",
            "sagemaker",
            "stop-notebook-instance",
            "--notebook-instance-name",
            "rl-inventory-notebook",
            "--region",
            "us-east-1",
        ]
    ]

    def down(path: str) -> Any:
        raise OSError("connection refused")

    monkeypatch.setattr(autostop, "get", down)
    assert not autostop.check(1, "us-east-1")
