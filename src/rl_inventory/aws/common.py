"""Names, sessions and the ``.env.aws`` file shared by provision, teardown and status.

Every project resource is named from one prefix, the project name (``rl-inventory`` by
default), and tagged ``project=<name>``:

==================  ===========================================
CloudFormation      ``<project>`` (the stack)
S3 bucket           ``<project>-<account>-<region>``
Execution role      ``<project>-sagemaker-execution``
Notebook instance   ``<project>-notebook``
SageMaker jobs,     names starting with ``<project>``
models, endpoints
==================  ===========================================

These are infrastructure names, not modelling assumptions, so they live here rather
than in ``configs/base.yaml``.
"""

from __future__ import annotations

import logging
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
from botocore.exceptions import ClientError

if TYPE_CHECKING:
    from mypy_boto3_cloudformation import CloudFormationClient

logger = logging.getLogger(__name__)

DEFAULT_PROJECT = "rl-inventory"
DEFAULT_REGION = "us-east-1"
TAG_KEY = "project"
ENV_FILE = Path(".env.aws")
TEMPLATE = Path(__file__).resolve().parents[3] / "infra" / "stack.yaml"
"""``infra/stack.yaml`` in a source checkout (the scripts run from the repository)."""
PRICING_URL = "https://aws.amazon.com/sagemaker/pricing/"
LOG_RETENTION_DAYS = 14
TRAINING_LOG_GROUP = "/aws/sagemaker/TrainingJobs"
ENDPOINT_LOG_GROUP = "/aws/sagemaker/Endpoints"
NOTEBOOK_LOG_GROUP = "/aws/sagemaker/NotebookInstances"


class AwsError(RuntimeError):
    """An AWS step failed or was refused."""


@dataclass(frozen=True)
class ProjectNames:
    """Every name derived from the project prefix, account and region."""

    project: str
    account: str
    region: str

    @property
    def stack(self) -> str:
        """CloudFormation stack name."""
        return self.project

    @property
    def bucket(self) -> str:
        """Project bucket name (as ``infra/stack.yaml`` builds it)."""
        return f"{self.project}-{self.account}-{self.region}"

    @property
    def notebook(self) -> str:
        """Notebook instance name."""
        return f"{self.project}-notebook"

    @property
    def execution_role(self) -> str:
        """SageMaker execution role name."""
        return f"{self.project}-sagemaker-execution"

    def owns(self, name: str) -> bool:
        """Whether a SageMaker resource name carries the project prefix."""
        return name.startswith(self.project)


def make_session(profile: str | None, region: str) -> boto3.Session:
    """A boto3 session for ``profile`` (None: the default chain) in ``region``."""
    return boto3.Session(profile_name=profile, region_name=region)


def caller_account(session: boto3.Session) -> str:
    """Account id of the caller, logging who is calling.

    Raises:
        AwsError: If the credentials do not work.
    """
    try:
        identity = session.client("sts").get_caller_identity()
    except ClientError as exc:
        msg = f"cannot verify the caller identity: {exc}"
        raise AwsError(msg) from exc
    arn = identity["Arn"]
    logger.info("caller: %s (account %s)", arn, identity["Account"])
    if arn.endswith(":root"):
        logger.warning("you are using the account root user; prefer an IAM user or role")
    return identity["Account"]


def stack_status(cfn: CloudFormationClient, stack: str) -> str | None:
    """Status of ``stack``, or None when it does not exist (or was deleted)."""
    try:
        stacks = cfn.describe_stacks(StackName=stack)["Stacks"]
    except ClientError as exc:
        if "does not exist" in str(exc):
            return None
        raise
    if not stacks or stacks[0]["StackStatus"] == "DELETE_COMPLETE":
        return None
    return stacks[0]["StackStatus"]


def stack_outputs(cfn: CloudFormationClient, stack: str) -> dict[str, str]:
    """``OutputKey -> OutputValue`` of ``stack`` ({} if it does not exist)."""
    if stack_status(cfn, stack) is None:
        return {}
    outputs = cfn.describe_stacks(StackName=stack)["Stacks"][0].get("Outputs", [])
    return {o["OutputKey"]: o["OutputValue"] for o in outputs if "OutputKey" in o}


def has_project_tag(tags: Iterable[Mapping[str, object]], project: str) -> bool:
    """Whether a tag list (``Key``/``Value`` dicts) carries ``project=<project>``."""
    return any(t.get("Key") == TAG_KEY and t.get("Value") == project for t in tags)


def write_env_file(path: Path, values: Mapping[str, str]) -> None:
    """Write ``KEY=value`` lines a shell can ``source``; values are shell-quoted."""
    lines = ["# Written by scripts/provision.sh; gitignored. Source it: set -a; . .env.aws"]
    lines += [f"{k}={shlex.quote(v)}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    logger.info("wrote %s", path)


def read_env_file(path: Path) -> dict[str, str]:
    """Read a file written by :func:`write_env_file` ({} if it is missing)."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, raw = line.split("=", 1)
        parts = shlex.split(raw)
        out[key.strip()] = parts[0] if parts else ""
    return out
