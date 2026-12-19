"""Deploy ``infra/stack.yaml`` and record its outputs (``scripts/provision.sh``).

Steps:

1. verify the caller identity (STS);
2. run cfn-lint on the template and stop on any error;
3. create the stack, or update it in place (CAPABILITY_NAMED_IAM, tag
   ``project=<name>``); a stack left in ``ROLLBACK_COMPLETE`` by a failed first create
   holds no resources and is deleted first;
4. write the outputs to ``.env.aws`` (gitignored) for later steps;
5. set 14-day retention on ``/aws/sagemaker/TrainingJobs`` and the project's
   ``/aws/sagemaker/Endpoints/...`` log groups, where they exist.

Usage::

    scripts/provision.sh --profile dev --budget-email me@example.com
    scripts/provision.sh --no-notebook --oidc --github-repo owner/repo
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from botocore.exceptions import ClientError, WaiterError

from rl_inventory.aws.common import (
    DEFAULT_PROJECT,
    DEFAULT_REGION,
    ENDPOINT_LOG_GROUP,
    ENV_FILE,
    LOG_RETENTION_DAYS,
    PRICING_URL,
    TAG_KEY,
    TEMPLATE,
    TRAINING_LOG_GROUP,
    AwsError,
    ProjectNames,
    caller_account,
    make_session,
    stack_outputs,
    stack_status,
    write_env_file,
)

if TYPE_CHECKING:
    from mypy_boto3_cloudformation import CloudFormationClient
    from mypy_boto3_cloudformation.literals import CapabilityType
    from mypy_boto3_cloudformation.type_defs import (
        ParameterTypeDef,
        TagTypeDef,
        WaiterConfigTypeDef,
    )
    from mypy_boto3_logs import CloudWatchLogsClient

logger = logging.getLogger(__name__)

NOTEBOOK_TYPE = "ml.t3.medium"
IDLE_MINUTES = 60
BUDGET_LIMIT_USD = 25
WAIT: WaiterConfigTypeDef = {"Delay": 15, "MaxAttempts": 120}
"""Stack waiters poll every 15 s for up to 30 minutes."""

Action = Literal["created", "updated", "unchanged"]


@dataclass(frozen=True)
class ProvisionArgs:
    """What to deploy."""

    project: str = DEFAULT_PROJECT
    region: str = DEFAULT_REGION
    profile: str | None = None
    notebook: bool = True
    notebook_type: str = NOTEBOOK_TYPE
    idle_minutes: int = IDLE_MINUTES
    budget_email: str = ""
    budget_limit_usd: int = BUDGET_LIMIT_USD
    oidc: bool = False
    github_repo: str = ""
    oidc_provider_arn: str = ""
    template: Path = TEMPLATE
    env_file: Path = ENV_FILE


def _flag(value: bool) -> str:
    return "true" if value else "false"


def stack_parameters(args: ProvisionArgs) -> list[ParameterTypeDef]:
    """CloudFormation parameters for ``args`` (every template parameter, explicitly)."""
    values = {
        "ProjectName": args.project,
        "NotebookInstanceType": args.notebook_type,
        "CreateNotebook": _flag(args.notebook),
        "NotebookIdleMinutes": str(args.idle_minutes),
        "CreateGithubOidcRole": _flag(args.oidc),
        "GithubOwnerRepo": args.github_repo if args.oidc else "",
        "ExistingOidcProviderArn": args.oidc_provider_arn if args.oidc else "",
        "BudgetEmail": args.budget_email,
        "BudgetLimitUsd": str(args.budget_limit_usd),
    }
    return [{"ParameterKey": k, "ParameterValue": v} for k, v in values.items()]


def stack_tags(args: ProvisionArgs) -> list[TagTypeDef]:
    """Stack-level tags (propagated to the resources that support them)."""
    return [{"Key": TAG_KEY, "Value": args.project}]


@dataclass(frozen=True)
class DeployRequest:
    """Arguments of ``create_stack`` / ``update_stack`` (always CAPABILITY_NAMED_IAM)."""

    stack_name: str
    template_body: str
    parameters: list[ParameterTypeDef]
    tags: list[TagTypeDef]


def deploy_request(args: ProvisionArgs, template_body: str) -> DeployRequest:
    """The stack call for ``args``."""
    return DeployRequest(
        stack_name=args.project,
        template_body=template_body,
        parameters=stack_parameters(args),
        tags=stack_tags(args),
    )


def run_cfn_lint(template: Path) -> None:
    """Lint the template with cfn-lint (in-process, the dev dependency's rules).

    Raises:
        AwsError: If cfn-lint reports anything, or is not installed.
    """
    try:
        from cfnlint.api import lint_file  # noqa: PLC0415 - a dev tool, needed only here
    except ImportError as exc:
        msg = "cfn-lint is not installed; run `make install`"
        raise AwsError(msg) from exc
    matches = lint_file(template)
    if matches:
        listed = "\n".join(f"  {m}" for m in matches)
        msg = f"cfn-lint found {len(matches)} problem(s) in {template}:\n{listed}"
        raise AwsError(msg)
    logger.info("cfn-lint: %s is clean", template)


def deploy(cfn: CloudFormationClient, request: DeployRequest) -> Action:
    """Create or update the stack and wait for it.

    Raises:
        AwsError: If the stack is busy, in a failed state, or the deploy fails.
    """
    name = request.stack_name
    status = stack_status(cfn, name)
    if status == "ROLLBACK_COMPLETE":
        logger.info("stack %s is ROLLBACK_COMPLETE (a failed create); deleting it first", name)
        cfn.delete_stack(StackName=name)
        cfn.get_waiter("stack_delete_complete").wait(StackName=name, WaiterConfig=WAIT)
        status = None
    if status is not None and (status.endswith("_IN_PROGRESS") or status.endswith("_FAILED")):
        msg = (
            f"stack {name} is {status}; wait for it to finish, or run "
            "scripts/deprovision.sh and provision again"
        )
        raise AwsError(msg)
    caps: list[CapabilityType] = ["CAPABILITY_NAMED_IAM"]
    action: Action = "created" if status is None else "updated"
    try:
        if status is None:
            logger.info("creating stack %s", name)
            cfn.create_stack(
                StackName=name,
                TemplateBody=request.template_body,
                Parameters=request.parameters,
                Capabilities=caps,
                Tags=request.tags,
            )
        else:
            logger.info("updating stack %s (now %s)", name, status)
            cfn.update_stack(
                StackName=name,
                TemplateBody=request.template_body,
                Parameters=request.parameters,
                Capabilities=caps,
                Tags=request.tags,
            )
    except ClientError as exc:
        if "No updates are to be performed" in str(exc):
            logger.info("stack %s is already up to date", name)
            return "unchanged"
        msg = f"stack call failed: {exc}"
        raise AwsError(msg) from exc
    try:
        if action == "created":
            cfn.get_waiter("stack_create_complete").wait(StackName=name, WaiterConfig=WAIT)
        else:
            cfn.get_waiter("stack_update_complete").wait(StackName=name, WaiterConfig=WAIT)
    except WaiterError as exc:
        msg = f"stack {name} did not finish ({exc}); see its events in the console"
        raise AwsError(msg) from exc
    logger.info("stack %s %s", name, action)
    return action


def env_values(args: ProvisionArgs, outputs: dict[str, str]) -> dict[str, str]:
    """What ``.env.aws`` records."""
    return {
        "AWS_PROFILE": args.profile or "",
        "AWS_REGION": args.region,
        "RL_PROJECT": args.project,
        "RL_STACK": args.project,
        "RL_BUCKET": outputs.get("BucketName", ""),
        "RL_EXECUTION_ROLE_ARN": outputs.get("ExecutionRoleArn", ""),
        "RL_NOTEBOOK": outputs.get("NotebookName", ""),
        "RL_OIDC_ROLE_ARN": outputs.get("OidcRoleArn", ""),
    }


def set_log_retention(logs: CloudWatchLogsClient, project: str) -> list[str]:
    """14-day retention on the SageMaker log groups that exist; returns their names."""
    wanted: list[str] = []
    for prefix in (TRAINING_LOG_GROUP, ENDPOINT_LOG_GROUP):
        for page in logs.get_paginator("describe_log_groups").paginate(logGroupNamePrefix=prefix):
            for group in page.get("logGroups", []):
                name = group.get("logGroupName", "")
                if name == prefix or name.startswith(f"{ENDPOINT_LOG_GROUP}/{project}"):
                    wanted.append(name)
    for name in wanted:
        logs.put_retention_policy(logGroupName=name, retentionInDays=LOG_RETENTION_DAYS)
        logger.info("log group %s: retention %d days", name, LOG_RETENTION_DAYS)
    if not wanted:
        logger.info("no SageMaker log groups yet; rerun provision after the first job")
    return wanted


def provision(args: ProvisionArgs) -> dict[str, str]:
    """Lint, deploy, write ``.env.aws`` and set log retention; returns the outputs.

    Raises:
        AwsError: On any failed step.
    """
    session = make_session(args.profile, args.region)
    account = caller_account(session)
    names = ProjectNames(args.project, account, args.region)
    run_cfn_lint(args.template)
    body = args.template.read_text(encoding="utf-8")
    cfn = session.client("cloudformation")
    deploy(cfn, deploy_request(args, body))
    outputs = stack_outputs(cfn, names.stack)
    write_env_file(args.env_file, env_values(args, outputs))
    set_log_retention(session.client("logs"), args.project)
    if args.notebook:
        logger.warning(
            "notebook %s is running and bills by the hour; it stops itself after %d idle "
            "minutes. Stop it when you finish.",
            outputs.get("NotebookName", names.notebook),
            args.idle_minutes,
        )
    logger.info("prices: %s. Tear down with scripts/deprovision.sh.", PRICING_URL)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``scripts/provision.sh``."""
    p = argparse.ArgumentParser(prog="provision.sh", description=__doc__.splitlines()[0])
    p.add_argument("--profile", default=None, help="AWS profile (default: the default chain)")
    p.add_argument("--region", default=DEFAULT_REGION, help=f"default {DEFAULT_REGION}")
    p.add_argument("--project", default=DEFAULT_PROJECT, help=f"default {DEFAULT_PROJECT}")
    p.add_argument(
        "--notebook",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="create the notebook instance (default: yes)",
    )
    p.add_argument("--notebook-type", default=NOTEBOOK_TYPE)
    p.add_argument("--idle-minutes", type=int, default=IDLE_MINUTES)
    p.add_argument("--budget-email", default="", help="monthly budget alerts (empty: none)")
    p.add_argument("--budget-limit", type=int, default=BUDGET_LIMIT_USD, help="USD per month")
    p.add_argument("--oidc", action="store_true", help="create the GitHub OIDC training role")
    p.add_argument("--github-repo", default="", help="owner/repo, required with --oidc")
    p.add_argument("--oidc-provider-arn", default="", help="reuse an existing OIDC provider")
    p.add_argument("--template", type=Path, default=TEMPLATE)
    p.add_argument("--env-file", type=Path, default=ENV_FILE)
    return p


def parse_args(argv: Sequence[str] | None = None) -> ProvisionArgs:
    """Parse and check the options."""
    parser = build_parser()
    ns = parser.parse_args(argv)
    if ns.oidc and not ns.github_repo:
        parser.error("--oidc needs --github-repo owner/repo")
    return ProvisionArgs(
        project=ns.project,
        region=ns.region,
        profile=ns.profile,
        notebook=ns.notebook,
        notebook_type=ns.notebook_type,
        idle_minutes=ns.idle_minutes,
        budget_email=ns.budget_email,
        budget_limit_usd=ns.budget_limit,
        oidc=ns.oidc,
        github_repo=ns.github_repo,
        oidc_provider_arn=ns.oidc_provider_arn,
        template=ns.template,
        env_file=ns.env_file,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        provision(args)
    except AwsError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
