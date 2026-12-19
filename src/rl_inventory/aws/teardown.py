"""Remove every billable resource of the project (``scripts/deprovision.sh``).

It first lists what exists, then (after confirmation, unless ``--yes``) works through it
in this order:

1. stop in-progress training and tuning jobs whose name starts with the project
   prefix (or that carry the project tag);
2. delete endpoints, then endpoint configs, then models, by prefix or tag;
3. stop notebook instances and wait until they have stopped;
4. empty the bucket, including object versions, delete markers and unfinished
   multipart uploads;
5. delete the stack and wait (this deletes the bucket, roles, notebook and lifecycle
   config); notebooks or a bucket left without a stack are deleted directly;
6. with ``--delete-logs``, delete the project's log streams and endpoint log groups;
7. verify with direct SageMaker and S3 calls and the Resource Groups Tagging API,
   report anything still there, and exit 1 if anything billable remains.

``--keep-data`` skips steps 4 and 5 (and never deletes a notebook), so the bucket,
roles and the stopped notebook stay; compute is still removed. ``--dry-run`` only
lists. A step that fails is logged and the rest still run; the exit code is then 1.
A second run finds nothing to do and exits 0.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from botocore.exceptions import ClientError, WaiterError

from rl_inventory.aws.common import (
    DEFAULT_PROJECT,
    DEFAULT_REGION,
    ENDPOINT_LOG_GROUP,
    NOTEBOOK_LOG_GROUP,
    PRICING_URL,
    TAG_KEY,
    TRAINING_LOG_GROUP,
    AwsError,
    ProjectNames,
    caller_account,
    has_project_tag,
    make_session,
    stack_outputs,
    stack_status,
)

if TYPE_CHECKING:
    import boto3
    from mypy_boto3_cloudformation import CloudFormationClient
    from mypy_boto3_cloudformation.type_defs import WaiterConfigTypeDef as CfnWaiterConfig
    from mypy_boto3_logs import CloudWatchLogsClient
    from mypy_boto3_resourcegroupstaggingapi import ResourceGroupsTaggingAPIClient
    from mypy_boto3_s3 import S3Client
    from mypy_boto3_s3.type_defs import ObjectIdentifierTypeDef
    from mypy_boto3_sagemaker import SageMakerClient
    from mypy_boto3_sagemaker.type_defs import WaiterConfigTypeDef as SmWaiterConfig

logger = logging.getLogger(__name__)

RUNNING_NOTEBOOK = frozenset({"Pending", "InService", "Updating"})
"""Notebook states that bill compute and must be stopped."""
DELETE_BATCH = 1000
"""Most keys ``delete_objects`` accepts per call."""
NOTEBOOK_WAIT: SmWaiterConfig = {"Delay": 15, "MaxAttempts": 80}
ENDPOINT_WAIT: SmWaiterConfig = {"Delay": 10, "MaxAttempts": 90}
STACK_WAIT: CfnWaiterConfig = {"Delay": 15, "MaxAttempts": 120}


@dataclass
class Clients:
    """The AWS clients teardown and status use."""

    sagemaker: SageMakerClient
    s3: S3Client
    cfn: CloudFormationClient
    logs: CloudWatchLogsClient
    tagging: ResourceGroupsTaggingAPIClient

    @classmethod
    def from_session(cls, session: boto3.Session) -> Clients:
        """Clients of ``session``."""
        return cls(
            sagemaker=session.client("sagemaker"),
            s3=session.client("s3"),
            cfn=session.client("cloudformation"),
            logs=session.client("logs"),
            tagging=session.client("resourcegroupstaggingapi"),
        )


# --- discovery --------------------------------------------------------------------------


def _is_project(sm: SageMakerClient, names: ProjectNames, name: str, arn: str) -> bool:
    """Prefix match, else the project tag."""
    if names.owns(name):
        return True
    try:
        tags = sm.list_tags(ResourceArn=arn).get("Tags", [])
    except ClientError:
        return False
    return has_project_tag(tags, names.project)


def training_jobs(sm: SageMakerClient, names: ProjectNames) -> list[str]:
    """In-progress project training jobs."""
    out = []
    pages = sm.get_paginator("list_training_jobs").paginate(StatusEquals="InProgress")
    for page in pages:
        for job in page["TrainingJobSummaries"]:
            if _is_project(sm, names, job["TrainingJobName"], job["TrainingJobArn"]):
                out.append(job["TrainingJobName"])
    return out


def tuning_jobs(sm: SageMakerClient, names: ProjectNames) -> list[str]:
    """In-progress project hyperparameter tuning jobs."""
    out = []
    pages = sm.get_paginator("list_hyper_parameter_tuning_jobs").paginate(StatusEquals="InProgress")
    for page in pages:
        for job in page["HyperParameterTuningJobSummaries"]:
            name, arn = job["HyperParameterTuningJobName"], job["HyperParameterTuningJobArn"]
            if _is_project(sm, names, name, arn):
                out.append(name)
    return out


def endpoints(sm: SageMakerClient, names: ProjectNames) -> list[str]:
    """Project endpoints, in any state."""
    out = []
    for page in sm.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            if _is_project(sm, names, ep["EndpointName"], ep["EndpointArn"]):
                out.append(ep["EndpointName"])
    return out


def endpoint_configs(sm: SageMakerClient, names: ProjectNames) -> list[str]:
    """Project endpoint configs."""
    out = []
    for page in sm.get_paginator("list_endpoint_configs").paginate():
        for cfg in page["EndpointConfigs"]:
            if _is_project(sm, names, cfg["EndpointConfigName"], cfg["EndpointConfigArn"]):
                out.append(cfg["EndpointConfigName"])
    return out


def models(sm: SageMakerClient, names: ProjectNames) -> list[str]:
    """Project models."""
    out = []
    for page in sm.get_paginator("list_models").paginate():
        for model in page["Models"]:
            if _is_project(sm, names, model["ModelName"], model["ModelArn"]):
                out.append(model["ModelName"])
    return out


def notebooks(sm: SageMakerClient, names: ProjectNames) -> dict[str, str]:
    """Project notebook instances and their status."""
    out: dict[str, str] = {}
    for page in sm.get_paginator("list_notebook_instances").paginate():
        for nb in page["NotebookInstances"]:
            name, arn = nb["NotebookInstanceName"], nb["NotebookInstanceArn"]
            if _is_project(sm, names, name, arn):
                out[name] = nb["NotebookInstanceStatus"]
    return out


def bucket_exists(s3: S3Client, bucket: str) -> bool:
    """Whether ``bucket`` exists (and is ours to see)."""
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        return False
    return True


def _object_keys(s3: S3Client, bucket: str) -> Iterator[tuple[str, str | None]]:
    """Every object version and delete marker (``VersionId`` None when unversioned)."""
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket):
        for item in [*page.get("Versions", []), *page.get("DeleteMarkers", [])]:
            yield item["Key"], item.get("VersionId")


@dataclass(frozen=True)
class BucketUsage:
    """Contents of the bucket."""

    objects: int
    versions: int
    bytes: int
    uploads: int

    @property
    def empty(self) -> bool:
        """No objects, versions, delete markers or unfinished uploads."""
        return self.versions == 0 and self.uploads == 0


def bucket_usage(s3: S3Client, bucket: str) -> BucketUsage:
    """Current objects (count and size), versions plus markers, and open uploads."""
    objects = size = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            objects += 1
            size += obj.get("Size", 0)
    versions = sum(1 for _ in _object_keys(s3, bucket))
    uploads = len(s3.list_multipart_uploads(Bucket=bucket).get("Uploads", []))
    return BucketUsage(objects, versions, size, uploads)


def log_targets(logs: CloudWatchLogsClient, project: str) -> list[tuple[str, str | None]]:
    """``(group, stream)`` pairs to delete; ``stream`` None means the whole group."""
    out: list[tuple[str, str | None]] = []
    for group in (TRAINING_LOG_GROUP, NOTEBOOK_LOG_GROUP):
        try:
            pages = logs.get_paginator("describe_log_streams").paginate(
                logGroupName=group, logStreamNamePrefix=project
            )
            out += [(group, s["logStreamName"]) for p in pages for s in p.get("logStreams", [])]
        except ClientError as exc:
            if "ResourceNotFound" not in str(exc):
                raise
    pages_g = logs.get_paginator("describe_log_groups").paginate(
        logGroupNamePrefix=f"{ENDPOINT_LOG_GROUP}/{project}"
    )
    out += [(g["logGroupName"], None) for p in pages_g for g in p.get("logGroups", [])]
    return out


@dataclass
class Inventory:
    """What the project has in the account and region."""

    training_jobs: list[str] = field(default_factory=list)
    tuning_jobs: list[str] = field(default_factory=list)
    endpoints: list[str] = field(default_factory=list)
    endpoint_configs: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    notebooks: dict[str, str] = field(default_factory=dict)
    bucket: str = ""
    bucket_usage: BucketUsage | None = None
    stack: str = ""
    stack_status: str | None = None
    logs: list[tuple[str, str | None]] = field(default_factory=list)

    def lines(self, *, keep_data: bool) -> list[str]:
        """One line per thing teardown would act on."""
        out = [f"training job {n}: stop" for n in self.training_jobs]
        out += [f"tuning job {n}: stop" for n in self.tuning_jobs]
        out += [f"endpoint {n}: delete" for n in self.endpoints]
        out += [f"endpoint config {n}: delete" for n in self.endpoint_configs]
        out += [f"model {n}: delete" for n in self.models]
        for name, status in self.notebooks.items():
            if status in RUNNING_NOTEBOOK:
                out.append(f"notebook {name} ({status}): stop")
            elif not keep_data and self.stack_status is None:
                out.append(f"notebook {name} ({status}): delete")
        if not keep_data:
            usage = self.bucket_usage
            if usage is not None and not usage.empty:
                out.append(
                    f"bucket {self.bucket}: empty ({usage.versions} objects/versions, "
                    f"{usage.uploads} open uploads)"
                )
            if self.stack_status is not None:
                out.append(f"stack {self.stack} ({self.stack_status}): delete")
            elif usage is not None:
                out.append(f"bucket {self.bucket} (no stack): delete")
        out += [f"log {g}{'' if s is None else ' / ' + s}: delete" for g, s in self.logs]
        return out


def discover(
    clients: Clients, names: ProjectNames, *, delete_logs: bool, bucket: str | None = None
) -> Inventory:
    """List everything teardown may act on."""
    sm = clients.sagemaker
    bucket = bucket or names.bucket
    inv = Inventory(
        training_jobs=training_jobs(sm, names),
        tuning_jobs=tuning_jobs(sm, names),
        endpoints=endpoints(sm, names),
        endpoint_configs=endpoint_configs(sm, names),
        models=models(sm, names),
        notebooks=notebooks(sm, names),
        bucket=bucket,
        stack=names.stack,
        stack_status=stack_status(clients.cfn, names.stack),
    )
    if bucket_exists(clients.s3, bucket):
        inv.bucket_usage = bucket_usage(clients.s3, bucket)
    if delete_logs:
        inv.logs = log_targets(clients.logs, names.project)
    return inv


# --- actions ----------------------------------------------------------------------------


@dataclass
class Report:
    """Failed steps, collected so later steps still run."""

    failures: list[str] = field(default_factory=list)

    def run(self, step: str, action: Callable[..., object], *args: Any) -> None:
        """Run ``action(*args)``; log and record a failure instead of raising."""
        try:
            action(*args)
        except (ClientError, WaiterError, AwsError) as exc:
            logger.error("%s failed: %s", step, exc)
            self.failures.append(step)


def stop_jobs(sm: SageMakerClient, inv: Inventory, report: Report) -> None:
    """Step 1: stop in-progress training and tuning jobs (billing ends when they stop)."""

    def training(name: str) -> None:
        sm.stop_training_job(TrainingJobName=name)
        logger.info("stopping training job %s", name)

    def tuning(name: str) -> None:
        sm.stop_hyper_parameter_tuning_job(HyperParameterTuningJobName=name)
        logger.info("stopping tuning job %s", name)

    for name in inv.training_jobs:
        report.run(f"stop training job {name}", training, name)
    for name in inv.tuning_jobs:
        report.run(f"stop tuning job {name}", tuning, name)


def delete_serving(sm: SageMakerClient, inv: Inventory, report: Report) -> None:
    """Step 2: endpoints (waiting for each), then endpoint configs, then models."""

    def endpoint(name: str) -> None:
        sm.delete_endpoint(EndpointName=name)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=name, WaiterConfig=ENDPOINT_WAIT)
        logger.info("deleted endpoint %s", name)

    def config(name: str) -> None:
        sm.delete_endpoint_config(EndpointConfigName=name)
        logger.info("deleted endpoint config %s", name)

    def model(name: str) -> None:
        sm.delete_model(ModelName=name)
        logger.info("deleted model %s", name)

    for name in inv.endpoints:
        report.run(f"delete endpoint {name}", endpoint, name)
    for name in inv.endpoint_configs:
        report.run(f"delete endpoint config {name}", config, name)
    for name in inv.models:
        report.run(f"delete model {name}", model, name)


def stop_notebooks(sm: SageMakerClient, inv: Inventory, report: Report) -> None:
    """Step 3: stop running notebooks and wait until each has stopped."""

    def stop(name: str, status: str) -> None:
        if status != "Stopping":
            sm.stop_notebook_instance(NotebookInstanceName=name)
            logger.info("stopping notebook %s", name)
        sm.get_waiter("notebook_instance_stopped").wait(
            NotebookInstanceName=name, WaiterConfig=NOTEBOOK_WAIT
        )
        logger.info("notebook %s stopped", name)

    for name, status in inv.notebooks.items():
        if status in RUNNING_NOTEBOOK or status == "Stopping":
            report.run(f"stop notebook {name}", stop, name, status)


def empty_bucket(s3: S3Client, bucket: str) -> int:
    """Step 4: delete every version and delete marker, abort open uploads; returns count.

    Raises:
        AwsError: If S3 reports keys it could not delete.
    """
    keys = list(_object_keys(s3, bucket))
    for start in range(0, len(keys), DELETE_BATCH):
        batch: list[ObjectIdentifierTypeDef] = []
        for key, version in keys[start : start + DELETE_BATCH]:
            if version and version != "null":
                batch.append({"Key": key, "VersionId": version})
            else:
                batch.append({"Key": key})
        result = s3.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})
        errors = result.get("Errors", [])
        if errors:
            msg = f"could not delete {len(errors)} object(s) from {bucket}: {errors[:3]}"
            raise AwsError(msg)
    for upload in s3.list_multipart_uploads(Bucket=bucket).get("Uploads", []):
        s3.abort_multipart_upload(Bucket=bucket, Key=upload["Key"], UploadId=upload["UploadId"])
    logger.info("emptied bucket %s (%d objects/versions)", bucket, len(keys))
    return len(keys)


def delete_stack(cfn: CloudFormationClient, stack: str) -> None:
    """Step 5: delete the stack and wait.

    Raises:
        AwsError: If the deletion fails.
    """
    cfn.delete_stack(StackName=stack)
    logger.info("deleting stack %s", stack)
    try:
        cfn.get_waiter("stack_delete_complete").wait(StackName=stack, WaiterConfig=STACK_WAIT)
    except WaiterError as exc:
        msg = f"stack {stack} was not deleted ({exc}); see its events in the console"
        raise AwsError(msg) from exc
    logger.info("deleted stack %s", stack)


def delete_orphans(clients: Clients, names: ProjectNames, bucket: str, report: Report) -> None:
    """Step 5b: once no stack exists, notebooks and the bucket it no longer owns.

    Skipped while the stack still exists (its deletion failed): those resources may be
    the stack's, and a rerun deletes them through the stack.
    """
    if stack_status(clients.cfn, names.stack) is not None:
        return
    sm = clients.sagemaker
    for name, status in notebooks(sm, names).items():
        if status not in RUNNING_NOTEBOOK and status != "Stopping":
            report.run(f"delete notebook {name}", _delete_notebook, sm, name)
    if bucket_exists(clients.s3, bucket):
        report.run(f"delete bucket {bucket}", _delete_bucket, clients.s3, bucket)


def _delete_notebook(sm: SageMakerClient, name: str) -> None:
    sm.delete_notebook_instance(NotebookInstanceName=name)
    logger.info("deleted notebook %s", name)


def _delete_bucket(s3: S3Client, bucket: str) -> None:
    empty_bucket(s3, bucket)
    s3.delete_bucket(Bucket=bucket)
    logger.info("deleted bucket %s", bucket)


def delete_logs(logs: CloudWatchLogsClient, inv: Inventory, report: Report) -> None:
    """Step 6: delete the project's log streams and endpoint log groups."""

    def one(group: str, stream: str | None) -> None:
        if stream is None:
            logs.delete_log_group(logGroupName=group)
            logger.info("deleted log group %s", group)
        else:
            logs.delete_log_stream(logGroupName=group, logStreamName=stream)
            logger.info("deleted log stream %s / %s", group, stream)

    for group, stream in inv.logs:
        report.run(f"delete log {group} {stream or ''}", one, group, stream)


# --- verification -----------------------------------------------------------------------


def tagged_resources(tagging: ResourceGroupsTaggingAPIClient, project: str) -> list[str]:
    """ARNs the Resource Groups Tagging API still lists with ``project=<project>``."""
    arns: list[str] = []
    pages = tagging.get_paginator("get_resources").paginate(
        TagFilters=[{"Key": TAG_KEY, "Values": [project]}]
    )
    for page in pages:
        arns += [r["ResourceARN"] for r in page.get("ResourceTagMappingList", [])]
    return arns


def remaining(inv: Inventory, *, keep_data: bool) -> list[str]:
    """Billable things still present after teardown."""
    out = [f"training job {n} (InProgress)" for n in inv.training_jobs]
    out += [f"tuning job {n} (InProgress)" for n in inv.tuning_jobs]
    out += [f"endpoint {n}" for n in inv.endpoints]
    for name, status in inv.notebooks.items():
        if status in RUNNING_NOTEBOOK or status == "Stopping":
            out.append(f"notebook {name} ({status})")
        elif not keep_data:
            out.append(f"notebook {name} ({status}, stored volume bills)")
    if not keep_data:
        if inv.bucket_usage is not None:
            out.append(f"bucket {inv.bucket}")
        if inv.stack_status is not None:
            out.append(f"stack {inv.stack} ({inv.stack_status})")
    return out


def verify(clients: Clients, names: ProjectNames, bucket: str, *, keep_data: bool) -> list[str]:
    """Step 7: report what is left; returns the billable leftovers."""
    inv = discover(clients, names, delete_logs=False, bucket=bucket)
    left = remaining(inv, keep_data=keep_data)
    for item in left:
        logger.warning("still there: %s", item)
    for kind, items in (("endpoint config", inv.endpoint_configs), ("model", inv.models)):
        for name in items:
            logger.warning("still there (not billable): %s %s", kind, name)
    try:
        tagged = tagged_resources(clients.tagging, names.project)
    except ClientError as exc:
        logger.warning("tagging API check skipped: %s", exc)
        tagged = []
    kept = {f"arn:aws:s3:::{bucket}"} if keep_data else set()
    for arn in tagged:
        if arn not in kept:
            logger.warning("tagging API still lists %s (it can lag a few minutes)", arn)
    if not left:
        logger.info("verified: no billable project resources remain in %s", names.region)
    return left


# --- entry point ------------------------------------------------------------------------


@dataclass(frozen=True)
class TeardownArgs:
    """Options of one teardown."""

    project: str = DEFAULT_PROJECT
    region: str = DEFAULT_REGION
    profile: str | None = None
    dry_run: bool = False
    yes: bool = False
    keep_data: bool = False
    delete_logs: bool = False


def confirm(lines: list[str]) -> bool:
    """Ask before deleting; refuses without a terminal."""
    if not sys.stdin.isatty():
        logger.error("no terminal to confirm on; pass --yes to tear down without asking")
        return False
    answer = input(f"Remove the {len(lines)} item(s) above? Type 'yes' to continue: ")
    return answer.strip().lower() == "yes"


def teardown(args: TeardownArgs, clients: Clients, account: str) -> int:
    """Run the steps; returns the exit code (0 clean, 1 something left or failed)."""
    names = ProjectNames(args.project, account, args.region)
    bucket = stack_outputs(clients.cfn, names.stack).get("BucketName", names.bucket)
    inv = discover(clients, names, delete_logs=args.delete_logs, bucket=bucket)
    plan = inv.lines(keep_data=args.keep_data)
    if not plan:
        logger.info("nothing to do for project %s in %s", args.project, args.region)
    for line in plan:
        logger.info("found: %s", line)
    if args.dry_run:
        logger.info("dry run: nothing was changed")
        return 0
    if plan and not args.yes and not confirm(plan):
        logger.error("aborted; nothing was changed")
        return 1
    report = Report()
    stop_jobs(clients.sagemaker, inv, report)
    delete_serving(clients.sagemaker, inv, report)
    stop_notebooks(clients.sagemaker, inv, report)
    if not args.keep_data:
        if inv.bucket_usage is not None and not inv.bucket_usage.empty:
            report.run(f"empty bucket {bucket}", empty_bucket, clients.s3, bucket)
        if inv.stack_status is not None:
            report.run(f"delete stack {names.stack}", delete_stack, clients.cfn, names.stack)
        delete_orphans(clients, names, bucket, report)
    if args.delete_logs:
        delete_logs(clients.logs, inv, report)
    left = verify(clients, names, bucket, keep_data=args.keep_data)
    if report.failures:
        logger.error("failed steps: %s", "; ".join(report.failures))
    if left or report.failures:
        logger.error("teardown incomplete; rerun it or remove the rest in the console")
        return 1
    logger.info("check the bill for anything else: %s", PRICING_URL)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``scripts/deprovision.sh``."""
    p = argparse.ArgumentParser(prog="deprovision.sh", description=__doc__.splitlines()[0])
    p.add_argument("--profile", default=None, help="AWS profile (default: the default chain)")
    p.add_argument("--region", default=DEFAULT_REGION, help=f"default {DEFAULT_REGION}")
    p.add_argument("--project", default=DEFAULT_PROJECT, help=f"default {DEFAULT_PROJECT}")
    p.add_argument("--dry-run", action="store_true", help="list only; change nothing")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument(
        "--keep-data",
        action="store_true",
        help="keep the bucket and the stack; still remove compute",
    )
    p.add_argument("--delete-logs", action="store_true", help="also delete project log streams")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ns = build_parser().parse_args(argv)
    args = TeardownArgs(
        project=ns.project,
        region=ns.region,
        profile=ns.profile,
        dry_run=ns.dry_run,
        yes=ns.yes,
        keep_data=ns.keep_data,
        delete_logs=ns.delete_logs,
    )
    try:
        session = make_session(args.profile, args.region)
        account = caller_account(session)
        return teardown(args, Clients.from_session(session), account)
    except (AwsError, ClientError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
