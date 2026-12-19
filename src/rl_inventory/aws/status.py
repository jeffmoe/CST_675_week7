"""What the project is running and storing right now (``scripts/aws_status.sh``).

Shows the stack status, notebook instances and their state, live endpoints, running
training and tuning jobs, and the bucket's object count and size, then reminds you to
deprovision. Prices change and differ by region, so none are shown: see the SageMaker
pricing page linked at the end. Read-only; changes nothing.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from botocore.exceptions import ClientError

from rl_inventory.aws.common import (
    DEFAULT_PROJECT,
    DEFAULT_REGION,
    PRICING_URL,
    AwsError,
    ProjectNames,
    caller_account,
    make_session,
    stack_outputs,
)
from rl_inventory.aws.teardown import (
    RUNNING_NOTEBOOK,
    BucketUsage,
    Clients,
    discover,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Status:
    """A snapshot of the project's resources."""

    stack_status: str | None
    notebooks: dict[str, str]
    endpoints: list[str]
    training_jobs: list[str]
    tuning_jobs: list[str]
    bucket: str
    bucket_usage: BucketUsage | None

    @property
    def billing_compute(self) -> bool:
        """Whether anything is billing for compute right now."""
        return bool(
            self.endpoints
            or self.training_jobs
            or self.tuning_jobs
            or any(s in RUNNING_NOTEBOOK for s in self.notebooks.values())
        )


def snapshot(clients: Clients, names: ProjectNames) -> Status:
    """Read the project's current state."""
    bucket = stack_outputs(clients.cfn, names.stack).get("BucketName", names.bucket)
    inv = discover(clients, names, delete_logs=False, bucket=bucket)
    return Status(
        stack_status=inv.stack_status,
        notebooks=inv.notebooks,
        endpoints=inv.endpoints,
        training_jobs=inv.training_jobs,
        tuning_jobs=inv.tuning_jobs,
        bucket=bucket,
        bucket_usage=inv.bucket_usage,
    )


KIB = 1024


def _size(n: int) -> str:
    """Bytes in B, KiB, MiB or GiB."""
    if n < KIB:
        return f"{n} B"
    value = n / KIB
    for unit in ("KiB", "MiB"):
        if value < KIB:
            return f"{value:.1f} {unit}"
        value /= KIB
    return f"{value:.1f} GiB"


def report_lines(status: Status, names: ProjectNames) -> list[str]:
    """Human-readable lines of a snapshot."""
    lines = [f"project {names.project} in {names.region} (account {names.account})"]
    lines.append(f"stack {names.stack}: {status.stack_status or 'not deployed'}")
    if status.notebooks:
        lines += [f"notebook {n}: {s}" for n, s in status.notebooks.items()]
    else:
        lines.append("notebook: none")
    lines += [f"endpoint {n}: LIVE (bills every hour)" for n in status.endpoints]
    if not status.endpoints:
        lines.append("endpoints: none")
    lines += [f"training job {n}: running" for n in status.training_jobs]
    lines += [f"tuning job {n}: running" for n in status.tuning_jobs]
    if not status.training_jobs and not status.tuning_jobs:
        lines.append("jobs: none running")
    usage = status.bucket_usage
    if usage is None:
        lines.append(f"bucket {status.bucket}: does not exist")
    else:
        lines.append(f"bucket {status.bucket}: {usage.objects} objects, {_size(usage.bytes)}")
    lines.append(f"prices: {PRICING_URL}")
    if status.billing_compute:
        lines.append("compute is billing now: run scripts/deprovision.sh when you are done")
    else:
        lines.append("no compute running; run scripts/deprovision.sh after each session")
    return lines


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``scripts/aws_status.sh``."""
    p = argparse.ArgumentParser(prog="aws_status.sh", description=__doc__.splitlines()[0])
    p.add_argument("--profile", default=None, help="AWS profile (default: the default chain)")
    p.add_argument("--region", default=DEFAULT_REGION, help=f"default {DEFAULT_REGION}")
    p.add_argument("--project", default=DEFAULT_PROJECT, help=f"default {DEFAULT_PROJECT}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns 0, or 1 if AWS could not be read."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ns = build_parser().parse_args(argv)
    try:
        session = make_session(ns.profile, ns.region)
        names = ProjectNames(ns.project, caller_account(session), ns.region)
        status = snapshot(Clients.from_session(session), names)
    except (AwsError, ClientError) as exc:
        logger.error("%s", exc)
        return 1
    for line in report_lines(status, names):
        (logger.warning if "LIVE" in line or "billing now" in line else logger.info)(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
