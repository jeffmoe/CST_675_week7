"""Status against a moto account, and the bash wrappers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from fixtures import aws_factory as af
from rl_inventory.aws import status as st
from rl_inventory.aws.common import PRICING_URL, ProjectNames
from rl_inventory.aws.teardown import Clients

REPO = Path(__file__).resolve().parents[2]
WRAPPERS = {
    "provision.sh": "rl_inventory.aws.provision",
    "deprovision.sh": "rl_inventory.aws.teardown",
    "aws_status.sh": "rl_inventory.aws.status",
}
NAMES = ProjectNames(af.PROJECT, af.ACCOUNT, af.REGION)


@pytest.fixture
def sess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[boto3.Session]:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        yield af.session()


def test_nothing_deployed(sess: boto3.Session) -> None:
    status = st.snapshot(Clients.from_session(sess), NAMES)
    assert not status.billing_compute
    lines = st.report_lines(status, NAMES)
    assert "stack rl-inventory: not deployed" in lines
    assert "notebook: none" in lines
    assert "endpoints: none" in lines
    assert "jobs: none running" in lines
    assert f"bucket {af.BUCKET}: does not exist" in lines
    assert f"prices: {PRICING_URL}" in lines
    assert lines[-1].startswith("no compute running")


def test_live_resources(sess: boto3.Session) -> None:
    af.everything(sess, n_objects=4)
    status = st.snapshot(Clients.from_session(sess), NAMES)
    assert status.billing_compute
    lines = st.report_lines(status, NAMES)
    assert "stack rl-inventory: CREATE_COMPLETE" in lines
    assert "notebook rl-inventory-notebook: InService" in lines
    assert "endpoint rl-inventory-policy: LIVE (bills every hour)" in lines
    assert f"bucket {af.BUCKET}: 4 objects, 10 B" in lines
    assert lines[-1].startswith("compute is billing now")
    assert not any("$" in line for line in lines)  # no hardcoded prices


def test_sizes() -> None:
    assert st._size(10) == "10 B"
    assert st._size(2048) == "2.0 KiB"
    assert st._size(5 * 1024**3) == "5.0 GiB"
    assert st._size(3 * 1024**4) == "3072.0 GiB"


def test_main(
    sess: boto3.Session, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    af.serving(sess)
    monkeypatch.setattr(st, "make_session", lambda _p, _r: sess)
    assert st.main([]) == 0
    assert "endpoint rl-inventory-policy: LIVE" in caplog.text
    assert "run scripts/deprovision.sh" in caplog.text

    def broken(_p: object, _r: object) -> boto3.Session:
        from rl_inventory.aws.common import AwsError

        raise AwsError("no credentials")

    monkeypatch.setattr(st, "make_session", broken)
    assert st.main([]) == 1


# --- bash wrappers ------------------------------------------------------------------------


@pytest.mark.parametrize(("script", "module"), sorted(WRAPPERS.items()))
def test_wrapper_runs_its_module(script: str, module: str) -> None:
    text = (REPO / "scripts" / script).read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert f"-m {module} " in text
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    env = {**os.environ, "PYTHON": sys.executable}
    result = subprocess.run(  # noqa: S603 - fixed argv, repository scripts
        [bash, str(REPO / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_wrappers_pass_shellcheck() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck not installed (it comes with the dev dependencies)")
    paths = [str(REPO / "scripts" / s) for s in WRAPPERS]
    result = subprocess.run(  # noqa: S603 - fixed argv, repository scripts
        [shellcheck, *paths], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
