"""Checks that the ``aws`` marker gate works; real AWS integration tests go in this folder."""

from __future__ import annotations

import os

import pytest


@pytest.mark.aws
def test_runs_only_when_aws_tests_enabled() -> None:
    assert os.environ.get("RUN_AWS_TESTS") == "1"
