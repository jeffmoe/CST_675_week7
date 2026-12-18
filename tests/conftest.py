"""Shared pytest configuration: repo paths and the RUN_AWS_TESTS gate."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``aws`` unless RUN_AWS_TESTS=1."""
    if os.environ.get("RUN_AWS_TESTS") == "1":
        return
    skip_aws = pytest.mark.skip(reason="needs real AWS; set RUN_AWS_TESTS=1 to run")
    for item in items:
        if "aws" in item.keywords:
            item.add_marker(skip_aws)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def base_config_path() -> Path:
    return REPO_ROOT / "configs" / "base.yaml"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES
