"""Shared pytest configuration: repo paths, the RUN_AWS_TESTS gate and M5 fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from fixtures import m5_factory as f
from rl_inventory.config import Config, load_config
from rl_inventory.data.prepare import prepare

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


def fixture_overrides(raw_dir: Path, processed_dir: Path) -> list[str]:
    """Dotted overrides that point the data config at a fixture dataset."""
    return [
        f"data.raw_dir={raw_dir.as_posix()}",
        f"data.processed_dir={processed_dir.as_posix()}",
        f"data.split.train_start={f.FIRST_DATE.isoformat()}",
        f"data.split.train_end={f.TRAIN_END.isoformat()}",
        f"data.split.holdout_start={f.HOLDOUT_START.isoformat()}",
        f"data.split.holdout_end={f.HOLDOUT_END.isoformat()}",
        "data.sample.min_on_sale_days=0",
    ]


@pytest.fixture
def m5() -> f.M5Fixture:
    return f.build_m5()


@pytest.fixture
def raw_dir(tmp_path: Path, m5: f.M5Fixture) -> Path:
    return m5.write(tmp_path / "raw")


@pytest.fixture
def fixture_config(tmp_path: Path, raw_dir: Path, base_config_path: Path) -> Config:
    overrides = fixture_overrides(raw_dir, tmp_path / "processed")
    return load_config(overrides=overrides, base_path=base_config_path)


@pytest.fixture
def prepared(fixture_config: Config) -> Config:
    """Config whose processed_dir holds the prepared fixture table."""
    data = fixture_config.data
    prepare(data.raw_dir, data.processed_dir, data.supplier_level, data.price_change_window_weeks)
    return fixture_config
