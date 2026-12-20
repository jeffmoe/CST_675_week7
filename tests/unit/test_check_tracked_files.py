"""Tests for ``scripts/ci/check_tracked_files.py``, the tracked-file guard."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "check_tracked_files.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_tracked_files", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_tracked_files"] = module
    spec.loader.exec_module(module)
    return module


ctf = _load()


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/sales_train_evaluation.csv",
        "data/raw/MANIFEST.json",
        "data/processed/demand_paths.parquet",
        "results/eval/run/metrics.json",
        "results/training/job/model/model.zip",
        ".env.aws",
        "configs/.env",
        "kaggle.json",
        "home/.kaggle/access_token",
        "notes/id_rsa",
        "certs/server.pem",
        "models/best_model.zip",
        "src/x/vecnormalize.pkl",
        "weights.pt",
        "output/model.tar.gz",
        "panel.parquet",
        "arrays.NPZ",
    ],
)
def test_forbidden_paths_are_reported(path: str) -> None:
    assert ctf.problem(path) is not None


@pytest.mark.parametrize(
    "path",
    [
        "results/.gitkeep",
        ".env.example",
        "src/rl_inventory/data/download.py",
        "src/rl_inventory/env/engine.py",
        "configs/calibrated.yaml",
        "docs/report/figures/eval-cost_by_policy.png",
        "docs/report/report.docx",
        "requirements/runtime.txt",
        "tests/fixtures/m5_factory.py",
        ".gitignore",
    ],
)
def test_allowed_paths_pass(path: str) -> None:
    assert ctf.problem(path) is None


def test_windows_separators_are_normalised() -> None:
    assert ctf.problem("data\\raw\\calendar.csv") is not None
    assert ctf.problem("results\\.gitkeep") is None


def test_check_keeps_input_order_and_gives_reasons() -> None:
    lines = ctf.check(["README.md", ".env.aws", "src/a.py", "data/x.csv"])
    assert [line.split(":")[0] for line in lines] == [".env.aws", "data/x.csv"]
    assert "environment file" in lines[0]


def test_main_with_paths(capsys: pytest.CaptureFixture[str]) -> None:
    assert ctf.main(["README.md", "src/a.py"]) == 0
    assert "tracked files OK (2 checked)" in capsys.readouterr().out
    assert ctf.main(["kaggle.json"]) == 1
    err = capsys.readouterr().err
    assert "tracked but forbidden: kaggle.json: Kaggle API credentials" in err
    assert "git rm --cached" in err


def test_the_repository_is_clean(capsys: pytest.CaptureFixture[str]) -> None:
    assert ctf.main([]) == 0
    assert "tracked files OK" in capsys.readouterr().out


def test_a_forced_add_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603, S607

    git("init", "-q")
    (tmp_path / ".gitignore").write_text(".env.*\n", encoding="utf-8")
    (tmp_path / ".env.aws").write_text("RL_BUCKET=x\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("x\n", encoding="utf-8")
    git("add", ".gitignore", "README.md")
    git("add", "-f", ".env.aws")
    monkeypatch.chdir(tmp_path)
    assert ctf.tracked_files() == [".env.aws", ".gitignore", "README.md"]
    assert ctf.main([]) == 1
