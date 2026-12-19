"""The notebook itself (layout, stripped outputs) and its HTML export."""

from __future__ import annotations

import builtins
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from rl_inventory.notebook import export as ex

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "rl_inventory_sagemaker.ipynb"
SCRIPT = REPO / "scripts" / "export_notebook.sh"
SECTIONS = (
    "## 1. Setup",
    "## 2. Define the environment",
    "## 3. Hyperparameters",
    "## 4. Train",
    "## 5. Monitor",
    "## 6. Evaluate",
    "## 7. Deploy and test the endpoint",
    "## 8. Strengths and weaknesses",
    "## 9. Improvements and retrain",
    "## 10. Clean up",
)


def _notebook() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return data


def _source(cell: dict[str, Any]) -> str:
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def test_sections_in_order_each_naming_brief_and_plan() -> None:
    cells = _notebook()["cells"]
    headings = [(i, _source(c)) for i, c in enumerate(cells) if c["cell_type"] == "markdown"]
    found = [(i, text) for i, text in headings if text.startswith("## ")]
    assert [text.splitlines()[0] for _, text in found] == list(SECTIONS)
    for _, text in found:
        assert "**Brief:**" in text
        assert "**Plan:**" in text


def test_outputs_are_stripped_in_git() -> None:
    for cell in _notebook()["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_the_brief_snippets_are_there() -> None:
    code = "\n".join(_source(c) for c in _notebook()["cells"] if c["cell_type"] == "code")
    assert '%pip install --quiet "sagemaker>=2.257,<3" boto3' in code
    assert 'rl_estimator.fit({"training": job.data_uri}' in code
    assert "plt.title('Reward Over Time')" in code
    assert "ep.endpoint_session(sm, names" in code
    assert "predictor = ep.deploy(model, deploy_args)" in code
    assert '"learning_rate": 0.01' in code
    assert "RUN AFTER PROMPT 13 MERGES" in code


# --- the export -------------------------------------------------------------------------


def _write(path: Path, outputs: list[list[dict[str, Any]]]) -> Path:
    cells = [{"cell_type": "markdown", "source": "# t", "metadata": {}}]
    cells += [
        {"cell_type": "code", "source": "x", "outputs": o, "metadata": {}, "execution_count": 1}
        for o in outputs
    ]
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return path


def _stream(text: str) -> dict[str, Any]:
    return {"output_type": "stream", "name": "stdout", "text": [text]}


def test_run_state() -> None:
    state = ex.run_state(
        {
            "cells": [
                {"cell_type": "code", "outputs": [_stream("DRY_RUN = True | x")]},
                {"cell_type": "code", "outputs": []},
                {"cell_type": "code", "outputs": [{"output_type": "error", "ename": "E"}]},
                {"cell_type": "code", "outputs": [{"output_type": "execute_result", "data": {}}]},
            ]
        }
    )
    assert state == ex.RunState(4, 3, (2,), dry_run=True)


def test_export_writes_html(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    nb = _write(tmp_path / "n.ipynb", [[_stream("DRY_RUN = False")], []])
    out = ex.export(nb, tmp_path / "out" / "n.html", convert=lambda p: f"<html>{p.name}</html>")
    assert out.read_text(encoding="utf-8") == "<html>n.ipynb</html>"
    assert "1 of 2 code cells have no output" in caplog.text


@pytest.mark.parametrize(
    ("outputs", "allow", "match"),
    [
        ([[], []], False, "has no outputs"),
        ([[_stream("ok")], [{"output_type": "error"}]], False, r"cell\(s\) 2 raised"),
        ([[_stream("INFO x: DRY RUN: no AWS calls")]], False, "DRY_RUN execution"),
    ],
)
def test_export_refuses(tmp_path: Path, outputs: Any, allow: bool, match: str) -> None:
    nb = _write(tmp_path / "n.ipynb", outputs)
    with pytest.raises(ex.ExportError, match=match):
        ex.export(nb, tmp_path / "n.html", allow_dry_run=allow, convert=lambda p: "")


def test_export_allows_a_dry_run_on_request(tmp_path: Path) -> None:
    nb = _write(tmp_path / "n.ipynb", [[_stream("DRY_RUN = True")]])
    assert ex.export(nb, tmp_path / "n.html", allow_dry_run=True, convert=lambda p: "x").is_file()


def test_main(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    nb = _write(tmp_path / "n.ipynb", [[_stream("ok")]])
    out = tmp_path / "n.html"
    argv = ["--notebook", str(nb), "--output", str(out)]
    assert ex.main(argv, convert=lambda p: "html") == 0
    assert out.is_file()
    assert ex.main(["--notebook", str(tmp_path / "missing.ipynb")], convert=lambda p: "") == 1
    assert "not found" in caplog.text


def test_missing_nbconvert(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real_import = builtins.__import__

    def no_nbconvert(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "nbconvert":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_nbconvert)
    with pytest.raises(ex.ExportError, match="pip install nbconvert"):
        ex.nbconvert_html(tmp_path / "n.ipynb")


def test_nbconvert_html(tmp_path: Path) -> None:
    pytest.importorskip("nbconvert")
    nb = tmp_path / "n.ipynb"
    nb.write_text(
        json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
        encoding="utf-8",
    )
    assert "<html" in ex.nbconvert_html(nb)


def test_wrapper_script() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "-m rl_inventory.notebook.export " in text
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    result = subprocess.run(  # noqa: S603 - fixed argv, a repository script
        [bash, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage: export_notebook.sh" in result.stdout


def test_wrapper_passes_shellcheck() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck not installed (it comes with the dev dependencies)")
    result = subprocess.run(  # noqa: S603 - fixed argv, a repository script
        [shellcheck, str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
