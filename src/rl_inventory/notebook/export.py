"""Export the executed notebook to HTML for submission (``scripts/export_notebook.sh``).

Run it after the notebook has run for real on SageMaker. Outputs are stripped in git
(nbstripout), but the working copy on the instance keeps them. The export refuses:

* a notebook without outputs (it has not been run);
* a notebook with a cell that raised;
* a dry run (``DRY_RUN=1``), unless ``--allow-dry-run`` is given.

The HTML goes to ``results/notebook/``, which git ignores; attach it to the submission.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_NOTEBOOK = Path("notebooks") / "rl_inventory_sagemaker.ipynb"
DEFAULT_OUTPUT = Path("results") / "notebook" / "rl_inventory_sagemaker.html"
DRY_RUN_MARKERS = ("DRY_RUN = True", "DRY RUN: no AWS calls")
"""Text the notebook prints in a dry run (section 1)."""

Converter = Callable[[Path], str]


class ExportError(RuntimeError):
    """Raised when the notebook is not fit to submit."""


@dataclass(frozen=True)
class RunState:
    """What the saved outputs say about the run."""

    code_cells: int
    with_outputs: int
    errors: tuple[int, ...]
    dry_run: bool


def _text(output: dict[str, Any]) -> str:
    if output.get("output_type") == "stream":
        text = output.get("text", "")
    else:
        text = output.get("data", {}).get("text/plain", "")
    return "".join(text) if isinstance(text, list) else str(text)


def run_state(notebook: dict[str, Any]) -> RunState:
    """Count executed cells and errors, and spot the dry-run marker."""
    cells = [c for c in notebook.get("cells", []) if c.get("cell_type") == "code"]
    errors = []
    with_outputs = 0
    dry = False
    for index, cell in enumerate(cells):
        outputs = cell.get("outputs", [])
        if outputs:
            with_outputs += 1
        for output in outputs:
            if output.get("output_type") == "error":
                errors.append(index)
            dry = dry or any(m in _text(output) for m in DRY_RUN_MARKERS)
    return RunState(len(cells), with_outputs, tuple(errors), dry)


def nbconvert_html(path: Path) -> str:
    """HTML of ``path`` with nbconvert (installed on SageMaker notebook instances).

    Raises:
        ExportError: If nbconvert is not installed.
    """
    try:
        from nbconvert import HTMLExporter  # noqa: PLC0415 - optional, only to export
    except ImportError as exc:
        msg = "nbconvert is not installed: python -m pip install nbconvert"
        raise ExportError(msg) from exc
    body, _ = HTMLExporter().from_filename(str(path))
    html: str = body
    return html


def export(
    notebook: Path,
    output: Path,
    *,
    allow_dry_run: bool = False,
    convert: Converter = nbconvert_html,
) -> Path:
    """Check the run and write the HTML; returns ``output``.

    Raises:
        ExportError: If the notebook has not run, a cell raised, or it was a dry run.
    """
    if not notebook.is_file():
        msg = f"{notebook} not found"
        raise ExportError(msg)
    state = run_state(json.loads(notebook.read_text(encoding="utf-8")))
    if state.with_outputs == 0:
        msg = f"{notebook} has no outputs: run it first (git keeps it stripped)"
        raise ExportError(msg)
    if state.errors:
        cells = ", ".join(str(i + 1) for i in state.errors)
        msg = f"code cell(s) {cells} raised an error; fix them and run the notebook again"
        raise ExportError(msg)
    if state.dry_run and not allow_dry_run:
        msg = "this is a DRY_RUN execution; run it on SageMaker, or pass --allow-dry-run"
        raise ExportError(msg)
    if state.with_outputs < state.code_cells:
        logger.warning(
            "%d of %d code cells have no output (not run, or nothing to show)",
            state.code_cells - state.with_outputs,
            state.code_cells,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(convert(notebook), encoding="utf-8", newline="\n")
    logger.info("wrote %s (results/ is not committed; attach it to the submission)", output)
    return output


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``scripts/export_notebook.sh``."""
    p = argparse.ArgumentParser(prog="export_notebook.sh", description=__doc__.splitlines()[0])
    p.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK, help=f"{DEFAULT_NOTEBOOK}")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"{DEFAULT_OUTPUT}")
    p.add_argument("--allow-dry-run", action="store_true", help="export a DRY_RUN execution anyway")
    return p


def main(argv: Sequence[str] | None = None, *, convert: Converter = nbconvert_html) -> int:
    """Entry point; returns 0, or 1 if the notebook is not fit to submit."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ns = build_parser().parse_args(argv)
    try:
        export(ns.notebook, ns.output, allow_dry_run=ns.allow_dry_run, convert=convert)
    except ExportError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
