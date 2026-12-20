"""``rl-inventory report build``: render ``report.md``, copy its figures, optionally the docx."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rl_inventory.config import Config
from rl_inventory.report.docx import write_docx
from rl_inventory.report.inputs import load_inputs
from rl_inventory.report.render import copy_figures, render

logger = logging.getLogger(__name__)

REPORT_FILE = "report.md"
DOCX_FILE = "report.docx"

Loader = Callable[[Config], tuple[dict[str, Any], dict[str, Path]]]


@dataclasses.dataclass(frozen=True)
class BuildResult:
    """What ``report build`` wrote."""

    markdown: Path
    figures: list[Path]
    docx: Path | None


def build_from(
    template: Path,
    out_dir: Path,
    context: Mapping[str, Any],
    figures: Mapping[str, Path],
    *,
    docx: bool = False,
    pandoc: str | None = None,
) -> BuildResult:
    """Render ``template`` into ``out_dir``: ``report.md``, ``figures/`` and the docx.

    Nothing is written when rendering fails.

    Raises:
        ReportError: If a number or figure is missing, or the docx cannot be written.
    """
    rendered = render(template, context, figures)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = out_dir / REPORT_FILE
    markdown.write_text(rendered.text, encoding="utf-8", newline="\n")
    copied = copy_figures(rendered.figures, out_dir)
    logger.info("wrote %s with %d figures", markdown, len(copied))
    out = write_docx(markdown, out_dir / DOCX_FILE, pandoc) if docx else None
    if out is not None:
        logger.info("wrote %s", out)
    return BuildResult(markdown, copied, out)


def build(config: Config, *, docx: bool = False, loader: Loader = load_inputs) -> BuildResult:
    """Build the report that ``config.report`` describes.

    Raises:
        ConfigError: If the config has no report section.
        ReportError: If an input, number or figure is missing.
    """
    report = config.require_report()
    context, figures = loader(config)
    return build_from(report.template, report.out_dir, context, figures, docx=docx)
