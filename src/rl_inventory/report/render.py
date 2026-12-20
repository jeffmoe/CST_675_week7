"""Render the report template: strict numbers, numbered figures and tables.

The template is Jinja2 with :class:`jinja2.StrictUndefined`, so a key that is not in the
context stops the build. Every value printed with ``{{ ... }}`` passes through
:func:`_finalize`, which also stops on ``None`` and NaN. The number filters do the same,
so a missing number cannot reach the report as an empty cell, ``None`` or ``nan``.

Figures and tables are numbered in order of first mention. ``fig(id)`` and ``tab(id)``
give the number for the text; ``figure(id, title)`` and ``table(id, title)`` place the
APA-style label and title. After rendering, :meth:`Numbering.check` fails if something
was placed but never mentioned, or mentioned but never placed.
"""

from __future__ import annotations

import dataclasses
import math
import shutil
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import jinja2

FIGURES_SUBDIR = "figures"


class ReportError(ValueError):
    """Raised when the report cannot be built: a missing number, figure or input."""


def _number(value: Any, what: str) -> float:
    if isinstance(value, jinja2.Undefined):
        str(value)  # StrictUndefined raises here, naming the missing key
        msg = f"missing number for {what}"
        raise ReportError(msg)
    if value is None:
        msg = f"missing number for {what} (the value is null)"
        raise ReportError(msg)
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{what} expects a number, got {value!r}"
        raise ReportError(msg)
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        msg = f"{what} got a missing number ({value!r})"
        raise ReportError(msg)
    return number


def num(value: Any, digits: int = 1) -> str:
    """``12,345.6``: thousands separators and ``digits`` decimals."""
    return f"{_number(value, 'num'):,.{digits}f}"


def signed(value: Any, digits: int = 1) -> str:
    """``+3,468.9`` or ``-1,370.0``: like :func:`num`, always with a sign."""
    return f"{_number(value, 'signed'):+,.{digits}f}"


def share(value: Any, digits: int = 1) -> str:
    """A fraction as a percentage: ``0.127`` gives ``12.7%``."""
    return f"{100.0 * _number(value, 'share'):.{digits}f}%"


def percent(value: Any, digits: int = 1) -> str:
    """A value already in percent: ``-21.29`` gives ``-21.3%``."""
    return f"{_number(value, 'percent'):.{digits}f}%"


def count(value: Any) -> str:
    """A whole number with thousands separators: ``1800`` gives ``1,800``."""
    return f"{round(_number(value, 'count')):,}"


def ci(stat: Any, digits: int = 1) -> str:
    """``mean [low, high]`` from a ``{"mean", "low", "high"}`` mapping."""
    if not isinstance(stat, Mapping):
        msg = f"ci expects a mapping with mean, low and high, got {stat!r}"
        raise ReportError(msg)
    parts = [stat.get(k) for k in ("mean", "low", "high")]
    if any(p is None for p in parts):
        msg = f"ci got a missing mean or interval: {dict(stat)!r}"
        raise ReportError(msg)
    mean, low, high = (num(p, digits) for p in parts)
    return f"{mean} [{low}, {high}]"


def _finalize(value: Any) -> Any:
    """Refuse ``None`` and NaN in any ``{{ ... }}`` output."""
    if value is None:
        msg = "a template expression printed None (a missing value)"
        raise ReportError(msg)
    if isinstance(value, float) and math.isnan(value):
        msg = "a template expression printed NaN (a missing number)"
        raise ReportError(msg)
    return value


@dataclasses.dataclass
class Numbering:
    """Numbers figures or tables by first mention and records where each is placed.

    Attributes:
        kind: ``Figure`` or ``Table``.
        sources: For figures, id to source image; tables have none.
    """

    kind: str
    sources: Mapping[str, Path] = dataclasses.field(default_factory=dict)
    numbers: dict[str, int] = dataclasses.field(default_factory=dict)
    mentioned: set[str] = dataclasses.field(default_factory=set)
    placed: dict[str, str] = dataclasses.field(default_factory=dict)

    def _number(self, key: str) -> int:
        if self.kind == "Figure" and key not in self.sources:
            known = ", ".join(sorted(self.sources)) or "none"
            msg = f"unknown figure {key!r} (known: {known})"
            raise ReportError(msg)
        if key not in self.numbers:
            self.numbers[key] = len(self.numbers) + 1
        return self.numbers[key]

    def mention(self, key: str) -> int:
        """The number to cite in the text, e.g. ``Figure {{ fig("x") }}``."""
        self.mentioned.add(key)
        return self._number(key)

    def place(self, key: str, title: str) -> int:
        """Record that ``key`` is placed with ``title``; returns its number.

        Raises:
            ReportError: If it is placed twice or its title is empty.
        """
        if key in self.placed:
            msg = f"{self.kind.lower()} {key!r} is placed twice"
            raise ReportError(msg)
        if not title.strip():
            msg = f"{self.kind.lower()} {key!r} has no title"
            raise ReportError(msg)
        self.placed[key] = title
        return self._number(key)

    def check(self) -> None:
        """Every placed item is mentioned in the text, and every mentioned one placed.

        Raises:
            ReportError: Naming the items that break either rule.
        """
        problems = []
        unmentioned = sorted(set(self.placed) - self.mentioned)
        unplaced = sorted(self.mentioned - set(self.placed))
        if unmentioned:
            problems.append(f"never referred to in the text: {', '.join(unmentioned)}")
        if unplaced:
            problems.append(f"referred to but not placed: {', '.join(unplaced)}")
        if problems:
            msg = f"{self.kind.lower()}s " + "; ".join(problems)
            raise ReportError(msg)


def figure_file(key: str) -> str:
    """The copied figure's file name: ``eval/cost_by_policy`` gives ``eval-cost_by_policy.png``."""
    return key.replace("/", "-") + ".png"


@dataclasses.dataclass(frozen=True)
class Rendered:
    """A rendered report and the figures it uses (id to source path)."""

    text: str
    figures: dict[str, Path]


def _template_line(exc: BaseException, template: Path) -> str:
    tb = exc.__traceback__
    line = None
    while tb is not None:
        if Path(tb.tb_frame.f_code.co_filename).name == template.name:
            line = tb.tb_lineno
        tb = tb.tb_next
    return f" ({template.name}, line {line})" if line is not None else ""


def render(template: Path, context: Mapping[str, Any], figures: Mapping[str, Path]) -> Rendered:
    """Render ``template`` with ``context``.

    Args:
        template: The ``.md.j2`` file.
        context: Values the template reads.
        figures: Figure id to source image, for ``figure`` and ``fig``.

    Raises:
        ReportError: If a value or figure is missing, a figure source does not exist, or
            the numbering check fails.
    """
    if not template.is_file():
        msg = f"report template not found: {template}"
        raise ReportError(msg)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template.parent)),
        # Escaping is on for HTML and XML templates only. The report is Markdown, where
        # HTML escaping would corrupt "&", "<" and quotes in the text and the tables.
        autoescape=jinja2.select_autoescape(("html", "htm", "xml"), default=False),
        undefined=jinja2.StrictUndefined,
        finalize=_finalize,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.do"],
    )
    env.filters.update(num=num, signed=signed, share=share, percent=percent, count=count, ci=ci)
    figs = Numbering("Figure", figures)
    tabs = Numbering("Table")

    def place_figure(key: str, title: str, note: str = "") -> str:
        number = figs.place(key, title)
        source = figs.sources[key]
        if not source.is_file():
            msg = f"figure {key!r}: source image not found: {source}"
            raise ReportError(msg)
        lines = [
            f"**Figure {number}**",
            "",
            f"*{title}*",
            "",
            f"![{title}]({FIGURES_SUBDIR}/{figure_file(key)})",
        ]
        if note:
            lines += ["", f"*Note.* {note}"]
        return "\n".join(lines)

    def place_table(key: str, title: str) -> str:
        number = tabs.place(key, title)
        return f"**Table {number}**\n\n*{title}*"

    env.globals.update(fig=figs.mention, tab=tabs.mention, figure=place_figure, table=place_table)
    try:
        text = env.get_template(template.name).render(**context)
    except jinja2.UndefinedError as exc:
        msg = f"missing value{_template_line(exc, template)}: {exc.message}"
        raise ReportError(msg) from exc
    except ReportError as exc:
        msg = f"{exc}{_template_line(exc, template)}"
        raise ReportError(msg) from exc
    except jinja2.TemplateError as exc:
        msg = f"template error in {template}: {exc}"
        raise ReportError(msg) from exc
    figs.check()
    tabs.check()
    return Rendered(text, {k: figs.sources[k] for k in figs.placed})


def copy_figures(figures: Mapping[str, Path], out_dir: Path) -> list[Path]:
    """Copy the used figures to ``<out_dir>/figures/`` and remove stale PNGs there.

    Returns:
        The copied files, in id order.
    """
    target = out_dir / FIGURES_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    wanted = {figure_file(k): src for k, src in figures.items()}
    for old in target.glob("*.png"):
        if old.name not in wanted:
            old.unlink()
    copied = []
    for name in sorted(wanted):
        dest = target / name
        shutil.copyfile(wanted[name], dest)
        copied.append(dest)
    return copied
