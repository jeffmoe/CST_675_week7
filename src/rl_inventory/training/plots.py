"""Training curves from ``reward_history.csv`` (the brief's "Reward Over Time" plot).

* ``reward_over_time.png``: reward per world-episode with its rolling mean.
* ``cost_and_fill_over_time.png``: raw cost per episode, and chain and worst-store fill
  rate per episode.

Figures are drawn with :class:`matplotlib.figure.Figure` directly, so no display or
pyplot state is needed (SageMaker containers have neither).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from rl_inventory.figure_style import BLUE_RAMP, CATEGORICAL, INK_SECONDARY, style_axes
from rl_inventory.figure_style import DPI as STYLE_DPI

logger = logging.getLogger(__name__)

REWARD_FIGURE = "reward_over_time.png"
COST_FILL_FIGURE = "cost_and_fill_over_time.png"
DPI = STYLE_DPI


class PlotError(ValueError):
    """Raised when the reward history is missing or empty."""


def read_history(path: Path) -> pd.DataFrame:
    """The reward history, sorted by episode.

    Raises:
        PlotError: If the file is missing or has no rows.
    """
    if not path.is_file():
        msg = f"{path} not found"
        raise PlotError(msg)
    raw: pd.DataFrame = pd.read_csv(path, dtype={"shock": str}, keep_default_na=False)
    frame: pd.DataFrame = raw.sort_values("episode", kind="stable")
    if frame.empty:
        msg = f"{path} has no episodes yet"
        raise PlotError(msg)
    return frame


def plot_reward_history(csv_path: Path, out_dir: Path, *, window: int = 10) -> list[Path]:
    """Write the two training figures for ``csv_path`` into ``out_dir``.

    Args:
        csv_path: A ``reward_history.csv``.
        out_dir: Folder for the PNG files (created if needed).
        window: Episodes in the rolling mean.

    Returns:
        The written files.

    Raises:
        PlotError: If the history is missing or empty.
    """
    frame = read_history(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = frame["episode"]
    rolling = frame["reward"].rolling(window, min_periods=1).mean()

    fig = Figure(figsize=(8, 4.5))
    ax = fig.add_subplot()
    ax.plot(episodes, frame["reward"], color=BLUE_RAMP[1], linewidth=1, label="Reward per episode")
    ax.plot(episodes, rolling, color=BLUE_RAMP[4], linewidth=2, label=f"Rolling mean ({window})")
    if "shock" in frame.columns:
        shocked = frame["shock"] != ""
        if shocked.any():
            ax.scatter(
                episodes[shocked],
                frame["reward"][shocked],
                marker="x",
                color=CATEGORICAL[1],
                zorder=3,
                label="Shock episode",
            )
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Reward (mean scaled return per store-item, unitless)")
    ax.set_title("Reward Over Time")
    style_axes(ax, grid_axis="both")
    ax.legend(loc="best", frameon=False, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    reward_path = out_dir / REWARD_FIGURE
    fig.savefig(reward_path, dpi=DPI)

    fig2 = Figure(figsize=(8, 6))
    cost_ax, fill_ax = fig2.subplots(2, 1, sharex=True)
    cost_ax.plot(episodes, frame["total_cost"], color=CATEGORICAL[0], linewidth=2)
    cost_ax.set_ylabel("Total raw cost (currency units)")
    cost_ax.set_title("Cost and fill rate per episode")
    style_axes(cost_ax, grid_axis="both")
    fill_ax.plot(episodes, frame["fill_rate"], color=CATEGORICAL[0], linewidth=2, label="Chain")
    fill_ax.plot(
        episodes,
        frame["worst_store_fill_rate"],
        color=CATEGORICAL[1],
        linewidth=2,
        label="Worst store",
    )
    fill_ax.set_xlabel("Episodes")
    fill_ax.set_ylabel("Fill rate (share of demand sold)")
    style_axes(fill_ax, grid_axis="both")
    fill_ax.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY)
    fig2.tight_layout()
    cost_path = out_dir / COST_FILL_FIGURE
    fig2.savefig(cost_path, dpi=DPI)
    logger.info("wrote %s and %s", reward_path, cost_path)
    return [reward_path, cost_path]


def find_history(run_dir: Path) -> Path:
    """``reward_history.csv`` in ``run_dir`` or its ``output`` folder.

    Raises:
        PlotError: If neither has one.
    """
    for candidate in (run_dir / "reward_history.csv", run_dir / "output" / "reward_history.csv"):
        if candidate.is_file():
            return candidate
    msg = f"no reward_history.csv in {run_dir} or {run_dir / 'output'}"
    raise PlotError(msg)
