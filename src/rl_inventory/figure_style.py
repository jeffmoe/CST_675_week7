"""One look for every figure: colours, inks and axes (training and evaluation).

Categorical colours are assigned in a fixed order and follow the entity: a policy keeps
its colour in every figure. The order is one whose adjacent pairs stay distinct under
the common colour-vision deficiencies. Magnitudes use one blue ramp; signed values
(cost saving) use a blue-grey-red diverging map. Text is always ink, never a series
colour.
"""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

CATEGORICAL = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
BLUE_RAMP = ("#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
DPI = 150
DIVERGING = LinearSegmentedColormap.from_list(
    "saving", ["#b8302f", "#e88b85", "#efefef", "#84b9f3", "#1757ac"]
)
"""Negative (red) through grey to positive (blue)."""

POLICY_ORDER = (
    "ppo",
    "ppo_guarded",
    "hybrid",
    "base_stock",
    "ss",
    "capped_base_stock",
    "newsvendor",
)
POLICY_LABELS = {
    "ppo": "PPO",
    "ppo_guarded": "PPO + fallback",
    "hybrid": "Hybrid",
    "base_stock": "Base-stock",
    "ss": "(s,S)",
    "capped_base_stock": "Capped base-stock",
    "newsvendor": "Newsvendor",
}


def policy_color(policy: str) -> str:
    """Fixed colour of a policy (by its place in :data:`POLICY_ORDER`)."""
    if policy in POLICY_ORDER:
        return CATEGORICAL[POLICY_ORDER.index(policy)]
    return INK_SECONDARY


def policy_label(policy: str) -> str:
    """Display name of a policy."""
    return POLICY_LABELS.get(policy, policy)


def ordered(policies: Sequence[str]) -> list[str]:
    """``policies`` in :data:`POLICY_ORDER`, unknown names last."""
    known = [p for p in POLICY_ORDER if p in policies]
    return known + [p for p in policies if p not in POLICY_ORDER]


def style_axes(ax: Axes, *, grid_axis: str = "y") -> None:
    """Recessive grid and spines, ink-coloured ticks and labels."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)
    if grid_axis != "none":
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)  # type: ignore[arg-type]
        ax.set_axisbelow(True)
