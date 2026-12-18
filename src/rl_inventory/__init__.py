"""Reinforcement learning for daily store-item inventory replenishment."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("rl_inventory")
except PackageNotFoundError:  # pragma: no cover - only when run from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
