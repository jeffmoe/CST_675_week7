"""SageMaker script-mode entry point; packaged as ``train.py`` at the root of the code bundle.

SageMaker unpacks the bundle into ``/opt/ml/code`` and runs ``python train.py
--config configs/ppo.yaml --learning_rate ...``. The bundle holds ``src/`` rather than an
installed wheel, so this script puts ``src/`` on ``sys.path`` and hands over to
:func:`rl_inventory.training.train.main`, which reads the ``SM_*`` folders.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path


def bootstrap(root: Path) -> None:
    """Put ``root/src`` first on ``sys.path`` (once)."""
    src = str(root / "src")
    if (root / "src").is_dir() and src not in sys.path:
        sys.path.insert(0, src)


def run(argv: Sequence[str] | None = None) -> int:
    """Train with SageMaker's arguments; returns the exit code."""
    bootstrap(Path(__file__).resolve().parent)
    from rl_inventory.training.train import main  # noqa: PLC0415 - needs sys.path first

    return main(argv)


if __name__ == "__main__":
    raise SystemExit(run())
