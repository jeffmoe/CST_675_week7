"""SageMaker serving entry point; packaged as ``inference.py`` at the root of the code bundle.

The PyTorch serving toolkit imports ``inference.py`` from ``/opt/ml/model/code`` and
calls its ``model_fn``, ``input_fn``, ``predict_fn`` and ``output_fn``. The bundle holds
``src/`` rather than an installed wheel, so this module puts ``src/`` on ``sys.path`` and
re-exports the handlers of :mod:`rl_inventory.aws.inference`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rl_inventory.aws.inference import (  # noqa: E402
    input_fn,
    model_fn,
    output_fn,
    predict_fn,
)

__all__ = ["input_fn", "model_fn", "output_fn", "predict_fn"]
