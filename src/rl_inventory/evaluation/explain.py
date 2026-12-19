"""Which observation features move PPO's days of cover (plan Section 5, explainability).

Permutation importance: on a sample of holdout states, shuffle one feature's column
across the states, ask the policy again, and measure how far its chosen ``k`` moves.
A feature the policy ignores scores 0 (every constant one-hot, for example).

This is the lightweight version. The plan's production method is SHAP (Lundberg & Lee,
2017), which attributes each single decision; permutation importance only ranks
features over the sample, and shuffling correlated features (the two demand windows)
can create states that never occur.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

Predict = Callable[[npt.NDArray[np.float32]], npt.NDArray[np.int64]]
"""Days-of-cover target per row of a state matrix."""


def permutation_importance(
    predict: Predict,
    states: npt.ArrayLike,
    names: Sequence[str],
    rng: np.random.Generator,
    *,
    n_repeats: int,
) -> pd.DataFrame:
    """Importance of every feature, most important first.

    Columns: ``feature``, ``mean_abs_change`` (mean |k_permuted - k| in days of cover),
    ``std_abs_change`` (over repeats) and ``share_changed`` (share of states whose ``k``
    changed).

    Raises:
        ValueError: If ``states`` and ``names`` disagree or there are no states.
    """
    x = np.asarray(states, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:  # noqa: PLR2004
        msg = "states must be a non-empty (n, features) matrix"
        raise ValueError(msg)
    if x.shape[1] != len(names):
        msg = f"{x.shape[1]} state columns but {len(names)} feature names"
        raise ValueError(msg)
    reference = np.asarray(predict(x), dtype=np.int64)
    rows = []
    for j, name in enumerate(names):
        changes, shares = [], []
        for _ in range(n_repeats):
            shuffled = x.copy()
            shuffled[:, j] = x[rng.permutation(x.shape[0]), j]
            moved = np.abs(np.asarray(predict(shuffled), dtype=np.int64) - reference)
            changes.append(float(moved.mean()))
            shares.append(float((moved > 0).mean()))
        rows.append(
            {
                "feature": name,
                "mean_abs_change": float(np.mean(changes)),
                "std_abs_change": float(np.std(changes)),
                "share_changed": float(np.mean(shares)),
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["mean_abs_change", "share_changed", "feature"],
        ascending=[False, False, True],
        kind="stable",
    )
    out: pd.DataFrame = table.reset_index(drop=True)
    return out
