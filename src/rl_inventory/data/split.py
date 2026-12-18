"""Train and holdout split by date (plan Section 4.1, step 4).

The split is defined by the inclusive dates in ``data.split`` of the config. In the
base case the holdout is the final 365 days, ``d_1577`` .. ``d_1941``, and training is
everything before it.
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from rl_inventory.config import SplitConfig
from rl_inventory.data import schema

logger = logging.getLogger(__name__)


class SplitError(ValueError):
    """Raised when the train and holdout sets overlap or a window has no rows."""


def day_number_for(date: dt.date, first_date: dt.date = schema.M5_FIRST_DATE) -> int:
    """M5 day index ``d`` of a date (``d_1`` is ``first_date``)."""
    return (date - first_date).days + 1


def split_day_ranges(
    split: SplitConfig, first_date: dt.date = schema.M5_FIRST_DATE
) -> tuple[range, range]:
    """Inclusive ``d`` ranges of the train and holdout windows, as Python ranges."""
    train = range(
        day_number_for(split.train_start, first_date),
        day_number_for(split.train_end, first_date) + 1,
    )
    holdout = range(
        day_number_for(split.holdout_start, first_date),
        day_number_for(split.holdout_end, first_date) + 1,
    )
    return train, holdout


def window_mask(dates: pd.Series, start: dt.date, end: dt.date) -> pd.Series:
    """Boolean mask of ``dates`` inside the inclusive window ``[start, end]``."""
    mask: pd.Series = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return mask


def assert_no_overlap(train: pd.DataFrame, holdout: pd.DataFrame) -> None:
    """Fail if any date appears in both sets.

    Raises:
        SplitError: If the date sets intersect.
    """
    shared = set(train["date"].unique()) & set(holdout["date"].unique())
    if shared:
        first = min(shared)
        msg = f"train and holdout share {len(shared)} date(s), first {first}"
        raise SplitError(msg)


def split_train_holdout(
    frame: pd.DataFrame, split: SplitConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a long table into train and holdout rows by date.

    Rows outside both windows are dropped and counted in the log.

    Raises:
        SplitError: If either window is empty or the two sets overlap.
    """
    train_mask = window_mask(frame["date"], split.train_start, split.train_end)
    holdout_mask = window_mask(frame["date"], split.holdout_start, split.holdout_end)
    train = frame.loc[train_mask].reset_index(drop=True)
    holdout = frame.loc[holdout_mask].reset_index(drop=True)
    if train.empty or holdout.empty:
        empty = "train" if train.empty else "holdout"
        msg = f"{empty} window has no rows; check data.split against the data's dates"
        raise SplitError(msg)
    assert_no_overlap(train, holdout)
    outside = len(frame) - len(train) - len(holdout)
    logger.info(
        "split: %d train rows (%s to %s), %d holdout rows (%s to %s), %d outside both",
        len(train),
        split.train_start,
        split.train_end,
        len(holdout),
        split.holdout_start,
        split.holdout_end,
        outside,
    )
    return train, holdout
