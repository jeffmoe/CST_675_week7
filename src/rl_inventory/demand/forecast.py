"""Probabilistic demand model (plan Section 4.1, step 2).

One global LightGBM model with a Tweedie objective predicts the daily mean of
de-censored demand for every store-item-day. It is trained on the training window
only. Its features are the hierarchy ids (as categoricals), calendar terms, events,
SNAP, price, the price change against the trailing 4-week mean, and trailing means
and standard deviations of de-censored demand. The trailing terms are shifted by one
day, so the features of day ``t`` use only days before ``t``.

The spread around the mean is a negative binomial with ``Var = m + alpha * m^2``.
``alpha`` is fitted per store-item from training residuals by the method of moments
and clipped to the configured range. :func:`sample_demand` draws from it.

Because demand in a lost-sales system does not depend on the ordering policy, the
mean and dispersion of every store-item-day can be computed once and stored; the
simulator then only samples from them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from rl_inventory.config import ForecastConfig, SplitConfig
from rl_inventory.data import schema
from rl_inventory.data.split import window_mask
from rl_inventory.demand.censoring import series_bounds

logger = logging.getLogger(__name__)

TARGET = "demand_decensored"
CATEGORICAL_FEATURES = ("store_id", "item_id", "dept_id", "cat_id", "event_type_1", "event_type_2")
CALENDAR_FEATURES = ("weekday_num", "month", "doy_sin", "doy_cos")
PRICE_FEATURES = ("snap", "sell_price", "price_change_vs_4wk")
DAYS_PER_YEAR = 365.25
"""Length of the seasonal cycle for the day-of-year terms (a calendar fact)."""

FloatArray = npt.NDArray[np.float64]


class ForecastError(ValueError):
    """Raised when the demand model cannot be fitted or applied."""


def rolling_names(windows: Sequence[int]) -> list[str]:
    """Names of the trailing mean and std features for each window."""
    return [name for w in windows for name in (f"dd_mean_{w}", f"dd_std_{w}")]


def feature_names(forecast: ForecastConfig) -> list[str]:
    """Model features, in the order the model sees them."""
    return [
        *CATEGORICAL_FEATURES,
        *CALENDAR_FEATURES,
        *PRICE_FEATURES,
        *rolling_names(forecast.rolling_windows),
    ]


def trailing_stats(
    values: FloatArray,
    first: npt.NDArray[np.int64],
    window: int,
) -> tuple[FloatArray, FloatArray]:
    """Mean and sample std of the ``window`` days before each row, within its series.

    Row ``i`` uses rows ``max(first[i], i - window) .. i - 1``, so day ``t`` never
    sees itself or later days. With no earlier day the mean is NaN; with fewer than
    two the std is NaN. Rows must be sorted by series and date with no gaps.
    """
    n = len(values)
    idx = np.arange(n)
    lo = np.maximum(first, idx - window)
    count = (idx - lo).astype(np.float64)
    csum = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    csq = np.concatenate([[0.0], np.cumsum(values * values, dtype=np.float64)])
    total = csum[idx] - csum[lo]
    total_sq = csq[idx] - csq[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
        var = np.where(count > 1, (total_sq - total * total / count) / (count - 1), np.nan)
    std = np.sqrt(np.clip(var, 0.0, None))
    return mean, std


def build_features(frame: pd.DataFrame, forecast: ForecastConfig) -> pd.DataFrame:
    """Feature matrix for every row of a de-censored long table.

    Args:
        frame: Sorted by store, item and date (as :func:`prepare_frame` returns), with
            the hierarchy ids, ``date``, event types, ``snap``, ``sell_price``,
            ``price_change_vs_4wk`` and ``demand_decensored``.
        forecast: Supplies the trailing windows.

    Returns:
        One row per input row, columns :func:`feature_names`, same index.
    """
    missing = [
        c
        for c in (
            *CATEGORICAL_FEATURES,
            *PRICE_FEATURES,
            "date",
            TARGET,
        )
        if c not in frame.columns
    ]
    if missing:
        msg = f"demand features need columns {missing}"
        raise ForecastError(msg)
    date = frame["date"]
    doy = date.dt.day_of_year.to_numpy(dtype=np.float64)
    features = pd.DataFrame(index=frame.index)
    for col in CATEGORICAL_FEATURES:
        values = frame[col]
        if not isinstance(values.dtype, pd.CategoricalDtype):
            values = values.astype("category")
        features[col] = values
    features["weekday_num"] = date.dt.day_of_week.to_numpy(dtype=np.int8)
    features["month"] = date.dt.month.to_numpy(dtype=np.int8)
    features["doy_sin"] = np.sin(2 * np.pi * doy / DAYS_PER_YEAR).astype(np.float32)
    features["doy_cos"] = np.cos(2 * np.pi * doy / DAYS_PER_YEAR).astype(np.float32)
    features["snap"] = frame["snap"].to_numpy(dtype=np.float32)
    features["sell_price"] = frame["sell_price"].to_numpy(dtype=np.float32)
    features["price_change_vs_4wk"] = frame["price_change_vs_4wk"].to_numpy(dtype=np.float32)
    first, _ = series_bounds(frame)
    target = frame[TARGET].to_numpy(dtype=np.float64)
    for w in forecast.rolling_windows:
        mean, std = trailing_stats(target, first, w)
        features[f"dd_mean_{w}"] = mean.astype(np.float32)
        features[f"dd_std_{w}"] = std.astype(np.float32)
    ordered: pd.DataFrame = features[feature_names(forecast)]
    return ordered


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort by store, item and date and drop unused categories (model input order)."""
    ordered = frame.sort_values([*schema.SERIES_KEYS, "date"], ignore_index=True)
    for col in ordered.columns:
        if isinstance(ordered[col].dtype, pd.CategoricalDtype):
            ordered[col] = ordered[col].cat.remove_unused_categories()
    result: pd.DataFrame = ordered
    return result


def lgb_params(forecast: ForecastConfig, seed: int) -> dict[str, Any]:
    """LightGBM parameters for the Tweedie mean model (deterministic for a seed)."""
    return {
        "objective": "tweedie",
        "tweedie_variance_power": forecast.tweedie_variance_power,
        "learning_rate": forecast.learning_rate,
        "num_leaves": forecast.num_leaves,
        "min_data_in_leaf": forecast.min_data_in_leaf,
        "feature_fraction": forecast.feature_fraction,
        "lambda_l2": forecast.lambda_l2,
        "num_threads": forecast.num_threads,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }


def fit_mean_model(
    features: pd.DataFrame,
    target: pd.Series,
    train_mask: npt.NDArray[np.bool_],
    forecast: ForecastConfig,
    seed: int,
) -> lgb.Booster:
    """Train the global LightGBM model on the training rows only.

    Raises:
        ForecastError: If there are no training rows.
    """
    rows = train_mask & target.notna().to_numpy()
    if not rows.any():
        msg = "no training rows with de-censored demand; check data.split"
        raise ForecastError(msg)
    dataset = lgb.Dataset(
        features.loc[rows],
        label=target.to_numpy(dtype=np.float64)[rows],
        free_raw_data=True,
    )
    booster = lgb.train(lgb_params(forecast, seed), dataset, forecast.num_boost_round)
    logger.info(
        "fitted LightGBM Tweedie model on %d training rows, %d features, %d rounds",
        int(rows.sum()),
        features.shape[1],
        forecast.num_boost_round,
    )
    return booster


def predict_mean(booster: lgb.Booster, features: pd.DataFrame) -> FloatArray:
    """Predicted daily mean demand, clipped at zero."""
    raw = np.asarray(booster.predict(features), dtype=np.float64)
    return np.clip(raw, 0.0, None)


def fit_dispersion(
    actual: FloatArray,
    mean: FloatArray,
    series: npt.NDArray[np.int64],
    n_series: int,
    forecast: ForecastConfig,
) -> FloatArray:
    """Negative binomial ``alpha`` per series by the method of moments.

    For one series, ``alpha = sum((y - m)^2 - m) / sum(m^2)`` over its rows, clipped
    to ``[dispersion_min, dispersion_max]``. A series whose ``sum(m^2)`` is zero gets
    the pooled estimate over all rows.

    Args:
        actual: Observed (de-censored) demand ``y`` of the fitting rows.
        mean: Model mean ``m`` of the same rows.
        series: Integer series code of each row, ``0 .. n_series - 1``.
        n_series: Number of series; codes without fitting rows get the pooled value.
        forecast: Supplies the clip range.

    Returns:
        One ``alpha`` per series code.
    """
    excess = (actual - mean) ** 2 - mean
    num = np.bincount(series, weights=excess, minlength=n_series)
    den = np.bincount(series, weights=mean * mean, minlength=n_series)
    pooled_den = float(den.sum())
    pooled = float(num.sum()) / pooled_den if pooled_den > 0 else forecast.dispersion_min
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = np.where(den > 0, num / den, pooled)
    clipped: FloatArray = np.clip(alpha, forecast.dispersion_min, forecast.dispersion_max)
    return clipped


def sample_demand(
    mean: npt.ArrayLike, dispersion: npt.ArrayLike, rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    """Draw negative binomial demand with ``E = mean`` and ``Var = mean + alpha * mean^2``.

    Sampled as a gamma-Poisson mixture: ``lambda ~ Gamma(1/alpha, alpha * mean)`` then
    ``demand ~ Poisson(lambda)``. ``alpha = 0`` gives plain Poisson demand.

    Args:
        mean: Expected demand, broadcastable with ``dispersion``; must be >= 0.
        dispersion: ``alpha`` >= 0.
        rng: Source of randomness (pass a seeded generator for reproducibility).

    Returns:
        Integer demand with the broadcast shape of the inputs.

    Raises:
        ValueError: If any mean or dispersion is negative or not finite.
    """
    m = np.asarray(mean, dtype=np.float64)
    a = np.asarray(dispersion, dtype=np.float64)
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(a))):
        msg = "mean and dispersion must be finite"
        raise ValueError(msg)
    if np.any(m < 0) or np.any(a < 0):
        msg = "mean and dispersion must be non-negative"
        raise ValueError(msg)
    m, a = np.broadcast_arrays(m, a)
    poisson_only = a == 0
    safe_a = np.where(poisson_only, 1.0, a)
    rate = rng.gamma(shape=1.0 / safe_a, scale=safe_a * m)
    rate = np.where(poisson_only, m, rate)
    draws: npt.NDArray[np.int64] = rng.poisson(rate).astype(np.int64)
    return draws


def nb_quantile(q: float, mean: FloatArray, dispersion: FloatArray) -> FloatArray:
    """Quantile ``q`` of the negative binomial of :func:`sample_demand`."""
    m = np.asarray(mean, dtype=np.float64)
    a = np.broadcast_to(np.asarray(dispersion, dtype=np.float64), m.shape)
    out = np.zeros_like(m)
    nb = (m > 0) & (a > 0)
    pois = (m > 0) & (a == 0)
    if nb.any():
        r = 1.0 / a[nb]
        out[nb] = stats.nbinom.ppf(q, r, r / (r + m[nb]))
    if pois.any():
        out[pois] = stats.poisson.ppf(q, m[pois])
    return out


def poisson_quantile(q: float, mean: FloatArray) -> FloatArray:
    """Quantile ``q`` of Poisson(``mean``); zero where the mean is zero."""
    m = np.asarray(mean, dtype=np.float64)
    out = np.zeros_like(m)
    pos = m > 0
    if pos.any():
        out[pos] = stats.poisson.ppf(q, m[pos])
    return out


def pinball_loss(actual: FloatArray, predicted: FloatArray, q: float) -> float:
    """Mean pinball (quantile) loss at level ``q``."""
    diff = actual - predicted
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def point_metrics(
    actual: FloatArray,
    point: FloatArray,
    quantiles: dict[float, FloatArray],
    interval: tuple[float, float],
) -> dict[str, Any]:
    """MAE and RMSE of a point forecast, pinball loss per quantile, interval coverage."""
    low, high = interval
    covered = (actual >= quantiles[low]) & (actual <= quantiles[high])
    return {
        "mae": float(np.mean(np.abs(actual - point))),
        "rmse": float(np.sqrt(np.mean((actual - point) ** 2))),
        "pinball": {f"{q:g}": pinball_loss(actual, quantiles[q], q) for q in quantiles},
        "interval_coverage": float(np.mean(covered)),
    }


def seasonal_naive(frame: pd.DataFrame, lag_days: int) -> FloatArray:
    """De-censored demand ``lag_days`` earlier in the same series (NaN without one)."""
    first, _ = series_bounds(frame)
    values = frame[TARGET].to_numpy(dtype=np.float64)
    idx = np.arange(len(values))
    src = idx - lag_days
    ok = src >= first
    out = np.full(len(values), np.nan)
    out[ok] = values[src[ok]]
    return out


@dataclass(frozen=True)
class FittedDemand:
    """Result of :func:`fit_demand`.

    Attributes:
        paths: One row per store-item-day with ``forecast_mean``, ``dispersion`` and
            ``mu`` next to the ids, calendar columns and ``demand_decensored``.
        booster: The trained LightGBM model.
        features: Feature names in model order.
    """

    paths: pd.DataFrame
    booster: lgb.Booster
    features: tuple[str, ...]


PATH_COLUMNS = (
    "store_id",
    "item_id",
    "dept_id",
    "cat_id",
    "state_id",
    "supplier_id",
    "segment",
    "d",
    "date",
    "event_type_1",
    "event_type_2",
    "snap",
    "sell_price",
    "price_change_vs_4wk",
    "sales",
    "demand_decensored",
    "forecast_mean",
    "dispersion",
    "mu",
)
"""Columns of ``demand_paths.parquet`` (those present in the input are kept)."""


def fit_demand(
    frame: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig, seed: int
) -> FittedDemand:
    """Fit the mean model and dispersions and build the demand-path table.

    Args:
        frame: De-censored long table (output of :func:`rl_inventory.demand.impute.decensor`).
        forecast: Model settings.
        split: Training window; holdout rows are predicted but never trained on.
        seed: LightGBM seed.

    Returns:
        The demand paths for every row of ``frame`` and the fitted model.
    """
    data = prepare_frame(frame)
    features = build_features(data, forecast)
    in_train = window_mask(data["date"], split.train_start, split.train_end).to_numpy()
    booster = fit_mean_model(features, data[TARGET], in_train, forecast, seed)
    mean = predict_mean(booster, features)

    codes = (
        data.groupby(list(schema.SERIES_KEYS), observed=True, sort=False)
        .ngroup()
        .to_numpy(dtype=np.int64)
    )
    actual = data[TARGET].to_numpy(dtype=np.float64)
    n_series = int(codes.max()) + 1
    alpha = fit_dispersion(actual[in_train], mean[in_train], codes[in_train], n_series, forecast)

    train_sum = np.bincount(codes[in_train], weights=actual[in_train], minlength=n_series)
    train_n = np.bincount(codes[in_train], minlength=n_series).astype(np.float64)
    all_sum = np.bincount(codes, weights=mean, minlength=n_series)
    all_n = np.bincount(codes, minlength=n_series).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(train_n > 0, train_sum / train_n, all_sum / all_n)
    mu = np.maximum(np.nan_to_num(mu, nan=forecast.mu_floor), forecast.mu_floor)

    keep = [c for c in PATH_COLUMNS if c in data.columns]
    paths = data[keep].copy()
    paths["forecast_mean"] = mean.astype(np.float32)
    paths["dispersion"] = alpha[codes].astype(np.float32)
    paths["mu"] = mu[codes].astype(np.float32)
    ordered = [c for c in PATH_COLUMNS if c in paths.columns]
    logger.info(
        "demand paths: %d rows, %d series; median alpha %.3f, median mu %.3f units/day",
        len(paths),
        n_series,
        float(np.median(alpha)),
        float(np.median(mu)),
    )
    return FittedDemand(paths=paths[ordered], booster=booster, features=tuple(features.columns))


def forecast_metrics(
    paths: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> dict[str, Any]:
    """Holdout metrics of the model and the seasonal-naive baseline.

    Both are scored on the same holdout rows: those with a de-censored value and a
    seasonal-naive value. The baseline's quantiles are Poisson around its point.

    Returns:
        ``{"n_rows", "model", "seasonal_naive", "by_cat_id", "model_better"}``.

    Raises:
        ForecastError: If no holdout row can be scored.
    """
    data = prepare_frame(paths)
    naive = seasonal_naive(data, forecast.seasonal_lag_days)
    holdout = window_mask(data["date"], split.holdout_start, split.holdout_end).to_numpy()
    actual_all = data[TARGET].to_numpy(dtype=np.float64)
    rows = holdout & ~np.isnan(naive) & ~np.isnan(actual_all)
    if not rows.any():
        msg = "no holdout rows to score; check data.split and the seasonal lag"
        raise ForecastError(msg)

    def score(mask: npt.NDArray[np.bool_]) -> dict[str, Any]:
        actual = actual_all[mask]
        mean = data["forecast_mean"].to_numpy(dtype=np.float64)[mask]
        alpha = data["dispersion"].to_numpy(dtype=np.float64)[mask]
        base = naive[mask]
        model_q = {q: nb_quantile(q, mean, alpha) for q in forecast.quantiles}
        base_q = {q: poisson_quantile(q, base) for q in forecast.quantiles}
        return {
            "n_rows": int(mask.sum()),
            "model": point_metrics(actual, mean, model_q, forecast.interval),
            "seasonal_naive": point_metrics(actual, base, base_q, forecast.interval),
        }

    overall = score(rows)
    by_cat = {
        str(cat): score(rows & (data["cat_id"] == cat).to_numpy())
        for cat in sorted(data.loc[rows, "cat_id"].astype(str).unique())
    }
    model, base = overall["model"], overall["seasonal_naive"]
    better = {
        "mae": model["mae"] < base["mae"],
        "rmse": model["rmse"] < base["rmse"],
        **{f"pinball_{q}": model["pinball"][q] < base["pinball"][q] for q in model["pinball"]},
    }
    low, high = forecast.interval
    result: dict[str, Any] = {
        "holdout_start": split.holdout_start.isoformat(),
        "holdout_end": split.holdout_end.isoformat(),
        "interval_nominal": round(high - low, 6),
        **overall,
        "model_better": better,
        "by_cat_id": by_cat,
    }
    logger.info(
        "holdout (%d rows): model MAE %.3f RMSE %.3f coverage %.3f; "
        "seasonal naive MAE %.3f RMSE %.3f coverage %.3f",
        overall["n_rows"],
        model["mae"],
        model["rmse"],
        model["interval_coverage"],
        base["mae"],
        base["rmse"],
        base["interval_coverage"],
    )
    return result
