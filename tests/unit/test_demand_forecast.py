"""Tests for the demand model, dispersion, sampler and metrics (rl_inventory.demand.forecast)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fixtures.demand_factory import synthetic_demand
from rl_inventory.config import CensoringConfig, ForecastConfig, SplitConfig
from rl_inventory.demand.forecast import (
    TARGET,
    ForecastError,
    build_features,
    feature_names,
    fit_demand,
    fit_dispersion,
    forecast_metrics,
    nb_quantile,
    pinball_loss,
    poisson_quantile,
    prepare_frame,
    sample_demand,
    seasonal_naive,
    trailing_stats,
)
from rl_inventory.demand.impute import decensor


@pytest.fixture
def forecast() -> ForecastConfig:
    return ForecastConfig(
        rolling_windows=(7, 28),
        tweedie_variance_power=1.1,
        num_boost_round=40,
        learning_rate=0.1,
        num_leaves=15,
        min_data_in_leaf=20,
        feature_fraction=0.8,
        lambda_l2=0.1,
        num_threads=1,
        dispersion_min=0.01,
        dispersion_max=10.0,
        mu_floor=0.05,
        quantiles=(0.1, 0.5, 0.9),
        seasonal_lag_days=7,
    )


@pytest.fixture
def split() -> SplitConfig:
    return SplitConfig(
        train_start=dt.date(2020, 1, 1),
        train_end=dt.date(2020, 11, 30),
        holdout_start=dt.date(2020, 12, 1),
        holdout_end=dt.date(2021, 2, 3),
    )


@pytest.fixture
def censoring() -> CensoringConfig:
    return CensoringConfig(
        p_threshold=0.01,
        sensitivity_thresholds=(0.01,),
        lookback_days=28,
        min_history_days=7,
        min_rate=0.1,
    )


@pytest.fixture
def decensored(censoring: CensoringConfig, split: SplitConfig) -> pd.DataFrame:
    return prepare_frame(decensor(synthetic_demand(seed=0), censoring, split))


# --- features -------------------------------------------------------------------


def test_trailing_stats_match_pandas_rolling() -> None:
    values = np.array([1.0, 3.0, 2.0, 7.0, 5.0, 4.0, 9.0, 0.0])
    first = np.zeros(len(values), dtype=np.int64)
    mean, std = trailing_stats(values, first, 3)
    shifted = pd.Series(values).shift(1)
    expected_mean = shifted.rolling(3, min_periods=1).mean().to_numpy()
    expected_std = shifted.rolling(3, min_periods=2).std().to_numpy()
    np.testing.assert_allclose(mean, expected_mean, equal_nan=True)
    np.testing.assert_allclose(std, expected_std, equal_nan=True, atol=1e-12)


def test_trailing_stats_stop_at_series_start() -> None:
    values = np.array([10.0, 10.0, 10.0, 1.0, 2.0])
    first = np.array([0, 0, 0, 3, 3], dtype=np.int64)
    mean, _ = trailing_stats(values, first, 7)
    assert np.isnan(mean[0])
    assert np.isnan(mean[3])
    assert mean[4] == 1.0


def test_feature_columns(decensored: pd.DataFrame, forecast: ForecastConfig) -> None:
    features = build_features(decensored, forecast)
    assert list(features.columns) == feature_names(forecast)
    assert len(features) == len(decensored)
    for col in ("store_id", "item_id", "dept_id", "cat_id", "event_type_1", "event_type_2"):
        assert isinstance(features[col].dtype, pd.CategoricalDtype)
    assert features["doy_sin"].between(-1, 1).all()
    assert set(features["weekday_num"].unique()) == set(range(7))


def test_no_leakage_features_at_t_use_only_earlier_days(
    decensored: pd.DataFrame, forecast: ForecastConfig
) -> None:
    cutoff = pd.Timestamp("2020-06-15")
    before = build_features(decensored, forecast)
    changed = decensored.copy()
    later = changed["date"] >= cutoff
    changed.loc[later, TARGET] = changed.loc[later, TARGET] * 10 + 50
    after = build_features(changed, forecast)
    upto = (decensored["date"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(before.loc[upto], after.loc[upto])
    assert not before.loc[~upto].equals(after.loc[~upto])


def test_missing_feature_columns_rejected(forecast: ForecastConfig) -> None:
    with pytest.raises(ForecastError, match="sell_price"):
        build_features(pd.DataFrame({"date": pd.to_datetime(["2020-01-01"])}), forecast)


def test_nan_prices_are_kept_and_fit_runs(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    frame = decensored.copy()
    frame.loc[frame.index[::5], ["sell_price", "price_change_vs_4wk"]] = np.nan
    features = build_features(frame, forecast)
    assert features["sell_price"].isna().sum() == len(frame.index[::5])
    fitted = fit_demand(frame, forecast, split, seed=1)
    assert np.isfinite(fitted.paths["forecast_mean"]).all()


# --- model and paths ------------------------------------------------------------


def test_fit_demand_paths(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    fitted = fit_demand(decensored, forecast, split, seed=1)
    paths = fitted.paths
    assert len(paths) == len(decensored)
    for col in ("forecast_mean", "dispersion", "mu", "demand_decensored", "segment"):
        assert col in paths.columns
    assert (paths["forecast_mean"] >= 0).all()
    assert paths["dispersion"].between(forecast.dispersion_min, forecast.dispersion_max).all()
    assert (paths["mu"] >= forecast.mu_floor).all()
    per_series = paths.groupby(["store_id", "item_id"], observed=True)
    assert (per_series["mu"].nunique() == 1).all()
    assert (per_series["dispersion"].nunique() == 1).all()
    assert fitted.features == tuple(feature_names(forecast))


def test_mu_is_training_mean_of_decensored_demand(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    paths = fit_demand(decensored, forecast, split, seed=1).paths
    train = paths[paths["date"] <= pd.Timestamp(split.train_end)]
    expected = train.groupby(["store_id", "item_id"], observed=True)[TARGET].mean()
    got = train.groupby(["store_id", "item_id"], observed=True)["mu"].first()
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=1e-5)


def test_slow_items_get_the_mu_floor(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    frame = decensored.copy()
    slow = frame["store_id"] == "CA_1"
    frame.loc[slow, TARGET] = 0.0
    paths = fit_demand(frame, forecast, split, seed=1).paths
    assert np.allclose(paths.loc[paths["store_id"] == "CA_1", "mu"], forecast.mu_floor)


def test_model_never_trains_on_holdout(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    a = fit_demand(decensored, forecast, split, seed=1).paths
    changed = decensored.copy()
    holdout = changed["date"] >= pd.Timestamp(split.holdout_start)
    changed.loc[holdout, TARGET] = changed.loc[holdout, TARGET] * 3 + 7
    b = fit_demand(changed, forecast, split, seed=1).paths
    train = (a["date"] <= pd.Timestamp(split.train_end)).to_numpy()
    np.testing.assert_allclose(
        a.loc[train, "forecast_mean"].to_numpy(), b.loc[train, "forecast_mean"].to_numpy()
    )
    np.testing.assert_allclose(a["dispersion"].to_numpy(), b["dispersion"].to_numpy())


def test_fit_is_reproducible(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    a = fit_demand(decensored, forecast, split, seed=3).paths
    b = fit_demand(decensored, forecast, split, seed=3).paths
    pd.testing.assert_frame_equal(a, b)


def test_no_training_rows_is_an_error(decensored: pd.DataFrame, forecast: ForecastConfig) -> None:
    late = SplitConfig(
        train_start=dt.date(2030, 1, 1),
        train_end=dt.date(2030, 2, 1),
        holdout_start=dt.date(2030, 3, 1),
        holdout_end=dt.date(2030, 4, 1),
    )
    with pytest.raises(ForecastError, match="no training rows"):
        fit_demand(decensored, forecast, late, seed=1)


# --- dispersion and sampling ----------------------------------------------------


def test_dispersion_method_of_moments(forecast: ForecastConfig) -> None:
    rng = np.random.default_rng(0)
    n = 200_000
    mean = np.full(2 * n, 4.0)
    alpha = np.repeat([0.5, 2.0], n)
    actual = sample_demand(mean, alpha, rng).astype(np.float64)
    codes = np.repeat([0, 1], n).astype(np.int64)
    est = fit_dispersion(actual, mean, codes, 3, forecast)
    assert est[0] == pytest.approx(0.5, rel=0.05)
    assert est[1] == pytest.approx(2.0, rel=0.05)
    assert est[2] == pytest.approx((est[0] + est[1]) / 2, rel=0.1)  # pooled fallback


def test_dispersion_is_clipped(forecast: ForecastConfig) -> None:
    mean = np.array([5.0, 5.0, 5.0, 5.0])
    actual_under = np.array([5.0, 5.0, 5.0, 5.0])  # variance below Poisson
    actual_over = np.array([0.0, 0.0, 0.0, 100.0])
    codes = np.zeros(4, dtype=np.int64)
    low = fit_dispersion(actual_under, mean, codes, 1, forecast)
    high = fit_dispersion(actual_over, mean, codes, 1, forecast)
    assert low[0] == forecast.dispersion_min
    assert high[0] == forecast.dispersion_max


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    mean=st.floats(min_value=0.2, max_value=30.0),
    alpha=st.floats(min_value=0.0, max_value=2.0),
)
def test_sampler_mean_and_variance_match(mean: float, alpha: float) -> None:
    rng = np.random.default_rng(12345)
    n = 200_000
    draws = sample_demand(np.full(n, mean), np.full(n, alpha), rng)
    assert draws.dtype == np.int64
    assert (draws >= 0).all()
    variance = mean + alpha * mean**2
    standard_error = np.sqrt(variance / n)
    assert abs(draws.mean() - mean) < 5 * standard_error
    assert draws.var() == pytest.approx(variance, rel=0.1)


def test_sampler_edge_cases() -> None:
    rng = np.random.default_rng(0)
    assert (sample_demand(np.zeros(10), np.full(10, 0.5), rng) == 0).all()
    a = sample_demand([2.0, 3.0], 0.3, np.random.default_rng(7))
    b = sample_demand([2.0, 3.0], 0.3, np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert sample_demand(np.full((2, 3), 1.0), 0.0, rng).shape == (2, 3)


@pytest.mark.parametrize(("mean", "alpha"), [(-1.0, 0.1), (1.0, -0.1), (np.nan, 0.1)])
def test_sampler_rejects_bad_parameters(mean: float, alpha: float) -> None:
    with pytest.raises(ValueError, match="mean and dispersion"):
        sample_demand([mean], [alpha], np.random.default_rng(0))


def test_nb_quantile_matches_samples() -> None:
    mean = np.array([0.0, 0.5, 3.0, 12.0, 4.0])
    alpha = np.array([0.4, 0.4, 0.4, 1.0, 0.0])
    rng = np.random.default_rng(1)
    draws = sample_demand(np.tile(mean, (100_000, 1)), np.tile(alpha, (100_000, 1)), rng)
    for q in (0.1, 0.5, 0.9):
        got = nb_quantile(q, mean, alpha)
        empirical = np.quantile(draws, q, axis=0, method="inverted_cdf")
        np.testing.assert_allclose(got, empirical, atol=1.0)
    assert nb_quantile(0.9, mean, alpha)[0] == 0


def test_poisson_quantile_and_pinball() -> None:
    assert poisson_quantile(0.9, np.array([0.0]))[0] == 0
    assert poisson_quantile(0.5, np.array([10.0]))[0] == 10
    actual = np.array([0.0, 10.0])
    predicted = np.array([2.0, 6.0])
    # q=0.9: under-forecast by 4 costs 0.9*4, over-forecast by 2 costs 0.1*2.
    assert pinball_loss(actual, predicted, 0.9) == pytest.approx((0.2 + 3.6) / 2)


def test_seasonal_naive_lags_within_series(decensored: pd.DataFrame) -> None:
    naive = seasonal_naive(decensored, 7)
    first_rows = decensored.groupby(["store_id", "item_id"], observed=True).head(7).index
    assert np.isnan(naive[first_rows]).all()
    i = 100
    assert naive[i] == decensored[TARGET].iloc[i - 7]


# --- metrics --------------------------------------------------------------------


def test_forecast_metrics_beat_seasonal_naive(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    paths = fit_demand(decensored, forecast, split, seed=1).paths
    metrics = forecast_metrics(paths, forecast, split)
    assert metrics["n_rows"] > 0
    for name in ("model", "seasonal_naive"):
        block = metrics[name]
        assert set(block) == {"mae", "rmse", "pinball", "interval_coverage"}
        assert set(block["pinball"]) == {"0.1", "0.5", "0.9"}
        assert 0 <= block["interval_coverage"] <= 1
    assert metrics["model_better"]["mae"]
    assert metrics["model_better"]["rmse"]
    assert metrics["model"]["interval_coverage"] >= 0.7
    assert set(metrics["by_cat_id"]) == {"FOODS", "HOBBIES"}
    assert metrics["interval_nominal"] == pytest.approx(0.8)


def test_forecast_metrics_need_holdout_rows(
    decensored: pd.DataFrame, forecast: ForecastConfig, split: SplitConfig
) -> None:
    paths = fit_demand(decensored, forecast, split, seed=1).paths
    train_only = paths[paths["date"] <= pd.Timestamp(split.train_end)]
    with pytest.raises(ForecastError, match="no holdout rows"):
        forecast_metrics(train_only, forecast, split)
