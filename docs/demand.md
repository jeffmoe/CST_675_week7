# Demand model

This note covers how M5 sales become the demand the simulator samples: stockout
detection, de-censoring, the probabilistic demand model and Gate A. It implements plan
Sections 1.4, 4.1 (steps 1 and 2) and the Gate A check in Section 8. All settings live
in the `demand` section of `configs/base.yaml`.

In a lost-sales system, demand does not depend on the ordering policy. A policy
changes how much of the demand is sold, not how much shows up. So the mean and
spread of every store-item-day can be computed once and stored, and the simulator
only has to draw from them.

## Commands and files

Run after `rl-inventory data prepare` and `rl-inventory data sample`. Each step reads
the items of the active sample mode (`data.sample.mode`) at every store.

| Command | Reads | Writes |
| --- | --- | --- |
| `rl-inventory decensor` | long table, `samples/<mode>/items.parquet` | `data/processed/decensored.parquet`, `results/demand/decensor_report.json` |
| `rl-inventory demand fit` | `decensored.parquet` | `data/processed/demand_paths.parquet`, `results/demand/forecast_metrics.json`, `results/demand/lightgbm_model.txt` |
| `rl-inventory demand gate-a` | `demand_paths.parquet` | `results/demand/gate_a.json` |

`demand gate-a` exits with code 3 when the gate fails and 1 on an error. `data/` and
`results/` are git-ignored.

`demand_paths.parquet` has one row per store-item-day over the full horizon (training
and holdout). Its columns are the ids, `segment`, `d`, `date`, the two event types,
`snap`, `sell_price`, `price_change_vs_4wk`, `sales`, `demand_decensored`,
`forecast_mean`, `dispersion` and `mu`. The simulator (`rl_inventory.env`) reads it.

## 1. Stockout detection (`demand.censoring`)

M5 has no stockout flag. A run of `r` consecutive zero-sales days is flagged as a
likely stockout when

```text
P(r zeros | Poisson(lambda)) = exp(-lambda * r) < p_threshold      (default 0.01)
```

- `lambda` is the store-item's mean daily sales over the `lookback_days` (28) before
  the run. The run is never part of its own rate.
- With fewer than `min_history_days` (7) days before the run, such as a run at the start
  of a series, the 28 days after the run are used. If neither side has 7 days, all the
  days on both sides are used. A series that is all zeros gets `lambda = 0`.
- A run with `lambda < min_rate` (0.1 units/day) is marked `intermittent` and never
  flagged.

New columns: `stockout_flag`, `run_id` (-1 on days with sales), `run_length`,
`lambda_used` and `intermittent`.

## 2. De-censoring

Flagged days get demand estimated from the same item at comparable stores on the same
date:

```text
demand(s, i, t) = level(s, i) * sum_j sales(j, i, t) / sum_j level(j, i)
```

- `level` is a store-item's mean daily sales over the training window, on days that
  were not flagged.
- Comparable stores `j` sell the same item, were not flagged that day and have a
  positive level. Stores in the same state come first. If the state has none, all
  states are used. If no store qualifies, the run's `lambda_used` is the estimate.
- `sales` is never changed. `demand_decensored` (float32) sits next to it, and
  `impute_source` records which rule filled each day.

`decensor_report.json` gives the share of days flagged and the units added, overall and
by store, by category, and for SNAP vs non-SNAP days. It also repeats detection and
imputation at each `sensitivity_thresholds` value (0.005, 0.01, 0.05).

## 3. Demand model (`demand.forecast`)

**Mean.** One global LightGBM model, Tweedie objective (variance power 1.1), trained on
`demand_decensored` over the training window only. Features:

- store, item, department and category as categoricals;
- weekday, month, and day-of-year sine and cosine;
- event types 1 and 2, SNAP, price and `price_change_vs_4wk`;
- trailing 7- and 28-day mean and standard deviation of de-censored demand. Each one
  uses days `t-w` to `t-1`, so the features of day `t` never see day `t` or later. A
  test checks this.

**Spread.** A negative binomial with `Var = m + alpha * m^2`. `alpha` is fitted per
store-item from training residuals by the method of moments,
`alpha = sum((y - m)^2 - m) / sum(m^2)`, and clipped to `[0.01, 10]`. A series with no
usable training rows gets the pooled value. `sample_demand(mean, dispersion, rng)` draws
from this distribution as a gamma-Poisson mixture. `alpha = 0` gives plain Poisson
draws.

**mu.** `mu` is the store-item's mean de-censored daily demand over training, floored at
`mu_floor` (0.05 units/day). It is the scale for the policy's state and action
(plan Section 2). A series with no training rows uses its mean forecast instead.

**Metrics.** `forecast_metrics.json` scores the holdout year:

- MAE and RMSE of the mean forecast;
- pinball loss at 0.1, 0.5 and 0.9, using negative binomial quantiles;
- coverage of the 80% interval.

The baseline is seasonal naive: de-censored demand on the same weekday last week, with
Poisson quantiles. Both are scored on the same rows, overall and by category.

## 4. Gate A (`demand.gate_a`)

Gate A draws `n_paths` (20) demand paths for the holdout window from the model. It then
compares them with held-out de-censored demand:

| Check | Statistic | Threshold |
| --- | --- | --- |
| Weekly totals by category | MAPE of the paths' mean weekly total vs the actual total, per category, over complete 7-day blocks; the largest category value is gated | `weekly_mape_max` 0.15 |
| Daily distribution per velocity segment | Two-sample KS statistic between pooled simulated and actual daily demand (actual rounded to whole units); the largest segment value is gated | `ks_max` 0.10 |
| SNAP-day uplift | `mean(SNAP days) / mean(other days) - 1`, actual vs simulated; largest absolute difference over `snap_categories` (FOODS) | `snap_uplift_abs_diff_max` 0.05 |

The gate passes only if the weekly and distribution checks were evaluated and every
evaluated check passes. The SNAP check is skipped when no gated category has both SNAP
and non-SNAP days. `gate_a.json` records every number, the seed and the window.

## Checks on synthetic data

These numbers come from synthetic data, not real M5. They show how the method behaves
when the true demand is known.

**Detection.** Synthetic store-item series, 400 days, 3 planted stockout runs of 5 to 12
days per series, default settings, mean of 3 seeds:

| True rate (units/day) | Poisson demand: precision / recall | Overdispersed (alpha 0.3): precision / recall |
| --- | --- | --- |
| 0.3 to 0.5 | 0.37 / 0.65 | 0.34 / 0.64 |
| 1.0 to 1.5 | 0.69 / 0.99 | 0.61 / 0.99 |
| 2 to 3 | 0.87 / 1.00 | 0.69 / 1.00 |
| 4 to 6 | 0.95 / 1.00 | 0.73 / 1.00 |
| 8 to 12 | 0.99 / 1.00 | 0.84 / 1.00 |

The unit tests require precision and recall above 0.8 on Poisson series at 2 to 8
units/day. On those series, imputation also has lower MAE and RMSE against the true
demand than leaving zeros in place, and gets total units within 15%.

**Run time and Gate A.** On a synthetic dataset at full M5 size (30,490 series, 1,941
days) with seasonality, SNAP and promotion effects, negative binomial noise and planted
stockouts:

| Sample | Series | decensor + fit + gate-a | Gate A |
| --- | --- | --- | --- |
| smoke (`configs/smoke.yaml`, 28-day holdout) | 90 | about 8 s | weekly MAPE 0.09 and KS 0.05 pass; SNAP uplift fails (0.10) |
| sample (base config, 365-day holdout) | 1,800 | about 40 s, peak 2.0 GiB | passes (0.022, 0.011, 0.012) |

On the smoke sample, the SNAP check compares 3 FOODS items over 28 days. The actual
uplift there was 4%, against 15% in the generator and 14% in the simulator. So the
failure comes from the short window, not the model.

## Assumptions and limitations

- **The Poisson rule over-flags slow and overdispersed series.** Long natural zero runs
  are common for slow items. Under overdispersed demand, a single zero day on a fast
  item already falls below 1% (`exp(-5) < 0.01`). The detection table above shows the
  cost. `min_rate`, `p_threshold` and the sensitivity report are the levers. The 1%
  threshold is an assumption the plan says needs tuning (4.1).
- **Earlier stockouts lower lambda.** Zeros from an earlier run inside the 28-day window
  count toward lambda, which makes a later run less likely to be flagged.
- **Holdout means are one step ahead.** The trailing features of a holdout day use the
  actual de-censored demand up to the day before. The demand paths, and so Gate A,
  are conditional on realised history. A multi-step simulation would be harder to
  pass.
- **Dispersion is fitted in-sample.** It uses training residuals of a model fitted on
  the same rows, which tends to understate the spread. The KS check in Gate A is where
  this would show.
- **Imputation borrows noise.** The estimate scales one day of other stores' sales, so it
  carries their day-to-day noise. It is roughly unbiased but noisy when only one comparable
  store exists.
- **Memory.** `decensor` holds the whole sample in memory, about 2 GiB for the 1,800
  series of `sample` mode. `full` mode (30,490 series) would need processing in item
  batches. Each item's stores must stay together, since imputation compares stores.
