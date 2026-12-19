# Data card: M5 Walmart sales

This card describes the data behind the running example in
[docs/design/plan.md](design/plan.md) (Sections 1.3, 2.2 and 4.1) and what
`rl_inventory.data` does to it. Raw and processed data are never committed: `data/` is
git-ignored.

## Source

- **Dataset:** M5 Forecasting - Accuracy, a Kaggle competition run with the University
  of Nicosia using Walmart unit sales (Makridakis et al., 2022).
- **Download page:** <https://www.kaggle.com/competitions/m5-forecasting-accuracy/data>
- **Coverage:** 3,049 items in 3 categories (FOODS, HOBBIES, HOUSEHOLD) and 7
  departments, sold in 10 stores across California (4), Texas (3) and Wisconsin (3),
  daily from 2011-01-29 (`d_1`) to 2016-05-22 (`d_1941`). That is 30,490 store-item
  series.

## Licence and terms

The data is not released under an open licence. Access goes through Kaggle and is
governed by the competition rules, which you accept on the
[rules page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules) while
signed in. Read the rules before you download anything; Kaggle competition data is
usually limited to non-commercial use such as the competition itself, academic
research and education. In practice, for this repository:

- Do not commit the files or anything derived from them (Parquet output, samples) and
  do not redistribute them. `data/` is git-ignored for that reason.
- Each person downloads their own copy with their own Kaggle account.
- Cite the dataset as shown under [Citation](#citation).

## Getting the files

1. Create a Kaggle API token (Kaggle, Settings, API, "Create New Token") and save the
   downloaded `kaggle.json` to `~/.kaggle/kaggle.json` (`chmod 600` on Linux and macOS).
   Setting `KAGGLE_USERNAME` and `KAGGLE_KEY` works too.
2. Accept the competition rules on the rules page linked above.
3. Run the pipeline:

```bash
rl-inventory data download    # data/raw/*.csv and data/raw/MANIFEST.json
rl-inventory data prepare     # data/processed/m5_long/store_id=*/part-0.parquet
rl-inventory data validate    # schema and invariant checks; logs row counts
rl-inventory data sample      # data/processed/samples/<mode>/items.parquet
```

Every command takes `--config PATH` and `--set key=value`. For example,
`--config configs/smoke.yaml` switches to the smoke sample and a 28-day holdout.

`download` is idempotent. `data/raw/MANIFEST.json` records the size and SHA-256 of every
file it fetched, and a file that still matches its record is skipped without contacting
Kaggle. If `kaggle.json` is missing, the command stops before any network call and says
where to put it. If the rules have not been accepted (HTTP 403), it prints the rules
URL.

## Files used

| File | Rows | Size (approx.) | Content |
| --- | --- | --- | --- |
| `calendar.csv` | 1,969 | 0.1 MB | One row per day: date, Walmart week `wm_yr_wk`, weekday, month, year, up to two events, `snap_CA`, `snap_TX`, `snap_WI` |
| `sell_prices.csv` | 6,841,121 | 203 MB | Weekly price per store and item (`store_id`, `item_id`, `wm_yr_wk`, `sell_price`) |
| `sales_train_evaluation.csv` | 30,490 | 122 MB | One row per store-item series: hierarchy ids and daily unit sales `d_1` .. `d_1941` |

These sizes are taken from the Kaggle listing. The exact bytes and hashes of your copy
are in `data/raw/MANIFEST.json`. The calendar runs 28 days past `d_1941`, the period the
competition was scored on; the pipeline uses only the days that have sales.

Not used: `sales_train_validation.csv` (a shorter copy that ends at `d_1913`) and
`sample_submission.csv`.

## Processed table

`rl-inventory data prepare` writes one long table, partitioned by store
(`data/processed/m5_long/store_id=<store>/part-0.parquet`), with one row per store, item
and day the item was on sale:

| Column | Type | Source and meaning |
| --- | --- | --- |
| `store_id`, `item_id`, `dept_id`, `cat_id`, `state_id` | category | Hierarchy ids from the sales file |
| `supplier_id` | category | Copy of `dept_id`; an assumption (see below) |
| `d` | int16 | Day number (the `n` in `d_n`) |
| `date` | datetime | From the calendar |
| `wm_yr_wk` | int16 | Walmart week; key for the price join |
| `weekday` | category | From the calendar |
| `month` | int8 | From the calendar |
| `year` | int16 | From the calendar |
| `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2` | category | Calendar events, null on most days |
| `snap` | int8 (0/1) | The SNAP flag of the store's own state: `snap_CA`, `snap_TX` or `snap_WI` |
| `sell_price` | float32 | Weekly shelf price |
| `price_change_vs_4wk` | float32 | `sell_price / mean(price over this and the previous 3 priced weeks) - 1` |
| `sales` | int16 | Units sold that day; censored by stockouts (plan Section 1.4) |

Processing rules:

- **Not yet on sale.** M5 records zero sales before an item's first price. Those rows
  are dropped, not imputed, so a launch never looks like a run of stockouts. Weeks
  without a price after the first sale are forward-filled and counted in the log; the
  published data has none.
- **Price change.** The trailing mean is taken over weekly prices. In an item's first
  weeks it uses only the weeks available, so the first week's change is 0. The window
  length is `data.price_change_window_weeks` (4).
- **SNAP.** One `snap` column replaces the three state columns, chosen by the store's
  `state_id`.
- **Train and holdout.** The dates in `data.split` define the split: training is
  2011-01-29 to 2015-05-23 (`d_1` .. `d_1576`) and the holdout is the final 365 days,
  2015-05-24 to 2016-05-22 (`d_1577` .. `d_1941`). The config rejects windows that
  overlap.

`rl-inventory data validate` checks every store partition and lists every failure at
once (`DataValidationError`). It checks the column types, that required columns have no
nulls, that sales are never negative and prices always positive, that `snap` is 0 or 1,
that there is exactly one row per (store, item, date), and that every series' dates
are contiguous.

## Sampling

Training on all 30,490 series is slow, so `rl-inventory data sample` draws a stratified
item sample. Velocity is an item's mean daily sales over the training window, averaged
over every store-day it was on sale. Items are split into slow, medium and fast by
`data.sample.velocity_thresholds`; by default the thresholds are the terciles of the
items with non-zero training sales. Items are then drawn within each `cat_id` x segment
stratum:

| `data.sample.mode` | Items per stratum | Series (x 10 stores) |
| --- | --- | --- |
| `smoke` | `smoke_items_per_stratum` (1) | up to 90 |
| `sample` | `n_items_per_stratum` (20) | up to 1,800 |
| `full` | all | 30,490 |

A sampled item is kept at all 10 stores, so the warehouse coupling between stores (plan
Section 2.4) is preserved. The draw is reproducible: it depends only on the data and
`data.sample.seed`.

Only items on sale at every store for at least the last `data.sample.min_on_sale_days`
(1,095) days of the training window are drawn. The simulator and the baseline tuner need
a forecast for every pair on every day of an episode, and M5 has items that first sell
late in the data, some inside the holdout year; one such item makes every episode start
invalid. Training also holds back the last `training.evaluation.validation_days` (365)
of the window, so the filter must cover that slice plus one 365-day episode and its 28
days of history (758 days); the config rejects a shorter value. With 1,095 days, 1,451
of the 3,049 items qualify, and a training episode can start on about 337 days. The
velocity thresholds are still computed from the whole catalogue. Set the field to 0 to
keep every item.

## Assumptions and known gaps

| Assumption | Why | Where set |
| --- | --- | --- |
| **One supplier per department (`supplier_id = dept_id`, 7 suppliers).** | M5 has no supplier data. The supplier smoothing cap (plan Section 2.4) needs a supplier per item, and a department is the closest grouping in the hierarchy. `prepare` logs this assumption on every run. | `data.supplier_level` (`dept_id`; `cat_id` is the other option) |
| Lead times are not in the data. | The lead-time distribution is assumed (plan Section 2.7). | `env.lead_time` |
| There is no stockout flag, so sales understate demand. | Sales are recorded as-is here and de-censored by `rl-inventory decensor` (plan Sections 1.4 and 4.1; see `docs/demand.md`). | `demand.censoring.p_threshold` |
| Prices are weekly and apply to every day of the Walmart week. | That is how M5 publishes them. | n/a |
| Missing price weeks after an item's first sale are forward-filled. | The published data has none, but the count is logged so a different extract cannot hide them. | n/a |

## Citation

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
