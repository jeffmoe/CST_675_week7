# Evaluation, stress tests and Gate B

`rl-inventory evaluate` compares the trained PPO policy with the four tuned baselines
on the holdout year (plan Sections 4.3 to 4.5 and 7). It is the only command that reads
the holdout. Nothing is tuned on it: the baselines keep the parameters tuned on the
training window, and PPO is the trained model as saved.

```bash
rl-inventory baselines tune --config configs/smoke.yaml       # once per config
rl-inventory train --config configs/smoke.yaml
rl-inventory evaluate --config configs/smoke.yaml \
    --model results/training/model --run-id smoke --stress    # --replications 10 by default
```

`--model` is a model folder (it prefers `best_model.zip` with `best_vecnormalize.pkl`,
else `model.zip` with `vecnormalize.pkl`) or a `.zip`. Without `--stress` only the base
case and the floor grid run, and Gate B reports `incomplete`.

## Why not "accuracy"

Accuracy, precision, recall and F1 score a classifier against known labels. This
policy has no labels: it picks a days-of-cover target each day, and no ground-truth
"right" target exists to compare against. Its decisions are judged by what they cost
and by how much demand they serve, in a simulation of the holdout year. The plan's
measures are:

- **total cost** (holding, lost sales, ordering), the objective of plan 2.5;
- **fill rate**, the share of de-censored demand that was sold. This is the
  customer-service measure of plan Section 7: the share of customers who found the
  product on the shelf. The worst store's fill rate and the floor breaches measure the
  fairness of plan 2.4.

The forecast inside the demand model does have accuracy measures. Those are checked at
Gate A (`docs/demand.md`), not here.

## Replications and common random numbers

Each scenario runs `R` replications (`evaluation.replications`, 10). Replication `r`
draws its demand, lead-time delays, injected shock and record noise from child streams
of `SeedSequence([seed, r])`, and every policy faces exactly those draws (demand is
fixed per pair-day, and unmet demand is lost). Differences between policies are
therefore paired. Each metric is reported as a mean with a two-sided t interval
(`evaluation.confidence`, 95%), and each policy as a paired difference against the
best baseline (the baseline with the lowest mean total cost). With one replication the
intervals are undefined and shown as missing.

## Policies

| Name | What it is |
| --- | --- |
| `base_stock`, `ss`, `capped_base_stock`, `newsvendor` | Tuned baselines (plan 3.4, `docs/design/decisions.md` ADR-024 to 029) |
| `ppo` | The trained model, deterministic, with its training `VecNormalize` statistics |
| `ppo_guarded` | `ppo` behind the shock detector, falling back to tuned base-stock |
| `hybrid` | The segment -> policy table of Gate B (plan 3.5) |

The Hybrid is chosen on the same holdout year it is scored on, so its numbers are
optimistic. They show what deploying the gate's table would have done; they are not an
independent test.

## Metrics

Each run is summarised by `rl_inventory.evaluation.metrics.run_metrics`:

| Metric | Definition |
| --- | --- |
| `total_cost`, `holding_cost`, `lost_sales_cost`, `ordering_cost` | Raw currency over the holdout and all pairs |
| `cumulative_reward` | Sum of the learning reward `-cost / (mu * price)`, mean per pair |
| `fill_rate` | Chain sales / demand |
| `store.<id>.fill_rate`, `worst_store_fill_rate` | Per store, and the lowest store |
| `floor_breaches`, `floor_shortfall_events` | Smoothing events that broke a floor; allocation days a store fell short (plan 2.4) |
| `orders_per_pair_week` | Order days per pair per week |
| `store.<id>.snap_gap`, `snap_gap_mean_abs` | SNAP-day minus non-SNAP-day fill rate, and its mean absolute value over stores |
| `segment.<cat>/<velocity>.*` | Cost parts, fill rate and order frequency per category x velocity |
| `action.*` | Histogram of `k`, entropy (bits), top action and its share, share at `k = 0` and `k = 21` |
| `days_of_cover_held` | Mean end-of-day stock in days of `mu` |
| `fallback_share`, `fallback_switches` | For `ppo_guarded` |

Cost saving is `100 * (best - policy) / best`, so a positive number means cheaper than
the best baseline.

Velocity segments come from the demand paths' `segment` column. Synthetic paths have
none, so items are split by their mean `mu` (`data.sample.velocity_thresholds`, else
terciles).

## Stress scenarios (plan 2.7)

Each scenario is the base case with one change, under the same seeds:

| Group | Values |
| --- | --- |
| holding rate | 0.15, 0.40 |
| gross margin | 0.14, 0.34 |
| goodwill `beta` | 0, 0.5, 1 |
| fixed order cost `K` | x0.5, x2 |
| late rate | 0.05, 0.20 |
| base lead time | 1, 4 days |
| warehouse fill | 0.85, 0.90, 0.95, 1.00 |
| smoothing cap | 0.15, 0.40, none |
| floor | 0.90, 0.925, 0.95 (always run; not part of Gate B) |
| injected shocks | on (one shock per replication), off |
| H4 | warehouse 0.85 + shocks |

A scenario identical to the base case (for example `warehouse=0.95` or `floor=0.9`)
reuses the base runs. The values live in `evaluation.stress` and the config's grids.
The observation has `env.transit_slots` (8) in-transit slots, which is enough for a
4-day lead time plus the longest late delay. The config refuses a stress lead time that
would not fit, so the observation size, and so the trained network, is the same in
every scenario.

The baselines are not retuned per scenario and PPO is not retrained. Each scenario
measures how the deployed policies cope with an assumption that turned out wrong.

## Shock detector and fallback (plan 4.4, 4.5)

`rl_inventory.evaluation.shock.ShockDetector` watches each store-item pair:

- demand outside the forecast's central 80% interval (`shock_detection.interval`) on
  `trigger_days` (N = 5) consecutive days switches the pair to the fallback and lifts
  the smoothing cap of its supplier (`cap_lifted`);
- missing or stale inputs (a NaN forecast or observation, or inputs older than
  `stale_after_days`) switch it at once, before that day's order;
- `recovery_days` (M = 7) consecutive normal days switch it back. The supplier's cap
  returns when none of its pairs is still in a shock fallback.

Every switch is logged at INFO and counted in `fallback_switches`. N and M are pilot
settings, not tuned on the holdout.

## Gate B (plan 3.5, 4.3)

For each segment, PPO passes only if its mean total cost is lower than the segment's
best baseline at a fill rate no lower (`fill_rate_tolerance`, 0), on the holdout base
case **and** in every stress scenario. Equal cost does not pass. The floor grid is
excluded because it is a trade-off the company chooses (plan 2.6), not a stress. The
result goes to `gate_b.json`:

- `pass`: PPO everywhere; the Hybrid uses PPO in that segment;
- `fail`: some scenario failed (listed in `failed_in`); the Hybrid uses the segment's
  best baseline from the base case;
- `incomplete`: stress was not run, so PPO cannot pass; the Hybrid uses the baseline.

Overall, the gate is `pass` (every segment), `mixed`, `fail` or `incomplete`. The gate
judges `ppo` itself; the guarded policy is judged by H4.

## Hypotheses (plan Section 7)

`hypotheses.json` holds each hypothesis with its measured numbers, the plan's disproof
condition, and `supported`, `not supported` or `not evaluated`. A missing number, a tie
or an overlapping interval where the check needs a measurable change is `not
supported`.

| | Supported only if |
| --- | --- |
| H1 | PPO's mean cost <= the best baseline's and its fill rate >= the baseline's |
| H2 | medium velocity has the largest positive saving, and the spread across classes exceeds `h2_uniform_tolerance_pp` (2 points) |
| H3 | from floor 0.90 to 0.95, PPO's worst-store fill rate and cost both rise, each with a paired interval above 0 |
| H4 | with warehouse 0.85 and shocks, `ppo_guarded`'s cost increase over its base case is no larger than the best baseline's, and its breaches are no more |
| H5 | PPO's mean absolute SNAP gap is below the best baseline's, with a paired interval below 0 |

H4 is `not evaluated` without `--stress`.

## Feature importance (plan Section 5)

`feature_importance.csv` ranks the observation features by permutation importance:
on up to `explain.n_states` (2,000) holdout states sampled from PPO's base-case runs,
one feature column is shuffled `n_repeats` times. The score is the mean absolute change
in the chosen `k`, in days of cover, with the share of states whose `k` changed. The
top 15 go into the summary and `feature_importance.png`.

This is the lightweight version. The plan's production method is SHAP (Lundberg & Lee,
2017), which attributes each single decision to its inputs. Permutation importance
only ranks features over the sample, and shuffling correlated features (such as the
two demand windows) can create states that never occur.

## Outputs

`results/eval/<run_id>/`:

| File | Content |
| --- | --- |
| `summary.md` | Every table below, the gate, the hypotheses, and strengths and weaknesses |
| `metrics.json` | The whole report: intervals per scenario and policy, paired differences, savings, diagnostics |
| `gate_b.json` | Gate B per segment, with every check |
| `hybrid_policy.csv` | Segment, chosen policy, verdict |
| `hypotheses.json` | H1 to H5 |
| `feature_importance.csv` | Every feature, sorted |
| `replications.csv` | One row per scenario, policy and replication |
| `figures/*.png` | See below |

The figures use the colour-blind-safe palette in `rl_inventory.figure_style`. Each
policy keeps its colour in every figure.

| Figure | Shows |
| --- | --- |
| `reward_over_time.png`, `cost_and_fill_over_time.png` | Training history of the model's run |
| `cost_by_policy.png` | Total cost with 95% intervals |
| `cost_components_by_policy.png` | Holding, lost sales and ordering, stacked |
| `fill_rate_by_store.png` | Fill rate per store and policy, with the floor |
| `floor_tradeoff.png` | Total cost against worst-store fill rate at 90 / 92.5 / 95% floors |
| `snap_gap.png` | SNAP minus non-SNAP fill rate per store |
| `segment_heatmap.png` | PPO's saving per category x velocity (diverging, 0 = grey) |
| `stress_results.png` | PPO's saving in every scenario, with paired intervals |
| `action_histogram.png` | Share of pair-days at each `k` for PPO, with its entropy |
| `feature_importance.png` | Top 15 features |

The strengths and weaknesses are rule-based, with thresholds in
`evaluation.diagnostics`: entropy under 1 bit or one action on more than 80% of
pair-days (stuck), more than 20% at `k = 21` or more than 14 days of cover held
(hoarding), the segments and scenarios where baselines win, and every hypothesis that
is not supported.

## Smoke run

The smoke model (`configs/smoke.yaml`, trained for about 15 s) was evaluated with
`--stress` and 10 replications on synthetic demand paths: 9 items x 10 stores from the
test generator, a 28-day holdout and calibrated K = 0.178. The run covered 27
scenarios and took about 55 s on a laptop CPU. It is a pipeline check, not a result
about M5.

| | PPO | Best baseline ((s,S)) | PPO - (s,S), paired |
| --- | --- | --- | --- |
| Total cost | 789.6 [777.2, 801.9] | 433.6 [414.3, 452.9] | +355.9 [335.7, 376.1] |
| Fill rate | 0.9989 | 0.9983 | +0.0006 [0.0001, 0.0012] |
| Days of cover held | 10.0 | 5.8 | |
| Orders / pair-week | 3.82 | 1.50 | +2.32 |

- PPO costs 82% more than (s,S). It holds about twice the stock and orders more often,
  which buys 0.06 points of fill rate. The action entropy is 3.8 bits, so PPO is not
  stuck on one action, but it over-stocks.
- Gate B **fails** in all 7 segments, so the Hybrid is (s,S) everywhere.
- PPO loses in every stress scenario except the two with injected shocks
  (`shocks=on` +7.6%, H4 +24.4%). Their intervals include 0, because a shock's size
  varies widely between replications.
- H1, H2, H3 and H5 are **not supported**. H3 fails because the floor never binds
  here: every store fills more than 99% of demand. H5 has the smaller gap (0.0028
  against 0.0031), but the paired interval includes 0. H4 is **supported**: with
  warehouse 0.85 and shocks, guarded PPO costs 3,567 against 5,346 for (s,S) (paired
  difference -1,779 [-3,482, -76]) with 0 floor breaches against 15.4.

A short smoke training run is not expected to beat a tuned (s,S). The full `ppo.yaml`
run on M5 is what the gate is for.
