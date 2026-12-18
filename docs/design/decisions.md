# Design decisions

Short records of choices the plan (`docs/design/plan.md`) leaves open. Each entry states
the decision, why it is the simplest defensible option, and where it lives. Settings
named here are in `configs/base.yaml`.

## ADR-001: Order rounding rounds halves up

**Context.** Plan 2.3 writes `q = max(0, round(k * mu_hat - IP))` without a rounding
rule. numpy's default rounds halves to even, so 2.5 and 3.5 would round differently.

**Decision.** `round(x) = floor(x + 0.5)`.

**Why.** It is the rounding people do by hand, and it makes test traces easy to check.
`rl_inventory.env.engine.InventoryEngine.order_quantities`.

## ADR-002: Each pair's cost rates use its median training price

**Context.** Plan 2.6 indexes `c`, `h`, `m` and `g` by item only, but M5 prices change
weekly.

**Decision.** `p_i` is the pair's median `sell_price` over the training window, or its
median over all days if it has none there. The rates stay fixed within an episode.

**Why.** Unit cost does not drop when an item goes on promotion, so cost rates should
not follow the shelf price. The median ignores short promotions.
`rl_inventory.env.panel.panel_from_paths`.

## ADR-003: Episodes start with 7 days of cover and nothing in transit

**Context.** The plan does not give the starting inventory.

**Decision.** Starting on-hand = `round(initial_cover_days * mu)`, with
`env.initial_cover_days: 7`, and an empty pipeline.

**Why.** Starting at zero would put stockouts on the first days of every episode.
Seven days is a middling cover inside the action range 0 to 21. With 365-day episodes
and γ = 0.99, the starting stock has little effect on the episode as a whole.

## ADR-004: Record noise is independent per pair-day, and orders use the record

**Context.** Plan Section 5 asks for record noise "so the policy does not fully trust
on-hand counts". It gives no model for the noise.

**Decision.** When `env.record_noise.enabled` is true, each pair-day's record is wrong
with probability `probability`. The recorded value is `round(true * (1 + e))` with `e`
uniform on `±max_relative_error`, floored at 0. Both the observation and the order rule
use the recorded on-hand. Sales use the true on-hand. Noise is off by default.

**Why.** The order rule sits in the ordering system, which only knows the records. If
the order rule used the truth, the noise could not change any order. Independent daily
errors are the simplest model. Persistent errors (DeHoratius & Raman, 2008) would be the
next step.

## ADR-005: Lead times are drawn per shipped order

**Context.** Plan 2.7 says 10% of orders arrive 1 to 2 days late.

**Decision.** Each shipped order is late with probability `late_rate`, independently.
A late order's delay is uniform on `{late_delay_min_days, ..., late_delay_max_days}`.
It arrives at the start of day `t + L`. The pipeline has one slot per day of the
longest possible lead time (`EnvConfig.max_lead_time_days`, 5 in the base case), so the
observation has a fixed size under randomization.

**Why.** This is the direct reading of the plan. A uniform delay needs no extra
parameters.

## ADR-006: The fixed order cost is charged on orders placed; an uncalibrated K is 0

**Context.** Plan 2.6 charges `K * 1{q > 0}`. Once allocation can cut a request, the
plan does not say whether `q` means requested or shipped. `costs.fixed_order_cost` is
null until it is calibrated.

**Decision.** `K` is charged when the requested `q > 0`. While `K` is null, the
simulator uses 0.

**Why.** Placing an order costs the same whether or not the warehouse fills it. A null
`K` must not stop the simulator from running before calibration, and 0 is the neutral
value.

## ADR-007: Trailing demand features use the simulated demand

**Context.** Plan 2.2 puts the recent de-censored demand in the state. Inside an
episode, the simulator knows the demand it drew.

**Decision.** The 7- and 28-day mean and std come from the historical de-censored demand
before the episode, then from the simulated demand `D` of each day.

**Why.** In the simulator, `D` plays the part of de-censored demand. In deployment, the
same features come from sales after de-censoring.

## ADR-008: The learning reward is cost divided by mu times price

**Context.** Plan 2.6 sums raw cost over all pairs. One policy is shared across pairs
whose daily cost differs by orders of magnitude.

**Decision.** `SingleStoreItemEnv` returns `reward = -daily_cost / (mu * price)`, the
cost as a share of the pair's typical daily sales value. `info` keeps the raw
holding, lost-sales and ordering costs and their total.

**Why.** Without scaling, fast and expensive items would dominate the gradient. Dividing
by a constant per pair does not change which policy is best for that pair. Evaluation
and the validation gate use the raw costs.

## ADR-009: Domain randomization draws uniformly within the plan's test ranges

**Context.** Plan 4.2 lists what to redraw each episode. Plan 2.7 gives the test values
but no distributions.

**Decision.** Each episode draws the following uniformly from `env.randomization`:

- `late_rate` from 5% to 20%;
- the lead-time spread, `late_delay_max_days`, from 1 to 3;
- `warehouse_fill_rate` from 85% to 100%;
- a demand-noise multiplier on the negative binomial dispersion, 0.5 to 1.5;
- `holding_rate` from 15% to 40%;
- `gross_margin` from 14% to 34%.

`beta` is drawn from `costs.goodwill_beta_grid`. The base lead time stays fixed.

**Why.** Uniform draws over the plan's own sensitivity ranges are the least informative
choice. A base lead time of 1 or 4 days is a separate sensitivity run in plan 2.7, not
day-to-day variation.

## ADR-010: At most one shock per episode, on every pair

**Context.** Plan 4.2 injects "sudden jumps and drops in demand" in some episodes.

**Decision.** With probability `env.shocks.probability` (20%), an episode gets one
shock:

- a jump or a drop, equally likely;
- a multiplier drawn from `jump_multiplier` (1.5 to 3) or `drop_multiplier`
  (0.3 to 0.7);
- a length of 7 to 28 days at a random position.

The multiplier scales mean demand for every pair in the episode. The forecast `mu_hat`
does not see the shock.

**Why.** Shocks such as panic buying or disasters hit many items at once. The policy
has to notice a shock from realised demand, as it would in a store.

## ADR-011: All pairs in an episode share one start date

**Context.** Plan 4.2 starts episodes on random dates. The allocation rule in plan 2.4
couples the stores that share a warehouse on the same day.

**Decision.** One start date per episode, drawn uniformly from the days that leave
`max(env.observation.demand_windows)` days of history before it. Those history days
and the whole episode must lie inside the training window, and every pair must have a
forecast on each of them.

**Why.** A shared date keeps the warehouse coupling, and requiring full coverage keeps
the trailing features honest. Items introduced late in the window are then left out of
episodes that start before they were introduced.

## ADR-012: Supplier and warehouse features

**Context.** Plan 2.2 lists the supplier lead-time mean, spread and recent on-time
rate, and yesterday's warehouse fill ratio. M5 has no supplier data.

**Decision.**

- The lead-time mean and std are the moments of the episode's lead-time distribution,
  divided by the pipeline length.
- The on-time rate is the share of orders that arrived on time, for the pair's
  supplier, over the last `on_time_window_days` (28). Before any arrival it is
  `1 - late_rate`.
- The fill ratio is yesterday's shipped units divided by requested units, chain-wide.
  It is 1 on a day with no requests.

**Why.** Planners know the agreed lead times, so their moments are fair inputs. The
on-time rate is the only supplier statistic the simulator can observe.

## ADR-013: Episodes end by truncation

**Decision.** `SingleStoreItemEnv` returns `terminated=False` and `truncated=True` on the
last day.

**Why.** Day 365 is a time limit, not a terminal state. PPO bootstraps from the value of
the final state only when the episode is truncated.

## ADR-014: The observation follows the prompt's feature list and the M5 vocabularies

**Context.** Plan 2.2 lists "current price and change vs 4-week average".

**Decision.**

- The observation holds `price_change_vs_4wk` and `log(mu)`, but not the absolute
  price, which is not scale-free.
- The store, category and department one-hots use the fixed M5 lists
  (`rl_inventory.data.schema`), so the vector length does not depend on the sample.
- An unknown id is an error.

**Why.** A fixed layout lets the inference handler reuse `FeatureSpec` without
retraining.

## ADR-015: The demand-path export carries the observation's calendar inputs

**Decision.** `demand_paths.parquet` now also has `event_type_1`, `event_type_2` and
`price_change_vs_4wk`. Rerun `rl-inventory demand fit` to refresh older files.

**Why.** The simulator reads only the demand paths, so every per-day input must be in
them.
