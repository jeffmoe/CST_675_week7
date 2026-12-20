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
value. ADR-021 extends this to units shipped by smoothing.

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

## ADR-016: Allocation works in whole units, by largest remainder

**Context.** Plan 2.4 writes the floors and the proportional split with real numbers;
shipments are whole units.

**Decision.**

- The warehouse can ship `T = floor(C)` units of an item, with
  `C = warehouse_fill_rate * sum q` (a 1e-9 tolerance, so 0.95 * 20 is 19).
- Floors are whole units: `f = min(q, max(0, round(floor * D_hat - IP)))`, rounding
  halves up (ADR-001). `IP` uses the recorded on-hand, as the order does (ADR-004).
- The proportional quotas are computed with integers and rounded by the
  largest-remainder method. Equal remainders go to the pair listed first.
- When `T >= sum q`, every request ships in full and the spare stock is unused.

**Why.** Shipments for an item add up to exactly `T` and no store gets more than it
asked for. Integer quotas avoid float error, so a store whose floor fits always gets at
least its floor. `rl_inventory.env.allocation.allocate_groups`.

## ADR-017: A floor shortfall is an event, not an error

**Decision.** When `T < sum f` the floors are scaled down in proportion and a
`FloorShortfall(item_id, day, shortfall_units, ...)` is appended to the allocator's
log. The episode continues; the world's metrics count the events and units.

**Why.** Plan 2.4 says the shortfall is "logged for review". Stopping the simulation
would hide how often it happens. `rl_inventory.env.allocation.WarehouseAllocator`.

## ADR-018: Lead-time demand is the forecast over today and the next L days

**Context.** The floor uses `D_hat^(L+1)`, forecast demand over the lead time plus one
day.

**Decision.** `D_hat^(L+1)` is the sum of `mu_hat` over days `t .. t + L`, with `L` the
episode's base lead time (late deliveries are not added). Past the last simulated day
the last day's forecast is repeated. Shock multipliers are not included: the forecast
does not know about an injected shock.

**Why.** The base lead time is the one the store plans for; adding expected lateness
would raise every floor by a fraction of a day. `InventoryEngine.lead_time_demand`.

## ADR-019: How the smoothing band is enforced

**Context.** Plan 2.4 caps a supplier's rolling 7-day total at +/-25% of the 7 days
before. It says an excess is scaled down and a drop "is spread out over the following
week", but not how.

**Decision.**

- Supplier totals count units shipped after smoothing (what the supplier sees).
- `Q_7d` is today plus the 6 days before; `Q_prev` is the 7 days before those. Only
  today's units can change.
- Above the band, today's shipments for the supplier are scaled to
  `floor((1 + cap) * Q_prev - P6)` units (never below 0), split by largest remainder in
  proportion to the allocated units.
- Below the band, the gap `S = (1 - cap) * Q_prev - Q_7d` starts a plan: for the next
  `window_days` days (today included) the supplier must ship
  `ceil(remaining / days left)` extra units a day. The extra units go to its
  store-items in proportion to `mu_hat`, each capped so the pair's inventory position
  stays at or below `max_days_of_cover * mu_hat` (21 days). Units that do not fit are
  dropped and counted as `unplaced`; they do not carry over. No new plan starts while
  one is running. Extra units never push the day above the upper band.
- The band applies once `warmup_days` (14) days of history exist, and only when
  `Q_prev > 0`: a supplier with no orders in the previous week would otherwise be
  stopped for good.
- `env.smoothing.enabled: false` is the plan's "no cap" stress case. A supplier in
  `cap_lifted` is not capped; lifting the cap ends its running plan.

**Why.** A fixed plan per drop keeps the spreading from being counted twice as the
window rolls. Capping at 21 days of cover keeps smoothing inside the action space's
limit. Proportional to forecast demand sends the extra units where they will sell.
`rl_inventory.env.smoothing.SupplierSmoother`.

## ADR-020: Smoothing may ship more than a store requested; breaches are logged

**Decision.** The engine accepts a smoothed shipment up to
`max(allocated, cover limit)`. If smoothing ships a pair less than both its floor and
its allocation, a `FloorBreach` is logged. Neither rule undoes the other.

**Why.** Plan 2.4 applies smoothing after allocation, so the supplier cap wins over the
store floor. Logging the breach shows the cost of that order of rules.
`InventoryEngine._ship`.

## ADR-021: An order is charged when units are requested or shipped

**Context.** ADR-006 charged `K` on days with `q > 0`. Lower-band smoothing can ship
units to a pair that requested none.

**Decision.** `K` is charged on days with `q > 0` or `shipped > 0`. The
`warehouse_fill_ratio` feature is allocated / requested units, so it stays in [0, 1].

**Why.** A delivery costs the same whoever triggered it. `InventoryEngine.step`.

## ADR-022: The shared-policy VecEnv

**Decision.**

- `SharedPolicyVecEnv` has `n_worlds * n_items * n_stores` slots, ordered world, item,
  store. The panel must hold every item at every store once.
- Each world has its own random stream, spawned from `numpy.random.SeedSequence(seed)`
  (default `config.seed`). `seed()` takes effect at the next `reset()`.
- Every world draws its own start date, settings and shock at each reset, and builds a
  new allocator and smoother, so the smoothing warm-up restarts each episode.
  `cap_lifted` is kept across episodes.
- At the end of an episode, every slot of the world has `done=True`,
  `TimeLimit.truncated=True` and a `terminal_observation`. The terminal observation is
  the state after the last day, with the last day's calendar inputs
  (`InventoryEngine.final_observation`). `world_metrics` is on the world's first slot
  only, so consumers count each world once.
- `get_attr`, `set_attr` and `env_method` act on the world of each slot; a method runs
  once per world even when several of its slots are named. `env_is_wrapped` is always
  False: slots are not gymnasium environments.

**Why.** All slots of a world share the warehouse and the suppliers, so they must step
and end together. `rl_inventory.env.coupled_env`.

## ADR-023: The floor proxy is checked, not assumed

**Context.** Plan 2.7 uses 90% of forecast lead-time demand as a stand-in for a 90%
fill rate and asks for a comparison with the realized fill rate.

**Decision.** `rl_inventory.env.metrics.floor_proxy_report` lists each store's realized
fill rate beside the floor, worst store first. A unit test runs a fixed-seed year
(base settings, no shocks) with every pair ordering up to `L + 1` days of cover and logs
the report.

**Why.** On the synthetic test panel that policy realizes about 73% to 75% per store
against the 90% floor: covering mean lead-time demand ignores demand variance and late
deliveries. The floor limits what allocation takes away; it does not guarantee a fill
rate. The gap must be re-measured on M5 data before the proxy is used in reporting.

## ADR-024: One policy interface; units and days of cover share the fixed rules

**Decision.**

- A `Policy` returns requested units per slot from the observation and a
  `PolicyContext`: IP (recorded on-hand plus in transit), `mu_hat`, the forecast and
  dispersion over the next `L + 1` days, `mu`, and the cost rates `h`, `m + g` and `K`.
- `InventoryEngine.step_quantities(q)` takes units; `step(k)` turns days of cover into
  units with the same function `DaysOfCoverPolicy` uses
  (`policies.base.days_of_cover_quantities`). Both go through allocation and smoothing.
- Baselines may order more than 21 days of cover. The 21-day limit of plan 4.5 bounds
  the learned policy's action space; the baselines' grids stop at 21 days anyway.
- A policy with `uses_observation = False` gets no observation, so tuning skips
  building it.

**Why.** PPO and the baselines must face identical rules for the comparison of plan 3.4
to be fair. `rl_inventory.policies.base`.

## ADR-025: The newsvendor uses moment matching over the base lead time

**Context.** The forecast newsvendor orders up to a quantile of demand over `L + 1`
days. Daily demand is negative binomial; a sum of negative binomials with different
means has no closed form.

**Decision.**

- The sum is matched by one negative binomial with the same mean
  `M = sum m_t` and variance `V = sum (m_t + alpha_t m_t^2)`, so
  `alpha = (V - M) / M^2` (Poisson when `V <= M`). Monte Carlo was not used: it is slower
  per decision and adds sampling noise to every order.
- `L` is the base lead time, as for the allocation floor (ADR-018).
- The critical ratio `(m + g) / (m + g + h)` uses the daily holding cost, as the
  reward does, and is clipped at `baselines.newsvendor_max_ratio` (0.9999) so the
  quantile stays finite.
- The policy uses the demand model's dispersion; it does not know an episode's
  randomized demand noise.

**Why.** Moment matching is exact for one day (tested against `scipy.stats.nbinom`)
and within one unit of a 200,000-draw Monte Carlo on a three-day test case.
`rl_inventory.policies.baselines.nb_sum_quantile`.

## ADR-026: Tuning with common random numbers in candidate worlds

**Decision.**

- Each simulated year (`baselines.tuning.n_years`, `horizon_days` days) starts at a
  column drawn without replacement from the training window, in the base case (no
  randomization or shocks).
- Demand and lead-time delays are drawn once per year and shared by every candidate
  (common random numbers). Record noise is switched off during tuning, since it would
  draw from the engine's random stream.
- The panel is copied once per candidate. Each copy's item and supplier ids are tagged,
  so allocation and smoothing act within a copy, where every pair uses that candidate,
  and never across copies. Each pair keeps the candidate with the lowest total raw cost
  over the years; ties go to the earlier grid row.
- Copies run in one vectorised engine, split into joblib tasks of at most
  `chunk_slots` slots.

**Why.** Common random numbers make cost differences come from the policy alone.
Tuning each pair while its item's other stores use the same candidate keeps the
warehouse and supplier rules in the loop without a joint search over every store's
parameters, which would be too large. The interaction between different parameters at
different stores is ignored. `rl_inventory.policies.tuning`.

## ADR-027: How K is calibrated

**Decision.**

- The median-velocity item is the item whose mean `mu` across its stores is the lower
  median over items. Its order frequency is the mean, over its stores, of the days with
  units requested or shipped (ADR-021), per week, under (s,S) tuned at that K.
- K is bisected on a log scale (geometric midpoints) inside
  `baselines.calibration.k_bounds`, re-tuning (s,S) at each step with the same common
  random numbers. It stops within `tolerance_orders_per_week` of the target, or after
  `max_iterations` with the closest K found. If even the lowest K orders less often
  than the target, the lowest K is returned (and the highest K in the opposite case),
  with a warning.
- The result goes to `configs/calibrated.yaml` as `costs.fixed_order_cost`, with the
  config hash, item, achieved frequency, iterations and the stress values (0.5 K, 2 K
  from `costs.fixed_order_cost_stress_multipliers`) as comments. It can be passed with
  `--config`; `baselines tune` and `simulate` also read it when `costs.fixed_order_cost`
  is null, and refuse to run when neither is set.

**Why.** K is in currency per order and could be anywhere from cents to dollars, so a
log scale needs fewer steps. `rl_inventory.policies.calibrate_k`.

## ADR-028: Tuned parameters are cached by a hash of the config and the panel

**Decision.** `results/baselines/params.parquet` holds one row per policy and pair, with
`config_hash`: the first 16 hex digits of SHA-256 over the whole resolved config (K
included) and the panel's ids, dates, forecasts, `mu` and prices. `baselines tune`
computes only policies missing for that hash (or all with `force=True`); rows of other
hashes are kept. `baselines simulate` reads the cache and never tunes.

**Why.** Any change to a setting or to the demand model invalidates the tuning, and a
rerun with the same inputs is free. Hashing the whole config may retune after a change
that does not matter (a new `rl` setting, say); that is the safe direction.

## ADR-029: Baseline simulation periods

**Decision.** `baselines simulate --period train` runs one base-case episode of
`env.episode_length` days from a start drawn in the training window with `config.seed`;
`--period holdout` starts on `data.split.holdout_start` and runs for
`env.episode_length` days or to the end of the holdout. Both sample demand from the
model, with allocation and smoothing on. The metrics are those of
`rl_inventory.env.metrics.world_metrics`.

**Why.** It is the smallest run that reports what the validation gate (plan 4.3) will
compare; the evaluation module will add paired runs and stress scenarios.

## ADR-030: Training settings live in an optional `training` section

**Decision.** `Config.training` is `None` in `configs/base.yaml`; `configs/ppo.yaml` and
`configs/smoke.yaml` each carry a full `training:` section, and `rl-inventory train`
refuses to run without one. The discount factor stays in `rl.gamma` and is shared by
PPO and DQN.

**Why.** Only one `--config` override file is supported, so the smoke run cannot layer
on top of `ppo.yaml`; a complete section per file keeps each run readable on its own.
Gamma is part of the objective (plan 2.6), not of the algorithm.

## ADR-031: Validation slice and best-model rule

**Decision.** Training ends `evaluation.validation_days` before `data.split.train_end`;
those days are the validation slice, run as one world of every item in the base case
(no randomization, no shocks, fixed start). `mu` and prices come from the shortened
window. A validation result becomes `best_model.zip` when its mean raw cost is lower
than the best so far and its fill rate is at least the best fill rate minus
`evaluation.fill_rate_tolerance` (0); the first result is always kept.

**Why.** The holdout year is reserved for the plan 4.3 gate, so model selection must
not see it, and a policy that buys a lower cost with a lower fill rate should not be
picked by the selection step any more than by the gate.

## ADR-032: Items per world

**Decision.** `training.world.items_per_world` items are drawn without replacement,
with the world's generator, at each world-episode start and run at every store.

**Why.** All 3,049 M5 items x 10 stores would not fit one VecEnv; a fixed draw size
keeps the slot count constant (Stable-Baselines3 needs that) while training sees every
item over time. A world keeps all stores, so the warehouse and supplier coupling of
plan 2.4 holds within it.

## ADR-033: Checkpoints are complete only with their marker

**Decision.** A checkpoint is the model, the `VecNormalize` statistics, the DQN replay
buffer and a copy of the output CSVs, with a `COMPLETE` file written last via
`os.replace`. Resume takes the newest complete one, restores the CSVs from it (dropping
rows logged after it) and continues the timestep count. Pruning deletes the marker
first.

**Why.** A managed spot interruption can stop the job mid-save. Renaming a staging
folder was the first design, but on Windows a fresh folder can be locked by a scanner
and the rename fails; replacing one small file is reliable on both platforms.

## ADR-034: Learning-sanity test measures the share of the gap closed

**Decision.** The slow test trains on constant, deterministic demand (lead time 2, no
warehouse cap, no smoothing, K = 0) and requires PPO to close at least 70% of the cost
gap between a uniformly random k and the tuned base-stock (the cheapest constant k,
which equals base-stock when the forecast equals mu). It deviates from the smoke
settings with 100-day episodes, `ent_coef` 0.001, 10 epochs and 230,400 timesteps.

**Why.** With deterministic demand the optimum holds almost nothing, so any cost ratio
to it is meaningless (k = 4 already costs 5x k = 3). The smoke settings with 28-day
episodes drift to k = 21: once the inventory position is above the target a lower k
orders nothing, so over-stocking is sticky and only shows up as small delayed holding,
while the entropy bonus keeps drawing high k. Measured: PPO 20.3, random 88.0,
base-stock 1.4 (78% of the gap); PPO settles at k = 6. See `docs/training.md`.

## ADR-035: A fixed number of in-transit slots

**Decision.** The observation has `env.transit_slots` (8) in-transit slots, a config
value, instead of `base_lead_days + late_delay_max_days`. The config rejects any lead
time, base or stress, that would not fit.

**Why.** The plan 2.7 stress test runs a 4-day base lead time, and with 3 days late
that needs 7 slots. A size that follows the lead time would change the observation and
make the trained network unusable in that scenario. Unused slots stay 0.

## ADR-036: Common random numbers in the evaluation

**Decision.** Replication `r` of every scenario draws its shock, demand, delays and
record noise from four child streams of `SeedSequence([seed, r])`. Demand and delays
are fixed in the engine inputs, so every policy meets the same draws, and a scenario
without a shock gets the same demand stream as one with a shock.

**Why.** Paired comparisons need far fewer replications than independent ones for the
same precision: the differences cancel the shared noise. Spawning one stream per source
keeps the draws aligned when a scenario adds or drops a source of randomness.

## ADR-037: Nothing is tuned or retrained per stress scenario

**Decision.** Every scenario uses the baselines tuned on the training window under the
base case and the trained PPO model as is. A scenario identical to the base case reuses
its runs. The tuning cache hash leaves out the `training` and `evaluation` sections.

**Why.** Plan 2.7 asks how the deployed policies behave when an assumption is wrong,
not what the best policy for that assumption would be. Retuning on the holdout would
also break the rule that the holdout is touched only by the evaluation. Settings that
do not change the simulator should not invalidate tuned parameters.

## ADR-038: Gate B scope and the Hybrid

**Decision.** The gate judges raw `ppo` on the base case and every stress scenario.
The floor grid is reported but excluded. The guarded PPO is judged by H4. Without
`--stress` no segment can pass (`incomplete`). The Hybrid uses PPO only in segments
that pass, otherwise the segment's best baseline in the base case. It is scored on the
same holdout, and the summary says its numbers are optimistic.

**Why.** Plan 4.3 requires "every stress scenario". The floor is a trade-off the
company sets (plan 2.6), not a condition that went wrong. Judging the network without
its fallback keeps the gate about what PPO learned.

## ADR-039: How the hypotheses are operationalised

**Decision.** H1 compares means. H2 needs medium velocity to have the largest positive
saving, with a spread above `h2_uniform_tolerance_pp`. H3 needs paired intervals
(floor 0.95 minus 0.90) above 0 for both worst-store fill rate and cost. H4 compares
the cost increase from base to warehouse 0.85 + shocks, and the breaches. H5 needs a
smaller mean absolute SNAP gap than the best baseline, with a paired interval below 0.
Missing values, ties and overlapping intervals are `not supported`.

**Why.** The plan states the hypotheses in words. Fixing the tests in code before
looking at the results, and erring towards `not supported`, prevents a failure from
being rounded into a pass.

## ADR-040: Shock detector settings and velocity segments

**Decision.** N = 5 days outside the 80% interval triggers the fallback; M = 7 normal
days switch it back; inputs more than 1 day old count as stale. When the demand paths
have no `segment` column (synthetic data), items are split by their mean `mu` with the
sample's velocity thresholds, else terciles.

**Why.** With an 80% interval a normal pair falls outside on 20% of days, so 5 in a row
happens by chance about once in 3,000 pair-days; 7 days covers a typical weekly cycle
before trusting the policy again. Both are pilot settings in config. They are not tuned
on the holdout.

## ADR-041: SageMaker training uses the PyTorch estimator, not RLEstimator

**Finding (checked 2026-12-19, SDK 2.257.9).**
- **RLEstimator is frozen.** `sagemaker.rl.RLEstimator` still ships in the pinned SDK,
  but its newest toolkit images are Ray 1.6.0 (PyTorch 1.8.1 or TensorFlow 2.5) and
  Coach 1.0.0 (TensorFlow 1.12). `RAY_LATEST_VERSION` is `"1.6.0"` in
  `sagemaker/rl/estimator.py`.
- **The RL container repository takes no changes.** Its README says: "As of April
  2024, SageMaker RL containers no longer accepts new pull requests"
  (<https://github.com/aws/sagemaker-rl-container>).
- **The RL guide gives no maintenance status.** It still lists Coach and Ray RLlib, but
  no versions
  (<https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html>).
- **The SDK's newest PyTorch image is out of support.** The SDK's
  `image_uri_config/pytorch.json` stops at PyTorch 2.8.0, whose patch support ended on
  2026-08-06. AWS now publishes Amazon Linux 2023 PyTorch images in the `pytorch`
  repository, 2.11 to 2.15, with Python 3.12. The `*-sagemaker` variants bundle the
  `sagemaker-pytorch-training` toolkit for script-mode training jobs. 2.15 is supported
  until 2027-12-07. AWS recommends moving off the Ubuntu 2.8 to 2.10 images because they
  cannot be fully patched:
  - <https://aws.github.io/deep-learning-containers/reference/available_images/>
  - <https://aws.github.io/deep-learning-containers/reference/support_policy/>
  - <https://aws.github.io/deep-learning-containers/pytorch/deployment/sagemaker/>

**Decision.**
- **Estimator.** Train with `sagemaker.pytorch.PyTorch` in script mode on the
  AWS-managed image `763104351884.dkr.ecr.<region>.amazonaws.com/pytorch:2.15.0-cpu-amzn2023-sagemaker`.
  `image_uri` is passed in full, and `framework_version` "2.15.0" and `py_version`
  "py312" are set to match. Every value lives in the `sagemaker:` section of
  `configs/base.yaml`.
- **Dependencies.** Stable-Baselines3 and the other runtime packages are installed from
  a `requirements.txt` in the code bundle. It is pinned from `requirements/runtime.txt`
  and leaves torch out, because the image has it.
- **No custom container.**
- **CPU instance.** The default is `ml.c5.xlarge`: the policy is a small MLP, and the
  simulator is numpy.

**Why.**
- RLEstimator's images would pin the project to Python 3.6 or 3.7 and to libraries
  from 2021. They also cannot run Stable-Baselines3 2.x or gymnasium 1.x, which this
  code needs.
- The framework image is maintained and patched, and script mode needs no Dockerfile.
- The brief's `estimator.fit({"training": s3_uri})` and `estimator.deploy(...)` calls
  stay exactly as written.
- To move to a newer image, change `sagemaker.image_tag` and `framework_version`. Then
  run the smoke job.

## ADR-042: Serving image, request shape and fallback inputs for the endpoint

**Finding (checked 2026-12-19, SDK 2.257.9).**
- **No supported CPU inference image.** The Deep Learning Containers docs list PyTorch
  Inference 2.6 as the last CPU inference image, out of support since 2026-06-30. The
  Amazon Linux 2023 `pytorch:2.11` to `2.15` `-sagemaker` images are for training only.
  The docs say "this image is not configured for serving" and point inference workloads
  to the vLLM and Ray images
  (<https://aws.github.io/deep-learning-containers/reference/available_images/>).
- **The SDK knows the image.** The SDK's registry resolves `framework_version="2.6.0"`,
  `py_version="py312"` to `pytorch-inference:2.6.0-cpu-py312`, which includes the
  `sagemaker-pytorch-inference` toolkit.

**Decision.**
- **Image.** Serve with `PyTorchModel(entry_point="inference.py", framework_version="2.6.0",
  py_version="py312")` on `ml.m5.large`. The settings live in `sagemaker.endpoint`.
  Stable-Baselines3 and the rest come from the bundle's `requirements.txt` (numpy
  pinned as well), as in training.
- **Request shape.** Requests carry the raw `recent_demand` window, not the 7- and
  28-day statistics. The endpoint computes them with the simulator's
  `ObservationBuilder`, so the statistics have one definition.
- **Model file.** `model_fn` serves `best_model.zip` with `best_vecnormalize.pkl` when
  the run has them, and `model.zip` with `vecnormalize.pkl` otherwise. This is the same
  choice `rl-inventory evaluate` makes, so the endpoint serves the model that passed
  Gate B.
- **Fallback inputs.** The fallback's tuned base-stock target comes in the record as
  `base_stock_days`. The endpoint holds no baseline table, and the ordering service
  that owns the table already knows it. A record that needs the fallback without one
  is a 400, because there is no safe default.
- **Smoothing** runs in the ordering service, not the endpoint (`docs/aws.md`).

**Why.**
- **A custom container is out of scope.** It would need a Dockerfile, ECR and its own
  patching. The brief asks only for a deployed endpoint.
- **Unpatched is acceptable here.** The image is unpatched, but `deploy-eval` keeps the
  endpoint up for minutes and deletes it, and the endpoint takes only JSON numbers from
  the caller's own account.
- **Upgrading.** For production serving, build a custom image from the 2.15 training
  image with the inference toolkit, or use serverless inference with that image. Then
  change `sagemaker.endpoint.framework_version` and pass an `image_uri`.

## ADR-043: The SageMaker notebook: package calls, DRY_RUN and two read permissions

**Context.** The brief asks for the work to be shown in a SageMaker notebook. A notebook
full of logic is hard to test, and a cell that reaches AWS by accident costs money.

**Decision.**
- **Logic lives in the package.** `notebooks/rl_inventory_sagemaker.ipynb` calls
  `rl_inventory.notebook` (`runtime`, `walkthrough`, `export`), which the unit tests
  cover. The notebook keeps the brief's snippets as written:
  - `rl_hyperparameters`;
  - `rl_estimator.fit({"training": ...})`;
  - the "Reward Over Time" plot;
  - `predictor = deploy(...)` on one `ml.m5.large`.
- **`DRY_RUN`.** When set, the variable decides. When unset, it is off on a SageMaker
  notebook instance (detected by `/opt/ml/metadata/resource-metadata.json`) and on
  everywhere else. In a dry run:
  - a local estimator trains in the kernel;
  - the evaluation runs on the local model;
  - the handlers are called directly, behind a stand-in SageMaker client, so
    `endpoint_session`'s real teardown code runs too.

  CI executes the notebook with nbmake and `DRY_RUN=1` on synthetic paths. The
  generator moved from the test fixtures to `rl_inventory.data.synthetic`.
- **Training metrics come from the logs.** The notebook parses the job's CloudWatch log
  streams with the regexes of its `metric_definitions`. The execution role may already
  read `/aws/sagemaker/*` logs; the CloudWatch metrics API would need
  `cloudwatch:GetMetricStatistics` on `*`.
- **Two read permissions for the execution role.**
  - `cloudformation:DescribeStacks` on this stack only, so the notebook can read the
    bucket and role from the stack outputs. The instance has no `.env.aws`.
  - `sagemaker:ListEndpoints` on `*`, the only resource it accepts, for the clean-up
    check.

  Without them, the notebook falls back: it derives the names from the stack's naming
  rule, and asks for `scripts/aws_status.sh` instead of the endpoint check.
- **Not `rl_estimator.deploy`.** The training image is not built for serving (ADR-042).
  The notebook deploys a `PyTorchModel` with the same arguments as the brief.

**Consequences.**
- A stack created before this change needs `scripts/provision.sh` again to gain the two
  permissions.
- Dry-run results are on synthetic data and are not evidence about M5.
- The exported HTML is the submission artifact. It is written to `results/notebook/`,
  which git ignores, and it is refused for a dry run.

## ADR-044: Reward refinements shape the learning signal only

**Context.** Tuning round 2 needs two levers on the reward: one for a policy that is too
conservative (stockouts, floor breaches), standing in for the brief's "larger penalty
for losses", and one for a policy that is too risky (excess stock, holding cost
dominant). Earlier results must stay reproducible, and runs with and without the levers
must remain comparable.

**Decision.**
- **Two config terms, off by default.** The new `reward` section holds
  `floor_breach_penalty`, `excess_cover_penalty` and `excess_cover_days` (14, the
  evaluation's hoarding threshold). Both penalties are 0 in `configs/base.yaml`, which
  leaves the reward of ADR-008 bit for bit.
- **Per pair and per day, priced in the pair's own currency.**
  `rl_inventory.env.shaping.shaping_cost` adds to each pair's daily cost:
  - `floor_breach_penalty * price * max(0, floor * demand - sales)`: the units that
    day's sales fell short of the store floor (`env.floor`) times the pair's demand;
  - `excess_cover_penalty * price * max(0, on_hand_end - excess_cover_days * mu)`: the
    end-of-day units above the cover threshold.

  The sum is then divided by `mu * price` like the cost, so both terms are on the same
  scale for every pair.
- **Pair level, not store level.** The floor is a store-level rule, but a per-pair term
  gives each slot of the shared policy its own credit. A store-level penalty would be
  shared out to every pair of the store, including pairs that sold everything.
- **Learning signal only.** Both `SingleStoreItemEnv` and `SharedPolicyVecEnv` add the
  terms to the returned reward. The engine's trace, the episode metrics, the validation
  callback, `best_model.zip` selection and `rl-inventory evaluate` all keep the raw plan
  2.6 cost.

**Consequences.**
- A shaped run's `reward_history.csv` `reward` column and its CloudWatch `train:reward`
  include the penalties. Compare runs on `total_cost` or the validation cost, never on
  reward.
- The penalty weights are tuning choices, not modelling assumptions. They are set per
  experiment in `configs/experiments/`, and the base case stays at 0.

## ADR-045: Sweeps, and picking the winner on the training window only

**Context.** Round 2 of tuning runs a handful of configurations with several seeds each
on SageMaker spot instances. The winner must be picked without looking at the holdout
year, which is reserved for the final check (plan 4.3).

**Decision.**
- **One YAML file per experiment.** Files in `configs/experiments/<sweep>/` hold a name,
  a written justification, the base config, the seeds and dotted overrides.
  - Every experiment of a sweep shares the base config and seeds, so runs are paired by
    seed.
  - Overrides may not touch what the comparison holds fixed: the seed, the data,
    `training.total_timesteps`, the validation slice, the holdout evaluation, the
    SageMaker settings.
  - A sweep holds at most `experiments.max_runs` (6) files.
- **`rl-inventory aws sweep`.**
  - Starts one spot job per experiment and seed through the same `prepared_job` path as
    `aws train`.
  - Names each job `<project>-<sweep>-<experiment>-s<n>-<UTC time>`, which keeps the
    prefix the IAM policies allow and fits SageMaker's 63 characters. Experiment names
    are at most 18 characters, sweep names 12, and seeds 9.
  - Tags each job with `project`, `sweep`, `experiment` and `seed`.
  - Before each launch, counts the sweep's jobs still in progress and waits while
    `max_parallel` (6, under the account's spot quota) are running.
  - Records every started job in `results/experiments/<sweep>/sweep.json`.
- **`rl-inventory experiments compare`.**
  - Reads only each job's training outputs (`best_state.json`, `evaluations.csv`,
    `reward_history.csv`), and judges each run by its best validation model, the one
    `evaluate` would load.
  - An experiment wins when its seed-mean validation cost is below the reference job's,
    at a seed-mean fill rate no lower than the reference's minus
    `training.evaluation.fill_rate_tolerance` (0), with every seed finished. Among
    several, the cheapest wins. Otherwise the reference stays.
- **The holdout comes last.** Only `--before-eval` and `--after-eval`, given explicitly
  after the winner is known, read `metrics.json` and `gate_b.json`, to add the
  before-vs-after table. A unit test spies on every file `compare` opens and checks that
  nothing under `results/eval/` is read without them.

**Consequences.**
- The reference is one seed and the experiments are three, so the comparison sets a
  three-seed mean against a single draw. `comparison.md` lists every run, so the spread
  is visible.
- Shaped runs are compared on raw validation cost, as ADR-044 requires.

## ADR-046: The report is generated from the result files and checked for citations

**Context.** The brief asks for an implementation report whose numbers come from the
training, evaluation, endpoint and sweep runs. Numbers typed by hand go stale when a run
is repeated, and the report must cite only the sources in the brief's reference list.

**Decision.**
- **Template plus build.** `docs/report/report.md.j2` (Jinja2) holds the text.
  `rl-inventory report build --config configs/report.yaml` loads the metrics JSON and
  CSV files named by the `report` config section, renders `docs/report/report.md` and
  copies the figures it places to `docs/report/figures/`.
- **Fail rather than guess.** The environment uses `StrictUndefined`. Number filters
  refuse null, NaN and infinite values. A missing input names the command that writes
  it. A placed figure without a PNG, or a figure or table that is placed but never
  mentioned (or the reverse), stops the build. Nothing is written on failure.
- **Numbering by first mention.** `fig()` and `tab()` number figures and tables in the
  order the text first refers to them; `figure()` and `table()` place them with an APA
  caption. Conditional text (for example a Gate B verdict) follows the results, so a
  failed result is stated as plainly as a passed one.
- **Word export.** `--docx` uses pandoc with a reference document patched to APA 7
  styles, or python-docx when pandoc is missing.
- **Citation check.** `scripts/check_citations.py` (standard library only) checks that
  every in-text citation has an entry and every entry is cited, the "et al." and
  two-author rules, alphabetical order, no `TODO-CITE`, and, with `--sources`, that
  every entry is in the brief's list. With `--docx` it checks the hanging indents.
  `make lint` and the CI lint job run it on `docs/report/report.md`.
- **The report and its figures are committed;** `results/` is not.

**Consequences.**
- After a new run, the report is rebuilt, not edited. A change of result shape fails
  the build until the template follows it.
- The brief is not in the repository, so CI cannot check against the allowed source
  list; `make citations` does it locally.
- The template names the round 2 experiments and stress scenarios it discusses, so a
  different sweep or stress grid needs template changes.
