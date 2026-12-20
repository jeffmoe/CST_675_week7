# Model card: shared PPO replenishment policy

| | |
| --- | --- |
| Model | One Proximal Policy Optimization (PPO) policy shared by every store-item pair |
| Version | 1.0.0; trained by SageMaker job `rl-inventory-ppo-20261219-224211` |
| Output | A daily days-of-cover target k in {0, ..., 21} per store-item pair; the order is `max(0, round(k * mu_hat - inventory position))` |
| Framework | Stable-Baselines3 PPO, MLP policy, observations normalised by `VecNormalize` |
| Status | **Not approved for deployment.** It failed Gate B in all 9 segments (below); the chain keeps the forecast newsvendor |
| Owner | The planning owner named in `docs/runbook.md` signs off each retrain |
| Design and results | [docs/design/plan.md](design/plan.md), [docs/report/report.md](report/report.md) |

## Intended use

- **Decision support in shadow mode.** The policy recommends a days-of-cover target for
  each store-item pair every day; planners place the orders (plan 4.5,
  [docs/runbook.md](runbook.md)).
- **Inside the fixed rules.** Its orders always pass through the allocation rule (a 90%
  fill-rate floor per store) and the supplier smoothing cap (±25% over 7 days). Neither
  rule is learned, so retraining cannot remove them.
- **Only in segments that pass Gate B.** The Hybrid policy uses PPO only in a category
  and velocity segment where it costs less than the best baseline at an equal or higher
  fill rate, on the holdout and in every stress scenario. In 1.0.0 that is no segment.
- **Research and teaching:** an end-to-end example of RL for replenishment on SageMaker,
  with its baselines, gates and failures stated.

## Out-of-scope uses

- **Placing orders without a person in the loop**, or outside the allocation and
  smoothing rules.
- **Perishable goods** (fresh food, blood products, medicines with expiry). The
  simulator has no spoilage or shelf life, so the policy has never paid for waste.
- **Other chains, categories or countries without retraining and new gates.** It was
  trained on 10 Walmart stores in California, Texas and Wisconsin, 2011 to 2016.
- **Ranking, scoring or delisting suppliers.** The supplier-reliability feature is an
  input only (plan 6.1).
- **Pricing or promotion decisions.** Price is an input; the policy does not set it.
- **Any customer-level use.** The model sees store-level sales only.

## Training data and de-censoring

- **Source:** the M5 Walmart data, 2011-01-29 to 2016-05-22: 46,881,677 store-item-day
  rows after dropping days before each item went on sale ([docs/data.md](data.md)).
- **Sample:** 20 items in each of the 9 category and velocity strata, so 180 items at 10
  stores, 1,800 store-item series. Every item was on sale for at least 1,095 days.
- **Split:** training window up to 2015-05-23; the holdout year 2015-05-24 to 2016-05-22
  is read only by `rl-inventory evaluate`. The last part of the training window is the
  validation slice that picks the best model.
- **De-censoring** ([docs/demand.md](demand.md)): sales understate demand on stockout
  days. 22.7% of series-days were flagged as likely stockouts (runs of zeros with a
  probability below 0.01), and imputation added 21.9% to recorded sales. Part of that is
  likely over-correction of intermittent sellers: 1,271 of 1,800 series have
  intermittent days.
- **Demand model:** LightGBM (Tweedie mean) with a negative binomial spread. Holdout MAE
  1.059 units against 1.347 for a seasonal naive forecast. The 80% interval covers 93.4%
  of outcomes, so it is too wide.
- **Gate A** (simulated against held-out demand): passed. Weekly error 3.9% (limit 15%),
  daily KS distance 0.009 (limit 0.1), FOODS SNAP-uplift error 0.8% (limit 5%).
- **Simulator:** 365-day world-episodes from random start dates. Each episode redraws the
  late-delivery rate, warehouse fill rate, demand noise, holding rate and margin, and 20%
  of episodes inject a demand shock ([docs/training.md](training.md)). Training ran
  20,152,320 timesteps in 2,560 parallel slots.

## Metrics

Holdout year, base case, 10 paired replications with common random numbers, 95% t
intervals ([docs/evaluation.md](evaluation.md)). Accuracy is not a metric: a
replenishment target has no ground-truth label. Cost and service replace it.

| Policy | Total cost | Fill rate | Worst store fill | Floor breaches | Orders per pair-week |
| --- | --- | --- | --- | --- | --- |
| Newsvendor (best baseline) | 16,293.7 [16,197.8, 16,389.5] | 0.9971 | 0.9961 | 4.0 | 3.57 |
| PPO | 19,762.6 [19,670.3, 19,854.9] | 0.9983 | 0.9965 | 7.6 | 1.97 |
| PPO + shock fallback | 19,790.1 | 0.9983 | 0.9967 | 6.8 | 1.97 |
| Base-stock | 37,386.0 | 0.9883 | 0.9735 | 4.6 | 3.77 |
| (s,S) | 34,759.1 | 0.9868 | 0.9756 | 9.1 | 1.26 |
| Capped base-stock | 41,997.7 | 0.9853 | 0.9711 | 9.4 | 3.84 |

- **Cost:** PPO costs 21.3% more than Newsvendor (paired difference 3,468.9 [3,295.6,
  3,642.2]). Holding is 81% of PPO's cost against 60% of Newsvendor's: PPO ends each day
  with 12.88 days of cover against 11.11.
- **Service:** PPO serves slightly more demand (fill +0.0012 [0.0010, 0.0014]).
- **Segments:** PPO costs 6.5% to 52.2% more than Newsvendor in every one of the 9
  segments.
- **Stress:** PPO is cheaper than the best baseline only with injected shocks: by 5.4%
  with shocks on and 6.4% with 85% warehouse supply plus shocks; with its fallback, by
  30.5% and 30.2%. It is worst with a 4-day lead time (−35.3%) and a 40% holding rate
  (−31.5%).
- **Gate B:** fail, 9 of 9 segments, each in 21 to 24 of 24 scenarios.
- **Hypotheses:** H4 (with its fallback, PPO loses no more than the best baseline under
  stress) is supported; H1, H2, H3 and H5 are not.
- **Endpoint:** 200 holdout records answered identically by the SageMaker endpoint and
  the local handler; latency 105 ms at the median and 583 ms at p95 per 50-record
  request.
- **Round 2 tuning:** no experiment beat the control at an equal fill rate (1 seed, 6M
  timesteps; [docs/experiments/round-2-diagnosis.md](experiments/round-2-diagnosis.md)).

## Fairness results

| Measure | PPO | Newsvendor | Reading |
| --- | --- | --- | --- |
| Worst store's fill rate | 0.9965 | 0.9961 | Far above the 90% floor; PPO's fill is at or above Newsvendor's at every store |
| Floor raised from 90% to 95% | cost +1.2, worst-store fill +0.00003 | | Neither moves measurably: the floor never binds in the simulation (H3 not supported) |
| Mean absolute SNAP gap (SNAP-day minus other-day fill) | 0.0008 | 0.0009 | No measurable difference (H5 not supported), and neither policy under-serves SNAP days |
| Floor breaches from smoothing | 7.6 a year | 4.0 | Smoothing events that cut into a floor; 0.0 for PPO with no cap |

The floor and SNAP monitoring guard against risks that did not occur in this
simulation; neither was tested under real scarcity. Store locations have not yet been
matched to the USDA food-access data the plan names.

## Limitations

- **No spoilage or shelf life.** Holding cost is a rate on stock value; nothing expires.
- **Assumed costs.** Holding rate, gross margin, goodwill loss and the fixed order cost
  are assumptions from `configs/base.yaml`, not Walmart figures. K was meant to make
  tuned (s,S) order about twice a week; the calibration stopped at the lowest K in its
  range (0.01), where (s,S) ordered 1.72 times a week. The stress grid shows how much the ranking
  depends on them: at a 40% holding rate PPO's gap widens to 31.5%.
- **Assumed lead times and supply.** Lead times and the warehouse fill rate are drawn
  from assumed distributions; M5 has no supplier or warehouse records.
- **Supplier = department.** M5 has no supplier field, so each department is treated as
  one supplier for the smoothing cap ([docs/data.md](data.md)).
- **Sim-to-real gap.** Every result comes from the simulator driven by the demand model.
  The policy has not run on real orders, and real demand, lead times and record errors
  will differ from the simulated ones.
- **Demand model.** The 80% interval is too wide (93.4% coverage), and de-censoring
  probably over-corrects intermittent items.
- **Learning stopped early.** The KL divergence and clip fraction fell to about zero as
  the learning rate decayed; validation cost stopped improving after about 12M
  timesteps. The policy over-stocks and jumps between distant targets for similar
  states.
- **Small sample.** 180 items at 10 stores; the full M5 data has 30,490 series.
- **Single seed** for the round 2 sweep.

## Ethical considerations

From plan Section 6, with what the 1.0.0 results show:

- **Censored-demand feedback loop.** A policy trained on sales would learn that
  stocked-out items sell little and order less. Mitigation: de-censor demand before
  training, put the SNAP flag in the state, and report SNAP and non-SNAP fill per store.
  Cost: more stock held ahead of SNAP days; de-censoring adds its own error.
- **Unequal service across stores.** A cost-minimising policy may serve high-margin
  stores first when stock is short. Mitigation: the fixed 90% floor per store, and Gate B
  judged on the worst-served store. The floor held with a wide margin; its price could
  not be measured because it never bound.
- **Pressure on small suppliers.** Volatile orders amplify up the supply chain.
  Mitigation: the ±25% smoothing cap; the supplier-reliability feature is never used to
  rank or delist. The cap cost PPO nothing measurable here (no cap: +159; ±15% cap: −43).
- **Slow-selling and niche items.** PPO's fill rate is lower than Newsvendor's in the
  three slow segments. Mitigation: the Hybrid keeps a baseline wherever PPO fails Gate B.
- **Accountability.** A named planning owner signs off each retrain; every order,
  override and fallback is logged ([docs/runbook.md](runbook.md)).
- **Privacy.** Store-level sales only; no loyalty-card or individual purchase data.
- **Proxy objectives.** The reward is a proxy for what the chain wants. The round 2
  stock penalty lowered validation cost and also lowered fill, which is why the floor and
  smoothing stay outside the reward.
