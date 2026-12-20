# Implementing a Shared PPO Replenishment Policy for a Multi-Store Retailer

## Introduction

A multi-store retailer loses money in two opposite ways: an empty shelf loses the sale, and
surplus stock ties up cash and space. This project built the reinforcement learning (RL)
system planned in `docs/design/plan.md`. One shared Proximal Policy Optimization (PPO) policy
picks a daily days-of-cover target for every store-item pair. Unmet demand is a lost sale.
A fixed allocation rule gives each store a 90% fill-rate floor,
and a supplier smoothing cap limits order swings to ±25%
over 7 days. The running example is the M5 Walmart data:
180 items at 10 stores, which gives
1,800 store-item series. The policy was trained on AWS SageMaker,
served from a SageMaker endpoint, and compared with four classical reorder policies on a
held-out year (2015-05-24 to 2016-05-22).
It did not beat the best of them: PPO cost 21.3% more than the
Newsvendor baseline,
and the plan's deployment gate (Gate B) failed in 9 of 9
segments. This report sets out how the system was built and trained, what the evaluation
found, what a second tuning round changed, and how the design would carry over to other
settings.

## 1 Model Development

### 1.1 SageMaker Setup

The brief suggests SageMaker's built-in RL support. The SageMaker RL guide lists the Coach
and Ray RLlib toolkits ("Use Reinforcement Learning with Amazon SageMaker," n.d.-b), but the
newest RL container images pin Ray 1.6.0 with PyTorch 1.8.1, and their repository has taken
no changes since April 2024 (ADR-041 in `docs/design/decisions.md`). Those images cannot run
Stable-Baselines3 2.x or gymnasium 1.x. Training therefore uses the SageMaker PyTorch
estimator in script mode on the AWS-managed image
`pytorch:2.15.0-cpu-amzn2023-sagemaker`, with Stable-Baselines3
installed from a pinned `requirements.txt`. The brief's `rl_estimator.fit({"training": ...})`
and `deploy(initial_instance_count=1, instance_type="ml.m5.large")` calls are used as written.

The AWS footprint is one S3 bucket and one execution role (a budget alarm is optional and
was not set up for these runs), created by
`scripts/provision.sh` and removed by `scripts/deprovision.sh` (`docs/aws.md`). The SageMaker
notebook `notebooks/rl_inventory_sagemaker.ipynb` runs every step from a notebook instance
and can run without AWS (`DRY_RUN=1`).

### 1.2 Environment

Deep RL uses a neural network to map what the agent observes to an action, which lets one
model handle a large state space (Varughese, 2026). The environment is the plan's Markov
decision process. Each simulated day has five steps: orders arrive, the policy picks an
order for each pair, the allocation rule splits scarce warehouse stock, demand happens, and
costs are charged.

**State.** Each pair's observation holds on-hand stock, 8 in-transit
slots, the mean and spread of de-censored demand over the last
7 and 28 days, calendar and event features,
the SNAP flag of the store's state, the price change against its 4-week average, store,
category and department identifiers, supplier lead-time statistics and yesterday's
warehouse fill ratio. Quantities are divided by μ, the pair's mean de-censored daily demand,
so slow and fast sellers share one network.

**Action.** The policy picks a days-of-cover target k from {0, 1, ..., 21},
22 choices that are the same for every item. The order is

$$
q_{s,i,t} = \max\left(0,\ \operatorname{round}\left(k \cdot \hat{\mu}_{s,i,t} - IP_{s,i,t}\right)\right)
$$

where IP is stock on hand plus stock in transit.

**Reward.** The daily reward is the negative of holding, lost-sales and ordering costs:

$$
r_t = -\sum_{s,i}\left[h_i\, I_{s,i,t+1} + (m_i + g_i)\, U_{s,i,t} + K \cdot \mathbf{1}\{q_{s,i,t} > 0\}\right]
$$

with holding rate h = 25% of unit cost per year (Azzi et al., 2014), margin
m = 24% of price (Walmart Inc., 2026), goodwill g = β·m with β =
0.5, and a fixed cost K per order. For learning, each pair's cost is
divided by μ times its price, so a fast seller does not dominate the gradient (ADR-008).
Evaluation always uses the raw cost.

### 1.3 Algorithm

PPO limits how far each update moves the policy with a clipped objective (Schulman et al.,
2017). It works with the discrete 22-way action and gathers experience from many simulated
pairs at once. DQN (Mnih et al., 2015) is implemented as the backup (`training.algo=dqn`) and
was not needed. One actor-critic network serves every pair: a slot is one store-item pair,
and 8 simulated copies of the chain ("worlds") of
32 items at 10 stores give
2,560 slots per step. The allocation floor and the
smoothing cap are fixed rules outside the network, so training cannot trade them away.
Lost sales with a lead time has no tractable optimal policy, and the base-stock rule is
known to do badly there (Zipkin, 2008). Deep RL has matched strong heuristics on this
problem (Gijsbrechts et al., 2022), which is the reason to try it at all.

### 1.4 Hyperparameters

Table 1 maps the brief's example values to the ones used.

**Table 1**

*The brief's example hyperparameters and the values used*

| Brief | Used | Why |
| --- | --- | --- |
| `learning_rate: 0.01` | 0.0003, linear decay | 0.01 is unstable for PPO with Adam: the clip limits how far the policy moves, not the size of each gradient step |
| `gamma: 0.95` | 0.99 | An order keeps costing holding for weeks; 0.99 gives an effective horizon of about 100 days |
| `epsilon: 1.0` | No PPO setting; entropy bonus 0.01 | PPO explores by sampling its stochastic policy; epsilon-greedy belongs to DQN, where it starts at 1.0 |
| Training steps | 20,000,000 store-item-days | Long enough for about 122 PPO updates |

The other settings: 64 steps per slot per rollout, minibatch
4,096, 10 epochs, clip range 0.2,
GAE λ 0.95, `target_kl` 0.02, and separate
256x256 actor and critic networks.

## 2 Training

### 2.1 Data and De-censoring

The M5 data was prepared into 46,881,677 store-item-day rows, with days
before an item went on sale dropped. A stratified sample of
20 items in each of the 9 category and
velocity strata was drawn from items on sale for at least 1,095
days. Sales understate demand on stockout days (Conrad, 1976; Nahmias, 1994). De-censoring
flagged 22.7% of series-days as likely
stockouts (runs of zeros with a probability below 0.01) and
added 21.9% to recorded sales.
That share is large, and part of it is likely over-correction of intermittent sellers:
1,271 of 1,800
series have intermittent days.

A LightGBM model gives the probabilistic demand forecast; tree models did well in the M5
competition (Makridakis et al., 2022). On the holdout year its mean absolute error is
1.059 units against 1.347
for a seasonal naive forecast. Its 80% interval
covers 93.4% of outcomes, so the interval is
too wide. Gate A, the check that simulated demand reproduces the held-out year, passed: weekly
error 3.9% (limit
15%), daily distribution distance
0.009 (limit 0.1)
and SNAP uplift error 0.8% (limit
5%).

### 2.2 Simulator and Domain Randomization

Each world-episode runs 365 days from a random start date. It redraws
the late-delivery rate, warehouse fill rate, demand noise, holding rate and margin within the
plan's test ranges. In 20% of episodes it injects a demand
jump of 1.5 to 3.0 times or a drop to
0.3 to 0.7 times for 7 to 28
days. Training across randomized conditions is a standard way to make a policy hold up when
reality differs from the simulator (Tobin et al., 2017). The store lead time is
2 days with 10% of
orders late, and the warehouse fills 95% of requests;
both stand in for Walmart's supplier on-time and in-full targets (SupplyChainBrain, 2024).
The fixed order cost K was calibrated so that a tuned (s,S) policy orders about
2.0 times a week. The calibration did not converge: even at the lowest K
in the search range, 0.01, tuned (s,S) ordered
1.72 times a week, so K stayed at that bound. Record noise, which the plan adds because store inventory records are often
wrong (DeHoratius & Raman, 2008), was off in this run.

### 2.3 SageMaker Job

The training job `rl-inventory-ppo-20261219-224211` ran on one `ml.c5.xlarge` with managed spot
on. It trained 20,152,320
timesteps in 27.2 minutes and was billed for
556 seconds, 66%
less than on-demand time. Checkpoints went to S3 every
1,000,000 timesteps, each with a completion marker,
so a reclaimed spot instance resumes from the last complete one.
The job was not interrupted.
Every 2,000,000 timesteps the deterministic policy
was scored on a validation slice, the last 365 days of
the training window, which training never sees. The saved best model is the one with the
lowest validation cost at a fill rate no lower than the best so far.

### 2.4 CloudWatch Monitoring

Every finished world-episode writes a `METRIC` line and every validation run an `EVAL` line
to the job log. The estimator's metric definitions turn them into CloudWatch series:
`train:reward`, `train:cost`, `train:fill_rate`, `train:worst_fill_rate`,
`train:floor_breaches` and `validation:*`. `rl-inventory aws monitor` saved
21 per-minute points of `train:reward` over
24 minutes. Figure 1
sets them beside the per-episode history from the job's output; both show the same rise and
plateau.

**Figure 1**

*Training reward as CloudWatch recorded it (per-minute mean, left) and per episode from the job output (right)*

![Training reward as CloudWatch recorded it (per-minute mean, left) and per episode from the job output (right)](figures/training-cloudwatch.png)

### 2.5 Reward Over Time

Figure 2 shows the reward of each of the
168 training world-episodes. The mean reward was -5.53,
-5.06 and -5.13 in the first,
middle and last third of training. It rose early and then plateaued. The
23 shock episodes make the deepest dips. Over all episodes, holding was
69% of training cost, lost sales
24% and ordering
6%.

**Figure 2**

*Reward per training episode, with a 10-episode rolling mean; crosses mark shock episodes*

![Reward per training episode, with a 10-episode rolling mean; crosses mark shock episodes](figures/training-reward_over_time.png)

*Note.* The reward is the mean scaled return per store-item: cost divided by mean demand times price, negated.

Per-episode cost and fill rate are noisy because every episode draws its own items, start
date, costs and shock (Figure 3). The chain's fill rate
averaged 0.9929 over training episodes and fell to
0.9343 in the worst one.

**Figure 3**

*Raw cost (top) and chain and worst-store fill rate (bottom) per training episode*

![Raw cost (top) and chain and worst-store fill rate (bottom) per training episode](figures/training-cost_and_fill.png)

The validation slice gives the cleaner signal (Table 2). Validation cost
fell from 22,227 at the first evaluation to a minimum
of 18,664 at
12M timesteps, then drifted. The saved best
model is evaluation
9, with validation cost 19,294.6 at
fill rate 0.99805. The cheaper
12M model was not kept, because its fill
rate (0.99698) was below the best so far. That is the
plan's rule, applied the same way to every run.

**Table 2**

*Validation slice results during training, deterministic policy*

| Evaluation | Timesteps (M) | Cost | Fill rate | Worst-store fill | Floor breaches | New best |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.0 | 22,227 | 0.99694 | 0.9945 | 127 | yes |
| 2 | 4.0 | 20,665 | 0.99790 | 0.9966 | 30 | yes |
| 3 | 6.0 | 19,746 | 0.99755 | 0.9956 | 15 | no |
| 4 | 8.0 | 18,825 | 0.99698 | 0.9953 | 37 | no |
| 5 | 10.0 | 18,938 | 0.99643 | 0.9950 | 47 | no |
| 6 | 12.0 | 18,664 | 0.99698 | 0.9954 | 21 | no |
| 7 | 14.0 | 19,014 | 0.99777 | 0.9971 | 10 | no |
| 8 | 16.0 | 18,945 | 0.99762 | 0.9957 | 22 | no |
| 9 | 18.0 | 19,295 | 0.99805 | 0.9972 | 13 | yes |
| 10 | 20.0 | 19,280 | 0.99756 | 0.9959 | 19 | no |
| 11 | 20.2 | 19,229 | 0.99755 | 0.9959 | 18 | no |

### 2.6 Challenges and Adjustments

- **Late-launched items.** The first sample held items that went on sale late, so no
  365-day episode with its demand history could start, and the simulator stopped. The sample
  was limited to items on sale long enough for an episode. The first SageMaker job then failed
  for the same reason, because training also holds back the
  365-day validation slice. The limit is now
  1,095 days, and the config refuses a shorter one.
- **Tuning memory.** Baseline tuning ran out of memory with one worker per CPU, so it ran
  with fewer workers. The worker count was left out of the tuning cache key so the cached
  parameters stayed valid.
- **Instance quota.** The first AWS account had a quota of 0 for `ml.c5.xlarge`
  training, so the stack was removed there and provisioned in a second account.
- **Old model configs.** Round 2 added `reward` and `experiments` config sections, and the
  saved config of a model trained before them would not load for evaluation or serving.
  Both sections are now optional.
- **Endpoint handler.** The serving toolkit passes its own context object as an extra
  argument to any handler with one more parameter than it supplies. `input_fn` had an
  optional third parameter, so it received that object instead of the model and every
  request failed. The handler now takes exactly two parameters, and a test checks every
  handler's signature.
- **Calibrated K.** K is at the lower bound of its search range (Section 2.2): tuned (s,S)
  orders less often than the plan's target even when an order costs
  0.01. Ordering is still 9%
  of PPO's holdout cost, because the totals are small; the K stress tests (×0.5 and ×2) show
  how much the result depends on it.

## 3 Evaluation

### 3.1 Metrics

Accuracy needs labels, and a replenishment policy has none: no "right" days-of-cover target
exists for a given day. The policy is judged on what it costs and how much demand it serves
over the held-out year, in 10 replications with common random numbers, so
every policy faces the same demand and lead-time draws. The measures are total cost and its
three parts, cumulative reward, fill rate (sales over de-censored demand), the worst store's
fill rate, floor breaches, orders per pair-week and the SNAP gap (SNAP-day minus other-day
fill rate). Intervals are two-sided 95% t intervals, and differences
are paired against the best baseline. The baselines are base-stock, (s,S), capped base-stock
(Xin, 2021) and a forecast newsvendor (Madeka et al., 2022), each tuned in the same
simulator.

### 3.2 Holdout Results

Newsvendor is the cheapest baseline. Table 3 and
Figure 4 compare every policy on the base case. PPO costs
19,762.6 against 16,293.7, a paired difference of
3,468.9 [3,295.6, 3,642.2]. It serves slightly more demand: fill rate
0.9983 against 0.9971, difference
0.0012 [0.0010, 0.0014]. The worst store's fill rate and the floor breaches do not differ
measurably; both intervals include 0. PPO beats base-stock, (s,S) and capped base-stock by wide
margins.

**Table 3**

*Holdout base case: mean over 10 replications, with 95% intervals for PPO and the best baseline*

| Policy | Total cost | Holding | Lost sales | Ordering | Fill rate | Worst store | Floor breaches | Orders / pair-week | Saving vs best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base-stock | 37,386.0 | 12,734.9 | 21,108.2 | 3,542.9 | 0.9883 | 0.9735 | 4.6 | 3.77 | -129.5% |
| (s,S) | 34,759.1 | 12,663.9 | 20,909.0 | 1,186.2 | 0.9868 | 0.9756 | 9.1 | 1.26 | -113.3% |
| Capped base-stock | 41,997.7 | 12,546.1 | 25,847.2 | 3,604.5 | 0.9853 | 0.9711 | 9.4 | 3.84 | -157.8% |
| Newsvendor | 16,293.7 [16,197.8, 16,389.5] | 9,762.4 | 3,176.5 | 3,354.8 | 0.9971 [0.9969, 0.9972] | 0.9961 | 4.0 | 3.57 | 0.0% |
| PPO | 19,762.6 [19,670.3, 19,854.9] | 16,105.5 | 1,806.4 | 1,850.7 | 0.9983 [0.9982, 0.9983] | 0.9965 | 7.6 | 1.97 | -21.3% |
| PPO + fallback | 19,790.1 | 16,154.5 | 1,789.2 | 1,846.5 | 0.9983 | 0.9967 | 6.8 | 1.97 | -21.5% |
| Hybrid | 16,293.7 | 9,762.4 | 3,176.5 | 3,354.8 | 0.9971 | 0.9961 | 4.0 | 3.57 | 0.0% |

*Note.* Saving is 100 × (best − policy) / best, so a negative value costs more than
Newsvendor. The Hybrid uses the Gate B table, which chose Newsvendor in every
segment, so it equals Newsvendor.

**Figure 4**

*Total holdout cost by policy, mean with 95% interval*

![Total holdout cost by policy, mean with 95% interval](figures/eval-cost_by_policy.png)

The cost split explains the gap (Figure 5).
Holding is 81% of PPO's cost against 60% of
Newsvendor's. PPO ends the day with 12.88 days of cover
against 11.11 and orders
1.97 times per pair-week against
3.57. The extra stock saves
1,370 in lost sales and
1,504 in ordering, but costs
6,343 more in holding.

**Figure 5**

*Holdout cost by component and policy*

![Holdout cost by component and policy](figures/eval-cost_components_by_policy.png)

**Stores.** PPO's fill rate is at or above Newsvendor's at every store
(Figure 6). Its worst store reaches
0.9965, far above the 90% floor.

**Figure 6**

*Holdout fill rate by store and policy*

![Holdout fill rate by store and policy](figures/eval-fill_rate_by_store.png)

**Segments.** Table 4 and Figure 7 split
the result by category and velocity. PPO costs more than Newsvendor in every segment,
from 6.5% to
52.2% more. Two patterns show. In the
fast and medium segments PPO holds more stock and loses fewer sales, yet still costs more;
order-up-to rules are close to optimal for such items when a lost sale costs much more than
a day of holding (Huh et al., 2009). In the slow segments the pattern reverses: PPO's fill
rate is lower than Newsvendor's, because a slow item's rare lost sale gives the policy
little to learn from.

**Table 4**

*Holdout cost by segment: PPO against Newsvendor*

| Segment | PPO cost | Newsvendor cost | PPO saving | PPO fill | Newsvendor fill | Gate B | Scenarios failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FOODS/fast | 5,860 | 3,850 | -52.2% | 0.9992 | 0.9963 | fail | 22 of 24 |
| FOODS/medium | 1,805 | 1,560 | -15.7% | 0.9988 | 0.9977 | fail | 24 of 24 |
| FOODS/slow | 1,475 | 1,358 | -8.6% | 0.9942 | 0.9968 | fail | 24 of 24 |
| HOBBIES/fast | 1,609 | 1,510 | -6.5% | 0.9981 | 0.9978 | fail | 21 of 24 |
| HOBBIES/medium | 1,960 | 1,770 | -10.7% | 0.9974 | 0.9973 | fail | 23 of 24 |
| HOBBIES/slow | 1,137 | 1,048 | -8.5% | 0.9892 | 0.9953 | fail | 24 of 24 |
| HOUSEHOLD/fast | 2,439 | 2,088 | -16.8% | 0.9996 | 0.9971 | fail | 22 of 24 |
| HOUSEHOLD/medium | 2,140 | 1,938 | -10.4% | 0.9980 | 0.9976 | fail | 22 of 24 |
| HOUSEHOLD/slow | 1,337 | 1,171 | -14.2% | 0.9896 | 0.9962 | fail | 24 of 24 |

**Figure 7**

*PPO's cost saving against the best baseline by category and velocity segment (negative = PPO costs more)*

![PPO's cost saving against the best baseline by category and velocity segment (negative = PPO costs more)](figures/eval-segment_heatmap.png)

**Stress tests.** Each scenario changes one assumption, under the same seeds, without
retuning or retraining (Table 5, Figure 8).
PPO costs less than the best baseline only with injected shocks:
5.4% with shocks on, and 6.4%
with 85% warehouse supply plus shocks. Both intervals are wide. With its shock fallback, PPO
saves 30.5% and 30.2%
in those two scenarios. The worst scenarios are a 4-day lead time
(-35.3%, fill rate
0.9909) and a 40% holding
rate (-31.5%): a policy that holds too
much stock pays most when stock is dear or the pipeline is long.

**Table 5**

*Stress scenarios: PPO and PPO with its fallback against the best baseline*

| Scenario | Best baseline | PPO cost | Best cost | PPO saving | PPO + fallback saving | PPO fill | Best fill | PPO breaches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holding_rate=0.15 | Newsvendor | 13,320 | 11,880 | -12.1% | -12.2% | 0.9983 | 0.9979 | 7.6 |
| holding_rate=0.4 | Newsvendor | 29,426 | 22,384 | -31.5% | -31.7% | 0.9983 | 0.9959 | 7.6 |
| gross_margin=0.14 | Newsvendor | 21,129 | 16,349 | -29.2% | -29.5% | 0.9983 | 0.9952 | 7.6 |
| gross_margin=0.34 | Newsvendor | 18,396 | 15,641 | -17.6% | -17.7% | 0.9983 | 0.9979 | 7.6 |
| goodwill_beta=0 | Newsvendor | 19,160 | 15,398 | -24.4% | -24.6% | 0.9983 | 0.9960 | 7.6 |
| goodwill_beta=0.5 | Newsvendor | 19,763 | 16,294 | -21.3% | -21.5% | 0.9983 | 0.9971 | 7.6 |
| goodwill_beta=1 | Newsvendor | 20,365 | 16,979 | -19.9% | -20.1% | 0.9983 | 0.9976 | 7.6 |
| fixed_order_cost=x0.5 | Newsvendor | 18,837 | 14,616 | -28.9% | -29.1% | 0.9983 | 0.9971 | 7.6 |
| fixed_order_cost=x2 | Newsvendor | 21,613 | 19,648 | -10.0% | -10.1% | 0.9983 | 0.9971 | 7.6 |
| late_rate=0.05 | Newsvendor | 19,310 | 15,458 | -24.9% | -25.1% | 0.9980 | 0.9979 | 5.7 |
| late_rate=0.2 | Newsvendor | 20,073 | 18,323 | -9.5% | -9.7% | 0.9982 | 0.9950 | 7.0 |
| base_lead_days=1 | Newsvendor | 18,989 | 15,928 | -19.2% | -19.3% | 0.9979 | 0.9962 | 11.9 |
| base_lead_days=4 | Newsvendor | 24,537 | 18,134 | -35.3% | -35.6% | 0.9909 | 0.9974 | 56.3 |
| warehouse=0.85 | Newsvendor | 19,088 | 16,817 | -13.5% | -13.4% | 0.9974 | 0.9966 | 11.3 |
| warehouse=0.9 | Newsvendor | 19,458 | 16,507 | -17.9% | -18.1% | 0.9980 | 0.9968 | 6.0 |
| warehouse=0.95 | Newsvendor | 19,763 | 16,294 | -21.3% | -21.5% | 0.9983 | 0.9971 | 7.6 |
| warehouse=1 | Newsvendor | 20,037 | 15,848 | -26.4% | -26.7% | 0.9987 | 0.9973 | 6.7 |
| smoothing_cap=0.15 | Newsvendor | 19,720 | 16,691 | -18.1% | -18.1% | 0.9980 | 0.9966 | 17.6 |
| smoothing_cap=0.4 | Newsvendor | 19,913 | 16,111 | -23.6% | -23.7% | 0.9983 | 0.9973 | 1.9 |
| smoothing_cap=none | Newsvendor | 19,922 | 16,043 | -24.2% | -24.3% | 0.9984 | 0.9973 | 0.0 |
| shocks=on | Newsvendor | 35,514 | 37,543 | 5.4% | 30.5% | 0.9828 | 0.9774 | 1,324.3 |
| shocks=off | Newsvendor | 19,763 | 16,294 | -21.3% | -21.5% | 0.9983 | 0.9971 | 7.6 |
| h4=warehouse+shocks | Newsvendor | 35,846 | 38,311 | 6.4% | 30.2% | 0.9807 | 0.9767 | 1,553.4 |

**Figure 8**

*PPO's cost saving against the best baseline in each stress scenario*

![PPO's cost saving against the best baseline in each stress scenario](figures/eval-stress_results.png)

### 3.3 Gate B

Gate B lets PPO into a segment only if it costs less than the segment's best baseline at a
fill rate no lower, on the holdout base case and in every stress scenario. The result is
**fail**: 9 of 9 segments fail, each in 21 to
24 of the
24 scenarios.
The Hybrid policy, which would deploy PPO where it passed, therefore uses Newsvendor
everywhere. By the plan's own rule, the chain would keep Newsvendor.

### 3.4 Hypotheses

Table 6 gives the plan's five hypotheses. One is supported.

**Table 6**

*The plan's hypotheses on the holdout year*

| | Hypothesis | Result | Measured |
| --- | --- | --- | --- |
| H1 | PPO matches or lowers total cost against the best baseline at an equal or higher fill rate | **not supported** | PPO costs more (19762.6 > 16293.7) |
| H2 | Gains concentrate in medium-velocity items with event- or SNAP-driven demand | **not supported** | no velocity class shows a saving |
| H3 | Raising the floor from 90% to 95% lifts the worst store's fill rate at a measurable added cost | **not supported** | neither rises measurably: the floor does not bind |
| H4 | Under stress, PPO with its fallback loses no more than the best baseline | **supported** | stress loss 6950.1 <= 22017.7 |
| H5 | The gap between fill rates on SNAP days and other days narrows | **not supported** | gap 0.0008 < 0.0009 but the paired interval includes 0 |

H3 fails because the floor never binds: raising it from 90% to 95% moves PPO's cost by
1.2 and its worst store's fill rate by
0.00003, neither measurably (Figure 9).
H4 holds because the fallback limits PPO's loss under stress to
6,950 against 22,018
for Newsvendor.

**Figure 9**

*PPO's cost and worst-store fill rate at floors of 90%, 92.5% and 95%*

![PPO's cost and worst-store fill rate at floors of 90%, 92.5% and 95%](figures/eval-floor_tradeoff.png)

### 3.5 Endpoint

`rl-inventory aws deploy-eval` deployed the model to one `ml.m5.large`
endpoint, sent 200 holdout records in 4 requests of
50, compared every answer with the local handler, and deleted the
endpoint, its config and the model 7.9 minutes
after it started. Parity held: 0 mismatches and
0 errors. No record took the base-stock fallback: stale
records need the tuned base-stock table, so the endpoint's fallback path was not exercised in
this run. The latency per request was
105 ms at the median and 583 ms
at the 95th percentile. The serving image ships PyTorch 2.6, older than Stable-Baselines3 2.9 accepts, so the endpoint
installs a newer PyTorch at start-up; a custom image or the serverless option in `docs/aws.md`
would avoid that delay.

### 3.6 Strengths and Weaknesses

**Strengths.** The system runs end to end on SageMaker, from data to a served model, with
every result reproducible from a config and a seed. PPO serves more demand than every
baseline, and it costs 43% to
53% less than
base-stock, (s,S) and capped base-stock. It keeps every store far above the
floor, and with the fallback it handles shocks better than Newsvendor.

**Weaknesses.** PPO costs 21.3% more than Newsvendor and
loses in every segment, so the plan's gate keeps it out of every store.

**Did the policy settle on a suboptimal solution?** Yes, but not by collapsing onto one
action. The deterministic policy's action entropy is 4.29 bits against
a maximum of 4.46 for a uniform pick, its most common target (k = 10) covers only
12.7% of pair-days, and k = 0 and k = 21
take 1.9% and 6.1%
(Figure 10). The policy jumps between distant targets for
similar states. The feature ranking agrees: the day of the week moves k about as much as the
demand history does (Figure 11). This is a permutation
ranking; the plan's production method is SHAP (Lundberg & Lee, 2017). The training curves
show why the policy stopped improving. The KL divergence per update fell from
0.0117 to 3.4e-07 and the clip
fraction from 0.079 to 0.000, as
the learning rate decayed to 1.7e-07. The training policy's
entropy only fell from 4.45 to 4.06
bits. The policy kept exploring while its updates shrank to nothing, and validation cost
stopped improving after about 12M timesteps.

**Figure 10**

*Share of holdout pair-days at each days-of-cover target k, PPO*

![Share of holdout pair-days at each days-of-cover target k, PPO](figures/eval-action_histogram.png)

**Figure 11**

*Permutation importance: mean change in the chosen k, in days of cover, when one feature is shuffled*

![Permutation importance: mean change in the chosen k, in days of cover, when one feature is shuffled](figures/eval-feature_importance.png)

## 4 Improvements

### 4.1 Diagnosis

The logs point to three causes (`docs/experiments/round-2-diagnosis.md`). First, the policy
was under-trained: the updates were small from the start and the linear learning-rate decay
stopped learning in the last quarter. Second, the entropy bonus kept the policy close to
uniform. Third, the policy was too risky in the brief's sense: it held too much stock.
Holding is 81% of its cost, and the fill rate it buys is above every
baseline's. The too-conservative case, which would call for a larger reward for bold actions,
does not apply.

### 4.2 Round 2 Changes

Each round 2 experiment changes one setting of the current run (Table 7).
The planned design was 5 experiments with 3 seeds at 20,000,000
timesteps. To keep the spot runtime under 15 minutes, the sweep ran 1 seed at
6M timesteps, plus an unchanged
**control** at the same budget, because the 20M
current best cannot be compared with 6M
runs. All 6 jobs ran at once on `ml.c5.xlarge` spot instances. The
longest trained for 10.3 minutes, and together they
billed 22.1 instance-minutes. The winner rule is ADR-045's:
lower validation cost than the control at a fill rate no lower, on the training window only.

**Table 7**

*Round 2 experiments: one change each from the current run*

| Experiment | Change | Reason |
| --- | --- | --- |
| control | none | Same budget and seed as the experiments |
| lr-1e-3 | `training.ppo.learning_rate` = 0.001 | The brief's learning-rate adjustment, toward larger updates |
| lr-constant | `training.ppo.learning_rate_schedule` = constant | The decay stopped learning in the last quarter |
| ent-coef-0001 | `training.ppo.ent_coef` = 0.001 | Less exploration, so the policy commits to its best targets |
| gamma-095 | `rl.gamma` = 0.95 | The brief's discount factor: a horizon of about 20 days |
| excess-cover | `reward.excess_cover_penalty` = 0.002, `reward.excess_cover_days` = 14.0 | Reward refinement for the too-risky case: a training-only penalty per unit-day above the cover threshold, as a multiple of price |

### 4.3 Before and After

Table 8 and Figure 12 give the validation results.
The control's best validation model costs 20,570.2 at fill rate
0.9981; the 20M current best
reached 19,294.6.
**No experiment won.** Three cost less than the control: excess-cover
(5.3%), lr-constant
(2.6%) and ent-coef-0001
(2.4%). Each did so at a lower fill
rate, and the rule allows no fill tolerance. The excess-cover penalty did what it was meant to
do, cutting the stock held. But it took fill down to 0.9955
and raised floor breaches to 86, against
18 for the control. lr-1e-3 cost 9.5%
more, so larger steps alone did not help, and gamma-095 was within
0.5% of the control. Because no
experiment qualified, none was run on the holdout year, and the current best stays. These
results come from one seed at 6M timesteps,
with 4 validation points per run. With one seed there is no
estimate of seed-to-seed spread, so differences of a few percent cannot be told apart from
noise.

**Table 8**

*Round 2 on the validation slice (training window), 1 seed per experiment*

| Run | Validation cost | Saving vs control | Fill rate | Worst store | Floor breaches | Qualifies |
| --- | --- | --- | --- | --- | --- | --- |
| control | 20,570.2 | 0.0% | 0.9981 | 0.9974 | 18 | — |
| ent-coef-0001 | 20,076.9 | 2.4% | 0.9975 | 0.9965 | 32 | no |
| excess-cover | 19,472.2 | 5.3% | 0.9955 | 0.9938 | 86 | no |
| gamma-095 | 20,676.9 | -0.5% | 0.9972 | 0.9928 | 25 | no |
| lr-1e-3 | 22,523.3 | -9.5% | 0.9973 | 0.9958 | 30 | no |
| lr-constant | 20,030.1 | 2.6% | 0.9974 | 0.9965 | 13 | no |

**Figure 12**

*Round 2: training reward (left) and validation cost (right) per experiment*

![Round 2: training reward (left) and validation cost (right) per experiment](figures/sweep-reward_curves.png)

*Note.* The dashed line labelled reference is the control run. The excess-cover reward is lower because it includes the training-only penalty.

### 4.4 Further Suggestions

- **Three seeds at the full budget.** The sweep should be rerun as planned before any
  setting is dropped; one seed gives no estimate of the spread between seeds.
- **A fill tolerance for selection.** The winner rule allows no fill-rate tolerance. Every
  experiment lost 0.05 to 0.26 percentage points
  of validation fill and was rejected outright. A small,
  pre-stated tolerance, or a cost that prices fill directly, would make the trade explicit.
- **A forecast feature.** Newsvendor sets its target from the day's forecast quantile.
  PPO sees only trailing 7- and 28-day demand. Adding the forecast mean and spread to the
  observation is the most likely fix for the fast segments.
- **Action masking.** Targets far below the inventory position order nothing, and targets far
  above it overstock. Masking actions more than a few days from the current cover, or
  predicting a change in k, would stop the jumps between distant targets.
- **A continuous action with SAC.** Soft actor-critic is an off-policy method that maximizes
  reward plus the entropy of a stochastic policy over continuous actions, reusing past
  experience from a replay buffer (Haarnoja et al., 2018). A continuous days-of-cover target
  would remove the whole-day rounding that costs most for fast items.
- **Direct backpropagation.** Madeka et al. (2022) train an ordering policy through a
  differentiable simulator built from historical data, and their policy beat newsvendor
  baselines in simulation and in real deployments. The simulator here is numpy, so this would
  need a differentiable rewrite.

## 5 Adaptation and Scaling

### 5.1 Other Business Contexts

The MDP has four parts that change between settings: the state, the action, the transition
and the reward. The fixed rules outside the policy change too.

- **Hospital supplies and blood products.** Stock expires, so the state needs inventory by
  age, and the transition removes units that pass their shelf life. The reward adds a cost
  per expired unit, and the lost-sale cost becomes the cost of an emergency order or a
  delayed procedure, set much higher than holding. The floor rule becomes a minimum stock per
  hospital, and the allocation rule shares scarce units between sites. A dataset with recorded
  stockouts (Wang et al., 2025) would let the de-censoring be checked against the truth.
- **Pharmacy.** Demand is closer to steady but stockouts carry a patient cost, and some items
  expire. The state adds expiry, and the floor applies per item class rather than per store.
- **Spare parts.** Demand is rare and lumpy, like the slow segments here, where PPO did
  worst. The state adds the installed base and failure rates, and lead times are long. The
  heuristic baselines will often win, and the gate should be expected to keep them.
- **Combining with dynamic pricing.** The action becomes a pair (days of cover, price change),
  the demand model takes price as an input it can be steered by, and the reward adds revenue.
  This also answers the brief's question the other way round: a pricing policy could be
  adapted for inventory by adding the order to its action.
- **Healthcare resource management.** The brief asks whether a supply-chain model can manage
  healthcare resources. The same structure fits beds, staff shifts or ventilators: the state
  holds occupancy and forecast admissions, the action sets capacity for the next days, the
  transition moves patients through stays, and the cost weighs unmet need against idle
  capacity. The fairness floor becomes a minimum service level per site.

In every case the policy should run behind fixed rules that encode the constraints people
will not trade away, as the floor does here. Neufeld et al. (2022) enforce ethical and legal
norms over an RL agent with a component that sits outside the learned policy, and the floor
and smoothing rules follow the same idea. A policy that has to adapt to many related settings
could be trained across them: meta-RL learns from a distribution of tasks how to adapt
quickly to a new one (AutoMLConf, 2023).

### 5.2 Scaling Up

- **More stores and categories.** The policy is shared and its inputs are scaled by each
  pair's own demand, so a new store or category adds training data, not a new model. The
  observation already carries store, category and department identifiers. The full M5 data
  has 30,490 store-item series (Makridakis et al., 2022); a national chain has thousands of stores. Each daily decision is one
  forward pass per pair, so serving scales with batch size, and a daily batch suits batch
  transform or serverless inference better than a real-time endpoint.
- **Training time and infrastructure.** This job trained 20,152,320
  timesteps on a 4-vCPU `ml.c5.xlarge` in 27
  minutes. Simulation is the bottleneck, and it grows with the number of pairs and days. A
  larger instance gives more parallel worlds per job. Past one machine, simulation workers
  would run on several instances and send their experience to one learner. Stable-Baselines3
  runs in one process, so the project fixes the estimator's `instance_count` at 1. Ray RLlib,
  one of the two toolkits the SageMaker RL guide lists ("Use Reinforcement Learning with Amazon SageMaker," n.d.-b),
  is the candidate for that change; it would replace the training loop, not the simulator.
- **Cost.** Managed spot billed 556 of 1,631
  training seconds here, and the sweep's 6 jobs billed
  1,329 of 3,524. Spot with
  checkpoints should stay the default as runs grow; the checkpoints are what make
  interruptions cheap.
- **Multi-echelon warehouses.** A chain also decides how much each warehouse orders from
  suppliers. That adds a second level of state (warehouse stock and pipelines) and of actions,
  and the allocation rule becomes part of a larger network. Deep RL has been tested on
  multi-echelon problems (Gijsbrechts et al., 2022), but the order swings that smoothing
  limits here grow with each level (Lee et al., 1997), so the smoothing rule matters more.
- **Learning from logged data.** At scale, a chain has years of orders from its current
  policy. Levine (2022) argues that RL trained on large, diverse logs of past behaviour is a
  route to more general models. Offline training on those logs, with the simulator as a check,
  would cut the simulation cost.
- **Drift.** A larger system sees more product launches and changing tastes. The plan's
  monthly retraining and forecast-error monitoring (Gama et al., 2014) become more important,
  and every retrained policy must pass the same gate.

## 6 Ethics Recap

- **Fill-rate floor.** The 90% floor held with a wide margin: PPO's
  worst store reached 0.9965 and every store was at or above
  Newsvendor's fill rate. Because the floor never bound, H3 could not show its price. The
  floor guarded against a risk that did not occur in this simulation; it was not tested under
  real scarcity.
- **SNAP monitoring.** SNAP benefits are issued on state-specific schedules
  (U.S. Department of Agriculture, Economic Research Service, 2019), and the M5 calendar flags
  those days per state. PPO's mean
  absolute SNAP gap was 0.0008 against 0.0009
  for Newsvendor. The difference is not measurable (H5), but neither policy under-served
  SNAP days. De-censoring targets the feedback loop in which past stockouts teach a model that
  demand was low (Ensign et al., 2018). Store locations were not matched to the USDA food-access
  data the plan names (U.S. Department of Agriculture, Economic Research Service, n.d.); that
  monitoring is still to do.
- **Supplier smoothing.** The ±25% cap limits the order swings that
  amplify up a supply chain (Lee et al., 1997). It did not cost PPO anything here: with no cap
  PPO cost 159
  more, and with a ±15% cap 43
  less. A likely reason is that the cap trims PPO's large orders, and PPO over-stocks. The floor breaches counted here are smoothing events that cut into a floor:
  7.6 a year for PPO, against
  0.0 with no cap.
- **Proxy objectives.** Deep RL optimizes the reward it is given, and a proxy that diverges from
  what people want can produce behaviour nobody intended
  ("View of The Societal Implications of Deep Reinforcement Learning," n.d.). Here the reward-shaping experiment showed the risk in
  small: a penalty on stock lowered validation cost and also lowered fill. Keeping the floor
  and smoothing outside the reward means no change to the reward can remove them.

## Conclusion

The project delivered the full pipeline the brief asks for: de-censored demand, a tested
simulator, a shared PPO policy trained on SageMaker spot instances with CloudWatch metrics,
a served endpoint, and a holdout evaluation with stress tests and a deployment gate. The
policy learned something real. It serves more demand than every baseline and handles shocks
better than the best one when its fallback is on. But it holds too much stock and costs
21.3% more than the forecast newsvendor, so by the plan's own rule it
is not deployed anywhere, and Newsvendor stays. A short second round found settings
that cut validation cost by up to 5.3%,
each at a small loss of fill rate, so none qualified. The next steps are a forecast feature,
a full three-seed sweep, and a selection rule that prices fill explicitly.

## References

AutoMLConf. (2023, September 20). *\[AUTOML23\] A tutorial on meta-reinforcement learning* \[Video\]. YouTube. https://www.youtube.com/watch?v=XUQ9jLOZqGc

Azzi, A., Battini, D., Faccio, M., Persona, A., & Sgarbossa, F. (2014). Inventory holding costs measurement: A multi-case study. *The International Journal of Logistics Management, 25*(1), 109–132. https://doi.org/10.1108/IJLM-01-2012-0004

Conrad, S. A. (1976). Sales data and the estimation of demand. *Operational Research Quarterly, 27*(1), 123–127.

DeHoratius, N., & Raman, A. (2008). Inventory record inaccuracy: An empirical analysis. *Management Science, 54*(4), 627–641. https://doi.org/10.1287/mnsc.1070.0789

Ensign, D., Friedler, S. A., Neville, S., Scheidegger, C., & Venkatasubramanian, S. (2018). Runaway feedback loops in predictive policing. In *Proceedings of the 1st Conference on Fairness, Accountability and Transparency* (Vol. 81, pp. 160–171). PMLR.

Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), Article 44. https://doi.org/10.1145/2523813

Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management, 24*(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064

Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In *Proceedings of the 35th International Conference on Machine Learning* (Vol. 80, pp. 1861–1870). PMLR.

Huh, W. T., Janakiraman, G., Muckstadt, J. A., & Rusmevichientong, P. (2009). Asymptotic optimality of order-up-to policies in lost sales inventory systems. *Management Science, 55*(3), 404–420.

Lee, H. L., Padmanabhan, V., & Whang, S. (1997). Information distortion in a supply chain: The bullwhip effect. *Management Science, 43*(4), 546–558.

Levine, S. (2022, January 4). Understanding the world through action: RL as a foundation for scalable self-supervised learning. *Medium*. https://medium.com/@sergey.levine/understanding-the-world-through-action-rl-as-a-foundation-for-scalable-self-supervised-learning-636e4e243001

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Curran Associates.

Madeka, D., Torkkola, K., Eisenach, C., Luo, A., Foster, D. P., & Kakade, S. M. (2022). *Deep inventory management* \[Preprint\]. arXiv. https://arxiv.org/abs/2210.03137

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting, 38*(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533. https://doi.org/10.1038/nature14236

Nahmias, S. (1994). Demand estimation in lost sales inventory systems. *Naval Research Logistics, 41*(6), 739–757.

Neufeld, E. A., Bartocci, E., Ciabattoni, A., & Governatori, G. (2022). Enforcing ethical goals over reinforcement-learning policies. *Ethics and Information Technology, 24*(4). https://doi.org/10.1007/s10676-022-09665-8

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms* \[Preprint\]. arXiv. https://arxiv.org/abs/1707.06347

SupplyChainBrain. (2024). *Walmart easing delivery requirements for suppliers*. https://www.supplychainbrain.com/articles/39137-walmart-easing-delivery-requirements-for-suppliers

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. In *2017 IEEE/RSJ International Conference on Intelligent Robots and Systems* (pp. 23–30). IEEE.

U.S. Department of Agriculture, Economic Research Service. (n.d.). *Food Access Research Atlas: Large Retailer Access Map reference guide*. https://ers.usda.gov/data-products/food-access-research-atlas/documentation/large-retailer-access-map-reference-guide

U.S. Department of Agriculture, Economic Research Service. (2019, August). *ERS's SNAP distribution schedule database allows for new research on program impacts*. Amber Waves. https://www.ers.usda.gov/amber-waves/2019/august/ers-s-snap-distribution-schedule-database-allows-for-new-research-on-program-impacts

*Use reinforcement learning with Amazon SageMaker - Amazon SageMaker*. (n.d.-b). https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html

Varughese, J. (2026, April 6). *What is deep reinforcement learning?* IBM. https://www.ibm.com/think/topics/deep-reinforcement-learning

*View of the societal implications of deep reinforcement learning*. (n.d.). https://jair.org/index.php/jair/article/view/12360/26667

Walmart Inc. (2026, February 19). *Walmart reports Q4 results* \[Press release\]. https://stock.walmart.com/sec-filings/all-sec-filings/content/0000104169-26-000032/earningsreleasefy26q4.htm

Wang, Y., et al. (2025). *FreshRetailNet-50K: A stockout-annotated censored demand dataset for latent demand recovery and forecasting in fresh retail* \[Preprint\]. arXiv. https://arxiv.org/abs/2505.16319

Xin, L. (2021). Understanding the performance of capped base-stock policies in lost-sales inventory models. *Operations Research, 69*(1), 61–70.

Zipkin, P. (2008). Old and new methods for lost-sales inventory systems. *Operations Research, 56*(5), 1256–1263. https://doi.org/10.1287/opre.1070.0471
