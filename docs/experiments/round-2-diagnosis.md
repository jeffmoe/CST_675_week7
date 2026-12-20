# Tuning round 2: diagnosis of the current best run

The current best (and only) M5 run is the SageMaker job
`rl-inventory-ppo-20261219-224211`. It used `configs/ppo.yaml`, seed 20261209 and 20M
timesteps on the sample dataset (180 items x 10 stores), on one `ml.c5.xlarge` spot
instance. This note reads its outputs and sets out the round-2 experiments that follow
from them.

**Sources.** Every number below comes from one of these files. None were edited.

| File | What it gives |
| --- | --- |
| `results/training/<job>/output/tensorboard/ppo_1/` | 122 PPO updates: `approx_kl`, `clip_fraction`, `entropy_loss`, `explained_variance`, `value_loss` |
| `results/training/<job>/output/reward_history.csv` | 168 training episodes with cost parts, fill and breaches |
| `results/training/<job>/output/evaluations.csv`, `best_state.json` | 11 evaluations on the validation slice (last 365 days of the training window) |
| `results/training/<job>/cloudwatch_metrics.csv` | The same series as CloudWatch saw them, at a 60 s period |
| `results/eval/<job>/summary.md`, `metrics.json`, `gate_b.json` | Holdout year, 10 replications, 24 stress scenarios, Gate B |

## Summary

- **Under-trained, not unstable.** The policy updates were small from the start. The
  linear learning-rate decay then stopped learning altogether in the last quarter.
  Validation cost stopped improving after about 8M of the 20M steps.
- **No collapse.** Even the deterministic policy spreads its picks over all 22 targets,
  with no clear preferred value per pair.
- **Too risky, not too conservative.** PPO holds more stock than Newsvendor (12.9
  against 11.1 days of cover). Holding is 81% of PPO's cost, and the extra holding buys
  0.12 points of fill rate. The floor never binds, and SNAP days are served as well as
  other days.
- **Newsvendor wins every segment.** It is the best baseline in every one of the 9
  segments, so Gate B fails everywhere and the Hybrid is all Newsvendor. PPO costs 21.3%
  more on the holdout. It beats Newsvendor only in the two shock scenarios, where the
  intervals are wide.

## Learning dynamics

One update uses 64 steps x 2,560 slots = 163,840 timesteps. Values are at the first
update, the quarter points and the last update.

| Series | First | 25% | 50% | 75% | Last | Range |
| --- | --- | --- | --- | --- | --- | --- |
| `approx_kl` | 0.0117 | 0.0071 | 0.0071 | 0.0060 | 3.4e-7 | 3.4e-7 to 0.0117 |
| `clip_fraction` | 0.079 | 0.073 | 0.064 | 0.036 | 0.000 | 0 to 0.088 |
| `explained_variance` | 0.085 | 0.877 | 0.902 | 0.890 | 0.879 | 0.085 to 0.937 |
| `value_loss` | 0.659 | 0.104 | 0.095 | 0.123 | 0.144 | 0.040 to 0.740 |
| `learning_rate` | 3.0e-4 | 2.2e-4 | 1.5e-4 | 7.4e-5 | 1.7e-7 | linear to 0 |

- **Step size.** `approx_kl` never came near `target_kl` (0.02), and the clip fraction
  never passed 0.09. PPO's trust region was not the binding constraint: the steps were
  small because the learning rate was. Over the last ten updates `approx_kl` averaged
  0.0015 and the clip fraction 0.0011, so the final ~1.6M steps changed the policy
  almost not at all.
- **Value function.** It learned quickly: explained variance rose from 0.09 to 0.88
  within the first quarter. After the midpoint the value loss rose again (0.095 to 0.144)
  and explained variance slipped (0.90 to 0.88). With `gamma` 0.99 each value target
  spreads credit over about 100 days, much longer than the lead time plus the 21-day
  maximum cover.
- **Reward.** The training reward plateaued early and then oscillated. The mean
  episode reward in each third of training was −5.53, −5.06 and −5.13, and the mean
  episode cost 5,084, 4,268 and 4,612. Single episodes swing widely because each draws
  its own items, start date, shock and cost settings: rewards ranged from −7.55 to
  −3.27 at 8-world granularity.
- **Validation.** Cost by evaluation:

  | Timestep (M) | 2.0 | 4.0 | 6.0 | 8.0 | 10.0 | 12.0 | 14.0 | 16.0 | 18.0 | 20.0 | 20.2 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | Cost | 22,227 | 20,665 | 19,746 | 18,825 | 18,938 | **18,664** | 19,014 | 18,945 | 19,295 | 19,280 | 19,229 |
  | Fill rate | 0.9969 | 0.9979 | 0.9976 | 0.9970 | 0.9964 | 0.9970 | 0.9978 | 0.9976 | 0.9980 | 0.9976 | 0.9975 |

  Cost fell by 15% in the first 8M steps, then drifted within ±2.5%. The CloudWatch
  `validation:cost` series has the same shape (22,227 down to a minimum of 18,664). Its
  last point, 19,255, is the mean of the two evaluations that fell in the final minute.
- **Model selection.** The saved `best_model.zip` is the 18M-step evaluation (cost
  19,295, fill 0.99805), not the cheaper 12M one (18,664). The rule (lower cost at a
  fill rate no lower than the best so far, tolerance 0) set the fill bar at 0.99790 at
  4M steps. Every cheaper later model fell below that bar by at most 0.0015. This is the
  plan 4.3 rule, and round 2 keeps it, so every run is judged the same way.

## Exploration

- **Training entropy.** The training policy's entropy fell only from 3.08 to 2.81 nats,
  that is from 4.45 to 4.06 bits, against 4.46 for a uniform pick over 22 targets. After
  20M steps the stochastic policy that collects experience still keeps 91% of the
  maximum entropy. The entropy bonus (`ent_coef` 0.01) is large next to policy-gradient
  losses of about −0.01.
- **Deterministic policy.** The policy used on the holdout (argmax) is also spread out.
  Its action entropy is 4.29 bits. Its most common target is k = 10, on 12.7% of
  pair-days, and every k from 0 to 21 is used:

  | k (days of cover) | 0 to 4 | 5 to 9 | 10 to 14 | 15 to 21 |
  | --- | --- | --- | --- | --- |
  | Share of pair-days | 15.3% | 21.6% | 33.5% | 29.6% |

  The ends are not avoided either: k = 0 on 1.9% and k = 21 on 6.1% of pair-days.
- **No collapse.** The diagnostics' "stuck" rule (under 1 bit, or one action above 80%)
  is far from triggered. The opposite problem shows instead: the argmax moves between
  distant targets for similar states. The feature ranking agrees. The day of the week
  (`weekday_sin`, `weekday_cos`) changes k by 1.5 to 1.8 days on average, about as much
  as the demand windows do. A cost-minimising policy should mostly follow `on_hand` and
  demand.

## Behaviour on the holdout

Base case, mean of 10 replications, PPO against the best baseline (Newsvendor):

| | PPO | Newsvendor | PPO − Newsvendor (paired 95% CI) |
| --- | --- | --- | --- |
| Total cost | 19,762.6 | 16,293.7 | +3,468.9 [3,295.6, 3,642.2] |
| Holding | 16,105.5 (81%) | 9,762.4 (60%) | +6,343 |
| Lost sales | 1,806.4 (9%) | 3,176.5 (19%) | −1,370 |
| Ordering | 1,850.7 (9%) | 3,354.8 (21%) | −1,504 |
| Fill rate | 0.9983 | 0.9971 | +0.0012 [0.0010, 0.0014] |
| Worst-store fill | 0.9965 | 0.9961 | +0.0005 [−0.0004, 0.0013] |
| Floor breaches | 7.6 | 4.0 | +3.6 [−0.9, 8.1] |
| Days of cover held | 12.88 | 11.11 | +1.77 |
| Orders / pair-week | 1.97 | 3.57 | −1.60 |

- **Too risky.** PPO orders about half as often and in bigger lots. It ends the day
  with 1.8 more days of cover and pays 65% more holding. In exchange it saves 1,370 in
  lost sales and 1,504 in ordering, which is less than half the extra holding.
- **Not too conservative.**
  - Fill rate is higher than every baseline's overall. It is at or above Newsvendor's at
    every store (0.9967 to 0.9990; TX_1 ties at 0.9967).
  - The 90% floor never binds: changing it to 92.5% or 95% moves PPO's cost by under
    0.1%, which is why H3 is not supported.
  - Floor breaches (smoothing events) average 7.6 against 4.0, but the paired interval
    includes 0.
- **SNAP days.** PPO's SNAP-day fill is 0.9984 against 0.9982 on other days, so there
  is no SNAP shortfall. The mean absolute gap across stores is 0.0008 against 0.0009
  for Newsvendor; the interval includes 0, so H5 is not supported.
- **Where it holds up.** With a shock injected, PPO saves 5.4% (`shocks=on`) and 6.4%
  (H4: warehouse at 85% plus a shock) against Newsvendor. Both intervals are wide
  (±12,000 to ±14,400). H4 is supported for the guarded policy.
- **Where it breaks.** The largest stress losses come where holding gets dearer or the
  pipeline longer:
  - `base_lead_days=4`: −35.3%, fill 0.9909, 56 breaches;
  - `holding_rate=0.4`: −31.5%;
  - `gross_margin=0.14`: −29.2%.

  A policy that over-stocks pays most when stock is expensive.

## Segments where the baselines won

PPO against Newsvendor per category x velocity segment, holdout base case:

| Segment | PPO cost | Newsvendor cost | Saving | PPO fill | NV fill | PPO holding | NV holding | PPO lost sales | NV lost sales |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FOODS/fast | 5,860 | 3,850 | −52.2% | 0.9992 | 0.9963 | 5,359 | 1,996 | 264 | 1,326 |
| FOODS/medium | 1,805 | 1,560 | −15.7% | 0.9988 | 0.9977 | 1,514 | 988 | 96 | 198 |
| FOODS/slow | 1,475 | 1,358 | −8.6% | 0.9942 | 0.9968 | 1,057 | 928 | 252 | 160 |
| HOBBIES/fast | 1,609 | 1,510 | −6.5% | 0.9981 | 0.9978 | 1,256 | 827 | 107 | 174 |
| HOBBIES/medium | 1,960 | 1,770 | −10.8% | 0.9974 | 0.9973 | 1,641 | 1,144 | 124 | 269 |
| HOBBIES/slow | 1,137 | 1,048 | −8.5% | 0.9892 | 0.9953 | 670 | 683 | 315 | 146 |
| HOUSEHOLD/fast | 2,440 | 2,088 | −16.8% | 0.9996 | 0.9971 | 2,088 | 1,098 | 45 | 458 |
| HOUSEHOLD/medium | 2,140 | 1,938 | −10.4% | 0.9980 | 0.9976 | 1,741 | 1,283 | 185 | 296 |
| HOUSEHOLD/slow | 1,337 | 1,172 | −14.2% | 0.9896 | 0.9962 | 778 | 815 | 419 | 150 |

Gate B fails in all 9 segments. Each fails in 21 to 24 of the 24 scenarios Gate B
judges, the base case among them (`gate_b.json`).

Two patterns show, and both match plan 3.5:

- **Fast and medium sellers: over-stocking.** In all six fast and medium segments PPO
  holds far more stock than Newsvendor (FOODS/fast 2.7 times), loses less, and still
  costs more. Plan 3.5 expects order-up-to rules to be near optimal for fast, steady
  sellers when the lost-sales penalty is large next to holding (Huh et al., 2009).
  Here the margin-plus-goodwill penalty per lost unit is far above the daily holding
  rate. Two further reasons are plausible:
  - Newsvendor sets its target from the day's forecast quantile, while PPO's
    observation has trailing 7- and 28-day demand but no forecast. PPO must infer from
    history what Newsvendor is told.
  - The action is whole days of cover. For a fast item one day is many units, so an
    erratic argmax (above) costs the most there.
- **Slow sellers: under-serving.** In the three slow segments the pattern reverses:
  PPO's fill is lower than Newsvendor's (0.989 to 0.994 against 0.995 to 0.997), its
  lost sales are 1.6 to 2.8 times higher, and holding is about the same. Plan 3.5
  expects this: slow, intermittent sellers give the policy little feedback per
  episode. The reward is scaled by `mu * price`, so a slow item's rare lost sale is one
  large, rare penalty, which is hard to credit to the order days before.

## Round-2 experiments

Each experiment is one change from `configs/ppo.yaml`. Each runs on the sample dataset
with seeds 20261209 (the reference's seed), 20261210 and 20261211. The files are in
`configs/experiments/round2/`.

| Experiment | Change | Why (from the diagnosis) |
| --- | --- | --- |
| `lr-1e-3` | `training.ppo.learning_rate` 3e-4 → 1e-3 | The brief's example adjustment, in the direction the curves support: small KL and clip fraction, a near-uniform policy, a plateau by 8M steps |
| `lr-constant` | `learning_rate_schedule` linear → constant | The decay drove KL to 3e-7 and the clip fraction to 0 in the last quarter |
| `ent-coef-0001` | `training.ppo.ent_coef` 0.01 → 0.001 | 91% of the maximum entropy remains, and the argmax still jumps between distant targets |
| `gamma-095` | `rl.gamma` 0.99 → 0.95 | The brief's value. A ~20-day horizon spans lead time plus cover. The value loss rose after mid-run |
| `excess-cover` | `reward.excess_cover_penalty` 0.002 above 14 days | The reward refinement for the too-risky case: holding is 81% of cost, 12.9 days of cover held |

**Considered and not run:**

- **`learning_rate` 1e-4.** The brief lists it, but every signal says the steps were too
  small, so a smaller rate would only slow learning further.
- **A higher `ent_coef`.** Exploration is already near its maximum.
- **`floor_breach_penalty`.** The floor never binds and fill is above every baseline,
  so the too-conservative case does not apply to the chain as a whole. It is
  implemented (ADR-044) for a later round aimed at the slow segments, where fill trails
  Newsvendor.
- **A forecast feature in the observation.** It is the most likely structural fix for
  the fast segments, but it changes the observation and the model interface, so it is
  not a tuning change.

**Budget.** 5 experiments x 3 seeds = **15 jobs**. Each runs 20M timesteps on one
`ml.c5.xlarge` spot instance. The reference job trained for 1,631 s and billed 556 s
(spot). With at most 6 running at once, the sweep takes about three waves of 30 to 35
minutes. The command, not yet run:

```bash
rl-inventory aws sweep --dir configs/experiments/round2              # 15 jobs, 6 at a time
rl-inventory experiments compare --dir configs/experiments/round2 \
    --reference-job rl-inventory-ppo-20261219-224211 --fetch
```

**Selection rule (ADR-045).** The winner is picked on the validation slice of the
training window. The reference's best validation model costs 19,294.6 at a fill rate of
0.99805. An experiment wins only if its three-seed mean costs less at a mean fill rate of
at least 0.99805. Only the winner is then evaluated on the holdout year with `--stress`,
and the before-vs-after table is added with `--before-eval` and `--after-eval`. If no
experiment qualifies, the current best stays.

## Short sweep: results

The full sweep above was not run. To keep spot runtime near 15 minutes, a reduced sweep
ran instead: `configs/experiments/round2-short/`, the same five experiments at **6M
timesteps and one seed** (20261209), plus a `control` run of `configs/ppo.yaml` at the
same budget. The 20M-step reference is not comparable at 6M, so the control is the
reference:

```bash
rl-inventory aws sweep --dir configs/experiments/round2-short
rl-inventory experiments compare --dir configs/experiments/round2-short \
    --reference-job rl-inventory-round2-short-control-s1-20261220-002530 --fetch
```

Validation slice of the training window, best validation model of each run:

| Experiment | Cost | Fill rate | Floor breaches | Saving vs control | Train / billed (s) |
| --- | --- | --- | --- | --- | --- |
| control | 20,570.2 | 0.9981 | 18 | - | 581 / 222 |
| ent-coef-0001 | 20,076.9 | 0.9975 | 32 | +2.4% | 596 / 227 |
| excess-cover | 19,472.2 | 0.9955 | 86 | +5.3% | 566 / 214 |
| gamma-095 | 20,676.9 | 0.9972 | 25 | -0.5% | 586 / 217 |
| lr-1e-3 | 22,523.3 | 0.9973 | 30 | -9.5% | 621 / 230 |
| lr-constant | 20,030.1 | 0.9974 | 13 | +2.6% | 574 / 219 |

- **No winner.** Three experiments cost less than the control, but every one has a
  lower fill rate than the control's 0.9981, so none qualifies under ADR-045. The
  20M-step job `rl-inventory-ppo-20261219-224211` stays the current best, and no
  holdout evaluation of a sweep run was made.
- **Excess-cover shaping** gave the largest saving and the most floor breaches (86
  against 18): it bought cost with service, as the diagnosis warned it might.
- **The faster learning rate** was 9.5% more expensive; the constant rate and the lower
  entropy coefficient were within about 2.5% of the control.
- **One seed at 6M steps** cannot separate differences of a few percent from seed noise.
  The six jobs trained 3,524 s and billed 1,329 s on `ml.c5.xlarge` spot.
