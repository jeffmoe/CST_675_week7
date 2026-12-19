# Training

This note covers how the shared days-of-cover policy is trained: the settings, the
SageMaker entry point, what a run writes, the metric lines CloudWatch reads, and what
the local runs showed. It implements plan Sections 3.2, 3.3 and 4.2. The holdout
comparison against the baselines (Section 4.3) belongs to `rl_inventory.evaluation`
and is not part of training.

One PPO network picks a target k in {0, ..., 21} for every store-item pair. Pairs are
grouped into *worlds*. A world is one copy of the chain that shares a warehouse and the
smoothing caps, and every world restarts on its own random date with its own drawn
settings and, sometimes, a demand shock (`SharedPolicyVecEnv`, see
`docs/design/decisions.md`). DQN is the plan's backup (Section 3.2) and takes the same
command with `training.algo=dqn`.

## Commands

```bash
rl-inventory baselines calibrate-k                    # K, once per data set
rl-inventory train --config configs/ppo.yaml          # full run
rl-inventory train --config configs/smoke.yaml        # tiny run, about 10 s on CPU
rl-inventory train --config configs/ppo.yaml --set training.ppo.ent_coef=0.005
rl-inventory plot-training results/training           # figures into results/figures
```

`train` needs a `training:` section, which `configs/base.yaml` does not have, so
always pass `--config configs/ppo.yaml` or `configs/smoke.yaml`. Each of those carries
the full section. `train` also takes `--data-dir`, `--model-dir`, `--output-dir` and
`--checkpoint-dir` (see [Folders](#folders)). `plot-training <run_dir>` reads
`reward_history.csv` from `<run_dir>` or `<run_dir>/output` and writes to
`training.figures_dir`, unless you pass `--out`.

SageMaker runs the same code through `train.py`, a shim at the root of the code bundle
(`rl_inventory.aws.sagemaker_entry`). `rl-inventory aws train` builds the bundle and
starts the job; see the Training section of `docs/aws.md`. Locally the same entry point
is `python -m rl_inventory.training.train`. It takes the same options plus every
hyperparameter as `--key value`, because SageMaker passes them that way:

```bash
python -m rl_inventory.training.train --config configs/ppo.yaml \
    --learning_rate 0.0003 --gamma 0.99 --total_timesteps 20000000 --n_worlds 8
```

## Settings

All the settings live in `training:` (`configs/ppo.yaml`) and are validated by
`TrainingConfig` in `rl_inventory.config`. The discount factor is `rl.gamma` in
`configs/base.yaml`, because the plan defines it as part of the objective (Section 2.6)
and both algorithms use it.

| Setting | `ppo.yaml` | `smoke.yaml` | Why |
| --- | --- | --- | --- |
| `algo` | `ppo` | `ppo` | Plan 3.2; `dqn` is the backup |
| `ppo.learning_rate` | 3e-4, linear decay | 1e-3, constant | Standard Adam step for PPO; the smoke run has only 10 updates |
| `rl.gamma` | 0.99 | 0.99 | Effective horizon of about 100 days (plan 2.6) |
| `ppo.gae_lambda` | 0.95 | 0.95 | Standard bias/variance trade-off for GAE |
| `ppo.n_steps` | 64 | 64 | Days collected per slot before each update |
| `ppo.batch_size` | 4096 | 960 | One rollout is 2,560 slots × 64 = 163,840 steps = 40 minibatches |
| `ppo.n_epochs` | 10 | 4 | Passes over each rollout |
| `ppo.clip_range` | 0.2 | 0.2 | PPO paper default |
| `ppo.ent_coef` | 0.01 | 0.01 | Keeps the 22-way policy exploring |
| `ppo.vf_coef`, `ppo.max_grad_norm` | 0.5, 0.5 | 0.5, 0.5 | Stable-Baselines3 defaults |
| `ppo.target_kl` | 0.02 | 0.02 | Stops an update's epochs early if the policy moves too far |
| `ppo.net_arch_pi`, `ppo.net_arch_vf` | [256, 256], [256, 256] | [64, 64], [64, 64] | Separate actor and critic |
| `world.n_worlds`, `world.items_per_world` | 8, 32 | 2, 3 | Slots = worlds × items × 10 stores |
| `world.normalize_observations` | true | true | `VecNormalize` on observations only; the reward is already scaled by mu × price |
| `total_timesteps` | 20,000,000 | 38,400 | Store-item-days; a resumed run counts the steps already done |
| `evaluation.validation_days` | 365 | 28 | Validation slice cut from the end of the training window |
| `evaluation.eval_freq_timesteps` | 2,000,000 | 7,680 | |
| `checkpoint_freq_timesteps`, `keep_checkpoints` | 1,000,000, 2 | 7,680, 2 | |

`items_per_world` draws that many items at random, without replacement, at the start
of each world-episode and runs them at every store. It keeps the VecEnv a fixed size
while training still sees the whole item sample over time. Set it to `null` to use
every item.

The DQN section (`training.dqn`) holds its own `learning_rate`,
`exploration_initial_eps` (1.0), `exploration_final_eps` (0.05),
`exploration_fraction`, `buffer_size`, `learning_starts`, `batch_size`, `train_freq`,
`gradient_steps`, `target_update_interval` and `net_arch`.

### The brief's hyperparameters

The course brief's SageMaker example sets `rl_hyperparameters = {'learning_rate':
0.01, 'gamma': 0.95, 'epsilon': 1.0}`. This project uses:

| Brief | This project | Why |
| --- | --- | --- |
| `learning_rate: 0.01` | 3e-4 with linear decay (`training.ppo.learning_rate`) | 0.01 is unstable for PPO with Adam. The clipped objective limits how far the *policy* moves per update, but not the size of each gradient step, so a step that large overshoots and the value loss diverges. 3e-4 is the usual PPO setting, and decay helps the last updates settle. |
| `gamma: 0.95` | 0.99 (`rl.gamma`) | 0.95 discounts away most costs after about 20 days. An order placed today keeps costing holding for weeks, and a stockout hurts a 365-day episode, so the plan sets 0.99, an effective horizon of about 100 days (Section 2.6). |
| `epsilon: 1.0` | No PPO setting; DQN's `exploration_initial_eps` = 1.0, decaying to 0.05 | PPO explores by sampling from its stochastic policy, with the entropy bonus `ent_coef` keeping it from collapsing too early. Epsilon-greedy belongs to DQN, where `--epsilon` maps to `training.dqn.exploration_initial_eps`. |

Gamma 0.95 and higher learning rates are tested as a sensitivity run in Prompt 13:
`--gamma 0.95` and `--learning_rate 0.001` work as written.

### Hyperparameters on the command line

`--key value` and `--key=value` both work, and hyphens count as underscores. A key is
one of:

- a dotted config path (`--training.ppo.ent_coef 0.005`);
- a name shared by both algorithms: `learning_rate`, `learning_rate_schedule` or
  `batch_size`. These go to the section of the run's `algo`, from `--algo` if given,
  else the config;
- a short name from `HYPERPARAMETER_ALIASES` in `rl_inventory.training.train`: `algo`,
  `total_timesteps`, `seed`, `device`, `demand_source`, `checkpoint_freq_timesteps`,
  `gamma`, `n_worlds`, `items_per_world`, `normalize_observations`, `validation_days`,
  `eval_freq_timesteps`, every PPO key (`gae_lambda`, `n_steps`, `n_epochs`,
  `clip_range`, `ent_coef`, `vf_coef`, `max_grad_norm`, `target_kl`, `net_arch_pi`,
  `net_arch_vf`), `epsilon`, and every DQN key.

An unknown name is an error. Values are parsed as YAML, so `--net_arch_pi "[128, 128]"`
works. `--set key=value` works too, as for every other command.

## Folders

| Folder | Option | SageMaker variable | Local default |
| --- | --- | --- | --- |
| Inputs | `--data-dir` | `SM_CHANNEL_TRAINING` | `data.processed_dir` |
| Model artifacts | `--model-dir` | `SM_MODEL_DIR` | `<run_dir>/model` |
| Logs, CSVs, figures | `--output-dir` | `SM_OUTPUT_DATA_DIR` | `<run_dir>/output` |
| Checkpoints | `--checkpoint-dir` | `/opt/ml/checkpoints` when `SM_MODEL_DIR` is set | `<run_dir>/checkpoints` |

An option beats its variable. The input folder must hold `demand_paths.parquet`, and may
hold `calibrated.yaml`, which is used when `costs.fixed_order_cost` is null. Upload both
to the training channel. Training stops with an error if K is neither set nor
calibrated.

## The training run

1. The validation slice is cut off the end of the training window: the last
   `validation_days` days before `data.split.train_end`. Training never sees those days,
   and neither ever touches the holdout year.
2. `mu` and prices come from the shortened training window.
3. The training VecEnv draws episodes with domain randomization and shocks as configured
   (plan 4.2).
4. The evaluation VecEnv runs one world of every item over the validation slice in the
   base case: no randomization, no shocks, and a fixed start.
5. Every `eval_freq_timesteps`, the deterministic policy runs `evaluation.n_episodes`
   episodes there. The result becomes the new `best_model.zip` when its mean raw cost is
   lower than the best so far *and* its fill rate is at least the best fill rate minus
   `evaluation.fill_rate_tolerance`, which is 0. This is the plan 4.3 rule, applied to
   model selection. The first evaluation is always kept.

### Resuming

Every `checkpoint_freq_timesteps`, the run saves the model, the `VecNormalize`
statistics, the DQN replay buffer and a copy of the output CSVs. A `COMPLETE` marker is
written last, so a checkpoint cut short by a spot interruption is ignored. On start, the
run resumes from the newest complete checkpoint:

- it reloads the model and statistics;
- it restores the CSVs to the checkpoint, dropping rows logged after it;
- it continues the timestep count up to `total_timesteps`.

Only the newest `keep_checkpoints` are kept. On SageMaker, set `checkpoint_s3_uri`, so
`/opt/ml/checkpoints` survives an interruption.

## Artifacts

| File | Folder | Contents |
| --- | --- | --- |
| `model.zip` | model | Final Stable-Baselines3 model |
| `vecnormalize.pkl` | model | Observation mean and variance; needed to run the model |
| `best_model.zip`, `best_vecnormalize.pkl` | model | Best validation model (above) |
| `feature_spec.json` | model | Observation features in order, from `rl_inventory.env.observation` |
| `config.yaml` | model | The resolved config, K included |
| `run_info.json` | model | Algo, timesteps, slot count, checkpoint resumed from, git SHA (`$GIT_SHA` or `git rev-parse HEAD`), seconds, and the metric definitions below |
| `reward_history.csv` | output | One row per finished world-episode |
| `evaluations.csv`, `best_state.json` | output | Validation results and the best so far |
| `tensorboard/` | output | TensorBoard logs (`tensorboard --logdir <output>/tensorboard`) |
| `figures/reward_over_time.png`, `figures/cost_and_fill_over_time.png` | output | Plots of `reward_history.csv` |

`reward_history.csv` columns:

- `timestep`, `episode` (numbered across worlds) and `world`;
- `reward`: the mean scaled return per store-item of the world's episode;
- `total_cost` (raw currency) and its three parts: `holding_cost`, `lost_sales_cost`
  and `ordering_cost`;
- `fill_rate` (chain), `worst_store_fill_rate` and `floor_breaches`;
- `orders_per_pair_week`;
- `shock` (`jump`, `drop` or empty).

The reward figure marks shock episodes with a cross, because they show up as spikes.

## Metric lines and CloudWatch

Each finished world-episode logs one line, and each validation run logs one more:

```text
METRIC episode=12 reward=-0.8421 cost=123456.7 fill_rate=0.9412 worst_fill=0.9013 breaches=0
EVAL timestep=2000000 cost=118022.4 fill_rate=0.9530 worst_fill=0.9120
```

The format is fixed. These are the SageMaker `metric_definitions`, from
`METRIC_DEFINITIONS` in `rl_inventory.training.callbacks`. A test checks that this
table matches the code.

| Name | Regex |
| --- | --- |
| `train:episode` | `METRIC episode=([0-9]+) ` |
| `train:reward` | `METRIC episode=[0-9]+ reward=(-?[0-9]+(?:\.[0-9]+)?) ` |
| `train:cost` | `METRIC .* cost=(-?[0-9]+(?:\.[0-9]+)?) ` |
| `train:fill_rate` | `METRIC .* fill_rate=(-?[0-9]+(?:\.[0-9]+)?) ` |
| `train:worst_fill_rate` | `METRIC .* worst_fill=(-?[0-9]+(?:\.[0-9]+)?) ` |
| `train:floor_breaches` | `METRIC .* breaches=([0-9]+)` |
| `validation:cost` | `EVAL timestep=[0-9]+ cost=(-?[0-9]+(?:\.[0-9]+)?) ` |
| `validation:fill_rate` | `EVAL .* fill_rate=(-?[0-9]+(?:\.[0-9]+)?) ` |
| `validation:worst_fill_rate` | `EVAL .* worst_fill=(-?[0-9]+(?:\.[0-9]+)?)` |

`train:cost` cannot match `fill_rate=` by mistake, because the pattern needs a space
before `cost=`. Pass the list to the estimator as `metric_definitions=METRIC_DEFINITIONS`.

## Local results

These runs use synthetic data, not M5. They show that the code runs end to end. They
say nothing about how PPO will do on the real data.

**Smoke run.** I ran `rl-inventory train --config configs/smoke.yaml` on synthetic demand
paths: 9 items × 10 stores over the M5 dates, from `tests/fixtures/panel_factory.py`,
with K calibrated to 0.178. It trained 38,400 timesteps (44 world-episodes) in about
10 s, and wrote every artifact above. The reward curve is mostly flat:

- **Episodes.** 7 of the 44 episodes had a shock, and two demand jumps (episodes 6 and
  35) are the large dips.
- **Trend.** Leaving shocks out, the mean reward was −0.284 over the first 10 episodes
  and −0.234 over the last 10. Mean cost went from 322 to 258.
- **Fill rate.** The chain fill rate stayed at 0.9995.
- **Floor breaches.** There was one, in total.
- **Validation.** The best validation model came from the second of five evaluations:
  cost 957 at fill rate 0.998. A later evaluation cost a little less (952), but at a
  lower fill rate (0.995), so the rule did not take it.

Ten PPO updates is too few to call this a learning trend. The smoke run checks the
pipeline; it does not show that PPO learns.

**Learning sanity check.** The slow test `test_ppo_learns_deterministic_demand` uses this
setup:

- **Demand.** Constant and deterministic: 1, 3 and 6 units a day for three items at two
  stores. The forecast equals demand, which equals mu.
- **Simulator.** Lead time 2 with no late orders, an unlimited warehouse, no smoothing,
  no randomization, no shocks, and K = 0.
- **Base-stock reference.** With mu equal to the forecast, a constant k is base-stock
  with S = k × mu. The tuned base-stock is therefore the cheapest constant k on the
  evaluation episode, which is k = 3: cover for the 2-day lead time plus today.

The test keeps the smoke settings, with these changes:

- 100-day episodes (the plan's horizon);
- `ent_coef` 0.001 and `n_epochs` 10;
- 230,400 timesteps, about 60 s.

On one 100-day evaluation episode (seed 3), the costs were:

| Policy | Cost |
| --- | --- |
| Uniformly random k | 88.0 |
| PPO (deterministic) | 20.3 |
| Tuned base-stock (k = 3) | 1.4 |

PPO closes 78% of the gap between random and base-stock, and the test requires at least
70%. It does not reach the optimum. It settles at k = 6 for most pairs: three extra days
of cover, with no lost sales. A cost ratio would be misleading as the tolerance, because
the optimum holds almost nothing (k = 4 already costs 7.6, five times k = 3). That is why
the test uses the share of the gap closed.

The earlier tries are worth recording. With the unchanged smoke settings and 28-day
episodes, PPO drifted to k = 21 and did no better than random (25.1 against 24.2). An
order-up-to action that is set too high is sticky. Once the inventory position is above
k × mu, a lower k orders nothing, and the cost of the extra stock shows up only as small,
delayed holding. The 0.01 entropy bonus kept sampling high k's that stuck. On the real
data, look for the same failure: training reward that falls while the fill rate stays at
1.0.
