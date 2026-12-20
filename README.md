# Applying Reinforcement Learning (RL) to Optimize Retail Inventory Management

[![CI](https://github.com/jeffmoe/CST_675_week7/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jeffmoe/CST_675_week7/actions/workflows/ci.yml)

Applying reinforcement learning to retail inventory replenishment. One shared PPO policy
sets a daily days-of-cover target for every store-item pair in a multi-store chain, with
a fixed 90% fill-rate floor and supplier smoothing rules outside the learned policy.
Walmart's M5 sales data is the running example. The design is in
[docs/design/plan.md](docs/design/plan.md). The course brief is not part of the
repository.

## Results (release 1.0.0)

On the held-out year (2015-05-24 to 2016-05-22, 180 items at 10 stores, 10 paired
replications), **PPO cost 21.3% more than the best baseline**, a forecast newsvendor:
19,762.6 against 16,293.7, at a slightly higher fill rate (0.9983 against 0.9971). It
beat base-stock, (s,S) and capped base-stock by 43% to 53%, and with its shock fallback
it cost 30.5% less than the newsvendor when demand shocks were injected. The deployment
gate (Gate B) failed in all 9 category and velocity segments, so by the plan's own rule
the chain keeps the newsvendor. Full results: [docs/report/report.md](docs/report/report.md)
and [docs/model_card.md](docs/model_card.md).

## Architecture

```mermaid
flowchart LR
    m5["M5 data<br/>(Kaggle)"] --> prep["data prepare<br/>validate, sample"]
    prep --> dec["decensor"] --> dem["demand fit<br/>Gate A"]
    dem --> sim["Simulator<br/>allocation floor + smoothing"]
    sim --> base["Baselines<br/>calibrate-k, tune"]
    sim --> train["PPO training<br/>SageMaker spot"]
    train --> cw["CloudWatch<br/>metrics"]
    train --> eval["evaluate<br/>holdout, stress, Gate B"]
    base --> eval
    train --> ep["SageMaker endpoint<br/>deploy, test, delete"]
    eval --> rep["report build<br/>model card"]
    ep --> rep
```

Every learned decision passes through two fixed rules the policy cannot change: the
allocation floor and the supplier smoothing cap (plan 2.4).

> [!WARNING]
> **AWS cost.** SageMaker training jobs, notebook instances and especially inference
> endpoints bill while they exist, whether or not they are used. After any AWS run,
> check what is left and remove it:
>
> ```bash
> scripts/aws_status.sh --profile <p> --region <r>
> scripts/deprovision.sh --profile <p> --region <r>              # everything
> scripts/deprovision.sh --profile <p> --region <r> --keep-data  # compute only
> ```
>
> See [docs/aws.md](docs/aws.md) and its
> [final teardown checklist](docs/aws.md#final-teardown-checklist).

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/design/plan.md](docs/design/plan.md) | The design: MDP, algorithm choice, gates, ethics |
| [docs/design/decisions.md](docs/design/decisions.md) | Architecture decision records (ADR-001 onward) |
| [docs/data.md](docs/data.md) | Data card: M5 source, terms, columns, processing |
| [docs/demand.md](docs/demand.md) | De-censoring, the demand model and Gate A |
| [docs/training.md](docs/training.md) | PPO training, hyperparameters and metrics |
| [docs/evaluation.md](docs/evaluation.md) | Holdout evaluation, stress tests, Gate B, H1 to H5 |
| [docs/aws.md](docs/aws.md) | AWS stack, SageMaker training, endpoint, notebook, teardown |
| [docs/experiments/round-2-diagnosis.md](docs/experiments/round-2-diagnosis.md) | Tuning round 2: diagnosis and results |
| [docs/report/report.md](docs/report/report.md) | The implementation report ([how it is built](docs/report/README.md)) |
| [docs/model_card.md](docs/model_card.md) | Intended use, metrics, fairness, limitations |
| [docs/runbook.md](docs/runbook.md) | Shadow-mode operation, kill switch, alerts, retraining |
| [docs/reproduce.md](docs/reproduce.md) | Reproducing the results, locally and on SageMaker |
| [docs/security.md](docs/security.md) | Scans, findings and accepted risks |
| [docs/ci-cd.md](docs/ci-cd.md) | CI jobs, branch protection, releases |
| [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) | How to contribute; what changed |

## Quickstart

Needs Python 3.10 to 3.12 and GNU make.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
make install                       # pinned deps + editable package + git hooks
make check                         # lint, format check, mypy, tests with coverage gate
rl-inventory --help
make reproduce-local --dry-run     # the 12 local pipeline steps (docs/reproduce.md)
make reproduce-local               # run them on the smoke config, about 4 minutes
```

On Windows, make is not installed by default: `winget install ezwinports.make` provides
it, and Git Bash runs the Makefile as written.

Configuration lives in [configs/base.yaml](configs/base.yaml). Layer an override file
and dotted keys on top (later wins):

```bash
rl-inventory train --config configs/smoke.yaml --set env.floor=0.95 --set costs.goodwill_beta=1
```

| Target | What it does |
| --- | --- |
| `make install` | Install `requirements/dev.txt`, the package (editable) and pre-commit hooks |
| `make lint` / `make format` / `make format-check` | Ruff lint, apply formatting, check formatting |
| `make typecheck` | `mypy --strict` on `src/` and `scripts/` |
| `make test` | Fast tests, coverage must be at least 85% |
| `make test-slow` | Tests marked `slow` |
| `make check` | lint (with citation, doc-link and tracked-file checks) + format-check + typecheck + test |
| `make reproduce-local` | Download to report build on the smoke config, into `results/reproduce/` (`-n` lists the steps) |
| `make ci-local` | Every CI job's commands, locally (needs network for pip-audit) |
| `make hygiene` | Scan this branch's commits for AI attribution (`HYGIENE_BASE=main`) |
| `make lock` | Regenerate the lock files |
| `make security` | bandit and pip-audit (needs network; not part of `check`) |
| `make ci-secrets` | gitleaks over the whole git history (needs `gitleaks`) |
| `make sbom` | CycloneDX SBOM of the runtime lock |
| `make clean` | Remove caches, build output and `reports/` |

## Data

The M5 files come from Kaggle and need an API token in `~/.kaggle/kaggle.json` plus
the competition rules accepted. Then:

```bash
rl-inventory data download   # data/raw/, verified against data/raw/MANIFEST.json
rl-inventory data prepare    # partitioned Parquet in data/processed/
rl-inventory data validate   # schema and invariant checks
rl-inventory data sample     # stratified item sample (mode: smoke | sample | full)
```

[docs/data.md](docs/data.md) is the data card: source, terms, columns, processing rules
and assumptions (one supplier per department). Data is never committed.

## Demand model

After `rl-inventory data sample`, three steps turn sales into demand the simulator can
sample (plan Sections 1.4, 4.1 and 8):

```bash
rl-inventory decensor        # flag likely stockouts, impute demand; decensor_report.json
rl-inventory demand fit      # LightGBM Tweedie mean + negative binomial dispersion;
                             # data/processed/demand_paths.parquet, forecast_metrics.json
rl-inventory demand gate-a   # simulated vs held-out demand; exits 3 if Gate A fails
```

Each step works on the items of the active sample mode (`--config configs/smoke.yaml`
for the small one). Reports go to `results/demand/`. [docs/demand.md](docs/demand.md)
describes the method, the outputs and the known limitations.

## Simulator

`rl_inventory.env` simulates the daily cycle of plan Section 2.1 for N store-item pairs
at once, with numpy. It reads `demand_paths.parquet` as a panel (`panel_from_paths`),
draws an episode with domain randomization and optional shocks (`draw_scenario`), and
steps `InventoryEngine` one day at a time. `SingleStoreItemEnv` wraps one pair as a
gymnasium environment with `Discrete(22)` actions (days of cover).

```python
import numpy as np
import pandas as pd
from rl_inventory.config import load_config
from rl_inventory.env.engine import EngineInputs, EngineSettings, InventoryEngine
from rl_inventory.env.observation import build_feature_spec
from rl_inventory.env.panel import panel_from_paths
from rl_inventory.env.scenario import draw_scenario, history_days

config = load_config()
paths = pd.read_parquet("data/processed/demand_paths.parquet")  # rl-inventory demand fit
panel = panel_from_paths(paths, config.data.split.train_start, config.data.split.train_end)
rng = np.random.default_rng(config.seed)
scenario = draw_scenario(panel, config, rng)
engine = InventoryEngine(
    EngineInputs.from_panel(panel, scenario, history_days(config)),
    scenario.params,
    EngineSettings.from_config(config),
    build_feature_spec(config),
    rng,
)
while not engine.done:
    obs = engine.observe()  # (N, features), scaled by mu
    engine.step(rng.integers(0, 22, panel.n_pairs))
print(engine.fill_rate(), engine.trace.total_cost.sum())
```

### Allocation, smoothing and the shared-policy VecEnv

Two fixed rules (plan 2.4) sit outside the learned policy, so retraining cannot change
them. `WarehouseAllocator` (`rl_inventory.env.allocation`) splits each item's warehouse
stock (`warehouse_fill_rate` x requests) across stores, floors first, and logs a
`FloorShortfall` when the floors do not fit. `SupplierSmoother`
(`rl_inventory.env.smoothing`) then keeps each supplier's rolling 7-day total within
+/-`env.smoothing.cap` of the week before and logs a `FloorBreach` when that pushes a
store below its floor. Both plug into `InventoryEngine` (`allocate=`, `smooth=`).

`SharedPolicyVecEnv` (`rl_inventory.env.coupled_env`) is a Stable-Baselines3 `VecEnv`
with one slot per world x item x store, so one PPO policy acts for every pair. The slots
of a world share the warehouse and suppliers, step together and reset together after
`episode_length` days; `world_metrics` at the end holds cost by component, fill rate per
store and of the worst store, floor events, orders per pair-week and SNAP vs non-SNAP
fill rates.

```python
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from rl_inventory.env.coupled_env import SharedPolicyVecEnv

env = VecNormalize(SharedPolicyVecEnv(panel, config, n_worlds=3))  # panel: item x store grid
PPO("MlpPolicy", env, n_steps=64, seed=config.seed).learn(10_000)
```

Choices the plan leaves open (rounding, starting stock, record noise, reward scaling,
how the smoothing band spreads a drop and others) are recorded in
[docs/design/decisions.md](docs/design/decisions.md).

## Baselines

`rl_inventory.policies` holds the four baselines of plan 3.4, behind one `Policy`
interface that returns requested units: base-stock, (s,S), capped base-stock and a
forecast newsvendor. `FallbackPolicy` is the tuned base-stock policy of plan 4.5.
Every policy's orders pass through the same allocation and smoothing rules as PPO's
(`InventoryEngine.step_quantities`).

```bash
rl-inventory baselines calibrate-k   # K so tuned (s,S) orders ~2x/week -> configs/calibrated.yaml
rl-inventory baselines tune          # per-pair parameters -> results/baselines/params.parquet
rl-inventory baselines simulate --policy ss --period holdout   # -> results/baselines/*.json
```

Tuning searches grids in days of cover (`baselines.tuning`) on the training window,
with the same demand and lead-time draws for every candidate, and caches the result
under a hash of the config and the demand paths. `tune` and `simulate` read K from
`configs/calibrated.yaml` while `costs.fixed_order_cost` is null. On a smoke-sized
synthetic panel (9 items x 10 stores), calibrate-k and tune together took about
30 seconds on a laptop.

## Training

`rl-inventory train` trains one PPO policy for every store-item pair (plan 3.3, 4.2).
`python -m rl_inventory.training.train` is the same run as a SageMaker entry point.

```bash
rl-inventory train --config configs/smoke.yaml   # tiny run, about 10 s on CPU
rl-inventory train --config configs/ppo.yaml --set training.ppo.ent_coef=0.005
rl-inventory plot-training results/training      # -> results/figures/*.png
```

A run writes `model.zip`, `vecnormalize.pkl`, `best_model.zip`, `feature_spec.json`,
the resolved config and `run_info.json` (with the git SHA), plus `reward_history.csv`,
TensorBoard logs and one `METRIC ...` line per episode for CloudWatch. It resumes from
its newest checkpoint. Settings, the mapping from the brief's `learning_rate 0.01`,
`gamma 0.95` and `epsilon 1.0`, the metric regexes and the local results are in
[docs/training.md](docs/training.md).

## Evaluation

`rl-inventory evaluate` scores PPO, guarded PPO, the four tuned baselines and the
Hybrid on the holdout year, the only command that reads it (plan 4.3 to 4.5, 7).

```bash
rl-inventory evaluate --config configs/smoke.yaml \
    --model results/training/model --run-id smoke --stress --replications 10
```

It runs paired replications with common random numbers and reports means with 95%
intervals. It covers the plan 2.7 stress scenarios, the shock detector and fallback,
Gate B per segment (`gate_b.json` and the Hybrid's segment table), H1 to H5,
permutation feature importance and ten figures, all summarised in
`results/eval/<run_id>/summary.md`. Why fill rate replaces "accuracy", every metric
and the gate rules are in [docs/evaluation.md](docs/evaluation.md).

## AWS

[docs/aws.md](docs/aws.md) describes the smallest AWS footprint that covers the brief,
as one CloudFormation stack (`infra/stack.yaml`):
- an S3 bucket;
- a least-privilege SageMaker execution role;
- a notebook instance that stops itself after 60 idle minutes;
- optionally, a GitHub OIDC training role and a monthly budget.

```bash
scripts/provision.sh --profile dev --budget-email you@example.com   # writes .env.aws
scripts/aws_status.sh --profile dev                                  # what is running
scripts/deprovision.sh --profile dev --dry-run                       # then without it
```

Teardown removes jobs, endpoints, models, the notebook, the bucket contents and the
stack. It verifies that nothing billable remains, and exits 1 if anything does. The
tests run against moto only, never against a real account.

Training runs as a SageMaker job on the AWS-managed PyTorch CPU image, with
Stable-Baselines3 in script mode, managed spot and checkpoints in S3. The built-in RL
estimator is frozen at Ray 1.6; see ADR-041.

```bash
rl-inventory aws train --config configs/smoke.yaml --dry-run   # what would run; no AWS calls
rl-inventory aws train --config configs/smoke.yaml             # upload data, train, stream logs
rl-inventory aws monitor --job <job>                           # status, spot saving, CloudWatch
rl-inventory aws fetch --job <job>                             # model and outputs locally
```

Brief Step 3 deploys the policy to an `ml.m5.large` endpoint, checks that its answers
equal the local model's, records latency, and deletes the endpoint, its config and the
model in one command (about 8 to 15 minutes of endpoint time). Requests that lack inputs
or are stale get the base-stock order instead (plan 4.5); see ADR-042.

```bash
rl-inventory aws deploy-eval --job <job> --config configs/ppo.yaml --samples 200
```

`notebooks/rl_inventory_sagemaker.ipynb` runs brief Steps 1 to 4 on the notebook
instance:
- the environment;
- the hyperparameters;
- training and CloudWatch monitoring;
- evaluation;
- the endpoint;
- retraining;
- clean-up.

Its cells call `rl_inventory.notebook`. With `DRY_RUN=1` it runs anywhere without AWS
(`make ci-notebook`). See the Notebook section of [docs/aws.md](docs/aws.md).

## CI/CD

CI/CD (GitHub Actions), the `ci-pass` gate, branch protection and releases are
described in [docs/ci-cd.md](docs/ci-cd.md).

Tests marked `aws` need real credentials and are skipped unless `RUN_AWS_TESTS=1`.

## Project map

| Module | Responsibility | Plan section |
| --- | --- | --- |
| `rl_inventory.config` | Typed config, YAML loading and overrides | 2.3 to 2.7 |
| `rl_inventory.cli` | `rl-inventory` entry point | all |
| `rl_inventory.data` | M5 download, prepare, validate, sample, train/holdout split | 1.3, 2.2, 4.1 |
| `rl_inventory.demand` | De-censoring, probabilistic demand model and Gate A | 1.4, 4.1, 8 |
| `rl_inventory.env` | Simulator, allocation and smoothing rules, shared-policy VecEnv | 2.1 to 2.7, 3.3, 4.2 |
| `rl_inventory.policies` | Policy interface, baselines, tuning, K calibration | 2.7, 3.4, 4.5 |
| `rl_inventory.training` | Shared PPO policy, checkpoints, metrics, plots | 3.2, 3.3, 4.2 |
| `rl_inventory.evaluation` | Holdout runs, metrics, stress tests, shock fallback, Gate B, hypotheses, figures | 4.3 to 4.5, 7 |
| `rl_inventory.aws` | Stack provisioning, status, teardown; training jobs and monitoring; serving handlers and deploy-eval | assignment Steps 1 to 3 |
| `rl_inventory.notebook` | The SageMaker notebook's run context, sections and HTML export | assignment Steps 1 to 4 |
| `rl_inventory.experiments` | Experiment files, `aws sweep`, `experiments compare` | 4.2, 4.3 |
| `rl_inventory.report` | `report build`: the implementation report from the result files | assignment Step 4 |

Other folders: `configs/` (YAML), `scripts/` (bash scripts and git hooks), `infra/`
(CloudFormation), `notebooks/` (outputs stripped on commit), `tests/{unit,integration,fixtures}`,
`results/` (generated, git-ignored). `data/` is git-ignored and holds the M5 download.

## Dependency notes

### Lock files

`requirements/runtime.txt` and `requirements/dev.txt` are produced by
[uv](https://docs.astral.sh/uv/) (`uv pip compile --universal`), so one file covers
Linux, macOS and Windows on Python 3.10+. Regenerate after editing dependencies in
`pyproject.toml`:

```bash
make lock
# which runs:
# uv pip compile pyproject.toml --universal --python-version 3.10 -o requirements/runtime.txt
# uv pip compile pyproject.toml --universal --python-version 3.10 --extra dev -o requirements/dev.txt
```

PyTorch is the CPU build. `[tool.uv.sources]` takes `torch` only from
`https://download.pytorch.org/whl/cpu` (the `+cpu` wheels on Linux and Windows; macOS
wheels are CPU-only already). Install the lock files with
`pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/dev.txt`,
as `make install` does. The index URL is not written into the files on purpose: a
`--index-url` line inside a requirements file makes pip drop a command-line
`--extra-index-url`.

### SageMaker SDK pin: `sagemaker>=2.257,<3`

Version 3 of the SageMaker Python SDK replaced the framework estimator classes
(`sagemaker.pytorch.PyTorch` and friends) and `Estimator.deploy()` with the unified
`ModelTrainer` and `ModelBuilder` APIs. The assignment's workflow
(`rl_estimator.fit(...)`, `rl_estimator.deploy(initial_instance_count=1, instance_type="ml.m5.large")`)
is the v2 API, so the project stays on v2. Checked against 2.257.9, the latest 2.x on
PyPI as of 2026-12-18: `sagemaker.pytorch.PyTorch` imports and has `.deploy()`. The v2
SDK prints a deprecation warning on import (set `SAGEMAKER_SUPPRESS_V2_WARNING=1` to
silence it). Moving to v3 is future work.

### SageMaker PyTorch container Python versions

Code must also run inside the AWS-managed SageMaker PyTorch containers, which is why
`requires-python` is `>=3.10`. The image registry bundled with SDK 2.257.9 lists:

| PyTorch | Training image | Inference image |
| --- | --- | --- |
| 2.4.0, 2.5.1 | py311 | py311 |
| 2.6.0 | py312 | py312 |
| 2.7.1, 2.8.0 | py312 | not listed |

AWS's Deep Learning Containers docs list newer images that the SDK does not know:
- PyTorch 2.10 on Ubuntu, Python 3.13;
- PyTorch 2.11 to 2.15 on Amazon Linux 2023, Python 3.12.

Training jobs use `pytorch:2.15.0-cpu-amzn2023-sagemaker`, passed as a full
`image_uri` (ADR-041). The endpoint uses the inference image 2.6.0 with py312, the last
CPU inference image (ADR-042). Target **Python 3.12** for SageMaker jobs.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes reach `main` only through pull requests.

## License

MIT, see [LICENSE](LICENSE).
