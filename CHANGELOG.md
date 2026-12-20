# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-19

First release. One shared PPO policy sets a daily days-of-cover target for every
store-item pair, inside a fixed 90% fill-rate floor and a ±25% supplier smoothing cap,
trained and served on AWS SageMaker and compared with four classical baselines on the M5
holdout year. On that year PPO cost 21.3% more than the forecast newsvendor at a slightly
higher fill rate, and Gate B failed in all 9 segments, so the chain keeps the newsvendor
(`docs/model_card.md`).

Merged features:

- Repository scaffold, CI (lint, typecheck, tests, security, infra-lint, commit
  hygiene, `ci-pass` gate) and CD (#1).
- M5 data pipeline: download, prepare, validate, stratified sample (#20, #32).
- De-censoring, the LightGBM demand model and Gate A (#21).
- Inventory simulator with domain randomisation and shocks (#23); the allocation floor,
  supplier smoothing and the shared-policy `VecEnv` (#24).
- Four tuned baselines and K calibration (#25).
- PPO training with checkpoints and CloudWatch metrics (#26).
- Holdout evaluation, stress tests, shock fallback, Gate B and H1 to H5 (#27).
- Minimal AWS stack with provisioning, status and teardown (#28).
- SageMaker training jobs (#29), the deploy, test and delete endpoint run (#30) and the
  SageMaker notebook (#31).
- Tuning round 2: reward refinements, sweeps and run comparison (#33).
- The template-driven implementation report and the citation checker (#34).
- Release readiness: security scans, SBOM, local reproduction, model card and runbook
  (this release).

### Added

- Release readiness (`chore/release-readiness`):
  - Secret scanning with gitleaks: a pre-commit hook for staged changes and a `secrets`
    CI job (`make ci-secrets`) over every commit on every ref, with a pinned,
    checksummed release.
  - `scripts/ci/check_tracked_files.py`: fails when git tracks `data/`, `results/`,
    model binaries, `.env*` (such as `.env.aws`), `kaggle.json`, Kaggle's
    `access_token` or key files. Run by `make lint` and the CI lint job.
  - `scripts/ci/check_doc_links.py`: every relative link in `README.md`,
    `CONTRIBUTING.md`, `CHANGELOG.md` and `docs/` points to a tracked file or folder,
    and every `#anchor` to a heading. Run by `make lint` and the CI lint job.
  - CycloneDX SBOM of `requirements/runtime.txt` (`make sbom`), attached to every
    GitHub Release by `cd.yml`; `cyclonedx-bom` dev dependency.
  - `make reproduce-local` (`scripts/reproduce.py`): download, prepare, validate,
    sample, decensor, demand fit, Gate A, calibrate-k, tune, train, evaluate and report
    build on the smoke config, into `results/reproduce/`, stopping at the first failure;
    `make reproduce-local --dry-run` lists the steps.
  - `report.aws_inputs` (default true): false builds the report without the SageMaker
    job summary, CloudWatch metrics and endpoint test, and the template states which
    parts are left out. The template also follows the sweep being absent and the Gate A
    result.
  - `docs/reproduce.md`, `docs/model_card.md`, `docs/runbook.md`, `docs/security.md`,
    and a final teardown checklist in `docs/aws.md`. The README has a CI badge, an
    architecture diagram, the results headline and an index of every document.
  - `requirements/audit-exceptions.txt`: the two Python 3.10 pins with no installable
    fix, left out of pip-audit (`docs/security.md`).
- Implementation report (`docs/evaluation-report`):
  - `rl-inventory report build --config configs/report.yaml [--docx]`
    (`rl_inventory.report`): renders `docs/report/report.md.j2` from the evaluation,
    training, endpoint, demand and sweep result files, copies the figures it places to
    `docs/report/figures/`, and fails, writing nothing, on any missing file, value or
    figure. `--docx` writes `docs/report/report.docx` with APA 7 styles through pandoc,
    or python-docx without it (ADR-046).
  - `docs/report/report.md.j2` and the generated `report.md`, figures and
    `README.md`.
  - `scripts/check_citations.py`: APA 7 in-text citations against the reference list,
    "et al." and two-author rules, alphabetical order, no `TODO-CITE`, optional
    `--sources` and `--docx` (hanging indents). Run by `make lint` and the CI lint job;
    `make citations` adds the source list and the Word file.
  - `report` config section (`configs/report.yaml`); `jinja2` runtime dependency and
    `python-docx` dev dependency.
  - `rl-inventory aws fetch` writes `job_summary.json`; `experiments compare` writes
    `comparison.json`.
  - `configs/experiments/round2-short/`: the round 2 experiments at 6M timesteps and one
    seed, with a `control` run; results in `docs/experiments/round-2-diagnosis.md`.

- Tuning round 2 (`exp/tuning-round-2`):
  - `reward.floor_breach_penalty` and `reward.excess_cover_penalty` (with
    `reward.excess_cover_days`): optional training-only shaping terms, 0 by default, in
    `rl_inventory.env.shaping`. Evaluation and validation keep the raw plan 2.6 cost
    (ADR-044).
  - `rl-inventory aws sweep --dir configs/experiments/<sweep>`: one spot job per
    experiment and seed, named `<project>-<sweep>-<experiment>-s<n>-<time>`, tagged by
    experiment and seed, at most `experiments.max_parallel` at once; started jobs are
    recorded in `results/experiments/<sweep>/sweep.json` (ADR-045).
  - `rl-inventory experiments compare`: `comparison.md` and overlaid reward and
    validation-cost curves; picks the winner on the training-window validation slice,
    never the holdout; `--before-eval`/`--after-eval` add the holdout before-vs-after
    table for the winner.
  - `configs/experiments/round2/*.yaml` and `docs/experiments/round-2-diagnosis.md`.
  - `experiments` config section; `LaunchArgs.job_name` and `LaunchArgs.tags`.
- Repository scaffold: `rl_inventory` package (src layout, hatchling), pinned lock
  files generated with uv, Makefile, pre-commit hooks, and contributor docs.
- Typed configuration (`rl_inventory.config`) for the plan's Section 2.3 to 2.7
  assumptions, loaded from `configs/base.yaml` with an optional override file and
  dotted CLI overrides.
- `rl-inventory` CLI with stub subcommands `data`, `decensor`, `train`, `evaluate`,
  `deploy` and `teardown`.
- `reject-ai-trailers` commit-msg hook.
- GitHub Actions CI (`ci.yml`) with lint, typecheck, test (Python 3.10 and 3.11),
  security, infra-lint and PR commit-hygiene jobs, behind a single `ci-pass` gate.
- CD (`cd.yml`): build and `twine check` on `main`; GitHub Release from the matching
  CHANGELOG section on `vX.Y.Z` tags.
- `scripts/setup_branch_protection.py` (ruleset with classic-protection fallback,
  squash-only merges), `scripts/ci/check_commit_hygiene.py`,
  `scripts/ci/changelog_section.py`, Dependabot config and `docs/ci-cd.md`.
- `make ci-local`, `make hygiene` and per-job `ci-*` targets.
- M5 data pipeline in `rl_inventory.data`, run with
  `rl-inventory data download | prepare | validate | sample`: idempotent Kaggle
  download checked against `data/raw/MANIFEST.json`; a long table partitioned by store
  with calendar, state SNAP flag, weekly price, `price_change_vs_4wk` and
  `supplier_id` (= department, an assumption); schema and invariant validation that
  raises `DataValidationError` with every failure; velocity segments and a stratified
  item sample by category x segment (`smoke`, `sample` and `full` modes); and a
  date-based train/holdout split.
- `docs/data.md` data card and an M5-shaped test fixture (`tests/fixtures/m5_factory.py`).
- Demand model in `rl_inventory.demand`, run with `rl-inventory decensor`,
  `rl-inventory demand fit` and `rl-inventory demand gate-a`: stockout detection on
  zero-sales runs (`exp(-lambda * r) < p_threshold`), imputation from the same item at
  comparable stores with a threshold sensitivity report; a global LightGBM Tweedie
  model with per-series negative binomial dispersion, `sample_demand`, exported
  `demand_paths.parquet` and holdout metrics against a seasonal-naive baseline; and
  Gate A (weekly MAPE by category, KS per velocity segment, SNAP-day uplift), which
  exits 3 on failure.
- `docs/demand.md` method card and a synthetic demand fixture with planted stockouts
  (`tests/fixtures/demand_factory.py`).
- Inventory simulator in `rl_inventory.env`: cost rates and daily cost by component
  (`costs`); a demand-path panel (`panel`); a vectorised `InventoryEngine` that runs the
  plan's daily cycle with a days-of-cover order rule, an allocation hook, random late
  deliveries, optional inventory record noise and a per-day trace; a documented,
  serialisable observation `FeatureSpec` (`observation`); episodes with domain
  randomization and demand shocks (`scenario`); and the gymnasium environment
  `SingleStoreItemEnv` with a reward scaled by `mu * price`.
- `docs/design/decisions.md` records the choices the plan leaves open.
- Fixed allocation and smoothing rules (plan 2.4) in `rl_inventory.env`:
  `WarehouseAllocator` gives each store its floor
  `min(q, max(0, floor * D_hat^(L+1) - IP))`, splits the rest by remaining request and
  scales floors down with a logged `FloorShortfall` when stock is short, all in whole
  units by largest remainder; `SupplierSmoother` keeps each supplier's rolling 7-day
  total within +/-cap of the week before, scaling excess down and spreading a drop over
  the next week within 21 days of cover, with a 14-day warm-up, per-supplier
  `cap_lifted` and a logged `FloorBreach`.
- `SharedPolicyVecEnv` (`rl_inventory.env.coupled_env`), a Stable-Baselines3 `VecEnv`
  over `n_worlds x n_items x n_stores` slots with shared rules per world, auto-reset,
  `terminal_observation`, per-world metrics (`rl_inventory.env.metrics`) and a floor
  proxy report (plan 2.7). Slow tests train PPO for two updates on it and time a
  365-day rollout of 3 worlds x 30 items x 10 stores.
- Baseline policies in `rl_inventory.policies`: a `Policy` protocol returning units
  with a `PolicyContext` (IP, forecasts, costs), `DaysOfCoverPolicy`, `BaseStock`,
  `SsPolicy`, `CappedBaseStock`, `ForecastNewsvendor` (negative binomial lead-time
  quantile by moment matching) and `FallbackPolicy`; per-pair tuning on the training
  window with common random numbers, joblib and a params cache keyed by config hash;
  K calibration by log-scale bisection on the median-velocity item; and
  `rl-inventory baselines calibrate-k | tune | simulate`.
- PPO training in `rl_inventory.training`, run with `rl-inventory train --config
  configs/ppo.yaml` or as the SageMaker entry point `python -m
  rl_inventory.training.train`: SageMaker-style `--key value` hyperparameters and
  `SM_*` folders; separate actor and critic, observation-only `VecNormalize`, linear
  learning-rate decay; DQN as the plan 3.2 backup; a validation slice cut from the end
  of the training window, keeping `best_model.zip` by cost at an equal or higher fill
  rate; checkpoints that resume after a spot interruption; `reward_history.csv`, fixed
  `METRIC`/`EVAL` log lines with CloudWatch metric definitions, TensorBoard logs; and
  `rl-inventory plot-training <run_dir>` (`reward_over_time.png`,
  `cost_and_fill_over_time.png`). `configs/ppo.yaml`, a smoke `training` section in
  `configs/smoke.yaml`, and `docs/training.md`, which maps the brief's hyperparameters
  to the project's. A slow learning-sanity test checks PPO against random and tuned
  base-stock on deterministic demand.
- Holdout evaluation in `rl_inventory.evaluation`, run with `rl-inventory evaluate
  --model <path> --run-id <id> [--stress] [--replications R]`: PPO, PPO with the shock
  fallback, the four tuned baselines and the Hybrid over R paired replications with
  common random numbers; means and 95% t intervals for every metric and paired
  differences against the best baseline. Metrics include cost and its parts,
  cumulative reward, chain, per-store and worst-store fill rate, floor breaches and
  shortfall events, orders per pair-week, the SNAP fill-rate gap per store, per-segment
  results and action diagnostics. Also: the plan 2.7 one-at-a-time stress scenarios;
  a shock detector (N days outside the forecast's 80% interval, or missing or stale
  inputs, switch a pair to the fallback and lift its supplier's cap; M normal days
  switch it back); Gate B per segment (`gate_b.json`, `hybrid_policy.csv`); H1 to H5
  with measured numbers (`hypotheses.json`); permutation feature importance; ten
  figures and an auto-generated `summary.md`; and `docs/evaluation.md` and ADR-035 to
  ADR-040.
- `rl_inventory.figure_style`: shared colour-blind-safe palette and axis style.
- Minimal AWS footprint in `infra/stack.yaml` (CloudFormation):
  - an S3 bucket (no public access, SSE-S3, TLS only, checkpoint and multipart
    lifecycle rules);
  - a least-privilege SageMaker execution role;
  - an optional notebook instance with an idle auto-stop lifecycle config;
  - an optional GitHub OIDC training role;
  - an optional monthly budget.
- `rl_inventory.aws.provision`, `.status` and `.teardown`, with the wrappers
  `scripts/provision.sh`, `scripts/aws_status.sh` and `scripts/deprovision.sh`:
  - provisioning lints and deploys the stack, then writes `.env.aws`;
  - teardown stops jobs, deletes serving resources, the notebook, the bucket contents
    and the stack, and verifies that nothing billable remains. It also supports
    dry-run and keep-data modes, and can run twice.
- `docs/aws.md` covers the architecture, the IAM policy, provisioning, teardown and
  the cost-safety checklist. Tests for the template, provisioning, teardown and status
  use moto and mocks only.
- SageMaker training jobs, `rl-inventory aws train | monitor | fetch`
  (`rl_inventory.aws.training_job`, `.monitor`, `.cli`, `.sagemaker_entry`):
  - the data channel is uploaded to `s3://<bucket>/data/<dataset_version>/`, and files
    whose hash is already there are skipped;
  - a code bundle holds only `src/`, `configs/` and a container `requirements.txt`
    without torch;
  - a PyTorch script-mode estimator runs on the AWS Amazon Linux 2023 PyTorch 2.15
    CPU image, with managed spot, checkpoints in S3, project tags and CloudWatch
    metric definitions;
  - `monitor` reports the status and spot saving, saves the CloudWatch metrics to CSV
    and plots reward from CloudWatch next to `reward_history.csv`;
  - `fetch` downloads and safely extracts the model and outputs. ADR-041 records why
    `RLEstimator` is not used.
- `sagemaker:` section in `configs/base.yaml` (instance, spot, `max_run`/`max_wait`,
  image), with tighter limits in `configs/smoke.yaml`.
- Manual `.github/workflows/train-sagemaker.yml`: `workflow_dispatch` in the
  `aws-training` environment. It uses GitHub OIDC through
  `aws-actions/configure-aws-credentials`, pinned by SHA, and does nothing until it is
  configured.
- An opt-in `aws`-marked test that launches the smoke job.
- SageMaker serving and `rl-inventory aws deploy-eval` (`rl_inventory.aws.inference`,
  `.endpoint`, `.serving_entry`):
  - `model_fn`, `input_fn`, `predict_fn` and `output_fn` handlers. Requests are validated
    with pydantic against the feature spec, and observations are built with the
    simulator's `ObservationBuilder`;
  - deterministic `k` and `order_qty` per record. Missing or stale inputs get the tuned
    base-stock order with `policy_used: "fallback"` (plan 4.5), and malformed records
    give a 400;
  - optional `allocate: true` applies the plan 2.4 allocation rule per item and returns
    `shipped_qty`. Smoothing stays in the ordering service;
  - `deploy-eval` deploys a `PyTorchModel` to `ml.m5.large` with project tags, checks
    parity with the local model on holdout records, and writes latency p50 and p95 and
    errors to `results/endpoint/<run>/endpoint_eval.json`. `endpoint_session` always
    deletes the endpoint, endpoint config and model, including on Ctrl+C;
  - new `sagemaker.endpoint` config section. ADR-042 records the serving image choice.
- SageMaker notebook `notebooks/rl_inventory_sagemaker.ipynb` (brief Steps 1 to 4), backed
  by `rl_inventory.notebook`:
  - ten sections, each naming its brief step and plan section: setup, the environment
    (observation spec, 22 actions, one step's reward decomposed, 30 days of a random
    agent against the tuned base-stock), the hyperparameters with the brief's mapping,
    training with `rl_estimator.fit`, CloudWatch monitoring with the brief's reward
    plot, the evaluation figures with Gate B and H1 to H5, the endpoint inside
    `endpoint_session` with parity and latency, strengths and weaknesses, a retrain
    cell marked for after Prompt 13, and clean-up;
  - a `DRY_RUN` switch, off on a notebook instance and on everywhere else, that
    replaces every AWS call with a local one on synthetic data;
  - a `notebook` CI job (`make ci-notebook`): nbmake with `DRY_RUN=1` on Python 3.10;
  - `scripts/export_notebook.sh`, which writes the executed notebook to
    `results/notebook/rl_inventory_sagemaker.html` and refuses unrun, failed or dry-run
    notebooks;
  - a Notebook section in `docs/aws.md`, and ADR-043.

### Fixed

- The CI `security` job failed on `main` since the report was merged. bandit B701: the
  report's Jinja2 environment now uses `select_autoescape` (escaping on for HTML and
  XML, off for the Markdown template). pip-audit on Python 3.10: the filelock and
  pillow pins have no fix that installs on 3.10; they are accepted and documented.
- The README linked the course brief, which is not in the repository.
- The endpoint's `input_fn` takes exactly `(body, content_type)`. With an optional third
  parameter the inference toolkit passed its `Context` there and every request returned
  500. Parsing with an explicit model moved to `read_request`.

- `rl-inventory data sample` draws only items on sale at every store for the last
  `data.sample.min_on_sale_days` (1,095) training days. On the real M5 data the sample
  held items launched in 2015 and 2016, so `baselines tune` and PPO training found no
  valid episode start. The config rejects a value shorter than the training validation
  slice plus one episode and its history. Velocity thresholds still come from the whole
  catalogue.
- The tuned-baseline cache key leaves out `baselines.tuning.n_jobs` and `chunk_slots`,
  so running `baselines tune` with fewer workers (to fit in memory) still matches the
  cache that `evaluate` reads.

### Changed

- Version 1.0.0.
- `make lint` also runs the doc-link and tracked-file checks; `make ci-security` runs
  bandit on `scripts/` too; `make ci-local` includes `ci-secrets`.
- `configs/smoke.yaml` does not gate the SNAP uplift in Gate A: over its 28-day holdout
  the uplift is noise. `configs/base.yaml` still gates FOODS.
- The `reward` and `experiments` config sections are optional (`require_experiments()`
  for the sweep commands); without `reward` the shaping terms are zero. An experiment
  file may have empty `overrides` (a control run) and its own `total_timesteps`, shared
  by every file of the sweep. `experiments compare` leaves the reference job out of the
  experiment runs.

- `training_job.copy_code` builds the code bundle for both training and serving.
- `training_job.prepared_job` yields the built estimator without starting it (the
  notebook calls `fit` itself); `launch` uses it. `endpoint.deploy` returns the
  predictor. The synthetic demand generator moved from the test fixtures to
  `rl_inventory.data.synthetic`.
- The execution role may call `cloudformation:DescribeStacks` on its own stack and
  `sagemaker:ListEndpoints`, so the notebook can read the stack outputs and check that
  no endpoint is left. Run `scripts/provision.sh` again to update an existing stack.
- `cd.yml`'s training placeholder now points to `train-sagemaker.yml`. The
  "What this means for the SDK" example in `docs/aws.md` now refers to the
  implementation.

- `scripts/deprovision.sh` runs the real teardown instead of printing manual
  commands. `rl-inventory teardown` calls the same module. New boto3-stubs extras
  (`logs`, `sts`, `resourcegroupstaggingapi`); `cfnlint` is added to the mypy
  missing-imports override.
- The observation's in-transit slots are a fixed `env.transit_slots` (8) instead of
  base lead time + longest delay, so a 4-day stress lead time keeps the network's input
  size. New `evaluation` config section. The baseline tuning cache no longer depends
  on the `training` or `evaluation` sections. The training plots use the shared style
  and label their units.
- `SharedPolicyVecEnv` and `World` take `items_per_world`: each world-episode draws
  that many items at random, so the VecEnv keeps a fixed size. New optional `training`
  config section and `tensorboard` runtime dependency.

- New `env` settings: `initial_cover_days`, `record_noise`, `observation`,
  `randomization`, `shocks` and `smoothing.warmup_days`. New `baselines` section
  (grids, tuning, calibration) and `costs.fixed_order_cost_stress_multipliers`.
  `demand_paths.parquet` now also carries the event types and `price_change_vs_4wk`.
- `data.holdout_days` is replaced by explicit `data.split` dates (train
  2011-01-29 to 2015-05-23, holdout 2015-05-24 to 2016-05-22); `holdout_days` remains
  as a derived property. New `data` settings: `raw_dir`, `processed_dir`, `kaggle`,
  `price_change_window_weeks`, `supplier_level` and `sample`.
- `data.decensor_p_threshold` moves to `demand.censoring.p_threshold`, in a new
  `demand` config section (`results_dir`, `censoring`, `forecast`, `gate_a`).
- `InventoryEngine.step_quantities` takes requested units, `policy_context()` exposes
  what a policy may know, and `EngineInputs.fixed_delay` fixes lead-time delays.
  `joblib` is a new runtime dependency.
- `InventoryEngine` takes a `smooth=` hook after allocation; `AllocationContext` adds
  the recorded on-hand, item ids, lead-time demand and the cover limit; `EngineInputs`
  adds `item_id`; the trace records allocated units. The fixed order cost is charged
  when units are requested or shipped, and `warehouse_fill_ratio` is allocated /
  requested units.
- The coverage gate and `mypy --strict` now also cover the Python scripts under
  `scripts/`.
- The build backend is pinned to `hatchling<1.32`, so `twine check` can validate the
  metadata while sagemaker v2 caps `packaging<25`.

[Unreleased]: https://github.com/jeffmoe/CST_675_week7/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/jeffmoe/CST_675_week7/releases/tag/v1.0.0
