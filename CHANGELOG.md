# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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

### Changed

- New `env` settings: `initial_cover_days`, `record_noise`, `observation`,
  `randomization` and `shocks`. `demand_paths.parquet` now also carries the event
  types and `price_change_vs_4wk`.
- `data.holdout_days` is replaced by explicit `data.split` dates (train
  2011-01-29 to 2015-05-23, holdout 2015-05-24 to 2016-05-22); `holdout_days` remains
  as a derived property. New `data` settings: `raw_dir`, `processed_dir`, `kaggle`,
  `price_change_window_weeks`, `supplier_level` and `sample`.
- `data.decensor_p_threshold` moves to `demand.censoring.p_threshold`, in a new
  `demand` config section (`results_dir`, `censoring`, `forecast`, `gate_a`).
- The coverage gate and `mypy --strict` now also cover the Python scripts under
  `scripts/`.
- The build backend is pinned to `hatchling<1.32`, so `twine check` can validate the
  metadata while sagemaker v2 caps `packaging<25`.
