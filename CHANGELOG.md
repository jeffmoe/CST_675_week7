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

### Changed

- The coverage gate and `mypy --strict` now also cover the Python scripts under
  `scripts/`.
- The build backend is pinned to `hatchling<1.32`, so `twine check` can validate the
  metadata while sagemaker v2 caps `packaging<25`.
