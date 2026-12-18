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
