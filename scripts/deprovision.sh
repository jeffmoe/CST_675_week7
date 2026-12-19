#!/usr/bin/env bash
# Remove every billable AWS resource of the project; --dry-run lists only.
# Options: run with --help. Details: docs/aws.md.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec "${PYTHON:-python}" -m rl_inventory.aws.teardown "$@"
