#!/usr/bin/env bash
# Show what the project is running and storing in AWS (read-only).
# Options: run with --help. Details: docs/aws.md.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec "${PYTHON:-python}" -m rl_inventory.aws.status "$@"
