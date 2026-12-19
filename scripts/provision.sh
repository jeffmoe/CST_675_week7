#!/usr/bin/env bash
# Deploy the project's AWS stack (infra/stack.yaml) and write .env.aws.
# Options: run with --help. Details: docs/aws.md.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec "${PYTHON:-python}" -m rl_inventory.aws.provision "$@"
