#!/usr/bin/env bash
# Export the executed SageMaker notebook to results/notebook/rl_inventory_sagemaker.html.
# Run it on the notebook instance after a real (not DRY_RUN) run. Options: --help.
# Details: the Notebook section of docs/aws.md.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec "${PYTHON:-python}" -m rl_inventory.notebook.export "$@"
