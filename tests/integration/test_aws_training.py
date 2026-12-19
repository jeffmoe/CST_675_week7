"""Opt-in: launch the smoke training job on real SageMaker (``RUN_AWS_TESTS=1``).

Needs ``.env.aws`` from ``scripts/provision.sh``, the smoke inputs
(``data/processed/demand_paths.parquet``, ``configs/calibrated.yaml``) and credentials
for the profile in ``.env.aws``. It waits for the job (about 10 minutes) and bills for
it; run ``scripts/deprovision.sh --keep-data`` afterwards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rl_inventory.aws import monitor as mon
from rl_inventory.aws import training_job as tj
from rl_inventory.aws.common import make_session

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.aws
def test_smoke_job_completes() -> None:
    result = tj.launch(tj.LaunchArgs(REPO / "configs" / "smoke.yaml", wait=True))
    assert result.started
    env = tj.load_job_env()
    sm = make_session(env.profile, env.region).client("sagemaker")
    summary = mon.describe(sm, result.job_name)
    assert summary.status == "Completed", summary.failure_reason
    assert summary.model_uri
