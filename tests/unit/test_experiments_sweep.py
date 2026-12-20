"""Sweep planning, job names, tags and the parallel limit (rl_inventory.experiments.sweep)."""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from fixtures import aws_factory as af
from rl_inventory.aws import cli as aws_cli
from rl_inventory.aws import training_job as tj
from rl_inventory.aws.common import write_env_file
from rl_inventory.config import BASE_CONFIG_ENV_VAR
from rl_inventory.experiments import sweep as sw
from rl_inventory.experiments.spec import ExperimentError, parse_experiment

REPO = Path(__file__).resolve().parents[2]
PPO = REPO / "configs" / "ppo.yaml"
NOW = dt.datetime(2026, 12, 19, 22, 42, 11, tzinfo=dt.timezone.utc)
SEEDS = [20261209, 20261210, 20261211]


def spec(name: str, **overrides: Any) -> Any:
    return parse_experiment(
        {
            "name": name,
            "description": "test",
            "base_config": str(PPO),
            "seeds": SEEDS,
            "overrides": overrides or {"training.ppo.ent_coef": 0.001},
        }
    )


def folder(tmp_path: Path, *names: str) -> Path:
    out = tmp_path / "round2"
    out.mkdir()
    for name in names:
        data = {
            "name": name,
            "description": "test",
            "base_config": str(PPO),
            "seeds": SEEDS,
            "overrides": {"training.ppo.ent_coef": 0.001},
        }
        (out / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return out


def env_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env.aws"
    write_env_file(
        path,
        {
            "AWS_PROFILE": "",
            "AWS_REGION": af.REGION,
            "RL_PROJECT": af.PROJECT,
            "RL_BUCKET": af.BUCKET,
            "RL_EXECUTION_ROLE_ARN": af.ROLE_ARN,
        },
    )
    return path


# --- names and tags -----------------------------------------------------------------------


def test_job_name_format_is_utc_and_iam_prefixed() -> None:
    local = NOW.astimezone(dt.timezone(dt.timedelta(hours=-6)))
    name = sw.sweep_job_name("rl-inventory", "round2", "lr-1e-3", 2, local)
    assert name == "rl-inventory-round2-lr-1e-3-s2-20261219-224211"
    assert name.startswith("rl-inventory")
    assert sw.JOB_NAME_PATTERN.match(name)


def test_the_longest_allowed_names_fit_and_longer_ones_fail() -> None:
    name = sw.sweep_job_name("rl-inventory", "a" * 12, "b" * 18, 9, NOW)
    assert len(name) == sw.MAX_JOB_NAME
    with pytest.raises(ExperimentError, match="63"):
        sw.sweep_job_name("rl-inventory-project-name", "a" * 12, "b" * 18, 3, NOW)
    with pytest.raises(ExperimentError, match="valid SageMaker"):
        sw.sweep_job_name("rl_inventory", "round2", "x", 1, NOW)


def test_tags_name_the_experiment_and_seed() -> None:
    assert sw.sweep_tags("rl-inventory", "round2", "gamma-095", 20261210) == (
        ("project", "rl-inventory"),
        ("sweep", "round2"),
        ("experiment", "gamma-095"),
        ("seed", "20261210"),
    )


def test_plan_has_one_job_per_experiment_and_seed() -> None:
    jobs = sw.plan_sweep(
        [spec("a"), spec("b", **{"rl.gamma": 0.95})], "rl-inventory", "round2", NOW
    )
    assert len(jobs) == 6
    assert [(j.experiment, j.seed_index) for j in jobs[:3]] == [("a", 1), ("a", 2), ("a", 3)]
    assert len({j.job_name for j in jobs}) == 6
    assert jobs[4].settings == ("rl.gamma=0.95", f"training.seed={SEEDS[1]}")
    assert ("experiment", "b") in jobs[4].tags
    assert jobs[0].record()["job_name"] == jobs[0].job_name
    lines = sw.describe_plan(jobs, "ml.c5.xlarge", True)
    assert lines[0] == "6 job(s): 2 experiment(s) x 3 seed(s) on ml.c5.xlarge (spot True)"


def test_select_filters_and_rejects_unknown_names() -> None:
    specs = [spec("a"), spec("b")]
    assert [s.name for s in sw.select(specs, ["b"])] == ["b"]
    assert sw.select(specs, []) == specs
    with pytest.raises(ExperimentError, match="unknown"):
        sw.select(specs, ["c"])


# --- the parallel limit ---------------------------------------------------------------------


def test_run_sweep_never_exceeds_max_parallel() -> None:
    jobs = sw.plan_sweep([spec("a"), spec("b")], "rl-inventory", "round2", NOW)
    running: list[str] = []
    peak = 0
    sleeps: list[float] = []

    def launch(job: sw.SweepJob) -> None:
        nonlocal peak
        running.append(job.job_name)
        peak = max(peak, len(running))

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        running.pop(0)  # one job finishes while we wait

    started = sw.run_sweep(
        jobs, launch, lambda: len(running), max_parallel=2, poll_seconds=30, sleep=sleep
    )
    assert started == jobs
    assert peak == 2
    assert sleeps == [30] * 4


def test_count_running_filters_on_the_prefix() -> None:
    sm = MagicMock()
    sm.get_paginator.return_value.paginate.return_value = [
        {"TrainingJobSummaries": [{"TrainingJobName": "rl-inventory-round2-a-s1-x"}]},
        {
            "TrainingJobSummaries": [
                {"TrainingJobName": "other-rl-inventory-round2-a"},
                {"TrainingJobName": "rl-inventory-round2-b-s1-x"},
            ]
        },
    ]
    assert sw.count_running(sm, "rl-inventory-round2-") == 2
    sm.get_paginator.return_value.paginate.assert_called_once_with(
        NameContains="rl-inventory-round2-", StatusEquals="InProgress"
    )


# --- manifest -------------------------------------------------------------------------------


def test_manifest_appends_and_rejects_foreign_files(tmp_path: Path) -> None:
    path = sw.manifest_path(tmp_path, "round2")
    assert sw.read_manifest(path) == {"jobs": []}
    jobs = sw.plan_sweep([spec("a")], "rl-inventory", "round2", NOW)
    sw.append_manifest(path, "round2", jobs[0])
    sw.append_manifest(path, "round2", jobs[1])
    data = sw.read_manifest(path)
    assert data["sweep"] == "round2"
    assert [j["job_name"] for j in data["jobs"]] == [jobs[0].job_name, jobs[1].job_name]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ExperimentError, match="not a sweep manifest"):
        sw.read_manifest(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ExperimentError, match="cannot read"):
        sw.read_manifest(path)


# --- sweep() and the CLI --------------------------------------------------------------------


def test_dry_run_plans_without_aws(tmp_path: Path) -> None:
    factory = MagicMock()
    jobs = sw.sweep(
        sw.SweepArgs(folder(tmp_path, "a", "b"), dry_run=True),
        session_factory=factory,
        now=NOW,
    )
    factory.assert_not_called()
    assert len(jobs) == 6
    assert not (tmp_path / "results").exists()


def test_sweep_launches_records_and_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BASE_CONFIG_ENV_VAR, str(REPO / "configs" / "base.yaml"))
    monkeypatch.chdir(tmp_path)
    sm = MagicMock()
    sm.get_paginator.return_value.paginate.return_value = [{"TrainingJobSummaries": []}]
    session = MagicMock()
    session.client.return_value = sm
    launched: list[sw.SweepJob] = []
    jobs = sw.sweep(
        sw.SweepArgs(folder(tmp_path, "a", "b"), env_file=env_file(tmp_path), only=("b",)),
        session_factory=lambda profile, region: session,
        launch_job=launched.append,
        now=NOW,
    )
    assert [j.experiment for j in jobs] == ["b", "b", "b"]
    assert launched == jobs
    assert jobs[0].job_name.startswith(f"{af.PROJECT}-round2-b-s1-")
    manifest = json.loads((tmp_path / "results/experiments/round2/sweep.json").read_text())
    assert [j["job_name"] for j in manifest["jobs"]] == [j.job_name for j in jobs]


def test_launch_uses_the_sweep_name_and_tags(tmp_path: Path) -> None:
    job = sw.plan_sweep([spec("a")], af.PROJECT, "round2", NOW)[0]
    seen: dict[str, Any] = {}

    def fake_launch(args: tj.LaunchArgs) -> None:
        seen["args"] = args

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sw, "launch", fake_launch)
        sw._launch_job(job, env_file(tmp_path), None)
    args = seen["args"]
    assert args.job_name == job.job_name
    assert args.tags == job.tags
    assert not args.wait
    assert args.settings == job.settings


def test_estimator_kwargs_carry_the_extra_tags() -> None:
    config, _ = tj.resolve_training_config(PPO)
    bundle = tj.SourceBundle(Path("."), "configs/ppo.yaml")
    env = tj.JobEnv(af.BUCKET, af.ROLE_ARN, af.REGION, None, af.PROJECT)
    tags = sw.sweep_tags(af.PROJECT, "round2", "a", 1)
    kwargs = tj.estimator_kwargs(config, env, bundle, "job", {}, tags=tags)
    assert kwargs["tags"] == [
        {"Key": "project", "Value": af.PROJECT},
        {"Key": "sweep", "Value": "round2"},
        {"Key": "experiment", "Value": "a"},
        {"Key": "seed", "Value": "1"},
    ]


def test_dry_run_launch_keeps_a_given_job_name(tmp_path: Path) -> None:
    result = tj.launch(
        tj.LaunchArgs(
            PPO,
            dry_run=True,
            data_uri="s3://b/data/v1/",
            env_file=env_file(tmp_path),
            job_name="rl-inventory-round2-a-s1-x",
        ),
        session_factory=MagicMock(),
        now=NOW,
    )
    assert result.job_name == "rl-inventory-round2-a-s1-x"


def test_cli_sweep_dry_run_and_errors(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    sweep_dir = folder(tmp_path, "a")
    assert aws_cli.main(["sweep", "--dir", str(sweep_dir), "--dry-run"]) == 0
    assert "3 job(s) planned" in caplog.text
    assert aws_cli.main(["sweep", "--dir", str(sweep_dir), "--max-parallel", "0"]) == 1
    assert aws_cli.main(["sweep", "--dir", str(tmp_path / "missing"), "--dry-run"]) == 1


def test_sweep_starts_jobs_through_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BASE_CONFIG_ENV_VAR, str(REPO / "configs" / "base.yaml"))
    monkeypatch.chdir(tmp_path)
    session = MagicMock()
    session.client.return_value.get_paginator.return_value.paginate.return_value = []
    seen: list[tj.LaunchArgs] = []
    monkeypatch.setattr(sw, "launch", seen.append)
    jobs = sw.sweep(
        sw.SweepArgs(folder(tmp_path, "a"), env_file=env_file(tmp_path), max_parallel=1),
        session_factory=lambda profile, region: session,
        now=NOW,
    )
    assert [a.job_name for a in seen] == [j.job_name for j in jobs]
    assert all(a.job_env is not None and a.job_env.bucket == af.BUCKET for a in seen)
