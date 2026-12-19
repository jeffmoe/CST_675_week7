"""SageMaker training job: inputs, code bundle, hyperparameters and estimator (no real AWS)."""

from __future__ import annotations

import datetime as dt
import logging
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from moto import mock_aws
from pydantic import ValidationError

from fixtures import aws_factory as af
from rl_inventory.aws import training_job as tj
from rl_inventory.aws.common import AwsError, write_env_file
from rl_inventory.config import Config, load_config
from rl_inventory.training import callbacks as cb
from rl_inventory.training import train as tr

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "configs" / "smoke.yaml"
FULL = REPO / "configs" / "ppo.yaml"
NOW = dt.datetime(2026, 12, 19, 9, 30, 5, tzinfo=dt.timezone.utc)
JOB = "rl-inventory-ppo-20261219-093005"
ENV = tj.JobEnv(af.BUCKET, af.ROLE_ARN, af.REGION, None, af.PROJECT)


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


def data_config(tmp_path: Path, *, sample: bool = True, calibrated: bool = True) -> Path:
    """An override YAML pointing the smoke config at fake inputs under ``tmp_path``."""
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "demand_paths.parquet").write_bytes(b"demand")
    if sample:
        items = processed / "samples" / "smoke"
        items.mkdir(parents=True)
        (items / "items.parquet").write_bytes(b"items")
    cal = tmp_path / "calibrated.yaml"
    if calibrated:
        cal.write_text("fixed_order_cost: 0.25\n", encoding="utf-8")
    text = SMOKE.read_text(encoding="utf-8")
    override = tmp_path / "configs" / "smoke-local.yaml"
    override.parent.mkdir()
    extra = f"\nbaselines:\n  calibrated_path: {cal.as_posix()}\n"
    text = text.replace("data:\n", f"data:\n  processed_dir: {processed.as_posix()}\n", 1)
    override.write_text(text + extra, encoding="utf-8")
    return override


@pytest.fixture
def sess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[boto3.Session]:
    af.isolate(monkeypatch, tmp_path)
    with mock_aws():
        s = af.session()
        s.client("s3").create_bucket(Bucket=af.BUCKET)
        yield s


# --- .env.aws ---------------------------------------------------------------------------


def test_missing_env_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(AwsError, match=r"not found.*provision\.sh"):
        tj.load_job_env(tmp_path / ".env.aws")


def test_env_file_without_role_is_refused(tmp_path: Path) -> None:
    path = tmp_path / ".env.aws"
    write_env_file(path, {"AWS_REGION": af.REGION, "RL_BUCKET": af.BUCKET})
    with pytest.raises(AwsError, match="RL_EXECUTION_ROLE_ARN"):
        tj.load_job_env(path)


def test_env_file_is_read(tmp_path: Path) -> None:
    assert tj.load_job_env(env_file(tmp_path)) == ENV


# --- dataset ----------------------------------------------------------------------------


def test_dataset_files_and_version(tmp_path: Path) -> None:
    config = load_config(data_config(tmp_path))
    files = tj.dataset_files(config)
    assert [f.name for f in files] == [
        "demand_paths.parquet",
        "calibrated.yaml",
        "sample/items.parquet",
    ]
    version = tj.dataset_version(files, "smoke")
    assert re.fullmatch(r"smoke-[0-9a-f]{12}", version)
    assert tj.dataset_version(list(reversed(files)), "smoke") == version


def test_dataset_without_sample_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config = load_config(data_config(tmp_path, sample=False))
    with caplog.at_level(logging.WARNING):
        names = [f.name for f in tj.dataset_files(config)]
    assert "sample/items.parquet" not in names
    assert "not uploaded" in caplog.text


def test_dataset_needs_demand_paths_and_k(tmp_path: Path) -> None:
    config = load_config(data_config(tmp_path, calibrated=False))
    with pytest.raises(AwsError, match="calibrate-k"):
        tj.dataset_files(config)
    (tmp_path / "processed" / "demand_paths.parquet").unlink()
    with pytest.raises(AwsError, match="demand fit"):
        tj.dataset_files(config)


def test_upload_skips_files_with_the_same_hash(sess: boto3.Session, tmp_path: Path) -> None:
    s3 = sess.client("s3")
    config = load_config(data_config(tmp_path))
    files = tj.dataset_files(config)
    version = tj.dataset_version(files, "smoke")
    first = tj.upload_dataset(s3, af.BUCKET, version, files)
    assert first.uri == f"s3://{af.BUCKET}/data/{version}/"
    assert set(first.uploaded) == {f.name for f in files} | {tj.MANIFEST_FILE}
    assert first.skipped == ()
    head = s3.head_object(Bucket=af.BUCKET, Key=f"data/{version}/demand_paths.parquet")
    assert head["Metadata"]["sha256"] == files[0].sha256

    second = tj.upload_dataset(s3, af.BUCKET, version, files)
    assert second.uploaded == ()
    assert set(second.skipped) == set(first.uploaded)

    (tmp_path / "processed" / "demand_paths.parquet").write_bytes(b"new demand")
    changed = tj.dataset_files(config)
    third = tj.upload_dataset(s3, af.BUCKET, version, changed)
    assert set(third.uploaded) == {"demand_paths.parquet", tj.MANIFEST_FILE}
    body = s3.get_object(Bucket=af.BUCKET, Key=f"data/{version}/demand_paths.parquet")["Body"]
    assert body.read() == b"new demand"


def test_stored_hash_reraises_other_errors() -> None:
    from botocore.exceptions import ClientError

    s3 = MagicMock()
    s3.head_object.side_effect = ClientError({"Error": {"Code": "403"}}, "HeadObject")
    with pytest.raises(ClientError):
        tj._stored_hash(s3, af.BUCKET, "k")


# --- code bundle ------------------------------------------------------------------------


def test_container_requirements_pin_the_lock_without_torch() -> None:
    lock = (REPO / "requirements" / "runtime.txt").read_text(encoding="utf-8")
    text = tj.container_requirements(lock, "3.12")
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    assert len(lines) == len(tj.CONTAINER_PACKAGES)
    assert all("==" in line and ";" not in line for line in lines)
    assert not any(line.lower().startswith("torch") for line in lines)
    assert any(line.startswith("stable-baselines3==") for line in lines)


def test_container_requirements_follow_the_python_marker() -> None:
    lock = "scipy==1.0 ; python_full_version < '3.11'\nscipy==2.0 ; python_full_version >= '3.12'\n"
    assert "scipy==2.0" in tj.container_requirements(lock, "3.12", ["scipy"])
    assert "scipy==1.0" in tj.container_requirements(lock, "3.10", ["scipy"])
    with pytest.raises(AwsError, match="no pin"):
        tj.container_requirements("-e .\nnot a requirement ===\n", "3.12", ["scipy"])


def test_bundle_holds_only_code_configs_and_requirements(tmp_path: Path) -> None:
    bundle = tj.package_source(tmp_path / "b", SMOKE, "3.12")
    files = tj.bundle_files(bundle.root)
    assert bundle.config == "configs/smoke.yaml"
    assert {"train.py", "requirements.txt", "configs/base.yaml", "configs/ppo.yaml"} <= set(files)
    assert "src/rl_inventory/training/train.py" in files
    assert "src/rl_inventory/aws/sagemaker_entry.py" in files
    tops = {f.split("/")[0] for f in files}
    assert tops == {"train.py", "requirements.txt", "src", "configs"}
    for name in files:
        assert not name.startswith(("data/", "results/", "tests/", "notebooks/"))
        assert "__pycache__" not in name
        assert not name.endswith(".pyc")
    assert "configs/calibrated.yaml" not in files


def test_bundle_excludes_everything_else_in_a_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    pkg = repo / "src" / "rl_inventory"
    (pkg / "aws").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "aws" / "sagemaker_entry.py").write_text("# entry\n", encoding="utf-8")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"")
    (repo / "requirements").mkdir()
    (repo / "requirements" / "runtime.txt").write_text(
        "".join(f"{p}==1.0\n" for p in tj.CONTAINER_PACKAGES), encoding="utf-8"
    )
    (repo / "configs").mkdir()
    for name in ("base.yaml", "ppo.yaml", "calibrated.yaml"):
        (repo / "configs" / name).write_text("{}\n", encoding="utf-8")
    for folder in ("data", "results", "tests", "notebooks"):
        (repo / folder).mkdir()
        (repo / folder / "keep.txt").write_text("x", encoding="utf-8")
    outside = tmp_path / "my-run.yaml"
    outside.write_text("training: {}\n", encoding="utf-8")
    bundle = tj.package_source(tmp_path / "b", outside, "3.12", repo_root=repo)
    assert tj.bundle_files(bundle.root) == [
        "configs/base.yaml",
        "configs/my-run.yaml",
        "configs/ppo.yaml",
        "requirements.txt",
        "src/rl_inventory/__init__.py",
        "src/rl_inventory/aws/sagemaker_entry.py",
        "train.py",
    ]
    assert bundle.config == "configs/my-run.yaml"


def test_bundle_needs_a_checkout(tmp_path: Path) -> None:
    with pytest.raises(AwsError, match="source checkout"):
        tj.package_source(tmp_path / "b", SMOKE, "3.12", repo_root=tmp_path)


def test_bundle_entry_point_runs_from_the_bundle(tmp_path: Path) -> None:
    bundle = tj.package_source(tmp_path / "b", SMOKE, "3.12")
    probe = (
        "import runpy, sys; sys.argv = ['train.py', '--help']; "
        "runpy.run_path('train.py', run_name='__main__')"
    )
    result = subprocess.run(  # noqa: S603 - fixed arguments
        [sys.executable, "-c", probe],
        cwd=bundle.root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "rl_inventory.training.train" in result.stdout


def test_entry_bootstrap_adds_src_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_inventory.aws import sagemaker_entry

    (tmp_path / "src").mkdir()
    monkeypatch.setattr(sys, "path", list(sys.path))
    sagemaker_entry.bootstrap(tmp_path)
    sagemaker_entry.bootstrap(tmp_path)
    assert sys.path.count(str(tmp_path / "src")) == 1
    called: list[Any] = []
    monkeypatch.setattr(tr, "main", lambda argv: called.append(argv) or 0)
    assert sagemaker_entry.run(["--x"]) == 0
    assert called == [["--x"]]


# --- hyperparameters --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (3e-4, "0.0003"),
        (1e-05, "1.0e-05"),
        (2e20, "2.0e+20"),
        (0.99, "0.99"),
        (True, "true"),
        (None, "null"),
        (64, "64"),
        ([256, 256], "[256, 256]"),
        ("linear", "linear"),
    ],
)
def test_hyperparameter_text(value: Any, text: str) -> None:
    assert tj.hyperparameter_text(value) == text


@pytest.mark.parametrize("path", [SMOKE, FULL])
def test_hyperparameters_round_trip_through_train_py(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What SageMaker passes to train.py rebuilds the same config inside the bundle."""
    config, dotted = tj.resolve_training_config(path, ["ent_coef=0.005", "env.floor=0.95"])
    bundle = tj.package_source(tmp_path / "b", path, "3.12")
    hyper = tj.hyperparameters(config, bundle.config, dotted)
    assert all(isinstance(v, str) for v in hyper.values())
    assert hyper["config"] == f"configs/{path.name}"
    assert hyper["ent_coef"] == "0.005"
    assert hyper["env.floor"] == "0.95"
    assert {"learning_rate", "gamma", "total_timesteps"} <= set(hyper)
    assert "exploration_initial_eps" not in hyper
    tokens = [token for key, value in hyper.items() for token in (f"--{key}", value)]
    monkeypatch.chdir(bundle.root)
    args = tr.parse_args(tokens, environ={})
    rebuilt: Config = tr.resolve_arguments(args)
    assert rebuilt.training == config.training
    assert rebuilt.rl == config.rl
    assert rebuilt.env == config.env


def test_sagemaker_overrides_stay_local() -> None:
    config, dotted = tj.resolve_training_config(SMOKE, ["sagemaker.instance_type=ml.m5.large"])
    assert config.require_sagemaker().instance_type == "ml.m5.large"
    hyper = tj.hyperparameters(config, "configs/smoke.yaml", dotted)
    assert not any(k.startswith("sagemaker") for k in hyper)


def test_dqn_hyperparameters_use_the_dqn_section() -> None:
    config, dotted = tj.resolve_training_config(SMOKE, ["algo=dqn"])
    hyper = tj.hyperparameters(config, "configs/smoke.yaml", dotted)
    assert hyper["algo"] == "dqn"
    assert hyper["batch_size"] == "256"
    assert "epsilon" in hyper
    assert "n_epochs" not in hyper


def test_bad_settings_are_rejected() -> None:
    with pytest.raises(tr.TrainingError, match="unknown hyperparameter"):
        tj.resolve_training_config(SMOKE, ["nonsense=1"])
    with pytest.raises(ValidationError):
        tj.resolve_training_config(SMOKE, ["sagemaker.instance_type=c5.xlarge"])


# --- estimator --------------------------------------------------------------------------


def test_job_name_uses_the_project_prefix() -> None:
    assert tj.job_name(af.PROJECT, "ppo", NOW) == JOB


@pytest.mark.parametrize(("path", "max_run"), [(SMOKE, 1800), (FULL, 28800)])
def test_estimator_kwargs(path: Path, max_run: int, tmp_path: Path) -> None:
    config, dotted = tj.resolve_training_config(path)
    bundle = tj.package_source(tmp_path / "b", path, "3.12")
    hyper = tj.hyperparameters(config, bundle.config, dotted)
    kwargs = tj.estimator_kwargs(config, ENV, bundle, JOB, hyper, sha="abc123")
    assert kwargs["entry_point"] == "train.py"
    assert kwargs["source_dir"] == str(bundle.root)
    assert kwargs["role"] == af.ROLE_ARN
    assert kwargs["instance_type"] == "ml.c5.xlarge"
    assert kwargs["instance_count"] == 1
    assert kwargs["use_spot_instances"] is True
    assert kwargs["max_run"] == max_run
    assert kwargs["max_wait"] >= max_run
    assert kwargs["checkpoint_s3_uri"] == f"s3://{af.BUCKET}/checkpoints/{JOB}"
    assert kwargs["output_path"] == f"s3://{af.BUCKET}/output"
    assert kwargs["code_location"] == f"s3://{af.BUCKET}/code"
    assert kwargs["base_job_name"] == "rl-inventory-ppo"
    assert kwargs["tags"] == [{"Key": "project", "Value": "rl-inventory"}]
    assert kwargs["image_uri"] == (
        "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch:2.15.0-cpu-amzn2023-sagemaker"
    )
    assert kwargs["framework_version"] == "2.15.0"
    assert kwargs["py_version"] == "py312"
    assert kwargs["environment"]["GIT_SHA"] == "abc123"
    assert all(
        isinstance(k, str) and isinstance(v, str) for k, v in kwargs["hyperparameters"].items()
    )
    assert kwargs["metric_definitions"] == [dict(d) for d in cb.METRIC_DEFINITIONS]


def test_estimator_accepts_the_kwargs_with_a_mocked_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sagemaker.session

    session = MagicMock(spec=sagemaker.session.Session)
    session.boto_region_name = af.REGION
    session.sagemaker_config = None
    session.local_mode = False
    factory = MagicMock(return_value=session)
    monkeypatch.setattr(sagemaker.session, "Session", factory)
    config, dotted = tj.resolve_training_config(FULL, ["ent_coef=0.02"])
    bundle = tj.package_source(tmp_path / "b", FULL, "3.12")
    kwargs = tj.estimator_kwargs(
        config, ENV, bundle, JOB, tj.hyperparameters(config, bundle.config, dotted)
    )
    estimator = tj.build_estimator(kwargs, tj.sagemaker_session(MagicMock(), af.BUCKET))
    factory.assert_called_once()
    assert estimator.training_image_uri() == kwargs["image_uri"]
    assert estimator.use_spot_instances is True
    assert estimator.checkpoint_s3_uri == f"s3://{af.BUCKET}/checkpoints/{JOB}"
    assert estimator.tags == kwargs["tags"]
    assert estimator.metric_definitions == kwargs["metric_definitions"]
    assert all(isinstance(v, str) for v in estimator.hyperparameters().values())
    assert "GIT_SHA" not in kwargs["environment"]


def test_without_spot_there_is_no_max_wait(tmp_path: Path) -> None:
    config, _ = tj.resolve_training_config(SMOKE, ["sagemaker.use_spot_instances=false"])
    bundle = tj.package_source(tmp_path / "b", SMOKE, "3.12")
    kwargs = tj.estimator_kwargs(config, ENV, bundle, JOB, {})
    assert kwargs["use_spot_instances"] is False
    assert "max_wait" not in kwargs


# --- metric definitions -----------------------------------------------------------------


def test_metric_regexes_match_the_lines_the_callbacks_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    callback = cb.RewardHistoryCallback(tmp_path / cb.HISTORY_FILE)
    callback.model = MagicMock()
    callback.num_timesteps = 640
    metrics = {
        "total_cost": 123456.789,
        "holding_cost": 1.0,
        "lost_sales_cost": 2.0,
        "ordering_cost": 3.0,
        "fill_rate": 0.941234,
        "worst_store_fill_rate": 0.901299,
        "floor_breaches": 3,
        "orders_per_pair_week": 2.0,
        "shock": None,
    }
    callback.locals = {
        "rewards": [-0.5, -0.25],
        "dones": [True, True],
        "infos": [{"world": 0, "world_metrics": metrics}, {"world": 0}],
    }
    with caplog.at_level(logging.INFO):
        callback._on_step()
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("METRIC"))
    logged = f"2026-12-19 09:30:05,123 INFO rl_inventory.training.metrics: {line}"
    expected = {
        "train:episode": 1.0,
        "train:reward": -0.375,
        "train:cost": 123456.8,
        "train:fill_rate": 0.9412,
        "train:worst_fill_rate": 0.9013,
        "train:floor_breaches": 3.0,
    }
    definitions = {d["Name"]: d["Regex"] for d in tj.metric_definitions()}
    for name, value in expected.items():
        match = re.search(definitions[name], logged)
        assert match is not None, name
        assert float(match.group(1)) == pytest.approx(value), name
    validation = cb.eval_line(2_000_000, 118022.44, 0.95301, 0.91204)
    for name, value in {
        "validation:cost": 118022.4,
        "validation:fill_rate": 0.953,
        "validation:worst_fill_rate": 0.912,
    }.items():
        match = re.search(definitions[name], validation)
        assert match is not None, name
        assert float(match.group(1)) == pytest.approx(value), name
        assert re.search(definitions[name], line) is None


# --- launch -----------------------------------------------------------------------------


def test_dry_run_uploads_and_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = MagicMock()
    result = tj.launch(
        tj.LaunchArgs(data_config(tmp_path), dry_run=True, env_file=env_file(tmp_path)),
        session_factory=factory,
        estimator_factory=factory,
        now=NOW,
    )
    factory.assert_not_called()
    assert not result.started
    assert result.job_name == JOB
    assert result.data_uri.startswith(f"s3://{af.BUCKET}/data/smoke-")


def test_launch_uploads_and_calls_fit(sess: boto3.Session, tmp_path: Path) -> None:
    estimator = MagicMock()
    seen: dict[str, Any] = {}

    def make_estimator(kwargs: dict[str, Any], session: Any) -> MagicMock:
        seen.update(
            kwargs=kwargs, session=session, bundle=tj.bundle_files(Path(kwargs["source_dir"]))
        )
        return estimator

    result = tj.launch(
        tj.LaunchArgs(
            data_config(tmp_path),
            settings=("ent_coef=0.003",),
            instance_type="ml.c5.2xlarge",
            wait=False,
            env_file=env_file(tmp_path),
        ),
        session_factory=lambda profile, region: sess,
        estimator_factory=make_estimator,
        sagemaker_session_factory=lambda boto, bucket: ("session", bucket),
        now=NOW,
    )
    assert result.started
    estimator.fit.assert_called_once_with(
        {"training": result.data_uri}, wait=False, logs=False, job_name=JOB
    )
    assert seen["session"] == ("session", af.BUCKET)
    assert seen["kwargs"]["instance_type"] == "ml.c5.2xlarge"
    assert seen["kwargs"]["hyperparameters"]["ent_coef"] == "0.003"
    assert "train.py" in seen["bundle"]
    keys = {o["Key"] for o in sess.client("s3").list_objects_v2(Bucket=af.BUCKET)["Contents"]}
    prefix = result.data_uri.removeprefix(f"s3://{af.BUCKET}/")
    assert f"{prefix}demand_paths.parquet" in keys
    assert f"{prefix}calibrated.yaml" in keys


def test_launch_with_a_data_uri_skips_the_upload(sess: boto3.Session, tmp_path: Path) -> None:
    estimator = MagicMock()
    result = tj.launch(
        tj.LaunchArgs(SMOKE, data_uri="s3://b/data/v1/", env_file=env_file(tmp_path)),
        session_factory=lambda profile, region: sess,
        estimator_factory=lambda kwargs, session: estimator,
        sagemaker_session_factory=lambda boto, bucket: None,
        now=NOW,
    )
    assert result.data_uri == "s3://b/data/v1/"
    estimator.fit.assert_called_once_with(
        {"training": "s3://b/data/v1/"}, wait=True, logs=True, job_name=JOB
    )
    assert "Contents" not in sess.client("s3").list_objects_v2(Bucket=af.BUCKET)
