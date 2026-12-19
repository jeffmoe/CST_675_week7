"""Endpoint deployment, guaranteed teardown and the deploy-eval run (no real AWS)."""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError, WaiterError
from moto import mock_aws

from fixtures import aws_factory as af
from fixtures import serving_factory as sf
from fixtures.panel_factory import grid_paths
from rl_inventory.aws import cli as aws_cli
from rl_inventory.aws import endpoint as ep
from rl_inventory.aws import inference as inf
from rl_inventory.aws.common import AwsError, write_env_file
from rl_inventory.aws.training_job import JobEnv, bundle_files
from rl_inventory.config import Config
from rl_inventory.training.train import load_panel

NOW = dt.datetime(2026, 12, 19, 14, 0, 0, tzinfo=dt.timezone.utc)
NAME = "rl-inventory-policy-20261219-140000"
NAMES = ep.ServingNames(NAME, NAME, NAME)
ENV = JobEnv(af.BUCKET, af.ROLE_ARN, af.REGION, None, af.PROJECT)
MODEL_KEY = "output/rl-inventory-ppo-x/output/model.tar.gz"


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("endpoint")
    sf.train_tiny_model(root)
    return root


@pytest.fixture(scope="module")
def local(workspace: Path) -> inf.ServingModel:
    return inf.model_fn(workspace / "model")


@pytest.fixture(scope="module")
def config(workspace: Path) -> Config:
    return sf.tiny_config(workspace)


def sm_client(status: str = "InService") -> MagicMock:
    sm = MagicMock()
    sm.describe_endpoint.return_value = {"EndpointStatus": status}
    return sm


def not_found(op: str) -> ClientError:
    return ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Could not find x"}}, op
    )


# --- names, bundle, kwargs ------------------------------------------------------------


def test_serving_names_use_the_prefix() -> None:
    assert ep.serving_names(af.PROJECT, NOW) == NAMES


def test_serving_bundle(tmp_path: Path) -> None:
    root = ep.package_serving(tmp_path / "code", "3.12")
    files = bundle_files(root)
    assert "inference.py" in files
    assert "src/rl_inventory/aws/inference.py" in files
    assert not any(f.startswith(("configs/", "data/", "results/", "tests/")) for f in files)
    reqs = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "numpy==" in reqs
    assert not any(line.startswith("torch") for line in reqs.splitlines())
    assert "from rl_inventory.aws.inference import" in (root / "inference.py").read_text("utf-8")


def test_model_and_deploy_kwargs(config: Config, tmp_path: Path) -> None:
    model = ep.model_kwargs(config, ENV, tmp_path, "s3://b/m.tar.gz", NAMES)
    assert model["entry_point"] == "inference.py"
    assert model["framework_version"] == "2.6.0"
    assert model["py_version"] == "py312"
    assert model["name"] == NAME
    assert model["code_location"] == f"s3://{af.BUCKET}/code"
    deploy = ep.deploy_kwargs(config, ENV, NAMES)
    assert deploy["initial_instance_count"] == 1
    assert deploy["instance_type"] == "ml.m5.large"
    assert deploy["endpoint_name"] == NAME
    assert deploy["tags"] == [{"Key": "project", "Value": "rl-inventory"}]


def test_pytorch_model_accepts_the_kwargs(config: Config, tmp_path: Path) -> None:
    import sagemaker.session

    session = MagicMock(spec=sagemaker.session.Session)
    session.boto_region_name = af.REGION
    session.sagemaker_config = None
    session.local_mode = False
    model = ep.build_model(
        ep.model_kwargs(config, ENV, tmp_path, "s3://b/m.tar.gz", NAMES), session
    )
    uri = model.serving_image_uri(af.REGION, "ml.m5.large")
    assert "pytorch-inference:2.6.0-cpu-py312" in uri
    assert model.name == NAME


def test_deploy_calls_the_sdk(config: Config) -> None:
    model = MagicMock()
    ep.deploy(model, ep.deploy_kwargs(config, ENV, NAMES))
    model.deploy.assert_called_once()
    assert model.deploy.call_args.kwargs["wait"] is True


# --- endpoint_session -----------------------------------------------------------------


def test_session_deletes_everything_when_the_body_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sm = sm_client()
    started: list[bool] = []

    def run() -> None:
        with ep.endpoint_session(sm, NAMES, lambda: started.append(True)):
            msg = "boom"
            raise RuntimeError(msg)

    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError, match="boom"):
        run()
    assert started == [True]
    sm.delete_endpoint.assert_called_once_with(EndpointName=NAME)
    sm.delete_endpoint_config.assert_called_once_with(EndpointConfigName=NAME)
    sm.delete_model.assert_called_once_with(ModelName=NAME)
    for kind in ("endpoint", "endpoint config", "model"):
        assert f"deleted {kind} {NAME}" in caplog.text


def test_session_deletes_on_keyboard_interrupt() -> None:
    sm = sm_client()
    with pytest.raises(KeyboardInterrupt), ep.endpoint_session(sm, NAMES, lambda: None):
        raise KeyboardInterrupt
    sm.delete_endpoint.assert_called_once()
    sm.delete_model.assert_called_once()


def test_session_cleans_up_a_failed_deployment() -> None:
    sm = sm_client("Failed")

    def fail() -> None:
        msg = "endpoint failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError), ep.endpoint_session(sm, NAMES, fail):
        pytest.fail("the body must not run")
    sm.delete_endpoint.assert_called_once()
    sm.delete_endpoint_config.assert_called_once()


def test_session_waits_for_a_creating_endpoint(caplog: pytest.LogCaptureFixture) -> None:
    sm = sm_client("Creating")
    sm.get_waiter.return_value.wait.side_effect = [WaiterError("w", "timeout", {}), None]
    with caplog.at_level(logging.WARNING), ep.endpoint_session(sm, NAMES, lambda: None):
        pass
    assert "is Creating; waiting" in caplog.text
    assert "deleting anyway" in caplog.text
    sm.delete_endpoint.assert_called_once()


def test_missing_resources_count_as_deleted(caplog: pytest.LogCaptureFixture) -> None:
    sm = sm_client()
    sm.describe_endpoint.side_effect = not_found("DescribeEndpoint")
    sm.delete_endpoint.side_effect = not_found("DeleteEndpoint")
    sm.delete_endpoint_config.side_effect = not_found("DeleteEndpointConfig")
    sm.delete_model.side_effect = not_found("DeleteModel")
    with caplog.at_level(logging.INFO), ep.endpoint_session(sm, NAMES, lambda: None):
        pass
    assert caplog.text.count("was not there") == 3


def test_a_failed_deletion_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    sm = sm_client()
    sm.delete_model.side_effect = ClientError({"Error": {"Code": "Throttling"}}, "DeleteModel")
    sm.get_waiter.return_value.wait.side_effect = WaiterError("w", "timeout", {})
    with pytest.raises(AwsError, match="deprovision"), ep.endpoint_session(sm, NAMES, lambda: None):
        pass
    assert "Run scripts/deprovision.sh now" in caplog.text
    assert f"model {NAME}" in caplog.text
    sm.delete_endpoint_config.assert_called_once()


def test_describe_errors_other_than_not_found_are_reported() -> None:
    sm = sm_client()
    sm.describe_endpoint.side_effect = ClientError({"Error": {"Code": "Throttling"}}, "Describe")
    assert ep.delete_serving(sm, NAMES) == [f"endpoint {NAME}"]
    sm.delete_model.assert_called_once()


# --- records and evaluation -----------------------------------------------------------


def test_sample_records_are_valid_requests(config: Config, local: inf.ServingModel) -> None:
    panel = load_panel(config, config.data.split.train_end)
    targets = {(str(s), str(i)): 5.0 for s, i in zip(panel.store_id, panel.item_id, strict=True)}
    records = ep.sample_records(
        panel,
        config,
        local.spec.event_types,
        60,
        np.random.default_rng(0),
        base_stock_days=targets,
        stale_share=0.5,
    )
    assert len(records) == 60
    request = inf.parse_request(json.dumps({"records": records}), local)
    batch = inf.predict(request, local)
    used = [p.policy_used for p in batch.predictions]
    assert 10 < used.count("fallback") < 50
    holdout = config.data.split.holdout_start.isoformat()
    assert all(r["date"] >= holdout for r in records)
    assert all(len(r["recent_demand"]) == 28 for r in records)


def test_sample_records_without_targets_are_never_stale(
    config: Config, local: inf.ServingModel
) -> None:
    panel = load_panel(config, config.data.split.train_end)
    records = ep.sample_records(
        panel, config, local.spec.event_types, 20, np.random.default_rng(1), stale_share=1.0
    )
    assert all(r["as_of"] == r["date"] and "base_stock_days" not in r for r in records)


def test_tuned_base_stock(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_inventory.policies import tuning

    panel = load_panel(config, config.data.split.train_end)
    assert ep.tuned_base_stock(panel, config) == {}
    rows = pd.DataFrame({"store_id": ["CA_1"], "item_id": ["FOODS_1_001"], "target_days": [6.0]})
    monkeypatch.setattr(tuning, "cached_params", lambda p, c, n: rows)
    assert ep.tuned_base_stock(panel, config) == {("CA_1", "FOODS_1_001"): 6.0}


def handler_invoke(model: inf.ServingModel) -> ep.Invoke:
    """What the endpoint would do, run locally through the four handlers."""

    def invoke(body: str) -> dict[str, Any]:
        batch = inf.predict_fn(inf.input_fn(body, "application/json"), model)
        out: dict[str, Any] = json.loads(inf.output_fn(batch, "application/json"))
        return out

    return invoke


def records_for(config: Config, local: inf.ServingModel, n: int) -> list[dict[str, Any]]:
    panel = load_panel(config, config.data.split.train_end)
    targets = {(str(s), str(i)): 5.0 for s, i in zip(panel.store_id, panel.item_id, strict=True)}
    return ep.sample_records(
        panel,
        config,
        local.spec.event_types,
        n,
        np.random.default_rng(2),
        base_stock_days=targets,
        stale_share=0.2,
    )


def test_evaluate_endpoint_parity(config: Config, local: inf.ServingModel) -> None:
    ticks = iter(range(100))
    result = ep.evaluate_endpoint(
        handler_invoke(local),
        local,
        records_for(config, local, 25),
        10,
        endpoint=NAME,
        clock=lambda: float(next(ticks)) / 10,
    )
    assert result.parity
    assert (result.records, result.requests, result.errors, result.mismatches) == (25, 3, 0, 0)
    assert result.latency_ms_p50 == pytest.approx(100.0)
    assert result.latency_ms_p95 == pytest.approx(100.0)
    assert result.fallback_records > 0
    assert result.model_version == local.model_version


def test_evaluate_endpoint_counts_mismatches_and_errors(
    config: Config, local: inf.ServingModel
) -> None:
    good = handler_invoke(local)
    calls = {"n": 0}

    def flaky(body: str) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            msg = "ModelError: 500"
            raise RuntimeError(msg)
        out = good(body)
        if calls["n"] == 2:
            out["predictions"][0]["order_qty"] += 1
        if calls["n"] == 3:
            out["predictions"] = out["predictions"][:1]
        return out

    result = ep.evaluate_endpoint(flaky, local, records_for(config, local, 30), 10, endpoint=NAME)
    assert not result.parity
    assert result.errors == 1
    assert result.mismatches == 1 + 10
    assert result.error_messages == ("ModelError: 500",)


def test_another_model_version_is_a_mismatch(config: Config, local: inf.ServingModel) -> None:
    good = handler_invoke(local)

    def other(body: str) -> dict[str, Any]:
        return {**good(body), "model_version": "ppo-other"}

    result = ep.evaluate_endpoint(other, local, records_for(config, local, 5), 5, endpoint=NAME)
    assert result.mismatches == 1


def test_runtime_invoker() -> None:
    runtime = MagicMock()
    runtime.invoke_endpoint.return_value = {"Body": io.BytesIO(b'{"predictions": []}')}
    assert ep.runtime_invoker(runtime, NAME)("{}") == {"predictions": []}
    kwargs = runtime.invoke_endpoint.call_args.kwargs
    assert kwargs["EndpointName"] == NAME
    assert kwargs["ContentType"] == "application/json"


def test_percentile_and_batches() -> None:
    assert ep.percentile([], 50) is None
    assert ep.percentile([1.0, 2.0, 3.0], 50) == 2.0
    assert [len(b) for b in ep.batches([{}] * 7, 3)] == [3, 3, 1]


# --- deploy-eval end to end -----------------------------------------------------------


def model_tar(model_dir: Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in sorted(model_dir.iterdir()):
            tar.add(path, arcname=path.name)
    return buffer.getvalue()


class FakeBoto:
    """A boto3 session whose S3 is moto and whose SageMaker clients are fakes."""

    def __init__(self, s3: Any, sm: Any, runtime: Any) -> None:
        self.clients = {"s3": s3, "sagemaker": sm, "sagemaker-runtime": runtime}

    def client(self, name: str) -> Any:
        return self.clients[name]


@pytest.fixture
def aws(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: Path
) -> Iterator[tuple[boto3.Session, Path]]:
    af.isolate(monkeypatch, tmp_path)
    env = tmp_path / ".env.aws"
    write_env_file(
        env,
        {"AWS_REGION": af.REGION, "RL_BUCKET": af.BUCKET, "RL_EXECUTION_ROLE_ARN": af.ROLE_ARN},
    )
    with mock_aws():
        s = af.session()
        s.client("s3").create_bucket(Bucket=af.BUCKET)
        s.client("s3").put_object(
            Bucket=af.BUCKET, Key=MODEL_KEY, Body=model_tar(workspace / "model")
        )
        yield s, env


def deploy_eval_args(
    workspace: Path, env: Path, tmp_path: Path, **changes: Any
) -> ep.DeployEvalArgs:
    overrides = (
        *sf.TINY,
        f"data.processed_dir={workspace / 'data'}",
        f"sagemaker.endpoint.results_dir={tmp_path / 'endpoint'}",
        f"baselines.results_dir={tmp_path / 'baselines'}",
    )
    values: dict[str, Any] = {
        "config_path": sf.SMOKE,
        "overrides": overrides,
        "model_data": f"s3://{af.BUCKET}/{MODEL_KEY}",
        "samples": 24,
        "run_id": "test",
        "env_file": env,
    }
    values.update(changes)
    return ep.DeployEvalArgs(**values)


def test_deploy_eval_deploys_checks_and_deletes(
    aws: tuple[boto3.Session, Path], workspace: Path, tmp_path: Path
) -> None:
    s, env = aws
    sm = sm_client()
    regions: list[str] = []
    served: dict[str, inf.ServingModel] = {}

    class Runtime:
        def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["EndpointName"] == NAME
            out = handler_invoke(served["model"])(kwargs["Body"].decode())
            return {"Body": io.BytesIO(json.dumps(out).encode())}

    built: dict[str, Any] = {}

    def factory(kwargs: Any, session: Any) -> MagicMock:
        built.update(kwargs=kwargs, bundle=bundle_files(Path(kwargs["source_dir"])))
        model = MagicMock()

        def deploy(**deploy_kwargs: Any) -> None:
            built["deploy"] = deploy_kwargs
            served["model"] = inf.model_fn(tmp_path / "endpoint" / "test" / "model")

        model.deploy.side_effect = deploy
        return model

    result = ep.deploy_eval(
        deploy_eval_args(workspace, env, tmp_path),
        session_factory=lambda profile, region: (
            regions.append(region) or FakeBoto(s.client("s3"), sm, Runtime())
        ),
        model_factory=factory,
        sagemaker_session_factory=lambda boto, bucket: ("session", bucket),
        now=NOW,
    )
    assert result.parity
    assert result.records == 24
    assert regions == [af.REGION]
    assert built["kwargs"]["model_data"] == f"s3://{af.BUCKET}/{MODEL_KEY}"
    assert "inference.py" in built["bundle"]
    assert built["deploy"]["instance_type"] == "ml.m5.large"
    sm.delete_endpoint.assert_called_once_with(EndpointName=NAME)
    sm.delete_model.assert_called_once_with(ModelName=NAME)
    saved = json.loads((tmp_path / "endpoint" / "test" / "endpoint_eval.json").read_text("utf-8"))
    assert saved["parity"] is True
    assert saved["deleted"] is True
    assert saved["latency_ms_p95"] is not None
    assert saved["endpoint_lifetime_seconds"] >= 0


def test_deploy_eval_deletes_when_the_evaluation_breaks(
    aws: tuple[boto3.Session, Path], workspace: Path, tmp_path: Path
) -> None:
    s, env = aws
    sm = sm_client()
    runtime = MagicMock()
    runtime.invoke_endpoint.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        ep.deploy_eval(
            deploy_eval_args(workspace, env, tmp_path),
            session_factory=lambda profile, region: FakeBoto(s.client("s3"), sm, runtime),
            model_factory=lambda kwargs, session: MagicMock(),
            sagemaker_session_factory=lambda boto, bucket: None,
            now=NOW,
        )
    sm.delete_endpoint.assert_called_once()
    sm.delete_endpoint_config.assert_called_once()
    sm.delete_model.assert_called_once()


def test_resolve_model_data() -> None:
    sm = MagicMock()
    sm.describe_training_job.return_value = {
        "TrainingJobName": "j",
        "TrainingJobStatus": "Completed",
        "ModelArtifacts": {"S3ModelArtifacts": "s3://b/j/model.tar.gz"},
    }
    args = ep.DeployEvalArgs(Path("c.yaml"), job="j")
    assert ep.resolve_model_data(sm, args) == "s3://b/j/model.tar.gz"
    assert ep.resolve_model_data(sm, ep.DeployEvalArgs(Path("c"), model_data="s3://x")) == "s3://x"
    with pytest.raises(AwsError, match="--job"):
        ep.resolve_model_data(sm, ep.DeployEvalArgs(Path("c")))
    sm.describe_training_job.return_value["TrainingJobStatus"] = "InProgress"
    with pytest.raises(AwsError, match="InProgress"):
        ep.resolve_model_data(sm, args)


# --- CLI ------------------------------------------------------------------------------


@pytest.mark.parametrize("parity", [True, False])
def test_cli_deploy_eval(monkeypatch: pytest.MonkeyPatch, parity: bool) -> None:
    seen: list[ep.DeployEvalArgs] = []

    def fake(args: ep.DeployEvalArgs) -> Any:
        seen.append(args)
        return MagicMock(parity=parity)

    monkeypatch.setattr(ep, "deploy_eval", fake)
    argv = ["deploy-eval", "--job", "j", "--config", "configs/ppo.yaml", "--samples", "10"]
    assert aws_cli.main([*argv, "--set", "seed=1", "--region", "eu-west-1"]) == (0 if parity else 1)
    assert seen[0].region == "eu-west-1"
    assert seen[0].job == "j"
    assert seen[0].samples == 10
    assert seen[0].overrides == ("seed=1",)


def test_cli_deploy_eval_needs_one_model_source() -> None:
    with pytest.raises(SystemExit):
        aws_cli.main(["deploy-eval", "--config", "c.yaml"])
    with pytest.raises(SystemExit):
        aws_cli.main(["deploy-eval", "--job", "j", "--model-data", "s3://x", "--config", "c"])


def test_cli_deploy_eval_errors_exit_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ep, "deploy_eval", MagicMock(side_effect=AwsError("no .env.aws")))
    assert aws_cli.main(["deploy-eval", "--job", "j", "--config", "c.yaml"]) == 1
    assert "no .env.aws" in caplog.text


def test_grid_fixture_has_every_store_for_the_round_trip() -> None:
    assert len(grid_paths(n_items=1, n_stores=2)["store_id"].unique()) == 2
