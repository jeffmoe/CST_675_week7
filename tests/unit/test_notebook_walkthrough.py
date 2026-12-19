"""The notebook's sections on a tiny dry run, and their SageMaker paths with fakes."""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError
from matplotlib.figure import Figure

from fixtures import aws_factory as af
from fixtures.panel_factory import grid_paths
from rl_inventory.aws import endpoint as ep
from rl_inventory.aws.inference import model_fn
from rl_inventory.notebook import runtime as rt
from rl_inventory.notebook import walkthrough as wt
from rl_inventory.training.callbacks import metric_line

REPO = Path(__file__).resolve().parents[2]
NOW = dt.datetime(2026, 12, 19, 12, 0, tzinfo=dt.timezone.utc)
TINY = (
    "env.episode_length=12",
    "training.ppo.n_steps=16",
    "training.ppo.batch_size=48",
    "training.ppo.n_epochs=1",
    "training.ppo.net_arch_pi=[16]",
    "training.ppo.net_arch_vf=[16]",
    "training.total_timesteps=192",
    "training.evaluation.validation_days=14",
    "training.evaluation.eval_freq_timesteps=96",
    "training.checkpoint_freq_timesteps=96",
    "evaluation.explain.n_states=20",
)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory: pytest.TempPathFactory) -> rt.NotebookContext:
    work = tmp_path_factory.mktemp("notebook")
    (work / "data").mkdir()
    grid_paths(n_items=3, n_stores=2).to_parquet(work / "data" / "demand_paths.parquet")
    env = rt.JobEnv(af.BUCKET, af.ROLE_ARN, af.REGION, None, "rl-inventory")
    overrides = (*rt.dry_run_overrides(work), "costs.fixed_order_cost=0.2", *TINY)
    context = rt.NotebookContext(REPO, True, work, overrides, env, None)
    rt.prepare_baselines(context.config("configs/smoke.yaml"))
    return context


@pytest.fixture(scope="module")
def trained(ctx: rt.NotebookContext) -> tuple[wt.TrainingJob, wt.FetchedRun]:
    with wt.training_job(ctx, "configs/smoke.yaml", now=NOW) as job:
        result = job.estimator.fit({"training": job.data_uri}, job_name=job.job_name)
    assert result.num_timesteps >= 192
    return job, wt.fetch_run(ctx, job)


@pytest.fixture(scope="module")
def evaluated(ctx: rt.NotebookContext, trained: Any) -> Path:
    job, run = trained
    return wt.evaluate_model(job.config, run.model_dir, "nb-test", stress=False)


# --- 2. environment ---------------------------------------------------------------------


def test_observation_and_step_tables(ctx: rt.NotebookContext) -> None:
    config = ctx.config("configs/smoke.yaml")
    env = wt.demo_env(config, 10, seed=1)
    obs = env.reset()
    table = wt.observation_table(env, obs)
    assert list(table["feature"]) == env.feature_spec.names
    assert env.action_space.n == 22
    step = wt.step_table(env, np.full(env.num_envs, 7))
    assert len(step) == env.num_envs == 6
    np.testing.assert_allclose(step["reward"], step["check"], atol=1e-5)
    assert (step["order_qty"] >= 0).all()


def test_step_table_refuses_the_last_day(ctx: rt.NotebookContext) -> None:
    env = wt.demo_env(ctx.config("configs/smoke.yaml"), 1, seed=1)
    env.reset()
    with pytest.raises(rt.NotebookError, match="ended"):
        wt.step_table(env, np.zeros(env.num_envs, dtype=np.int64))


def test_demo_needs_enough_history(ctx: rt.NotebookContext) -> None:
    with pytest.raises(rt.NotebookError, match="too short"):
        wt.demo_env(ctx.config("configs/smoke.yaml"), 5000, seed=1)


def test_interaction_runs(ctx: rt.NotebookContext) -> None:
    config = ctx.config("configs/smoke.yaml")
    runs = pd.concat([wt.interaction_run(config, p, 20, seed=3) for p in wt.DEMO_POLICIES])
    assert len(runs) == 40
    assert runs.groupby("policy")["day"].max().tolist() == [20, 20]
    summary = wt.interaction_summary(runs).set_index("policy")
    assert set(summary.index) == {"random", "base_stock"}
    assert summary["fill_rate"].between(0, 1).all()
    np.testing.assert_allclose(
        summary["cost"], summary[["holding", "lost_sales", "ordering"]].sum(axis=1)
    )
    with pytest.raises(rt.NotebookError, match="policy"):
        wt.interaction_run(config, "ppo", 5, seed=3)


# --- 3. hyperparameters -----------------------------------------------------------------


def test_markdown_section() -> None:
    text = wt.markdown_section(REPO / "docs" / "training.md", "### The brief's hyperparameters")
    assert text.startswith("The course brief's")
    assert "| `gamma: 0.95` |" in text
    assert "### Hyperparameters on the command line" not in text
    with pytest.raises(rt.NotebookError, match="no heading"):
        wt.markdown_section(REPO / "docs" / "training.md", "### Nope")


def test_markdown_section_stops_at_a_higher_heading(tmp_path: Path) -> None:
    doc = tmp_path / "d.md"
    doc.write_text("## A\n\nbody\n#not a heading\n### B\n\nmore\n## C\n\nx\n", encoding="utf-8")
    assert wt.markdown_section(doc, "## A") == "body\n#not a heading\n### B\n\nmore"


def test_ppo_settings(ctx: rt.NotebookContext) -> None:
    table = wt.ppo_settings(ctx.config("configs/smoke.yaml")).set_index("setting")["value"]
    assert table["gamma (rl.gamma)"] == "0.99"
    assert table["ppo.n_steps"] == "16"


# --- 4 and 5. training and monitoring ---------------------------------------------------


def test_dry_run_training_and_fetch(ctx: rt.NotebookContext, trained: Any) -> None:
    job, run = trained
    assert job.job_name == "rl-inventory-ppo-20261219-120000"
    assert job.data_uri == str(ctx.work_dir / "data")
    assert job.config.require_training().run_dir == ctx.work_dir / "training" / job.job_name
    assert (run.model_dir / "feature_spec.json").is_file()
    assert job.estimator.model_data == str(run.model_dir)
    assert wt.model_data(ctx, job, run) == str(run.model_dir)


def test_training_metrics_from_the_csv(ctx: rt.NotebookContext, trained: Any) -> None:
    job, run = trained
    metrics = wt.training_metrics(ctx, job, run)
    assert list(metrics.columns) == list(wt.HISTORY_COLUMNS.values())
    assert len(metrics) >= 1
    fig = wt.plot_cost_and_fill(metrics)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2


def _row(i: int) -> dict[str, float]:
    return {
        "reward": -0.5 + i / 10,
        "total_cost": 100.0 + i,
        "fill_rate": 0.95,
        "worst_store_fill_rate": 0.9,
        "floor_breaches": i % 2,
    }


def test_parse_metric_lines_uses_the_job_regexes() -> None:
    lines = [
        f"2026-12-19 12:00:0{i} INFO rl_inventory.training.callbacks: {metric_line(i, _row(i))}"
        for i in range(1, 4)
    ]
    lines += ["EVAL timestep=96 cost=1.0 fill_rate=1.0 worst_fill=1.0", "unrelated"]
    frame = wt.parse_metric_lines(lines)
    assert frame["episode"].tolist() == [1, 2, 3]
    assert frame["reward"].tolist() == pytest.approx([-0.4, -0.3, -0.2])
    assert frame["floor_breaches"].tolist() == [1, 0, 1]
    assert wt.parse_metric_lines(["nothing"]).empty


def test_log_lines_pages_through_every_stream() -> None:
    logs = MagicMock()
    logs.describe_log_streams.return_value = {
        "logStreams": [{"logStreamName": "job/algo-1"}, {"logStreamName": "job/algo-2"}]
    }
    pages = {
        ("job/algo-1", None): {"events": [{"message": "a"}], "nextForwardToken": "t1"},
        ("job/algo-1", "t1"): {"events": [{"message": "b"}], "nextForwardToken": "t1"},
        ("job/algo-2", None): {"events": [{"message": "c"}]},
    }
    logs.get_log_events.side_effect = lambda **kw: pages[(kw["logStreamName"], kw.get("nextToken"))]
    assert wt.log_lines(logs, "job") == ["a", "b", "c"]
    assert logs.describe_log_streams.call_args.kwargs["logStreamNamePrefix"] == "job/"


def _aws_context(ctx: rt.NotebookContext, clients: dict[str, Any]) -> rt.NotebookContext:
    session = MagicMock()
    session.client.side_effect = lambda name: clients[name]
    return rt.NotebookContext(REPO, False, ctx.work_dir, (), ctx.job_env, session)


def test_training_metrics_from_cloudwatch(ctx: rt.NotebookContext, trained: Any) -> None:
    job, run = trained
    logs = MagicMock()
    logs.describe_log_streams.return_value = {"logStreams": [{"logStreamName": "s"}]}
    logs.get_log_events.return_value = {"events": [{"message": metric_line(1, _row(1))}]}
    real = _aws_context(ctx, {"logs": logs})
    assert wt.training_metrics(real, job, run)["episode"].tolist() == [1]
    logs.get_log_events.return_value = {"events": []}
    assert len(wt.training_metrics(real, job, run)) >= 1  # falls back to the CSV


def test_sagemaker_training_path(ctx: rt.NotebookContext, monkeypatch: pytest.MonkeyPatch) -> None:
    made: dict[str, Any] = {}

    def factory(kwargs: Any, session: Any) -> MagicMock:
        made.update(kwargs=kwargs, session=session)
        return MagicMock(model_data="s3://b/output/job/output/model.tar.gz")

    monkeypatch.setattr(wt, "sagemaker_session", lambda boto, bucket: ("sm-session", bucket))
    s3 = MagicMock()
    s3.head_object.side_effect = ClientError({"Error": {"Code": "404"}}, "HeadObject")
    real = _aws_context(ctx, {"s3": s3})
    with wt.training_job(
        real, "configs/smoke.yaml", (*ctx.overrides,), now=NOW, estimator_factory=factory
    ) as job:
        assert Path(made["kwargs"]["source_dir"]).is_dir()
        job.estimator.fit({"training": job.data_uri}, job_name=job.job_name)
    assert job.data_uri.startswith(f"s3://{af.BUCKET}/data/")
    assert made["session"] == ("sm-session", af.BUCKET)
    run = wt.FetchedRun(ctx.work_dir / "m", ctx.work_dir / "o")
    assert wt.model_data(real, job, run) == "s3://b/output/job/output/model.tar.gz"
    with pytest.raises(rt.NotebookError, match="model_data"):
        wt.model_data(real, wt.TrainingJob("j", "u", MagicMock(model_data=None), job.config), run)
    got = {"model": ctx.work_dir / "m", "output": ctx.work_dir / "o"}
    monkeypatch.setattr(wt, "fetch", lambda sm, s3c, name, results: got)
    assert wt.fetch_run(_aws_context(ctx, {"s3": s3, "sagemaker": MagicMock()}), job) == run


# --- 6, 8 and 9. evaluation -------------------------------------------------------------


def test_evaluation_tables(evaluated: Path) -> None:
    gate = wt.gate_table(evaluated)
    assert set(gate.columns) == {"segment", "verdict", "hybrid uses", "scenarios failed"}
    assert gate.attrs["overall"] in {"pass", "fail", "incomplete"}
    hyp = wt.hypotheses_table(evaluated)
    assert hyp["id"].tolist() == ["H1", "H2", "H3", "H4", "H5"]
    assert "## Gate B" in wt.summary_markdown(evaluated)
    figures = wt.evaluation_figures(evaluated)
    assert [f.name for f in figures] == [
        n for n in wt.EVAL_FIGURES if (evaluated / "figures" / n).is_file()
    ]
    assert figures
    compared = wt.compare_runs({"a": evaluated, "b": evaluated})
    assert compared["run"].tolist() == ["a", "b"]
    assert compared.loc[0, "total_cost"] == compared.loc[1, "total_cost"]


# --- 7. endpoint ------------------------------------------------------------------------


def test_local_endpoint_round_trip(ctx: rt.NotebookContext, trained: Any) -> None:
    job, run = trained
    local = model_fn(run.model_dir)
    records = wt.endpoint_records(job.config, local, 12)
    sm = wt.sagemaker_client(ctx)
    names = ep.serving_names("rl-inventory", NOW)
    kwargs = ep.deploy_kwargs(job.config, ctx.job_env, names)
    with (
        wt.serving_model(ctx, job.config, str(run.model_dir), names, sm) as model,
        ep.endpoint_session(sm, names, start=lambda: None),
    ):
        predictor = ep.deploy(model, kwargs)
        assert wt.remaining_endpoints(sm, "rl-inventory") == [names.endpoint]
        result = ep.evaluate_endpoint(
            wt.invoker(ctx, predictor), local, records, 5, endpoint=names.endpoint
        )
    assert result.parity
    assert result.requests == 3
    assert wt.remaining_endpoints(sm, "rl-inventory") == []
    assert sm.endpoints == set()
    assert sm.configs == set()
    assert sm.models == set()
    with pytest.raises(ClientError, match="Could not find"):
        sm.describe_endpoint(EndpointName=names.endpoint)


def test_sagemaker_serving_path(
    ctx: rt.NotebookContext, trained: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _ = trained
    built: dict[str, Any] = {}
    monkeypatch.setattr(wt, "sagemaker_session", lambda boto, bucket: "sm-session")
    monkeypatch.setattr(ep, "build_model", lambda kw, s: built.update(kw=kw, s=s) or "model")
    runtime = MagicMock()
    runtime.invoke_endpoint.return_value = {"Body": io.BytesIO(b'{"predictions": []}')}
    real = _aws_context(ctx, {"sagemaker-runtime": runtime})
    names = ep.serving_names("rl-inventory", NOW)
    with wt.serving_model(real, job.config, "s3://b/m.tar.gz", names, MagicMock()) as model:
        assert model == "model"
        assert (Path(built["kw"]["source_dir"]) / "inference.py").is_file()
    assert built["s"] == "sm-session"
    predictor = MagicMock(endpoint_name=names.endpoint)
    assert wt.invoker(real, predictor)(json.dumps({"records": []})) == {"predictions": []}
    assert runtime.invoke_endpoint.call_args.kwargs["EndpointName"] == names.endpoint
    assert wt.endpoint_log_group(names.endpoint).endswith(names.endpoint)


# --- 10. clean-up -----------------------------------------------------------------------


def test_remaining_endpoints_without_permission(caplog: pytest.LogCaptureFixture) -> None:
    sm = MagicMock()
    sm.list_endpoints.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "ListEndpoints"
    )
    assert wt.remaining_endpoints(sm, "rl-inventory") is None
    assert "aws_status.sh" in caplog.text


def test_deprovision_command(ctx: rt.NotebookContext) -> None:
    assert wt.deprovision_command(ctx) == f"scripts/deprovision.sh --region {af.REGION} --keep-data"
    env = rt.JobEnv(af.BUCKET, af.ROLE_ARN, af.REGION, "dev", "rl-inventory")
    other = rt.NotebookContext(REPO, False, ctx.work_dir, (), env, None)
    assert wt.deprovision_command(other, keep_data=False) == (
        f"scripts/deprovision.sh --profile dev --region {af.REGION}"
    )
