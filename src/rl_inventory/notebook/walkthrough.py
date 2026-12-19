"""One function per section of ``notebooks/rl_inventory_sagemaker.ipynb``.

Each function works the same way in a dry run and on SageMaker; only the source of the
result changes:

=============================  =================================  ==============================
Section                        SageMaker                          Dry run (``DRY_RUN=1``)
=============================  =================================  ==============================
4. Train                       ``PyTorch`` estimator, ``fit``     :class:`LocalEstimator` trains
                                                                  in the kernel
5. Monitor                     ``METRIC`` lines from the job's    ``reward_history.csv``
                               CloudWatch log streams
6. Evaluate                    the fetched ``model.tar.gz``       the local model folder
7. Endpoint                    ``PyTorchModel`` on ``ml.m5.large``  :class:`LocalModel`: the
                                                                  handlers, called directly
10. Clean up                   ``ListEndpoints``                  the local registry
=============================  =================================  ==============================

Monitoring reads the CloudWatch *log streams* of the job with the regexes the job's
``metric_definitions`` use, because the execution role may read
``/aws/sagemaker/*`` logs but not the CloudWatch metrics API. ``rl-inventory aws
monitor`` reads the metrics themselves from a laptop.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import json
import logging
import re
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from botocore.exceptions import ClientError
from matplotlib.figure import Figure

from rl_inventory.aws import endpoint as ep
from rl_inventory.aws.common import ENDPOINT_LOG_GROUP, TRAINING_LOG_GROUP
from rl_inventory.aws.inference import ServingModel, input_fn, model_fn, output_fn, predict_fn
from rl_inventory.aws.monitor import fetch
from rl_inventory.aws.training_job import (
    TRAINING_CHANNEL,
    LaunchArgs,
    build_estimator,
    job_name,
    prepared_job,
    sagemaker_session,
)
from rl_inventory.config import Config
from rl_inventory.env.coupled_env import SharedPolicyVecEnv
from rl_inventory.env.scenario import history_days
from rl_inventory.evaluation.pipeline import evaluate
from rl_inventory.figure_style import CATEGORICAL, DPI, INK, style_axes
from rl_inventory.notebook.runtime import NotebookContext, NotebookError, prepare_baselines
from rl_inventory.policies import pipeline as baselines
from rl_inventory.policies.tuning import (
    cached_params,
    policy_from_days,
    resolve_fixed_order_cost,
    tuned_days,
)
from rl_inventory.training import train as tr
from rl_inventory.training.callbacks import METRIC_DEFINITIONS
from rl_inventory.training.plots import find_history

logger = logging.getLogger(__name__)

HISTORY_COLUMNS = {
    "episode": "episode",
    "reward": "reward",
    "total_cost": "cost",
    "fill_rate": "fill_rate",
    "worst_store_fill_rate": "worst_fill_rate",
    "floor_breaches": "floor_breaches",
}
"""``reward_history.csv`` column -> the name of the matching CloudWatch metric."""
EVAL_FIGURES = (
    "cost_by_policy.png",
    "cost_components_by_policy.png",
    "fill_rate_by_store.png",
    "snap_gap.png",
    "segment_heatmap.png",
)
COMPARE_METRICS = ("total_cost", "fill_rate", "worst_store_fill_rate", "floor_breaches")
DEMO_POLICIES = ("random", "base_stock")


# --- 2. the environment -----------------------------------------------------------------


def demo_env(config: Config, days: int, seed: int) -> SharedPolicyVecEnv:
    """One world of every item, base case, on the last ``days`` days of training.

    Raises:
        NotebookError: If the training window is shorter than ``days`` plus the history.
    """
    resolved = resolve_fixed_order_cost(config)
    panel = tr.load_panel(resolved, resolved.data.split.train_end)
    start = panel.offset(resolved.data.split.train_end) - days + 1
    if start - history_days(resolved) < 0:
        msg = f"the training window is too short for a {days}-day demo"
        raise NotebookError(msg)
    return SharedPolicyVecEnv(
        panel,
        resolved,
        1,
        seed=seed,
        randomize=False,
        shocks=False,
        start=start,
        episode_length=days,
    )


def observation_table(env: SharedPolicyVecEnv, observation: npt.ArrayLike) -> pd.DataFrame:
    """The observation spec, with the first slot's values."""
    spec = env.feature_spec
    first = np.asarray(observation)[0]
    table: pd.DataFrame = pd.DataFrame(
        {
            "feature": [f.name for f in spec.features],
            "scaling": [f.scaling for f in spec.features],
            "low": [f.low for f in spec.features],
            "high": [f.high for f in spec.features],
            "slot 0": first,
        }
    )
    return table


def step_table(env: SharedPolicyVecEnv, actions: npt.ArrayLike) -> pd.DataFrame:
    """Step every slot once and decompose its reward (plan 2.6).

    ``reward = -(holding + lost_sales + ordering) / (mu * price)`` per slot; the
    ``reward`` column is what the VecEnv returned, ``check`` recomputes it.

    Raises:
        NotebookError: If the step ended the episode (use a longer demo).
    """
    a = np.asarray(actions, dtype=np.int64)
    _, rewards, dones, _ = env.step(a)
    if dones.any():
        msg = "the episode ended on this step; build the demo with more days"
        raise NotebookError(msg)
    world = env.worlds[0]
    engine = world.engine
    day = engine.day - 1
    trace = engine.trace
    frame = pd.DataFrame(
        {
            "store": env.store_ids,
            "item": world.panel.item_id,
            "k": a,
            "order_qty": trace.orders[day],
            "demand": trace.demand[day],
            "sales": trace.sales[day],
            "lost": trace.lost[day],
            "holding": trace.holding_cost[day],
            "lost_sales": trace.lost_sales_cost[day],
            "ordering": trace.ordering_cost[day],
            "scale": world.scale,
            "reward": rewards,
        }
    )
    frame["check"] = -(frame["holding"] + frame["lost_sales"] + frame["ordering"]) / frame["scale"]
    table: pd.DataFrame = frame
    return table


def base_stock_policy(config: Config, env: SharedPolicyVecEnv) -> Any:
    """The tuned base-stock policy, in the slot order of ``env``'s world.

    Raises:
        TuningError: If ``baselines tune`` has not been run for this config.
    """
    resolved = resolve_fixed_order_cost(config)
    table = cached_params(baselines.load_panel(resolved), resolved, "base_stock")
    panel = env.worlds[0].panel
    return policy_from_days("base_stock", tuned_days(table, "base_stock", panel), panel.mu)


def interaction_run(config: Config, policy: str, days: int, seed: int) -> pd.DataFrame:
    """Run ``policy`` (``random`` or ``base_stock``) for ``days`` days; one row per day.

    Both start on the same day with the same seed. The random agent acts through the
    VecEnv, as PPO does; the base-stock orders units through the same engine and rules.

    Raises:
        NotebookError: If ``policy`` is unknown.
    """
    if policy not in DEMO_POLICIES:
        msg = f"policy must be one of {DEMO_POLICIES}, got {policy!r}"
        raise NotebookError(msg)
    env = demo_env(config, days, seed)
    env.reset()
    world = env.worlds[0]
    engine = world.engine  # the VecEnv starts a new engine after the last day; keep this one
    scale = world.scale
    rng = np.random.default_rng(seed)
    orderer = base_stock_policy(config, env) if policy == "base_stock" else None
    rows = []
    for t in range(days):
        if orderer is None:
            env.step(rng.integers(0, config.env.n_actions, size=env.num_envs))
        else:
            engine.step_quantities(orderer.act(None, engine.policy_context()))
        trace = engine.trace
        cost = trace.holding_cost[t] + trace.lost_sales_cost[t] + trace.ordering_cost[t]
        rows.append(
            {
                "policy": policy,
                "day": t + 1,
                "reward": float(np.mean(-cost / scale)),
                "cost": float(cost.sum()),
                "holding": float(trace.holding_cost[t].sum()),
                "lost_sales": float(trace.lost_sales_cost[t].sum()),
                "ordering": float(trace.ordering_cost[t].sum()),
                "demand": int(trace.demand[t].sum()),
                "sales": int(trace.sales[t].sum()),
            }
        )
    frame = pd.DataFrame(rows)
    frame["fill_rate_to_date"] = frame["sales"].cumsum() / frame["demand"].cumsum().clip(lower=1)
    table: pd.DataFrame = frame
    return table


def interaction_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Totals per policy of :func:`interaction_run` rows."""
    grouped = runs.groupby("policy", sort=False)
    out = grouped[["cost", "holding", "lost_sales", "ordering", "reward"]].sum()
    out["fill_rate"] = grouped["sales"].sum() / grouped["demand"].sum().clip(lower=1)
    out = out.rename(columns={"reward": "cumulative_reward"})
    table: pd.DataFrame = out.reset_index()
    return table


# --- 3. hyperparameters -----------------------------------------------------------------


def markdown_section(path: Path, heading: str) -> str:
    """The text under ``heading`` in a Markdown file, up to the next heading of its level.

    Raises:
        NotebookError: If the heading is not there.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    level = len(heading) - len(heading.lstrip("#"))
    try:
        first = lines.index(heading)
    except ValueError as exc:
        msg = f"{path} has no heading {heading!r}"
        raise NotebookError(msg) from exc
    body: list[str] = []
    for line in lines[first + 1 :]:
        hashes = len(line) - len(line.lstrip("#"))
        if 0 < hashes <= level and line[hashes : hashes + 1] == " ":
            break
        body.append(line)
    return "\n".join(body).strip()


def ppo_settings(config: Config) -> pd.DataFrame:
    """The PPO hyperparameters of a config, with gamma (``rl.gamma``)."""
    t = config.require_training()
    values: dict[str, Any] = {
        "algo": t.algo,
        "gamma (rl.gamma)": config.rl.gamma,
        **{f"ppo.{k}": v for k, v in t.ppo.model_dump().items()},
        "world.n_worlds": t.world.n_worlds,
        "world.items_per_world": t.world.items_per_world,
        "total_timesteps": t.total_timesteps,
    }
    table: pd.DataFrame = pd.DataFrame(
        {"setting": list(values), "value": [str(v) for v in values.values()]}
    )
    return table


# --- 4. training ------------------------------------------------------------------------


class LocalEstimator:
    """Dry-run stand-in for the SageMaker estimator: ``fit`` trains in this kernel.

    It reads the training channel from a local folder, as the SageMaker container reads
    ``SM_CHANNEL_TRAINING``, and writes the run where ``training.run_dir`` says.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.model_data: str | None = None
        self.result: tr.TrainResult | None = None

    def fit(
        self, inputs: Mapping[str, str], *, job_name: str | None = None, **_: Any
    ) -> tr.TrainResult:
        """Train on ``inputs["training"]`` (a local folder)."""
        data_dir = Path(inputs[TRAINING_CHANNEL])
        args = tr.TrainArgs(None, (), data_dir, None, None, None)
        paths = tr.RunPaths.resolve(self.config, args)
        logger.info("dry run: training %s locally on %s", job_name or "the run", data_dir)
        self.result = tr.train(self.config, paths)
        self.model_data = str(paths.model_dir)
        return self.result


@dataclasses.dataclass(frozen=True)
class TrainingJob:
    """What section 4 needs: the job name, the channel and the estimator."""

    job_name: str
    data_uri: str
    estimator: Any
    config: Config


@contextlib.contextmanager
def training_job(
    context: NotebookContext,
    config_path: str | Path,
    settings: Sequence[str] = (),
    *,
    now: dt.datetime | None = None,
    estimator_factory: Any = build_estimator,
) -> Iterator[TrainingJob]:
    """Upload the data, package the code and build the estimator; ``fit`` it in the block.

    The code bundle exists only inside the block. A dry run trains into
    ``<training.run_dir>/<job name>``, so a second run starts afresh instead of resuming.
    """
    when = now or dt.datetime.now(dt.timezone.utc)
    if context.dry_run:
        first = context.config(config_path, *settings)
        name = job_name(context.job_env.project, first.require_training().algo, when)
        run_dir = first.require_training().run_dir / name
        config = context.config(config_path, *settings, f"training.run_dir={run_dir.as_posix()}")
        data_uri = str(config.data.processed_dir)
        logger.info("dry run: the training channel is the local folder %s", data_uri)
        yield TrainingJob(name, data_uri, LocalEstimator(config), config)
        return
    path = Path(config_path)
    args = LaunchArgs(
        config_path=path if path.is_absolute() else context.repo / path,
        settings=tuple(settings),
        job_env=context.job_env,
    )
    with prepared_job(
        args,
        session_factory=lambda _p, _r: context.session,
        estimator_factory=estimator_factory,
        sagemaker_session_factory=sagemaker_session,
        now=when,
    ) as job:
        yield TrainingJob(job.job_name, job.data_uri, job.estimator, job.config)


@dataclasses.dataclass(frozen=True)
class FetchedRun:
    """A finished run's folders."""

    model_dir: Path
    output_dir: Path


def fetch_run(context: NotebookContext, job: TrainingJob) -> FetchedRun:
    """The job's model and outputs locally (downloaded from S3 outside a dry run)."""
    if context.dry_run:
        paths = tr.RunPaths.resolve(job.config)
        return FetchedRun(paths.model_dir, paths.output_dir)
    results = job.config.require_sagemaker().results_dir
    got = fetch(context.client("sagemaker"), context.client("s3"), job.job_name, results)
    return FetchedRun(got["model"], got["output"])


# --- 5. monitoring ----------------------------------------------------------------------


def parse_metric_lines(lines: Sequence[str]) -> pd.DataFrame:
    """Training metrics from ``METRIC`` log lines, with the job's metric regexes.

    Returns:
        One row per episode line: ``episode``, ``reward``, ``cost``, ``fill_rate``,
        ``worst_fill_rate``, ``floor_breaches``.
    """
    patterns = [
        (d["Name"].split(":", 1)[1], re.compile(d["Regex"]))
        for d in METRIC_DEFINITIONS
        if d["Name"].startswith("train:")
    ]
    rows = []
    for line in lines:
        if "METRIC " not in line:  # the job's regexes search anywhere (log prefixes)
            continue
        row: dict[str, float] = {}
        for name, pattern in patterns:
            match = pattern.search(line + " ")
            if match:
                row[name] = float(match.group(1))
        if "episode" in row:
            rows.append(row)
    frame = pd.DataFrame(rows, columns=list(HISTORY_COLUMNS.values()))
    table: pd.DataFrame = frame.astype({"episode": "int64"}) if len(frame) else frame
    return table


def log_lines(logs: Any, job: str, group: str = TRAINING_LOG_GROUP) -> list[str]:
    """Every message of the job's CloudWatch log streams, oldest first."""
    streams = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=f"{job}/")
    lines: list[str] = []
    for stream in streams.get("logStreams", []):
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {
                "logGroupName": group,
                "logStreamName": stream["logStreamName"],
                "startFromHead": True,
            }
            if token:
                kwargs["nextToken"] = token
            page = logs.get_log_events(**kwargs)
            lines.extend(e["message"] for e in page.get("events", []))
            nxt = page.get("nextForwardToken")
            if not nxt or nxt == token:
                break
            token = nxt
    return lines


def history_metrics(output_dir: Path) -> pd.DataFrame:
    """The same columns as :func:`parse_metric_lines`, from ``reward_history.csv``."""
    frame = pd.read_csv(find_history(output_dir))
    table: pd.DataFrame = frame[list(HISTORY_COLUMNS)].rename(columns=HISTORY_COLUMNS)
    return table


def training_metrics(context: NotebookContext, job: TrainingJob, run: FetchedRun) -> pd.DataFrame:
    """Per-episode training metrics: CloudWatch logs on SageMaker, the CSV in a dry run."""
    if context.dry_run:
        return history_metrics(run.output_dir)
    frame = parse_metric_lines(log_lines(context.client("logs"), job.job_name))
    if frame.empty:
        logger.warning("no METRIC lines in the job's logs yet; using reward_history.csv")
        return history_metrics(run.output_dir)
    return frame


def plot_cost_and_fill(metrics: pd.DataFrame) -> Figure:
    """Episode cost and fill rate (chain and worst store), one axis each."""
    fig = Figure(figsize=(9, 3.4), dpi=DPI)
    cost_ax, fill_ax = fig.subplots(1, 2)
    cost_ax.plot(metrics["episode"], metrics["cost"], color=CATEGORICAL[0], linewidth=2)
    cost_ax.set(xlabel="Episodes", ylabel="Total cost per episode", title="Cost over time")
    fill_ax.plot(
        metrics["episode"], metrics["fill_rate"], color=CATEGORICAL[0], linewidth=2, label="Chain"
    )
    fill_ax.plot(
        metrics["episode"],
        metrics["worst_fill_rate"],
        color=CATEGORICAL[1],
        linewidth=2,
        label="Worst store",
    )
    fill_ax.set(xlabel="Episodes", ylabel="Fill rate", title="Fill rate over time")
    fill_ax.legend(frameon=False, labelcolor=INK)
    for ax in (cost_ax, fill_ax):
        style_axes(ax)
    fig.tight_layout()
    return fig


# --- 6. evaluation ----------------------------------------------------------------------


def evaluate_model(config: Config, model_dir: Path, run_id: str, *, stress: bool = True) -> Path:
    """Tune the baselines (cached), then run the holdout evaluation; returns its folder."""
    prepare_baselines(config)
    return evaluate(config, model_dir, run_id, stress=stress)


def evaluation_figures(out_dir: Path, names: Sequence[str] = EVAL_FIGURES) -> list[Path]:
    """The figures of an evaluation that exist, in ``names`` order."""
    return [out_dir / "figures" / n for n in names if (out_dir / "figures" / n).is_file()]


def gate_table(out_dir: Path) -> pd.DataFrame:
    """Gate B per segment (``gate_b.json``)."""
    gate = json.loads((out_dir / "gate_b.json").read_text(encoding="utf-8"))
    rows = [
        {
            "segment": name,
            "verdict": seg["verdict"],
            "hybrid uses": seg["chosen_policy"],
            "scenarios failed": len(seg.get("failed_in", [])),
        }
        for name, seg in gate["segments"].items()
    ]
    frame = pd.DataFrame(rows)
    frame.attrs["overall"] = gate["overall"]
    table: pd.DataFrame = frame
    return table


def hypotheses_table(out_dir: Path) -> pd.DataFrame:
    """H1 to H5 (``hypotheses.json``)."""
    items = json.loads((out_dir / "hypotheses.json").read_text(encoding="utf-8"))
    table: pd.DataFrame = pd.DataFrame(
        [
            {"id": h["id"], "statement": h["statement"], "status": h["status"], "why": h["reason"]}
            for h in items
        ]
    )
    return table


def summary_markdown(out_dir: Path) -> str:
    """``summary.md`` of an evaluation (strengths and weaknesses included)."""
    return (out_dir / "summary.md").read_text(encoding="utf-8")


def compare_runs(runs: Mapping[str, Path], policy: str = "ppo") -> pd.DataFrame:
    """Base-case metrics of ``policy`` in several evaluations, one row per run."""
    rows = []
    for label, out_dir in runs.items():
        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        base = metrics["scenarios"]["base"]
        row: dict[str, Any] = {"run": label, "best baseline": base["best_baseline"]}
        for name in COMPARE_METRICS:
            row[name] = base["policies"][policy][name]["mean"]
        row["saving vs best (%)"] = base["saving_pct"][policy]
        row["gate B"] = metrics["gate"]["overall"]
        rows.append(row)
    table: pd.DataFrame = pd.DataFrame(rows)
    return table


# --- 7. the endpoint --------------------------------------------------------------------


class LocalSageMaker:
    """Dry-run stand-in for the SageMaker client's endpoint calls.

    :class:`LocalModel` registers what it "creates"; the delete calls remove it, so
    :func:`~rl_inventory.aws.endpoint.endpoint_session` runs its real teardown code.
    """

    def __init__(self) -> None:
        self.endpoints: set[str] = set()
        self.configs: set[str] = set()
        self.models: set[str] = set()

    @staticmethod
    def _missing(operation: str, name: str) -> ClientError:
        return ClientError(
            {"Error": {"Code": "ValidationException", "Message": f"Could not find {name}"}},
            operation,
        )

    def _drop(self, names: set[str], name: str, operation: str) -> dict[str, Any]:
        if name not in names:
            raise self._missing(operation, name)
        names.discard(name)
        return {}

    def describe_endpoint(self, EndpointName: str) -> dict[str, Any]:  # noqa: N803 - boto3
        """``InService`` for a registered endpoint."""
        if EndpointName not in self.endpoints:
            raise self._missing("DescribeEndpoint", EndpointName)
        return {"EndpointName": EndpointName, "EndpointStatus": "InService"}

    def delete_endpoint(self, EndpointName: str) -> dict[str, Any]:  # noqa: N803
        """Forget the endpoint."""
        return self._drop(self.endpoints, EndpointName, "DeleteEndpoint")

    def delete_endpoint_config(self, EndpointConfigName: str) -> dict[str, Any]:  # noqa: N803
        """Forget the endpoint config."""
        return self._drop(self.configs, EndpointConfigName, "DeleteEndpointConfig")

    def delete_model(self, ModelName: str) -> dict[str, Any]:  # noqa: N803
        """Forget the model."""
        return self._drop(self.models, ModelName, "DeleteModel")

    def get_waiter(self, name: str) -> Any:
        """A waiter that returns at once (nothing is really being created or deleted)."""
        del name
        return _NoWait()

    def list_endpoints(self, **_: Any) -> dict[str, Any]:
        """Registered endpoints, in the boto3 shape."""
        return {"Endpoints": [{"EndpointName": n} for n in sorted(self.endpoints)]}


class _NoWait:
    def wait(self, **_: Any) -> None:
        return None


@dataclasses.dataclass
class LocalPredictor:
    """What :meth:`LocalModel.deploy` returns: the four handlers in this kernel."""

    endpoint_name: str
    model: ServingModel

    def invoke(self, body: str) -> dict[str, Any]:
        """``input_fn -> predict_fn -> output_fn`` on a JSON body."""
        batch = predict_fn(input_fn(body, "application/json"), self.model)
        out: dict[str, Any] = json.loads(output_fn(batch, "application/json"))
        return out


@dataclasses.dataclass
class LocalModel:
    """Dry-run stand-in for ``PyTorchModel``: ``deploy`` loads the handlers locally."""

    model_dir: Path
    registry: LocalSageMaker
    names: ep.ServingNames

    def deploy(self, **kwargs: Any) -> LocalPredictor:
        """Register the model, config and endpoint, and load the model with ``model_fn``."""
        logger.info(
            "dry run: 'deploying' %s as %s on %s (no AWS)",
            self.model_dir,
            kwargs["endpoint_name"],
            kwargs["instance_type"],
        )
        self.registry.models.add(self.names.model)
        self.registry.configs.add(self.names.endpoint_config)
        self.registry.endpoints.add(kwargs["endpoint_name"])
        return LocalPredictor(kwargs["endpoint_name"], model_fn(self.model_dir))


def sagemaker_client(context: NotebookContext) -> Any:
    """The SageMaker client, or a :class:`LocalSageMaker` in a dry run."""
    return LocalSageMaker() if context.dry_run else context.client("sagemaker")


def model_data(context: NotebookContext, job: TrainingJob, run: FetchedRun) -> str:
    """What the endpoint serves: the job's ``model.tar.gz``, or the local model folder."""
    if context.dry_run:
        return str(run.model_dir)
    uri = getattr(job.estimator, "model_data", None)
    if not uri:
        msg = "the estimator has no model_data; run the training cell first"
        raise NotebookError(msg)
    return str(uri)


@contextlib.contextmanager
def serving_model(
    context: NotebookContext,
    config: Config,
    model_uri: str,
    names: ep.ServingNames,
    sm: Any,
) -> Iterator[Any]:
    """The model to deploy: a ``PyTorchModel`` with ``inference.py``, or a local one.

    The serving bundle exists only inside the block, so deploy there.
    """
    if context.dry_run:
        yield LocalModel(Path(model_uri), sm, names)
        return
    with tempfile.TemporaryDirectory(prefix="rl-inventory-serving-") as tmp:
        sm_config = config.require_sagemaker().endpoint
        bundle = ep.package_serving(Path(tmp) / "code", ep.python_version(sm_config.py_version))
        kwargs = ep.model_kwargs(config, context.job_env, bundle, model_uri, names)
        session = context.session
        if session is None:  # pragma: no cover - a dry run returned above
            msg = "no AWS session"
            raise NotebookError(msg)
        yield ep.build_model(kwargs, sagemaker_session(session, context.job_env.bucket))


def invoker(context: NotebookContext, predictor: Any) -> ep.Invoke:
    """Send a JSON body to the deployed endpoint (or the local handlers) and parse the answer."""
    if isinstance(predictor, LocalPredictor):
        return predictor.invoke
    return ep.runtime_invoker(context.client("sagemaker-runtime"), predictor.endpoint_name)


def endpoint_records(
    config: Config, local: ServingModel, n: int | None = None
) -> list[dict[str, Any]]:
    """Holdout request records, some stale, as ``deploy-eval`` draws them."""
    resolved = resolve_fixed_order_cost(config)
    endpoint = resolved.require_sagemaker().endpoint
    panel = tr.load_panel(resolved, resolved.data.split.train_end)
    return ep.sample_records(
        panel,
        resolved,
        local.spec.event_types,
        n or endpoint.eval_samples,
        np.random.default_rng(resolved.seed),
        base_stock_days=ep.tuned_base_stock(panel, resolved),
        stale_share=endpoint.eval_stale_share,
    )


def endpoint_log_group(endpoint: str) -> str:
    """CloudWatch log group of an endpoint."""
    return f"{ENDPOINT_LOG_GROUP}/{endpoint}"


# --- 10. clean-up -----------------------------------------------------------------------


def remaining_endpoints(sm: Any, project: str) -> list[str] | None:
    """Endpoints whose names contain ``project``; None if the role may not list them."""
    try:
        found = sm.list_endpoints(NameContains=project, MaxResults=100)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "error")
        logger.warning("cannot list endpoints (%s); run scripts/aws_status.sh instead", code)
        return None
    return sorted(e["EndpointName"] for e in found.get("Endpoints", []))


def deprovision_command(context: NotebookContext, *, keep_data: bool = True) -> str:
    """The teardown command to run from a laptop (the notebook role cannot delete the stack)."""
    profile = f" --profile {context.job_env.profile}" if context.job_env.profile else ""
    region = f" --region {context.job_env.region}"
    keep = " --keep-data" if keep_data else ""
    return f"scripts/deprovision.sh{profile}{region}{keep}"
