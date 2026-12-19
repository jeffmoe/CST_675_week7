"""Deploy, evaluate and delete a real-time endpoint for the policy (brief Step 3).

``rl-inventory aws deploy-eval --job <name> | --model-data s3://... --config <yaml>`` does
everything in one go, and nothing it creates outlives it:

1. It downloads the job's ``model.tar.gz`` and loads it locally with the serving
   handler, for the parity check.
2. It draws holdout records from the local demand paths (:func:`sample_records`). A
   share of them is marked stale, so the base-stock fallback is exercised too.
3. Inside :func:`endpoint_session` it deploys a ``PyTorchModel``
   (``entry_point="inference.py"``, the AWS PyTorch inference CPU image) to
   ``ml.m5.large``, as the brief's ``rl_estimator.deploy(initial_instance_count=1,
   instance_type="ml.m5.large")`` does. The model, endpoint config and endpoint are all
   named ``rl-inventory-policy-YYYYmmdd-HHMMSS`` and tagged ``project=rl-inventory``.
4. It sends the records in batches (:func:`evaluate_endpoint`). It checks that each
   endpoint answer equals the local handler's (``k``, ``order_qty``, ``policy_used``)
   and records latency p50 and p95 and the error count in
   ``results/endpoint/<run>/endpoint_eval.json``.
5. The ``finally`` block of :func:`endpoint_session` deletes the endpoint, the endpoint
   config and the model, whatever happened, including Ctrl+C. Each deletion is logged.

There is deliberately no command that leaves an endpoint running. For daily batches,
serverless inference would be cheaper (see ``docs/aws.md``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from botocore.exceptions import ClientError, WaiterError

from rl_inventory.aws.common import TAG_KEY, AwsError, make_session
from rl_inventory.aws.inference import InferenceRequest, ServingModel, model_fn, predict
from rl_inventory.aws.training_job import (
    CODE_PREFIX,
    CONTAINER_PACKAGES,
    REPO_ROOT,
    JobEnv,
    bundle_files,
    copy_code,
    load_job_env,
)
from rl_inventory.config import Config, load_config
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import base_params
from rl_inventory.evaluation.runner import holdout_window
from rl_inventory.training.train import load_panel

logger = logging.getLogger(__name__)

ENTRY_POINT = "inference.py"
EVAL_FILE = "endpoint_eval.json"
SERVING_PACKAGES = (*CONTAINER_PACKAGES, "numpy")
"""numpy is pinned too: the VecNormalize statistics are a numpy 2 pickle."""
BUSY_STATES = frozenset({"Creating", "Updating", "SystemUpdating", "RollingBack"})
WAIT = {"Delay": 15, "MaxAttempts": 80}
MS = 1000.0
PERCENTILES = (50, 95)
PARITY_FIELDS = ("k", "order_qty", "policy_used")


# --- names, bundle and deployment -------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ServingNames:
    """Model, endpoint config and endpoint of one deploy-eval run."""

    model: str
    endpoint_config: str
    endpoint: str


def serving_names(project: str, now: dt.datetime) -> ServingNames:
    """``<project>-policy-YYYYmmdd-HHMMSS`` (UTC) for all three; the IAM prefix matches."""
    name = f"{project}-policy-{now.astimezone(dt.timezone.utc):%Y%m%d-%H%M%S}"
    return ServingNames(name, name, name)


def package_serving(dest: Path, python_version: str, repo_root: Path = REPO_ROOT) -> Path:
    """Write the serving bundle: ``inference.py``, ``src/rl_inventory``, ``requirements.txt``.

    Raises:
        AwsError: If the checkout is incomplete.
    """
    copy_code(
        dest,
        "serving_entry.py",
        ENTRY_POINT,
        python_version,
        repo_root=repo_root,
        packages=SERVING_PACKAGES,
    )
    return dest


def model_kwargs(
    config: Config, env: JobEnv, bundle: Path, model_data: str, names: ServingNames
) -> dict[str, Any]:
    """Keyword arguments of ``sagemaker.pytorch.PyTorchModel``.

    The SDK repacks ``model_data`` with the bundle under ``code/`` and uploads the result
    to ``s3://<bucket>/code/<model>/``.
    """
    ep = config.require_sagemaker().endpoint
    return {
        "model_data": model_data,
        "role": env.role_arn,
        "entry_point": ENTRY_POINT,
        "source_dir": str(bundle),
        "framework_version": ep.framework_version,
        "py_version": ep.py_version,
        "name": names.model,
        "code_location": f"s3://{env.bucket}/{CODE_PREFIX}",
        "env": {"SAGEMAKER_MODEL_SERVER_WORKERS": "1"},
    }


def deploy_kwargs(config: Config, env: JobEnv, names: ServingNames) -> dict[str, Any]:
    """Keyword arguments of ``PyTorchModel.deploy`` (the brief's instance and count)."""
    ep = config.require_sagemaker().endpoint
    return {
        "initial_instance_count": ep.initial_instance_count,
        "instance_type": ep.instance_type,
        "endpoint_name": names.endpoint,
        "tags": [{"Key": TAG_KEY, "Value": env.project}],
        "container_startup_health_check_timeout": ep.startup_timeout_seconds,
        "wait": True,
    }


def build_model(kwargs: Mapping[str, Any], session: Any) -> Any:
    """The ``PyTorchModel``."""
    os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")  # v2 is pinned on purpose
    from sagemaker.pytorch.model import PyTorchModel  # noqa: PLC0415 - slow import

    return PyTorchModel(sagemaker_session=session, **kwargs)


def deploy(model: Any, kwargs: Mapping[str, Any]) -> Any:
    """``model.deploy(...)``; blocks until the endpoint is ``InService``.

    Returns:
        The SDK's ``Predictor`` (whatever ``model.deploy`` returns).
    """
    logger.info(
        "deploying %s on %s (this takes several minutes)",
        kwargs["endpoint_name"],
        kwargs["instance_type"],
    )
    predictor = model.deploy(**kwargs)
    logger.info("endpoint %s is InService", kwargs["endpoint_name"])
    return predictor


# --- teardown ---------------------------------------------------------------------------


def _gone(exc: ClientError) -> bool:
    text = str(exc)
    return "Could not find" in text or "does not exist" in text or "NotFound" in text


def _settle(sm: Any, endpoint: str) -> None:
    """Wait for an endpoint that is still being created or updated (it cannot be deleted)."""
    try:
        status = sm.describe_endpoint(EndpointName=endpoint)["EndpointStatus"]
    except ClientError as exc:
        if _gone(exc):
            return
        raise
    if status in BUSY_STATES:
        logger.warning("endpoint %s is %s; waiting before deleting it", endpoint, status)
        try:
            sm.get_waiter("endpoint_in_service").wait(EndpointName=endpoint, WaiterConfig=WAIT)
        except WaiterError:
            logger.warning("endpoint %s did not reach InService; deleting anyway", endpoint)


def delete_serving(sm: Any, names: ServingNames) -> list[str]:
    """Delete the endpoint, its config and the model; each step is logged.

    Missing resources count as deleted. A step that fails is logged and the next one
    still runs.

    Returns:
        What could not be deleted (empty when everything is gone).
    """
    left: list[str] = []
    steps: list[tuple[str, str, Callable[[], object]]] = [
        ("endpoint", names.endpoint, lambda: sm.delete_endpoint(EndpointName=names.endpoint)),
        (
            "endpoint config",
            names.endpoint_config,
            lambda: sm.delete_endpoint_config(EndpointConfigName=names.endpoint_config),
        ),
        ("model", names.model, lambda: sm.delete_model(ModelName=names.model)),
    ]
    for kind, name, action in steps:
        try:
            if kind == "endpoint":
                _settle(sm, name)
            action()
            if kind == "endpoint":
                sm.get_waiter("endpoint_deleted").wait(EndpointName=name, WaiterConfig=WAIT)
            logger.info("deleted %s %s", kind, name)
        except ClientError as exc:
            if _gone(exc):
                logger.info("%s %s was not there (nothing to delete)", kind, name)
                continue
            logger.error("could not delete %s %s: %s", kind, name, exc)
            left.append(f"{kind} {name}")
        except WaiterError as exc:
            logger.error("deleting %s %s did not finish: %s", kind, name, exc)
            left.append(f"{kind} {name}")
    if left:
        logger.error("still there: %s. Run scripts/deprovision.sh now.", ", ".join(left))
    return left


@contextlib.contextmanager
def endpoint_session(
    sm: Any, names: ServingNames, start: Callable[[], None]
) -> Iterator[ServingNames]:
    """Run ``start`` (the deployment) and yield; always delete what it created.

    The names are fixed before ``start`` runs, so a deployment that fails or is
    interrupted halfway is cleaned up too. The ``finally`` block also runs on
    ``KeyboardInterrupt``.

    Raises:
        AwsError: After the body, if a resource could not be deleted.
    """
    began = time.monotonic()
    left: list[str] = []
    try:
        start()
        yield names
    finally:
        logger.info("deleting the endpoint, its config and the model of %s", names.endpoint)
        left = delete_serving(sm, names)
        logger.info("endpoint lifetime: %.0f s", time.monotonic() - began)
    if left:
        msg = f"could not delete {', '.join(left)}; run scripts/deprovision.sh"
        raise AwsError(msg)


# --- holdout records --------------------------------------------------------------------


def _float(value: float) -> float | None:
    return None if not np.isfinite(value) else float(value)


def sample_records(
    panel: PairPanel,
    config: Config,
    spec_event_types: Sequence[str],
    n: int,
    rng: np.random.Generator,
    *,
    base_stock_days: Mapping[tuple[str, str], float] | None = None,
    stale_share: float = 0.0,
) -> list[dict[str, Any]]:
    """``n`` request records at random pairs and holdout days.

    Demand history, calendar, SNAP, prices, ``mu`` and ``mu_hat`` come from the panel. The
    supplier statistics and the warehouse fill ratio are the base case of the config.
    Stock is drawn: ``on_hand`` is 0 to 14 days of ``mu``, and the slots before the base
    lead time hold 0 to 2 days of ``mu_hat``. Pairs with a tuned base-stock target carry
    it. Of those, a ``stale_share`` are dated a day past ``stale_after_days``, so they
    take the fallback.
    """
    start, length = holdout_window(panel, config)
    params = base_params(config)
    window = max(config.env.observation.demand_windows)
    slots = config.env.transit_slots
    stale_after = config.evaluation.shock_detection.stale_after_days
    targets = base_stock_days or {}
    records: list[dict[str, Any]] = []
    for _ in range(n):
        p = int(rng.integers(panel.n_pairs))
        t = start + int(rng.integers(length))
        date = dt.date.fromisoformat(str(panel.dates[t])[:10])
        mu, mu_hat = float(panel.mu[p]), float(panel.forecast_mean[p, t])
        transit = [0] * slots
        for j in range(min(params.base_lead_days, slots)):
            transit[j] = round(float(rng.uniform(0, 2)) * mu_hat)
        key = (str(panel.store_id[p]), str(panel.item_id[p]))
        record: dict[str, Any] = {
            "store_id": key[0],
            "item_id": key[1],
            "dept_id": str(panel.dept_id[p]),
            "cat_id": str(panel.cat_id[p]),
            "date": date.isoformat(),
            "as_of": date.isoformat(),
            "on_hand": round(float(rng.uniform(0, 14)) * mu),
            "in_transit": transit,
            "recent_demand": [float(v) for v in panel.demand[p, t - window : t]],
            "event_types": [
                e for e, on in zip(spec_event_types, panel.events[t], strict=True) if on
            ],
            "snap": bool(panel.snap[p, t]),
            "price_change_vs_4wk": _float(float(panel.price_change[p, t])),
            "mu": mu,
            "mu_hat": mu_hat,
            "lead_time_mean": params.lead_time_mean,
            "lead_time_std": params.lead_time_std,
            "on_time_rate": 1.0 - params.late_rate,
            "warehouse_fill_ratio": params.warehouse_fill_rate,
        }
        if key in targets:
            record["base_stock_days"] = float(targets[key])
            if rng.random() < stale_share:
                record["as_of"] = (date - dt.timedelta(days=stale_after + 1)).isoformat()
        records.append(record)
    return records


def tuned_base_stock(panel: PairPanel, config: Config) -> dict[tuple[str, str], float]:
    """Tuned base-stock targets in days of cover by (store, item); {} if not tuned."""
    from rl_inventory.policies.tuning import TuningError, cached_params  # noqa: PLC0415

    try:
        rows = cached_params(panel, config, "base_stock")
    except TuningError as exc:
        logger.warning("no tuned base-stock targets (%s); no record will be stale", exc)
        return {}
    return {
        (str(s), str(i)): float(z)
        for s, i, z in zip(rows["store_id"], rows["item_id"], rows["target_days"], strict=True)
    }


# --- evaluation -------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class EndpointEval:
    """What ``endpoint_eval.json`` holds."""

    endpoint: str
    records: int
    requests: int
    errors: int
    mismatches: int
    parity: bool
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    fallback_records: int
    model_version: str | None
    feature_spec_hash: str | None
    error_messages: tuple[str, ...]


def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q``-th percentile (linear), or None for no values."""
    return float(np.percentile(np.asarray(values), q)) if values else None


def batches(records: Sequence[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    """Consecutive slices of ``size`` records."""
    for i in range(0, len(records), size):
        yield list(records[i : i + size])


Invoke = Callable[[str], dict[str, Any]]
"""Sends one JSON body to the endpoint and returns the decoded response."""


def runtime_invoker(runtime: Any, endpoint: str) -> Invoke:
    """An :data:`Invoke` through ``sagemaker-runtime``'s ``InvokeEndpoint``."""

    def invoke(body: str) -> dict[str, Any]:
        response = runtime.invoke_endpoint(
            EndpointName=endpoint,
            ContentType="application/json",
            Accept="application/json",
            Body=body.encode("utf-8"),
        )
        decoded: dict[str, Any] = json.loads(response["Body"].read())
        return decoded

    return invoke


def evaluate_endpoint(
    invoke: Invoke,
    local: ServingModel,
    records: Sequence[dict[str, Any]],
    batch_size: int,
    *,
    endpoint: str,
    clock: Callable[[], float] = time.perf_counter,
) -> EndpointEval:
    """Send ``records`` in batches and compare every answer with the local handler."""
    latencies: list[float] = []
    errors: list[str] = []
    mismatches = 0
    fallback = 0
    version: str | None = None
    spec: str | None = None
    for chunk in batches(records, batch_size):
        body = json.dumps({"records": chunk})
        expected = predict(InferenceRequest.model_validate_json(body), local)
        began = clock()
        try:
            answer = invoke(body)
        except Exception as exc:
            errors.append(str(exc)[:300])
            continue
        finally:
            latencies.append((clock() - began) * MS)
        version, spec = answer.get("model_version"), answer.get("feature_spec_hash")
        got = answer.get("predictions", [])
        if len(got) != len(expected.predictions):
            mismatches += len(expected.predictions)
            continue
        for mine, theirs in zip(expected.predictions, got, strict=True):
            fallback += mine.policy_used == "fallback"
            if any(getattr(mine, f) != theirs.get(f) for f in PARITY_FIELDS):
                mismatches += 1
    if version is not None and version != local.model_version:
        logger.error("the endpoint serves %s, the local model is %s", version, local.model_version)
        mismatches += 1
    return EndpointEval(
        endpoint=endpoint,
        records=len(records),
        requests=len(latencies),
        errors=len(errors),
        mismatches=mismatches,
        parity=mismatches == 0 and not errors,
        latency_ms_p50=percentile(latencies, PERCENTILES[0]),
        latency_ms_p95=percentile(latencies, PERCENTILES[1]),
        fallback_records=fallback,
        model_version=version,
        feature_spec_hash=spec,
        error_messages=tuple(errors[:10]),
    )


def write_eval(result: EndpointEval, path: Path, extra: Mapping[str, Any]) -> Path:
    """Write ``endpoint_eval.json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**dataclasses.asdict(result), **extra}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("wrote %s", path)
    return path


# --- deploy-eval ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DeployEvalArgs:
    """Options of ``rl-inventory aws deploy-eval``."""

    config_path: Path
    overrides: tuple[str, ...] = ()
    job: str | None = None
    model_data: str | None = None
    samples: int | None = None
    instance_type: str | None = None
    run_id: str | None = None
    env_file: Path = Path(".env.aws")
    profile: str | None = None
    region: str | None = None


def resolve_model_data(sm: Any, args: DeployEvalArgs) -> str:
    """``--model-data``, or the completed job's ``model.tar.gz``.

    Raises:
        AwsError: If neither is given or the job has not completed.
    """
    if args.model_data:
        return args.model_data
    if not args.job:
        msg = "pass --job <name> or --model-data s3://.../model.tar.gz"
        raise AwsError(msg)
    from rl_inventory.aws.monitor import describe  # noqa: PLC0415

    summary = describe(sm, args.job)
    if summary.status != "Completed" or not summary.model_uri:
        msg = f"{args.job} is {summary.status}; deploy a completed job"
        raise AwsError(msg)
    return summary.model_uri


def deploy_eval(
    args: DeployEvalArgs,
    *,
    session_factory: Callable[[str | None, str], Any] = make_session,
    model_factory: Callable[[Mapping[str, Any], Any], Any] = build_model,
    sagemaker_session_factory: Callable[[Any, str | None], Any] | None = None,
    now: dt.datetime | None = None,
) -> EndpointEval:
    """Deploy, evaluate and delete (module notes). Returns the evaluation.

    Raises:
        AwsError: On missing inputs, or if a resource could not be deleted.
    """
    from rl_inventory.aws.monitor import download_archive  # noqa: PLC0415
    from rl_inventory.aws.training_job import sagemaker_session  # noqa: PLC0415

    env = load_job_env(args.env_file)
    env = dataclasses.replace(
        env, profile=args.profile or env.profile, region=args.region or env.region
    )
    overrides = list(args.overrides)
    if args.instance_type:
        overrides.append(f"sagemaker.endpoint.instance_type={args.instance_type}")
    config = load_config(args.config_path, overrides)
    ep = config.require_sagemaker().endpoint
    names = serving_names(env.project, now or dt.datetime.now(dt.timezone.utc))
    run_id = args.run_id or names.endpoint
    out_dir = ep.results_dir / run_id
    boto = session_factory(env.profile, env.region)
    sm, s3, runtime = boto.client("sagemaker"), boto.client("s3"), boto.client("sagemaker-runtime")
    model_data = resolve_model_data(sm, args)
    download_archive(s3, model_data, out_dir / "model.tar.gz", out_dir / "model")
    local = model_fn(out_dir / "model")
    panel = load_panel(config, config.data.split.train_end)
    rng = np.random.default_rng(config.seed)
    records = sample_records(
        panel,
        config,
        local.spec.event_types,
        args.samples or ep.eval_samples,
        rng,
        base_stock_days=tuned_base_stock(panel, config),
        stale_share=ep.eval_stale_share,
    )
    sm_session = sagemaker_session_factory or sagemaker_session
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rl-inventory-serving-") as tmp:
        bundle = package_serving(Path(tmp) / "code", python_version(ep.py_version))
        logger.info("serving bundle: %d files", len(bundle_files(bundle)))
        model = model_factory(
            model_kwargs(config, env, bundle, model_data, names), sm_session(boto, env.bucket)
        )
        with endpoint_session(sm, names, lambda: deploy(model, deploy_kwargs(config, env, names))):
            result = evaluate_endpoint(
                runtime_invoker(runtime, names.endpoint),
                local,
                records,
                ep.eval_batch_size,
                endpoint=names.endpoint,
            )
    extra = {
        "model_data": model_data,
        "instance_type": ep.instance_type,
        "batch_size": ep.eval_batch_size,
        "endpoint_lifetime_seconds": round(time.monotonic() - began, 1),
        "deleted": True,
    }
    write_eval(result, out_dir / EVAL_FILE, extra)
    level = logging.INFO if result.parity else logging.ERROR
    logger.log(
        level,
        "parity %s: %d records, %d mismatches, %d errors; latency p50 %s ms, p95 %s ms",
        "ok" if result.parity else "FAILED",
        result.records,
        result.mismatches,
        result.errors,
        _ms(result.latency_ms_p50),
        _ms(result.latency_ms_p95),
    )
    return result


def python_version(py_version: str) -> str:
    """``py312`` -> ``3.12`` (the image's Python, for the container requirements)."""
    digits = py_version[2:]
    return f"{digits[0]}.{digits[1:]}"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"
