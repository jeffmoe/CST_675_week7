"""SageMaker PyTorch serving handlers for the days-of-cover policy (brief Step 3).

The serving toolkit calls ``model_fn`` once, then ``input_fn -> predict_fn -> output_fn``
for each request. The code bundle exposes them through ``inference.py``
(:mod:`rl_inventory.aws.serving_entry`).

**Request** (``application/json``)::

    {
        "allocate": false,
        "warehouse_units": {"FOODS_3_090": 120},  # optional, with allocate
        "records": [
            {
                "store_id": "CA_1",
                "item_id": "FOODS_3_090",
                "date": "2016-04-25",
                "as_of": "2016-04-25",  # as_of: when the inputs were read
                "on_hand": 12,
                "in_transit": [0, 6],  # units arriving in 1, 2, ... days
                "recent_demand": [3, 4, ...],  # last max(demand_windows) days
                "event_types": ["Sporting"],
                "snap": true,
                "price_change_vs_4wk": -0.05,
                "mu": 3.2,
                "mu_hat": 3.6,
                "lead_time_mean": 2.1,
                "lead_time_std": 0.3,
                "on_time_rate": 0.9,
                "warehouse_fill_ratio": 0.95,
                "base_stock_days": 5.0,  # tuned base-stock S / mu (fallback)
                "lead_time_demand": 10.8,  # optional, for the allocation floor
            }
        ],
    }

The 7- and 28-day demand means and spreads of the observation are computed from
``recent_demand`` by the simulator's own :class:`~rl_inventory.env.observation.
ObservationBuilder`. Passing the raw window, rather than the statistics, keeps one
definition of them.

**What happens to each record:**

* **Errors (HTTP 400).** The whole request is rejected, with the record index and field,
  when:
  - the body is not JSON or has unknown keys;
  - a value has the wrong type or is out of range (negative stock, NaN, rates outside
    [0, 1]);
  - an id is not in the feature vocabulary;
  - ``in_transit`` is longer than the model's transit slots;
  - ``recent_demand`` has the wrong length;
  - ``as_of`` is later than ``date``;
  - a record needs the fallback but has no ``base_stock_days``.

  Another content type gives 415. ``store_id``, ``item_id``, ``date``, ``on_hand`` and
  ``mu`` are always required, because no order can be computed without them.
  ``in_transit`` defaults to nothing in transit.
* **Fallback (plan 4.5).** If any policy input is missing (``null`` or absent:
  ``recent_demand``, ``snap``, ``mu_hat``, the supplier statistics, the warehouse fill
  ratio), or the inputs are stale (``date - as_of > stale_after_days``), the record
  gets the tuned base-stock order instead:
  ``q = max(0, round(base_stock_days * mu - IP))``, with ``policy_used = "fallback"``.
  A missing ``price_change_vs_4wk`` counts as 0, as in training.
* **Policy.** Otherwise the deterministic action is ``k`` and the order is
  ``q = max(0, round(k * mu_hat - IP))`` (plan 2.3).

``allocate: true`` applies the plan 2.4 warehouse rule to every item whose records
cover every store of the chain, using ``warehouse_units`` or the configured warehouse
fill rate. ``shipped_qty`` is returned for those items. **Supplier smoothing is not
applied here.** It needs each supplier's orders over the last 14 days, which an endpoint
does not keep, so it runs in the ordering service that calls the endpoint.

**Response**: ``model_version``, ``feature_spec_hash``, ``allocated``, and one prediction
per record with ``k``, ``order_qty``, ``shipped_qty`` (if allocated), ``policy_used``
and ``fallback_reason``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rl_inventory.config import Config
from rl_inventory.env.allocation import WarehouseAllocator
from rl_inventory.env.engine import AllocationContext
from rl_inventory.env.observation import (
    DayInputs,
    FeatureSpec,
    ObservationBuilder,
    ObservationError,
)
from rl_inventory.evaluation.pipeline import load_model
from rl_inventory.evaluation.runner import ModelPolicy
from rl_inventory.policies.base import days_of_cover_quantities, order_up_to
from rl_inventory.policies.baselines import BaseStock

logger = logging.getLogger(__name__)

JSON = "application/json"
CONFIG_FILE = "config.yaml"
SPEC_FILE = "feature_spec.json"
PolicyUsed = Literal["policy", "fallback"]


class RequestError(ValueError):
    """A request the handler rejects; ``status_code`` is the HTTP status to return."""

    status_code = 400


class UnsupportedContentTypeError(RequestError):
    """Anything but ``application/json``."""

    status_code = 415


def toolkit_error(exc: RequestError) -> Exception:
    """The serving toolkit's error for ``exc``, so the endpoint returns its status code.

    Outside the container (tests, local runs) the toolkit is absent and ``exc`` is
    returned unchanged.
    """
    try:
        from sagemaker_inference.errors import (  # type: ignore[import-not-found]  # noqa: PLC0415
            GenericInferenceToolkitError,
        )
    except ImportError:
        return exc
    error: Exception = GenericInferenceToolkitError(exc.status_code, str(exc))
    return error


# --- request schema ---------------------------------------------------------------------

Units = Field(ge=0)
Share = Field(default=None, ge=0, le=1)


class Record(BaseModel):
    """One store-item pair on one day."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    store_id: str
    item_id: str
    date: dt.date
    as_of: dt.date | None = None
    on_hand: int = Units
    in_transit: tuple[int, ...] = Field(default=())
    recent_demand: tuple[float, ...] | None = None
    event_types: tuple[str, ...] = ()
    snap: bool | None = None
    price_change_vs_4wk: float | None = None
    mu: float = Field(gt=0)
    mu_hat: float | None = Field(default=None, ge=0)
    lead_time_mean: float | None = Field(default=None, ge=0)
    lead_time_std: float | None = Field(default=None, ge=0)
    on_time_rate: float | None = Share
    warehouse_fill_ratio: float | None = Share
    base_stock_days: float | None = Field(default=None, ge=0)
    lead_time_demand: float | None = Field(default=None, ge=0)
    dept_id: str | None = None
    cat_id: str | None = None

    @property
    def dept(self) -> str:
        """Department: ``dept_id``, else the item id without its number (M5 layout)."""
        return self.dept_id or self.item_id.rsplit("_", 1)[0]

    @property
    def category(self) -> str:
        """Category: ``cat_id``, else the department's first part."""
        return self.cat_id or self.dept.split("_", 1)[0]


class InferenceRequest(BaseModel):
    """A batch of records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    records: tuple[Record, ...] = Field(min_length=1)
    allocate: bool = False
    warehouse_units: dict[str, int] | None = None


POLICY_FIELDS = (
    "recent_demand",
    "snap",
    "mu_hat",
    "lead_time_mean",
    "lead_time_std",
    "on_time_rate",
    "warehouse_fill_ratio",
)
"""Inputs the policy needs; a record missing any of them falls back (plan 4.5)."""


# --- the loaded model -------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ServingModel:
    """What ``model_fn`` returns."""

    policy: ModelPolicy
    config: Config
    spec: FeatureSpec
    model_version: str
    feature_spec_hash: str


def spec_hash(spec: FeatureSpec) -> str:
    """First 16 hex digits of the SHA-256 of the spec's canonical JSON."""
    text = json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def model_fn(model_dir: str | Path) -> ServingModel:
    """Load the policy, its observation statistics and its feature spec.

    ``model_dir`` is the extracted ``model.tar.gz`` of a training job. It must hold
    ``config.yaml``, ``feature_spec.json``, the model and the VecNormalize statistics.
    The model is ``best_model.zip`` with ``best_vecnormalize.pkl`` when present (the model
    the holdout evaluation scores), else ``model.zip`` with ``vecnormalize.pkl``.

    Raises:
        FileNotFoundError: If ``config.yaml`` or ``feature_spec.json`` is missing.
        ValueError: If ``config.yaml`` was written by an incompatible version of the code.
        rl_inventory.evaluation.runner.EvaluationError: If the model is missing or was
            trained on another observation layout.
    """
    root = Path(model_dir)
    for name in (CONFIG_FILE, SPEC_FILE):
        if not (root / name).is_file():
            msg = f"{root / name} not found; serve a model.tar.gz from `rl-inventory train`"
            raise FileNotFoundError(msg)
    saved = yaml.safe_load((root / CONFIG_FILE).read_text("utf-8"))
    saved.pop("sagemaker", None)  # job settings; older models lack fields added since
    try:
        config = Config.model_validate(saved)
    except ValidationError as exc:
        msg = (
            f"{root / CONFIG_FILE} does not match this code's config schema "
            f"({exc.error_count()} problem(s)); retrain, or serve it from the commit in "
            "run_info.json (git_sha)"
        )
        raise ValueError(msg) from exc
    spec = FeatureSpec.from_dict(json.loads((root / SPEC_FILE).read_text("utf-8")))
    bundle = load_model(root, config)  # checks the spec against the config's layout
    digest = hashlib.sha256(bundle.model_file.read_bytes()).hexdigest()[:12]
    version = f"{bundle.algo}-{bundle.model_file.stem}-{digest}"
    serving = ServingModel(
        ModelPolicy(bundle.model, bundle.normalizer), config, spec, version, spec_hash(spec)
    )
    logger.info("serving %s (feature spec %s)", version, serving.feature_spec_hash)
    return serving


# --- input ------------------------------------------------------------------------------


def _check(record: Record, index: int, spec: FeatureSpec, stale_after: int) -> None:
    """Request-level checks against the feature spec; raises RequestError."""
    where = f"records[{index}] ({record.store_id}, {record.item_id})"
    for value, vocab, kind in (
        (record.store_id, spec.stores, "store_id"),
        (record.dept, spec.departments, "department"),
        (record.category, spec.categories, "category"),
    ):
        if value not in vocab:
            msg = f"{where}: {kind} {value!r} is not in the feature vocabulary"
            raise RequestError(msg)
    unknown = sorted(set(record.event_types) - set(spec.event_types))
    if unknown:
        msg = f"{where}: event_types {unknown} not in {list(spec.event_types)}"
        raise RequestError(msg)
    if len(record.in_transit) > spec.n_transit_slots:
        msg = f"{where}: in_transit has {len(record.in_transit)} slots; the model has "
        msg += str(spec.n_transit_slots)
        raise RequestError(msg)
    window = max(spec.demand_windows)
    if record.recent_demand is not None and len(record.recent_demand) != window:
        msg = f"{where}: recent_demand needs the last {window} days, got "
        msg += str(len(record.recent_demand))
        raise RequestError(msg)
    if any(v < 0 for v in record.in_transit) or any(v < 0 for v in record.recent_demand or ()):
        msg = f"{where}: in_transit and recent_demand must not be negative"
        raise RequestError(msg)
    if record.as_of is not None and record.as_of > record.date:
        msg = f"{where}: as_of {record.as_of} is after date {record.date}"
        raise RequestError(msg)
    if fallback_reason(record, stale_after) and record.base_stock_days is None:
        msg = f"{where}: needs the base-stock fallback but has no base_stock_days"
        raise RequestError(msg)


def fallback_reason(record: Record, stale_after_days: int) -> str | None:
    """Why ``record`` cannot use the policy (missing or stale inputs), or None."""
    missing = [name for name in POLICY_FIELDS if getattr(record, name) is None]
    if missing:
        return f"missing {', '.join(missing)}"
    if record.as_of is not None and (record.date - record.as_of).days > stale_after_days:
        return f"stale inputs ({(record.date - record.as_of).days} days old)"
    return None


def parse_request(body: str | bytes, model: ServingModel) -> InferenceRequest:
    """Validate a JSON body against the schema and the feature spec.

    Raises:
        RequestError: With the record index and field (HTTP 400).
    """
    try:
        request = InferenceRequest.model_validate_json(body)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:10]
        )
        msg = f"invalid request: {problems}"
        raise RequestError(msg) from exc
    stale = model.config.evaluation.shock_detection.stale_after_days
    for i, record in enumerate(request.records):
        _check(record, i, model.spec, stale)
    return request


def input_fn(body: str | bytes, content_type: str) -> Any:
    """Serving-toolkit hook: parse the request body (``application/json`` only).

    It takes exactly two parameters. The toolkit counts a handler's parameters and passes
    its own ``Context`` object as an extra last argument to a handler that has one more,
    so a third parameter here would receive that object, not the model. The request is
    checked against the feature spec in :func:`predict_fn`.

    Raises:
        RequestError: 415 for another content type, 400 for invalid JSON (via the
            toolkit's error class inside the container).
    """
    return read_request(body, content_type)


def read_request(body: str | bytes, content_type: str, model: ServingModel | None = None) -> Any:
    """Parse the request body (``application/json`` only); with ``model``, check it too.

    Raises:
        RequestError: 415 for another content type, 400 for invalid JSON (via the
            toolkit's error class inside the container).
    """
    try:
        if content_type.split(";", maxsplit=1)[0].strip().lower() != JSON:
            msg = f"content type {content_type!r} is not supported; send {JSON}"
            raise UnsupportedContentTypeError(msg)
        if model is not None:
            return parse_request(body, model)
        text = body.decode("utf-8") if isinstance(body, bytes) else body
        try:
            json.loads(text)
        except ValueError as exc:
            msg = f"the body is not valid JSON: {exc}"
            raise RequestError(msg) from exc
        return text
    except RequestError as exc:
        raise toolkit_error(exc) from exc


# --- predict ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Prediction:
    """The handler's answer for one record."""

    store_id: str
    item_id: str
    k: int | None
    order_qty: int
    shipped_qty: int | None
    policy_used: PolicyUsed
    fallback_reason: str | None


@dataclasses.dataclass(frozen=True)
class PredictionBatch:
    """Predictions in request order, what the allocation found, and the model's identity."""

    predictions: tuple[Prediction, ...]
    allocated: bool
    floor_shortfalls: tuple[dict[str, Any], ...]
    skipped_items: tuple[str, ...]
    model_version: str
    feature_spec_hash: str


def _positions(records: Sequence[Record], slots: int) -> tuple[npt.NDArray[np.int64], ...]:
    on_hand = np.asarray([r.on_hand for r in records], dtype=np.int64)
    pipeline = np.zeros((len(records), slots), dtype=np.int64)
    for i, r in enumerate(records):
        pipeline[i, : len(r.in_transit)] = r.in_transit
    return on_hand, pipeline


def observations(records: Sequence[Record], spec: FeatureSpec) -> npt.NDArray[np.float32]:
    """Observation rows with the simulator's :class:`ObservationBuilder`.

    Records are grouped by the inputs ``DayInputs`` holds once per day (calendar, events,
    supplier lead times, warehouse fill ratio), and each group is built in one call.
    Every record must have the policy inputs (see :data:`POLICY_FIELDS`).
    """
    out = np.zeros((len(records), spec.size), dtype=np.float32)
    groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        key = (
            r.date.weekday(),
            r.date.month,
            frozenset(r.event_types),
            r.lead_time_mean,
            r.lead_time_std,
            r.warehouse_fill_ratio,
        )
        groups[key].append(i)
    on_hand, pipeline = _positions(records, spec.n_transit_slots)
    for (weekday, month, events, lt_mean, lt_std, fill), rows in groups.items():
        chosen = [records[i] for i in rows]
        builder = ObservationBuilder(
            spec,
            np.asarray([r.store_id for r in chosen]),
            np.asarray([r.category for r in chosen]),
            np.asarray([r.dept for r in chosen]),
            np.asarray([r.mu for r in chosen]),
        )
        out[rows] = builder.build(
            DayInputs(
                on_hand=on_hand[rows],
                pipeline=pipeline[rows],
                recent_demand=np.asarray([r.recent_demand for r in chosen], dtype=np.float64),
                weekday=weekday,
                month=month,
                events=np.asarray([e in events for e in spec.event_types], dtype=np.float64),
                snap=np.asarray([float(bool(r.snap)) for r in chosen]),
                price_change=np.asarray(
                    [
                        np.nan if r.price_change_vs_4wk is None else r.price_change_vs_4wk
                        for r in chosen
                    ],
                    dtype=np.float64,
                ),
                lead_time_mean=float(lt_mean),
                lead_time_std=float(lt_std),
                on_time_rate=np.asarray([r.on_time_rate for r in chosen], dtype=np.float64),
                warehouse_fill_ratio=float(fill),
            )
        )
    return out


def _allocate(
    request: InferenceRequest,
    orders: npt.NDArray[np.int64],
    config: Config,
    slots: int,
    stores: Sequence[str],
) -> tuple[dict[int, int], list[dict[str, Any]], list[str]]:
    """Plan 2.4 per item whose records cover every store; returns shipped per record."""
    by_item: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(request.records):
        by_item[r.item_id].append(i)
    shipped: dict[int, int] = {}
    shortfalls: list[dict[str, Any]] = []
    skipped: list[str] = []
    base_lead = config.env.lead_time.base_days
    for item, rows in sorted(by_item.items()):
        records = [request.records[i] for i in rows]
        present = [r.store_id for r in records]
        if sorted(present) != sorted(stores):
            skipped.append(item)
            continue
        q = orders[rows]
        units = (request.warehouse_units or {}).get(item)
        total = int(q.sum())
        fill = config.env.warehouse.fill_rate if units is None else units / total if total else 1.0
        on_hand, pipeline = _positions(records, slots)
        mu_hat = np.asarray([r.mu_hat if r.mu_hat is not None else r.mu for r in records])
        demand = np.asarray(
            [
                r.lead_time_demand if r.lead_time_demand is not None else m * (base_lead + 1)
                for r, m in zip(records, mu_hat, strict=True)
            ]
        )
        context = AllocationContext(
            day=0,
            on_hand=on_hand,
            pipeline=pipeline,
            forecast_mean=mu_hat,
            store_id=np.asarray(present),
            supplier_id=np.asarray([r.dept for r in records]),
            warehouse_fill_rate=min(float(fill), 1.0),
            recorded_on_hand=on_hand.copy(),
            item_id=np.asarray([item] * len(rows)),
            lead_time_demand=demand,
            max_days_of_cover=config.env.max_days_of_cover,
        )
        allocator = WarehouseAllocator(floor=config.env.floor)
        result = allocator(q, context)
        shipped.update({row: int(x) for row, x in zip(rows, result, strict=True)})
        for event in allocator.events:
            logger.warning("floor shortfall for %s: %s units", item, event.shortfall_units)
            shortfalls.append(dataclasses.asdict(event))
    return shipped, shortfalls, skipped


def predict(request: InferenceRequest, model: ServingModel) -> PredictionBatch:
    """Orders for every record: the policy, or the base-stock fallback (module notes)."""
    config, spec = model.config, model.spec
    records = request.records
    stale = config.evaluation.shock_detection.stale_after_days
    max_k = config.env.max_days_of_cover
    reasons = [fallback_reason(r, stale) for r in records]
    on_hand, pipeline = _positions(records, spec.n_transit_slots)
    position = on_hand + pipeline.sum(axis=1)
    orders = np.zeros(len(records), dtype=np.int64)
    ks: list[int | None] = [None] * len(records)
    policy_rows = [i for i, reason in enumerate(reasons) if reason is None]
    if policy_rows:
        obs = observations([records[i] for i in policy_rows], spec)
        k = np.clip(model.policy.predict_k(obs), 0, max_k).astype(np.int64)
        mu_hat = np.asarray([records[i].mu_hat for i in policy_rows], dtype=np.float64)
        orders[policy_rows] = days_of_cover_quantities(k, mu_hat, position[policy_rows], max_k)
        for row, action in zip(policy_rows, k, strict=True):
            ks[row] = int(action)
    fallback_rows = [i for i, reason in enumerate(reasons) if reason is not None]
    if fallback_rows:
        days = np.asarray([records[i].base_stock_days for i in fallback_rows], dtype=np.float64)
        mu = np.asarray([records[i].mu for i in fallback_rows], dtype=np.float64)
        target = BaseStock.from_days(days, mu).target
        orders[fallback_rows] = order_up_to(target, position[fallback_rows])
    shipped: dict[int, int] = {}
    shortfalls: list[dict[str, Any]] = []
    skipped: list[str] = []
    if request.allocate:
        shipped, shortfalls, skipped = _allocate(
            request, orders, config, spec.n_transit_slots, spec.stores
        )
    predictions = tuple(
        Prediction(
            store_id=r.store_id,
            item_id=r.item_id,
            k=ks[i],
            order_qty=int(orders[i]),
            shipped_qty=shipped.get(i),
            policy_used="policy" if reasons[i] is None else "fallback",
            fallback_reason=reasons[i],
        )
        for i, r in enumerate(records)
    )
    return PredictionBatch(
        predictions,
        request.allocate,
        tuple(shortfalls),
        tuple(skipped),
        model.model_version,
        model.feature_spec_hash,
    )


def predict_fn(data: Any, model: ServingModel) -> PredictionBatch:
    """Validate (if ``input_fn`` passed raw JSON) and predict.

    Raises:
        RequestError: On a request the spec rejects (HTTP 400 inside the container).
    """
    try:
        request = data if isinstance(data, InferenceRequest) else parse_request(data, model)
        return predict(request, model)
    except ObservationError as exc:
        raise toolkit_error(RequestError(str(exc))) from exc
    except RequestError as exc:
        raise toolkit_error(exc) from exc


# --- output -----------------------------------------------------------------------------


def response_dict(batch: PredictionBatch) -> dict[str, Any]:
    """The JSON-ready response."""
    rows = []
    for p in batch.predictions:
        row = dataclasses.asdict(p)
        if not batch.allocated:
            row.pop("shipped_qty")
        rows.append(row)
    out: dict[str, Any] = {
        "model_version": batch.model_version,
        "feature_spec_hash": batch.feature_spec_hash,
        "allocated": batch.allocated,
        "predictions": rows,
    }
    if batch.allocated:
        out["floor_shortfalls"] = list(batch.floor_shortfalls)
        out["unallocated_items"] = list(batch.skipped_items)
    return out


def output_fn(batch: PredictionBatch, accept: str = JSON) -> str:
    """Serialize to JSON.

    Raises:
        RequestError: 415 if the client accepts only something other than JSON.
    """
    if accept and "*/*" not in accept and JSON not in accept:
        raise toolkit_error(UnsupportedContentTypeError(f"accept {accept!r}: only {JSON}"))
    return json.dumps(response_dict(batch))
