"""Serving handlers: round trip, parity with the simulator, validation and allocation."""

from __future__ import annotations

import inspect
import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from fixtures import engine_factory as ef
from fixtures import serving_factory as sf
from rl_inventory.aws import inference as inf
from rl_inventory.env.allocation import allocate_groups
from rl_inventory.env.observation import ObservationError
from rl_inventory.policies.base import days_of_cover_quantities

JSON = "application/json"
DATE = "2012-03-12"


def loads(path: Path) -> bool:
    """Whether ``model_fn`` can serve ``path`` (an older local model may not)."""
    if not (path / "config.yaml").is_file():
        return False
    try:
        inf.model_fn(path)
    except Exception:  # an older or incompatible local model
        return False
    return True


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The local smoke model if it loads, else a tiny one trained here."""
    if loads(sf.LOCAL_SMOKE_MODEL):
        return sf.LOCAL_SMOKE_MODEL
    return sf.train_tiny_model(tmp_path_factory.mktemp("serving"))


@pytest.fixture(scope="module")
def model(model_dir: Path) -> inf.ServingModel:
    return inf.model_fn(model_dir)


def stepped_engine(model: inf.ServingModel, days: int = 9, seed: int = 4) -> Any:
    """An engine on the model's config, moved through random actions."""
    rng = np.random.default_rng(seed)
    mean = rng.uniform(0.5, 6.0, size=(6, 40))
    inputs = ef.inputs(mean, history=2.0)
    inputs.events[days, 1] = True
    inputs.snap[:, days] = 1.0
    inputs.price_change[:, days] = rng.uniform(-0.2, 0.2, size=6)
    eng = ef.engine(inputs, cfg=model.config, episode=ef.params(late_rate=0.1), seed=seed)
    for _ in range(days):
        eng.step(sf.random_actions(6, model.config.env.max_days_of_cover, rng))
    return eng


def body(records: list[dict[str, Any]], **extra: Any) -> str:
    return json.dumps({"records": records, **extra})


def run(model: inf.ServingModel, payload: str) -> dict[str, Any]:
    data = inf.input_fn(payload, JSON)
    out: dict[str, Any] = json.loads(inf.output_fn(inf.predict_fn(data, model), JSON))
    return out


def record(**changes: Any) -> dict[str, Any]:
    """A valid record of one pair; ``changes`` set or (with None) drop fields."""
    base: dict[str, Any] = {
        "store_id": "CA_1",
        "item_id": "FOODS_1_001",
        "date": DATE,
        "on_hand": 3,
        "in_transit": [2, 1],
        "recent_demand": [2.0] * 28,
        "event_types": [],
        "snap": False,
        "price_change_vs_4wk": 0.0,
        "mu": 2.0,
        "mu_hat": 2.5,
        "lead_time_mean": 2.1,
        "lead_time_std": 0.3,
        "on_time_rate": 0.9,
        "warehouse_fill_ratio": 0.95,
        "base_stock_days": 4.0,
    }
    base.update(changes)
    return base


# --- model_fn -------------------------------------------------------------------------


def test_model_fn_loads_policy_statistics_and_spec(model: inf.ServingModel) -> None:
    assert model.policy.normalizer is not None
    assert model.spec.size == len(model.spec.names)
    assert len(model.feature_spec_hash) == 16
    assert model.model_version.startswith("ppo-")
    assert model.feature_spec_hash == inf.spec_hash(model.spec)


def test_model_fn_needs_config_and_spec(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"config\.yaml"):
        inf.model_fn(tmp_path)


def test_model_fn_ignores_the_job_settings_of_older_models(model_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "model"
    shutil.copytree(model_dir, copy)
    saved = yaml.safe_load((copy / "config.yaml").read_text(encoding="utf-8"))
    saved["sagemaker"] = {"instance_type": "ml.c5.xlarge"}  # an incomplete old section
    (copy / "config.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    assert inf.model_fn(copy).spec.size > 0


def test_model_fn_explains_an_incompatible_config(model_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "model"
    shutil.copytree(model_dir, copy)
    saved = yaml.safe_load((copy / "config.yaml").read_text(encoding="utf-8"))
    del saved["env"]["transit_slots"]
    (copy / "config.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="git_sha"):
        inf.model_fn(copy)


def test_serving_entry_exports_the_handlers() -> None:
    from rl_inventory.aws import serving_entry

    assert serving_entry.model_fn is inf.model_fn
    assert set(serving_entry.__all__) == {"model_fn", "input_fn", "predict_fn", "output_fn"}


# --- round trip and parity ------------------------------------------------------------


def test_handler_round_trip(model: inf.ServingModel) -> None:
    eng = stepped_engine(model)
    out = run(model, body(sf.engine_records(eng)))
    assert out["model_version"] == model.model_version
    assert out["feature_spec_hash"] == model.feature_spec_hash
    assert out["allocated"] is False
    rows = out["predictions"]
    assert len(rows) == 6
    for row in rows:
        assert set(row) == {
            "store_id",
            "item_id",
            "k",
            "order_qty",
            "policy_used",
            "fallback_reason",
        }
        assert row["policy_used"] == "policy"
        assert 0 <= row["k"] <= model.config.env.max_days_of_cover
        assert row["order_qty"] >= 0


def test_observations_are_the_simulators(model: inf.ServingModel) -> None:
    eng = stepped_engine(model)
    request = inf.parse_request(body(sf.engine_records(eng)), model)
    np.testing.assert_array_equal(inf.observations(request.records, model.spec), eng.observe())


def test_handler_actions_equal_the_local_policy(model: inf.ServingModel) -> None:
    for seed, days in ((1, 3), (2, 9), (3, 15)):
        eng = stepped_engine(model, days=days, seed=seed)
        out = run(model, body(sf.engine_records(eng)))
        max_k = model.config.env.max_days_of_cover
        k = np.clip(model.policy.predict_k(eng.observe()), 0, max_k).astype(np.int64)
        assert [r["k"] for r in out["predictions"]] == k.tolist()
        expected = eng.order_quantities(k)
        assert [r["order_qty"] for r in out["predictions"]] == expected.tolist()


def test_records_of_different_days_are_grouped(model: inf.ServingModel) -> None:
    a = stepped_engine(model, days=5, seed=7)
    b = stepped_engine(model, days=11, seed=8)
    records = sf.engine_records(a) + sf.engine_records(b)
    request = inf.parse_request(body(records), model)
    obs = inf.observations(request.records, model.spec)
    np.testing.assert_array_equal(obs[:6], a.observe())
    np.testing.assert_array_equal(obs[6:], b.observe())


def test_formula_of_plan_2_3(model: inf.ServingModel) -> None:
    out = run(model, body([record()]))
    row = out["predictions"][0]
    ip = 3 + 2 + 1
    expected = days_of_cover_quantities(np.asarray([row["k"]]), [2.5], [ip], 21)[0]
    assert row["order_qty"] == expected == max(0, int(np.floor(row["k"] * 2.5 - ip + 0.5)))


# --- fallback and validation ----------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"mu_hat": None}, "missing mu_hat"),
        ({"recent_demand": None, "snap": None}, "missing recent_demand, snap"),
        ({"warehouse_fill_ratio": None}, "missing warehouse_fill_ratio"),
        ({"as_of": "2012-03-10"}, "stale inputs (2 days old)"),
    ],
)
def test_missing_or_stale_inputs_fall_back_to_base_stock(
    model: inf.ServingModel, changes: dict[str, Any], reason: str
) -> None:
    row = run(model, body([record(**changes)]))["predictions"][0]
    assert row["policy_used"] == "fallback"
    assert row["fallback_reason"] == reason
    assert row["k"] is None
    assert row["order_qty"] == round(4.0 * 2.0 - 6)  # S = z * mu = 8, IP = 6


def test_a_dropped_field_falls_back_too(model: inf.ServingModel) -> None:
    rec = record()
    del rec["on_time_rate"]
    row = run(model, body([rec]))["predictions"][0]
    assert row["policy_used"] == "fallback"


def test_fresh_inputs_one_day_old_use_the_policy(model: inf.ServingModel) -> None:
    row = run(model, body([record(as_of="2012-03-11")]))["predictions"][0]
    assert row["policy_used"] == "policy"


def test_missing_price_change_counts_as_zero(model: inf.ServingModel) -> None:
    a = run(model, body([record(price_change_vs_4wk=None)]))["predictions"][0]
    b = run(model, body([record(price_change_vs_4wk=0.0)]))["predictions"][0]
    assert a == b


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (body([record(on_hand="three")]), "on_hand"),
        (body([record(on_hand=-1)]), "on_hand"),
        (body([record(on_hand=1.5)]), "on_hand"),
        (body([record(mu=0)]), "mu"),
        (body([record(on_time_rate=1.5)]), "on_time_rate"),
        (body([record(unknown=1)]), "unknown"),
        (body([record(store_id=None)]), "store_id"),
        (body([record(mu=None)]), "mu"),
        (body([record(date="yesterday")]), "date"),
        ('{"records": [' + json.dumps(record()).replace('"mu": 2.0', '"mu": NaN') + "]}", "mu"),
        (body([]), "records"),
        ('{"rows": []}', "records"),
        (body([record(store_id="XX_9")]), "store_id 'XX_9'"),
        (body([record(item_id="TOYS_1_001")]), "department"),
        (body([record(event_types=["Birthday"])]), "event_types"),
        (body([record(in_transit=[0] * 30)]), "in_transit has 30 slots"),
        (body([record(in_transit=[-1])]), "must not be negative"),
        (body([record(recent_demand=[1.0] * 5)]), "last 28 days"),
        (body([record(as_of="2012-03-20")]), "is after date"),
        (body([record(mu_hat=None, base_stock_days=None)]), "no base_stock_days"),
    ],
)
def test_invalid_requests_are_400(model: inf.ServingModel, payload: str, match: str) -> None:
    data = inf.input_fn(payload, JSON) if "NaN" not in payload else payload
    with pytest.raises(inf.RequestError, match=match) as exc:
        inf.predict_fn(data, model)
    assert exc.value.status_code == 400


def test_input_fn_can_validate_against_the_model(model: inf.ServingModel) -> None:
    request = inf.read_request(body([record()]).encode(), "application/json; charset=utf-8", model)
    assert isinstance(request, inf.InferenceRequest)
    assert inf.predict_fn(request, model).predictions[0].policy_used == "policy"


def test_input_fn_rejects_other_content_and_bad_json() -> None:
    with pytest.raises(inf.UnsupportedContentTypeError) as exc:
        inf.input_fn("a,b", "text/csv")
    assert exc.value.status_code == 415
    with pytest.raises(inf.RequestError, match="not valid JSON"):
        inf.input_fn(b"{not json", JSON)


def test_output_fn_needs_a_json_accept(model: inf.ServingModel) -> None:
    batch = inf.predict_fn(inf.input_fn(body([record()]), JSON), model)
    assert json.loads(inf.output_fn(batch, "*/*"))["predictions"]
    with pytest.raises(inf.UnsupportedContentTypeError):
        inf.output_fn(batch, "text/csv")


def test_errors_become_toolkit_errors_in_the_container(
    model: inf.ServingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ToolkitError(Exception):
        def __init__(self, status_code: int, message: str) -> None:
            super().__init__(message)
            self.status_code = status_code

    errors = types.ModuleType("sagemaker_inference.errors")
    errors.GenericInferenceToolkitError = ToolkitError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sagemaker_inference", types.ModuleType("sagemaker_inference"))
    monkeypatch.setitem(sys.modules, "sagemaker_inference.errors", errors)
    with pytest.raises(ToolkitError) as exc:
        inf.input_fn("a,b", "text/csv")
    assert exc.value.status_code == 415
    with pytest.raises(ToolkitError) as exc:
        inf.predict_fn(body([record(store_id="XX_9")]), model)
    assert exc.value.status_code == 400


def test_observation_errors_are_400(
    model: inf.ServingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(records: Any, spec: Any) -> Any:
        msg = "bad ids"
        raise ObservationError(msg)

    monkeypatch.setattr(inf, "observations", broken)
    with pytest.raises(inf.RequestError, match="bad ids"):
        inf.predict_fn(body([record()]), model)


# --- allocation -----------------------------------------------------------------------


def item_records(
    item: str, requests: list[int], floors: list[int], stores: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Fallback records with exact requests q (z = q, mu = 1, IP = 0) and floors f.

    The floor is ``round(0.9 * D - IP)``, so ``D = f / 0.9`` gives ``f``.
    """
    q = [*requests, *[0] * (len(stores) - len(requests))]
    f = [*floors, *[0] * (len(stores) - len(floors))]
    return [
        record(
            store_id=s,
            item_id=item,
            mu=1.0,
            mu_hat=None,
            on_hand=0,
            in_transit=[],
            base_stock_days=float(qs),
            lead_time_demand=fs / 0.9,
        )
        for s, qs, fs in zip(stores, q, f, strict=True)
    ]


@pytest.mark.parametrize(
    ("requests", "floors", "units", "shipped", "shortfall"),
    [
        # test_env_allocation: enough stock, floors fit, floors scaled down.
        ([10, 5, 0], [6, 2, 0], 15, [10, 5, 0], 0),
        ([10, 6, 4], [6, 2, 0], 16, [9, 5, 2], 0),
        ([10, 6, 4], [2, 0, 0], 10, [5, 3, 2], 0),
        ([10, 6, 4], [6, 3, 3], 10, [5, 3, 2], 2),
    ],
)
def test_allocate_matches_the_allocation_unit_tests(
    model: inf.ServingModel,
    *,
    requests: list[int],
    floors: list[int],
    units: int,
    shipped: list[int],
    shortfall: int,
) -> None:
    stores = model.spec.stores
    payload = body(
        item_records("FOODS_1_001", requests, floors, stores),
        allocate=True,
        warehouse_units={"FOODS_1_001": units},
    )
    out = run(model, payload)
    rows = out["predictions"]
    assert [r["order_qty"] for r in rows[:3]] == requests
    assert [r["shipped_qty"] for r in rows] == [*shipped, *[0] * (len(stores) - 3)]
    assert out["unallocated_items"] == []
    total = sum(s["shortfall_units"] for s in out["floor_shortfalls"])
    assert total == shortfall


def test_allocate_defaults_to_the_configured_fill_rate(model: inf.ServingModel) -> None:
    stores = model.spec.stores
    requests = [10, 6, 4, 8, 3, 0, 7, 2, 5, 1][: len(stores)]
    floors = [6, 2, 0, 4, 1, 0, 3, 0, 2, 0][: len(stores)]
    out = run(model, body(item_records("FOODS_1_001", requests, floors, stores), allocate=True))
    fill = model.config.env.warehouse.fill_rate
    expected, _ = allocate_groups(
        np.asarray(requests), np.asarray(floors), np.zeros(len(stores), dtype=np.int64), fill
    )
    assert [r["shipped_qty"] for r in out["predictions"]] == expected.tolist()


def test_items_missing_a_store_are_not_allocated(model: inf.ServingModel) -> None:
    stores = model.spec.stores
    full = item_records("FOODS_1_001", [10, 6, 4], [6, 2, 0], stores)
    partial = item_records("FOODS_1_002", [5], [1], stores)[:3]
    out = run(model, body(full + partial, allocate=True))
    assert out["unallocated_items"] == ["FOODS_1_002"]
    assert [r["shipped_qty"] for r in out["predictions"][-3:]] == [None, None, None]
    assert out["predictions"][0]["shipped_qty"] is not None


def test_allocation_of_policy_orders_uses_lead_time_demand(model: inf.ServingModel) -> None:
    stores = model.spec.stores
    records = [record(store_id=s, item_id="FOODS_1_001") for s in stores]
    out = run(model, body(records, allocate=True, warehouse_units={"FOODS_1_001": 0}))
    assert all(r["shipped_qty"] == 0 for r in out["predictions"])
    ordered = sum(r["order_qty"] for r in out["predictions"])
    assert bool(out["floor_shortfalls"]) == (ordered > 0)


def test_handlers_take_exactly_the_toolkit_arguments() -> None:
    # The serving toolkit passes its Context as an extra last argument to any handler with
    # one more parameter than it supplies; a third input_fn parameter would get that object.
    supplied = {"model_fn": 1, "input_fn": 2, "predict_fn": 2, "output_fn": 2}
    for name, n in supplied.items():
        assert len(inspect.signature(getattr(inf, name)).parameters) == n, name
