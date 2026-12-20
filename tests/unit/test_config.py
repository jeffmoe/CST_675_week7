"""Tests for rl_inventory.config: plan defaults, validation and merge precedence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from rl_inventory.config import (
    BASE_CONFIG_ENV_VAR,
    Config,
    ConfigError,
    apply_overrides,
    deep_merge,
    find_base_config,
    load_config,
    parse_override,
    read_yaml,
)


@pytest.fixture
def base_data(base_config_path: Path) -> dict[str, Any]:
    return read_yaml(base_config_path)


def _with(data: dict[str, Any], *overrides: str) -> dict[str, Any]:
    return apply_overrides(data, overrides)


# --- defaults match docs/design/plan.md ---------------------------------------


def test_base_config_matches_plan(base_config_path: Path) -> None:
    cfg = load_config(base_path=base_config_path)

    # Section 2.7 cost assumptions
    assert cfg.costs.holding_rate == 0.25
    assert cfg.costs.gross_margin == 0.24
    assert cfg.costs.unit_cost_ratio == pytest.approx(0.76)
    assert cfg.costs.goodwill_beta_grid == (0.0, 0.5, 1.0)
    assert cfg.costs.goodwill_beta in {0.0, 0.5, 1.0}
    assert cfg.costs.fixed_order_cost is None  # placeholder until calibrated
    assert not cfg.costs.is_order_cost_calibrated
    assert cfg.costs.fixed_order_cost_target_orders_per_week == 2.0
    assert cfg.costs.days_per_year == 365

    # Section 2.7 supply assumptions
    assert cfg.env.lead_time.base_days == 2
    assert cfg.env.lead_time.late_rate == 0.10
    assert (cfg.env.lead_time.late_delay_min_days, cfg.env.lead_time.late_delay_max_days) == (1, 2)
    assert cfg.env.warehouse.fill_rate == 0.95
    assert cfg.env.spoilage is False

    # Sections 2.3, 2.4, 2.6
    assert cfg.env.floor == 0.90
    assert cfg.env.floor_report_grid == (0.90, 0.925, 0.95)
    assert cfg.env.smoothing.cap == 0.25
    assert cfg.env.smoothing.window_days == 7
    assert cfg.env.smoothing.enabled is True
    assert cfg.env.smoothing.warmup_days == 14
    assert cfg.env.max_days_of_cover == 21
    assert cfg.env.n_actions == 22
    assert cfg.rl.gamma == 0.99
    assert cfg.env.episode_length == 365
    assert cfg.env.max_lead_time_days == 5
    assert cfg.env.record_noise.enabled is False
    assert cfg.env.observation.demand_windows == (7, 28)
    assert cfg.env.randomization.late_rate == (0.05, 0.20)
    assert cfg.env.shocks.duration_days == (7, 28)

    # Section 4.1
    assert cfg.data.holdout_days == 365
    assert cfg.data.split.holdout_start.isoformat() == "2015-05-24"
    assert cfg.data.split.holdout_end.isoformat() == "2016-05-22"
    assert cfg.demand.censoring.p_threshold == 0.01
    assert cfg.demand.censoring.sensitivity_thresholds == (0.005, 0.01, 0.05)
    assert cfg.demand.censoring.lookback_days == 28
    assert cfg.demand.forecast.rolling_windows == (7, 28)
    assert cfg.demand.forecast.interval == (0.1, 0.9)
    assert cfg.demand.gate_a.snap_categories == ("FOODS",)

    # Sections 1.3, 2.2 (data pipeline)
    assert cfg.data.kaggle.competition == "m5-forecasting-accuracy"
    assert cfg.data.kaggle.files == (
        "calendar.csv",
        "sell_prices.csv",
        "sales_train_evaluation.csv",
    )
    assert cfg.data.supplier_level == "dept_id"
    assert cfg.data.price_change_window_weeks == 4
    assert cfg.data.sample.mode == "sample"
    assert cfg.data.sample.velocity_thresholds is None
    assert cfg.data.sample.min_on_sale_days == 1095
    assert cfg.data.sample.items_per_stratum == cfg.data.sample.n_items_per_stratum
    assert isinstance(cfg.seed, int)


def test_evaluation_config_matches_plan(base_config_path: Path) -> None:
    cfg = load_config(base_path=base_config_path)
    ev = cfg.evaluation
    assert ev.replications == 10
    assert ev.confidence == 0.95
    assert ev.baselines == ("base_stock", "ss", "capped_base_stock", "newsvendor")
    assert ev.shock_detection.interval == 0.80
    assert ev.stress.holding_rate == (0.15, 0.40)
    assert ev.stress.gross_margin == (0.14, 0.34)
    assert ev.stress.late_rate == (0.05, 0.20)
    assert ev.stress.base_lead_days == (1, 4)
    assert ev.stress.warehouse_fill_rate == (0.85, 0.90, 0.95, 1.00)
    assert ev.stress.smoothing_cap == (0.15, 0.40, None)
    assert ev.explain.top_k == 15
    assert cfg.env.transit_slots >= 4 + cfg.env.lead_time.late_delay_max_days
    assert cfg.env.floor_report_grid == (0.90, 0.925, 0.95)


def test_config_is_frozen(base_config_path: Path) -> None:
    cfg = load_config(base_path=base_config_path)
    with pytest.raises(ValidationError):
        cfg.env.floor = 0.5  # type: ignore[misc]


def test_smoke_config_loads(repo_root: Path, base_config_path: Path) -> None:
    cfg = load_config(repo_root / "configs" / "smoke.yaml", base_path=base_config_path)
    assert cfg.env.episode_length < 365
    assert cfg.costs.holding_rate == 0.25  # untouched values come from base


def test_on_sale_days_must_cover_the_training_validation_slice(
    repo_root: Path, base_config_path: Path
) -> None:
    ppo = repo_root / "configs" / "ppo.yaml"
    cfg = load_config(ppo, base_path=base_config_path)
    assert cfg.data.sample.min_on_sale_days >= 365 + 365 + 28
    with pytest.raises(ValidationError, match="need at least 758"):
        load_config(ppo, overrides=["data.sample.min_on_sale_days=757"], base_path=base_config_path)
    off = load_config(ppo, overrides=["data.sample.min_on_sale_days=0"], base_path=base_config_path)
    assert off.data.sample.min_on_sale_days == 0


# --- invalid values are rejected ----------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        "costs.holding_rate=-0.1",
        "costs.gross_margin=0",
        "costs.gross_margin=1.2",
        "costs.goodwill_beta=0.3",
        "costs.goodwill_beta=-1",
        "costs.goodwill_beta_grid=[0, 2]",
        "costs.goodwill_beta_grid=[]",
        "costs.fixed_order_cost=-5",
        "costs.days_per_year=0",
        "env.floor=1.01",
        "env.floor=-0.1",
        "env.floor_report_grid=[0.9, 1.5]",
        "env.max_days_of_cover=0",
        "env.episode_length=-1",
        "env.lead_time.base_days=0",
        "env.lead_time.late_rate=-0.1",
        "env.lead_time.late_rate=1.5",
        "env.lead_time.late_delay_min_days=3",
        "env.warehouse.fill_rate=0",
        "env.warehouse.fill_rate=1.1",
        "env.smoothing.cap=-0.25",
        "env.smoothing.window_days=0",
        "env.initial_cover_days=-1",
        "env.record_noise.probability=1.5",
        "env.observation.demand_windows=[]",
        "env.observation.scaled_clip=0",
        "env.randomization.late_rate=[0.3, 0.1]",
        "env.randomization.late_rate=[0.1, 1.2]",
        "env.randomization.late_delay_max_days=[0, 2]",
        "env.randomization.warehouse_fill_rate=[0, 1]",
        "env.randomization.gross_margin=[0.1, 1]",
        "env.shocks.probability=2",
        "env.shocks.jump_multiplier=[0.5, 2]",
        "env.shocks.drop_multiplier=[0.5, 1.5]",
        "env.shocks.duration_days=[0, 5]",
        "rl.gamma=0",
        "rl.gamma=1.5",
        "data.split.holdout_start=2015-05-01",
        "data.split.train_start=2016-01-01",
        "data.kaggle.files=[]",
        "data.kaggle.competition=''",
        "data.price_change_window_weeks=0",
        "data.supplier_level=store_id",
        "data.sample.mode=huge",
        "data.sample.n_items_per_stratum=0",
        "data.sample.seed=-1",
        "data.sample.velocity_thresholds=[2, 1]",
        "data.sample.velocity_thresholds=[-1, 1]",
        "data.sample.min_on_sale_days=-1",
        "data.sample.min_on_sale_days=392",
        "demand.censoring.p_threshold=1",
        "demand.censoring.p_threshold=0",
        "demand.censoring.sensitivity_thresholds=[0.01, 1.5]",
        "demand.censoring.sensitivity_thresholds=[]",
        "demand.censoring.lookback_days=0",
        "demand.censoring.min_history_days=40",
        "demand.censoring.min_rate=-1",
        "demand.forecast.rolling_windows=[]",
        "demand.forecast.tweedie_variance_power=2",
        "demand.forecast.num_boost_round=0",
        "demand.forecast.learning_rate=0",
        "demand.forecast.num_leaves=1",
        "demand.forecast.feature_fraction=1.5",
        "demand.forecast.dispersion_min=20",
        "demand.forecast.mu_floor=0",
        "demand.forecast.quantiles=[0.9, 0.5, 0.1]",
        "demand.forecast.quantiles=[0, 0.5, 0.9]",
        "demand.gate_a.n_paths=0",
        "demand.gate_a.ks_max=1.5",
        "demand.gate_a.weekly_mape_max=0",
        "data.decensor_p_threshold=0.01",
        "seed=-1",
        "env.transit_slots=0",
        "env.transit_slots=3",
        "evaluation.replications=0",
        "evaluation.confidence=1",
        "evaluation.baselines=[]",
        "evaluation.baselines=[ss, ss]",
        "evaluation.baselines=[fallback]",
        "evaluation.fill_rate_tolerance=-0.1",
        "evaluation.shock_detection.interval=1",
        "evaluation.shock_detection.trigger_days=0",
        "evaluation.shock_detection.recovery_days=0",
        "evaluation.shock_detection.stale_after_days=-1",
        "evaluation.stress.holding_rate=[1.5]",
        "evaluation.stress.late_rate=[-0.1]",
        "evaluation.stress.gross_margin=[1]",
        "evaluation.stress.warehouse_fill_rate=[0]",
        "evaluation.stress.smoothing_cap=[-0.1]",
        "evaluation.stress.base_lead_days=[0]",
        "evaluation.stress.base_lead_days=[7]",
        "evaluation.stress.shock_probability=0",
        "evaluation.stress.h4_warehouse_fill_rate=1.2",
        "evaluation.explain.n_states=0",
        "evaluation.explain.top_k=0",
        "evaluation.diagnostics.max_top_action_share=0",
        "evaluation.diagnostics.max_share_at_max_k=1.5",
        "evaluation.diagnostics.hoarding_days_of_cover=0",
        "evaluation.hypotheses.h2_uniform_tolerance_pp=-1",
        "env.unknown_key=1",
        "env.floor=high",
    ],
)
def test_invalid_values_rejected(base_data: dict[str, Any], override: str) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(_with(base_data, override))


def test_missing_required_value_rejected(base_data: dict[str, Any]) -> None:
    del base_data["env"]["floor"]
    with pytest.raises(ValidationError, match="floor"):
        Config.model_validate(base_data)


def test_calibrated_order_cost_accepted(base_data: dict[str, Any]) -> None:
    cfg = Config.model_validate(_with(base_data, "costs.fixed_order_cost=1.5"))
    assert cfg.costs.fixed_order_cost == 1.5
    assert cfg.costs.is_order_cost_calibrated


@given(st.floats(min_value=0, max_value=1, allow_nan=False))
def test_any_floor_in_unit_interval_accepted(floor: float) -> None:
    data = read_yaml(Path(__file__).resolve().parents[2] / "configs" / "base.yaml")
    data["env"]["floor"] = floor
    assert Config.model_validate(data).env.floor == floor


# --- merge order ---------------------------------------------------------------


def test_merge_order_base_then_file_then_cli(base_config_path: Path, fixtures_dir: Path) -> None:
    override_file = fixtures_dir / "override.yaml"

    from_file = load_config(override_file, base_path=base_config_path)
    assert from_file.seed == 7
    assert from_file.env.floor == 0.925
    assert from_file.env.lead_time.base_days == 4
    assert from_file.env.lead_time.late_rate == 0.10  # sibling kept from base

    with_cli = load_config(
        override_file,
        ["env.floor=0.95", "env.floor=0.9", "rl.gamma=0.95"],
        base_path=base_config_path,
    )
    assert with_cli.env.floor == 0.9  # CLI beats file; later CLI beats earlier
    assert with_cli.rl.gamma == 0.95
    assert with_cli.env.lead_time.base_days == 4  # file value survives CLI


def test_deep_merge_is_nested_and_pure() -> None:
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 1}
    override = {"a": {"c": [3]}, "e": 2}
    merged = deep_merge(base, override)
    assert merged == {"a": {"b": 1, "c": [3]}, "d": 1, "e": 2}
    assert base == {"a": {"b": 1, "c": [1, 2]}, "d": 1}


def test_override_replaces_section_with_scalar_only_when_asked() -> None:
    assert deep_merge({"a": {"b": 1}}, {"a": 5}) == {"a": 5}


@pytest.mark.parametrize(
    ("item", "keys", "value"),
    [
        ("env.floor=0.95", ["env", "floor"], 0.95),
        ("seed=3", ["seed"], 3),
        ("env.smoothing.enabled=false", ["env", "smoothing", "enabled"], False),
        ("costs.fixed_order_cost=null", ["costs", "fixed_order_cost"], None),
        ("costs.fixed_order_cost=", ["costs", "fixed_order_cost"], None),
        ("env.floor_report_grid=[0.9, 0.95]", ["env", "floor_report_grid"], [0.9, 0.95]),
        (" env.floor = 0.9", ["env", "floor"], 0.9),
    ],
)
def test_parse_override(item: str, keys: list[str], value: object) -> None:
    assert parse_override(item) == (keys, value)


@pytest.mark.parametrize("item", ["env.floor", "=1", "env..floor=1", ".floor=1"])
def test_malformed_override_rejected(item: str) -> None:
    with pytest.raises(ConfigError):
        parse_override(item)


def test_override_through_scalar_rejected() -> None:
    with pytest.raises(ConfigError, match="not a section"):
        apply_overrides({"seed": 1}, ["seed.x=2"])


def test_apply_overrides_does_not_mutate_input() -> None:
    data = {"env": {"floor": 0.9}}
    apply_overrides(data, ["env.floor=0.95"])
    assert data == {"env": {"floor": 0.9}}


# --- file handling --------------------------------------------------------------


def test_read_yaml_empty_and_invalid(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert read_yaml(empty) == {}

    listy = tmp_path / "list.yaml"
    listy.write_text(yaml.safe_dump([1, 2]), encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        read_yaml(listy)

    with pytest.raises(ConfigError, match="cannot read"):
        read_yaml(tmp_path / "missing.yaml")


def test_find_base_config_searches_parents(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BASE_CONFIG_ENV_VAR, raising=False)
    found = find_base_config(repo_root / "src" / "rl_inventory")
    assert found == repo_root / "configs" / "base.yaml"


def test_find_base_config_default_uses_cwd(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BASE_CONFIG_ENV_VAR, raising=False)
    monkeypatch.chdir(repo_root / "tests")
    assert load_config().env.floor == 0.90


def test_find_base_config_env_var(
    tmp_path: Path, base_config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "base.yaml"
    custom.write_text(base_config_path.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv(BASE_CONFIG_ENV_VAR, str(custom))
    assert find_base_config() == custom

    monkeypatch.setenv(BASE_CONFIG_ENV_VAR, str(tmp_path / "nope.yaml"))
    with pytest.raises(ConfigError, match="missing file"):
        find_base_config()


def test_find_base_config_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(BASE_CONFIG_ENV_VAR, raising=False)
    with pytest.raises(ConfigError, match="could not find"):
        find_base_config(tmp_path)


# --- sagemaker ------------------------------------------------------------------------


def test_sagemaker_section(base_config_path: Path) -> None:
    sm = load_config(base_path=base_config_path).require_sagemaker()
    assert sm.instance_type == "ml.c5.xlarge"
    assert sm.instance_count == 1
    assert sm.use_spot_instances
    assert sm.max_wait_seconds >= sm.max_run_seconds
    assert sm.python_version == "3.12"
    assert sm.image_uri("eu-west-1") == (
        "763104351884.dkr.ecr.eu-west-1.amazonaws.com/pytorch:2.15.0-cpu-amzn2023-sagemaker"
    )


@pytest.mark.parametrize(
    "override",
    [
        "sagemaker.max_wait_seconds=60",
        "sagemaker.image_tag=2.8.0-cpu-py312",
        "sagemaker.instance_count=2",
        "sagemaker.instance_type=c5.xlarge",
        "sagemaker.max_run_seconds=2419201",
        "sagemaker.py_version=3.12",
    ],
)
def test_sagemaker_bounds(base_data: dict[str, Any], override: str) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(_with(base_data, override))


def test_endpoint_section(base_config_path: Path) -> None:
    ep = load_config(base_path=base_config_path).require_sagemaker().endpoint
    assert ep.instance_type == "ml.m5.large"  # the brief's instance
    assert ep.initial_instance_count == 1
    assert (ep.framework_version, ep.py_version) == ("2.6.0", "py312")
    assert ep.eval_batch_size <= ep.eval_samples
    assert 0 <= ep.eval_stale_share <= 1


@pytest.mark.parametrize(
    "override",
    [
        "sagemaker.endpoint.instance_type=m5.large",
        "sagemaker.endpoint.initial_instance_count=2",
        "sagemaker.endpoint.initial_instance_count=0",
        "sagemaker.endpoint.framework_version=latest",
        "sagemaker.endpoint.py_version=3.12",
        "sagemaker.endpoint.startup_timeout_seconds=30",
        "sagemaker.endpoint.startup_timeout_seconds=3601",
        "sagemaker.endpoint.eval_samples=0",
        "sagemaker.endpoint.eval_batch_size=0",
        "sagemaker.endpoint.eval_stale_share=1.5",
    ],
)
def test_endpoint_bounds(base_data: dict[str, Any], override: str) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(_with(base_data, override))


def test_spot_off_needs_no_wait(base_data: dict[str, Any]) -> None:
    data = _with(base_data, "sagemaker.use_spot_instances=false", "sagemaker.max_wait_seconds=60")
    assert not Config.model_validate(data).require_sagemaker().use_spot_instances


def test_missing_sagemaker_section(base_data: dict[str, Any]) -> None:
    data = {k: v for k, v in base_data.items() if k != "sagemaker"}
    with pytest.raises(ConfigError, match="sagemaker"):
        Config.model_validate(data).require_sagemaker()


def test_a_model_config_saved_before_reward_and_experiments_still_loads(
    base_data: dict[str, Any],
) -> None:
    del base_data["reward"]
    del base_data["experiments"]
    cfg = Config.model_validate(base_data)
    assert cfg.reward is None
    assert cfg.experiments is None
    with pytest.raises(ConfigError, match="experiments"):
        cfg.require_experiments()


def test_base_config_has_reward_and_experiments(base_config_path: Path) -> None:
    cfg = load_config(base_path=base_config_path)
    assert cfg.reward is not None
    assert cfg.reward.floor_breach_penalty == 0.0
    assert cfg.reward.excess_cover_penalty == 0.0
    assert cfg.require_experiments().max_runs == 6
