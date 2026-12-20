"""``rl-inventory report build`` on fixture results: the real template, inputs and CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from fixtures import report_inputs_factory as rif
from rl_inventory import cli
from rl_inventory.config import ConfigError, load_config
from rl_inventory.report import build as rb
from rl_inventory.report import inputs as ri
from rl_inventory.report.render import ReportError

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_citations.py"


def _checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_citations", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_citations"] = module
    spec.loader.exec_module(module)
    return module


cc = _checker()


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    root = tmp_path_factory.mktemp("report")
    return root, rif.build_tree(root)


def test_the_real_template_renders_on_fixture_results(tree: tuple[Path, list[str]]) -> None:
    root, overrides = tree
    result = rb.build(load_config(None, overrides))
    text = result.markdown.read_text(encoding="utf-8")
    report = rif.metrics()
    ppo = report["scenarios"]["base"]["policies"]["ppo"]["total_cost"]["mean"]
    assert f"{ppo:,.1f}" in text
    assert "**Table 1**" in text
    assert "**Figure 1**" in text
    assert "## References" in text
    assert "None" not in text
    assert "nan" not in text.lower().replace("financial", "")
    assert len(result.figures) == 12
    assert all(p.parent == root / "docs" / "report" / "figures" for p in result.figures)
    assert {"eval-cost_by_policy.png", "sweep-reward_curves.png"} <= {
        p.name for p in result.figures
    }
    assert result.docx is None
    assert cc.check_report(text) == []


def test_a_number_missing_from_the_results_stops_the_build(
    tree: tuple[Path, list[str]], tmp_path: Path
) -> None:
    _, overrides = tree
    config = load_config(None, overrides)
    context, figures = ri.load_inputs(config)
    del context["m"]["scenarios"]["base"]["policies"]["ppo"]["holding_cost"]
    out = tmp_path / "out"
    with pytest.raises(ReportError, match=r"missing value \(report\.md\.j2, line \d+\).*holding"):
        rb.build_from(config.require_report().template, out, context, figures)
    assert not (out / rb.REPORT_FILE).exists()


def test_a_null_number_in_the_results_stops_the_build(
    tree: tuple[Path, list[str]], tmp_path: Path
) -> None:
    _, overrides = tree
    config = load_config(None, overrides)
    context, figures = ri.load_inputs(config)
    context["endpoint"]["latency_ms_p50"] = None
    with pytest.raises(ReportError, match="missing number"):
        rb.build_from(config.require_report().template, tmp_path, context, figures)


def test_a_missing_figure_stops_the_build(tree: tuple[Path, list[str]], tmp_path: Path) -> None:
    _, overrides = tree
    config = load_config(None, overrides)
    context, figures = ri.load_inputs(config)
    figures["eval/cost_by_policy"] = tmp_path / "gone.png"
    with pytest.raises(ReportError, match=r"source image not found.*gone\.png"):
        rb.build_from(config.require_report().template, tmp_path / "o", context, figures)


def test_a_missing_input_file_names_the_command_that_writes_it(
    tree: tuple[Path, list[str]],
) -> None:
    _, overrides = tree
    config = load_config(None, [*overrides, "report.run_id=no-such-run"])
    with pytest.raises(ReportError, match="rl-inventory evaluate --run-id no-such-run"):
        ri.load_inputs(config)


def test_a_winner_evaluation_adds_its_figures(tree: tuple[Path, list[str]]) -> None:
    _, overrides = tree
    config = load_config(None, [*overrides, f"report.after_run_id={rif.RUN}"])
    context, figures = ri.load_inputs(config)
    assert context["after"]["run_id"] == rif.RUN
    assert "after/cost_by_policy" in figures
    text = rb.build(config).markdown.read_text(encoding="utf-8")
    assert "The winner's holdout evaluation" in text


def test_a_local_build_leaves_out_the_aws_and_sweep_parts(
    tree: tuple[Path, list[str]], tmp_path: Path
) -> None:
    root, overrides = tree
    results = root / "results"
    for name in (ri.METRICS_FILE, ri.JOB_SUMMARY_FILE):
        (results / "training" / rif.RUN / name).rename(tmp_path / name)
    try:
        sets = [
            *overrides,
            "report.aws_inputs=false",
            "report.sweep_dir=null",
            f"report.out_dir={(tmp_path / 'local').as_posix()}",
        ]
        config = load_config(None, sets)
        context, figures = ri.load_inputs(config)
        assert context["endpoint"] is None
        assert context["training"]["summary"] is None
        assert context["training"]["cloudwatch"] is None
        assert context["sweep"] is None
        assert "training/cloudwatch" not in figures
        result = rb.build(config)
    finally:
        for name in (ri.METRICS_FILE, ri.JOB_SUMMARY_FILE):
            (tmp_path / name).rename(results / "training" / rif.RUN / name)
    text = " ".join(result.markdown.read_text(encoding="utf-8").split())
    assert "> **Local build.**" in text
    assert "the round 2 results are left out" in text
    assert "runs on AWS only and is not part of this build" in text
    assert "No sweep is part of this build" in text
    assert "CloudWatch holds metrics only for SageMaker jobs" in text
    assert "ml.c5.xlarge" not in text
    assert {p.name for p in result.figures}.isdisjoint(
        {"training-cloudwatch.png", "sweep-reward_curves.png"}
    )


def test_a_failed_gate_a_without_a_snap_check_is_stated(
    tree: tuple[Path, list[str]], tmp_path: Path
) -> None:
    _, overrides = tree
    config = load_config(None, overrides)
    context, figures = ri.load_inputs(config)
    context["demand"]["gate_a"]["passed"] = False
    context["demand"]["gate_a"]["checks"]["snap_uplift"] = {
        "value": None,
        "threshold": 0.05,
        "evaluated": False,
    }
    result = rb.build_from(config.require_report().template, tmp_path, context, figures)
    text = " ".join(result.markdown.read_text(encoding="utf-8").split())
    assert "reproduces the held-out year, failed: weekly" in text
    assert "the SNAP uplift check was not evaluated" in text


def test_the_docx_is_written_with_python_docx_when_pandoc_is_missing(
    tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("docx")
    _, overrides = tree
    monkeypatch.setattr("rl_inventory.report.docx.shutil.which", lambda _name: None)
    result = rb.build(load_config(None, overrides), docx=True)
    assert result.docx is not None
    assert result.docx.stat().st_size > 1000
    assert cc.check_docx(result.docx) == []


def test_inputs_summaries(tree: tuple[Path, list[str]]) -> None:
    _, overrides = tree
    context, _ = ri.load_inputs(load_config(None, overrides))
    training = context["training"]
    assert training["history"]["episodes"] == 9
    assert training["history"]["shock_episodes"] == 2
    assert sum(training["history"]["cost_share"].values()) == pytest.approx(1.0)
    assert training["tensorboard"]["approx_kl"]["first"] == pytest.approx(0.01)
    assert training["tensorboard"]["entropy_bits"]["first"] > 4.0
    assert training["cloudwatch"]["train:reward"]["n"] == 3
    assert training["best_evaluation"] == 2
    assert context["sweep"]["jobs"] == 6
    assert context["sweep"]["billable_seconds"] == 6 * 220
    assert context["max_entropy_bits"] == pytest.approx(4.459, abs=1e-3)


def test_series_summary_quarter_points_and_empty_series() -> None:
    s = ri.series_summary(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert (s["first"], s["q50"], s["last"], s["min"], s["max"]) == (1.0, 3.0, 5.0, 1.0, 5.0)
    with pytest.raises(ReportError, match="empty"):
        ri.series_summary(pd.Series([], dtype=float))


def test_tensorboard_summary_needs_events_and_tags(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="no TensorBoard events"):
        ri.tensorboard_summary(tmp_path)
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(tmp_path / "tb"))
    writer.add_scalar("train/approx_kl", 0.01, 0)
    writer.close()
    with pytest.raises(ReportError, match="tag train/clip_fraction missing"):
        ri.tensorboard_summary(tmp_path / "tb")


def test_hypotheses_may_be_a_list_or_a_mapping(tmp_path: Path) -> None:
    for name, data in (("metrics.json", {}), ("gate_b.json", {})):
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "hypotheses.json").write_text(
        json.dumps({"hypotheses": [{"id": "H1"}]}), encoding="utf-8"
    )
    assert set(ri.eval_inputs(tmp_path)["hypotheses"]) == {"H1"}


def test_cli_report_build(tree: tuple[Path, list[str]]) -> None:
    root, overrides = tree
    args = ["report", "build"]
    for o in overrides:
        args += ["--set", o]
    assert cli.main(args) == 0
    assert (root / "docs" / "report" / "report.md").is_file()
    assert cli.main([*args, "--set", "report.run_id=missing"]) == 1


def test_report_build_needs_the_report_section() -> None:
    with pytest.raises(ConfigError, match=r"configs/report\.yaml"):
        load_config(None, []).require_report()


def test_configs_report_yaml_names_the_template_and_run() -> None:
    repo = Path(__file__).resolve().parents[2]
    report = load_config(repo / "configs" / "report.yaml", []).require_report()
    assert report.template == Path("docs/report/report.md.j2")
    assert report.out_dir == Path("docs/report")
    assert report.run_id.startswith("rl-inventory-ppo-")
    assert (repo / report.template).is_file()
    assert report.aws_inputs is True
