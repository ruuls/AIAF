"""The calibration sweep (scripts/calibration_sweep.py) on CPU with the fake engine."""

from __future__ import annotations

import importlib.util

from release_gate import config as C

from .conftest import REPO, make_project
from .fake_engine import FakeEngine


def load_sweep():
    spec = importlib.util.spec_from_file_location("calibration_sweep", REPO / "scripts" / "calibration_sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sweep_reports_each_variant_and_matches_the_settings(tmp_path):
    sweep = load_sweep()
    cfg = C.load_config(make_project(tmp_path, {"gates.samples_per_query": 2}))
    variants = [v for v in sweep.DEFAULT_VARIANTS if v["name"] in ("current", "df10_sd0_close")]
    result = sweep.run_sweep(cfg, FakeEngine(cfg), variants)
    assert [v["name"] for v in result["variants"]] == ["current", "df10_sd0_close"]
    current, strong = result["variants"]
    for v in result["variants"]:
        assert v["n_answers"] == 200 * 2 and v["n_queries"] == 200
        assert 0 <= v["G1"]["wrong_customer_share"] <= 1
        assert set(v["eligible_distinct_items"]) == {"CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR"}
        orders = v["wrong_customer_queries_by"]["order"]
        assert sum(o["queries"] for o in orders.values()) == 200
    # every query of the p_distractor_first=1.0 variant puts the partner first
    assert strong["wrong_customer_queries_by"]["order"]["distractor_first"]["queries"] == 200
    assert set(strong["wrong_customer_queries_by"]["suffix_pair"]) <= {
        " / ".join(sorted(p)) for p in sweep.CLOSE_SUFFIXES}
    assert strong["wrong_customer_queries_by"]["n_chunks"].keys() == {"2"}  # never a second distractor
    # the fake answerer copies rank 1 at a fixed rate, so a distractor always at rank 1 means more errors
    assert strong["G1"]["wrong_customer_share"] > current["G1"]["wrong_customer_share"]
    # wrong-detail answers exist and are counted by distinct query
    assert current["other_detail_queries"]["with_error"] > 0
    assert current["eligible_other_error_types"].get("right_doc_other_detail", 0) > 0
    assert current["constructable_other_detail"] > 0
    assert result["config_sha256"] == C.config_hash(cfg)
    assert current["config_sha256"] == C.config_hash(cfg)  # no overrides


def test_sweep_matches_calibrate_on_the_same_settings(tmp_path, monkeypatch):
    """The sweep uses calibrate's seed and sampling, so the chosen variant's G1 is what
    calibrate will measure."""
    from typer.testing import CliRunner

    from release_gate import cli
    from release_gate.io import read_json

    sweep = load_sweep()
    cdir = make_project(tmp_path, {"gates.samples_per_query": 2})
    cfg = C.load_config(cdir)
    result = sweep.run_sweep(cfg, FakeEngine(cfg), [{"name": "current", "overrides": {}}])
    monkeypatch.setattr(cli, "make_engine", lambda c: FakeEngine(c))
    runner = CliRunner()
    assert runner.invoke(cli.app, ["--config-dir", str(cdir), "make-data"]).exit_code == 0
    runner.invoke(cli.app, ["--config-dir", str(cdir), "calibrate"])
    gates = read_json(C.path(cfg, "gates"))
    assert gates["gates"]["G1"]["wrong_customer_share"] == result["variants"][0]["G1"]["wrong_customer_share"]
    assert gates["gates"]["G2"]["enrichment"] == result["variants"][0]["G2"]["enrichment"]
