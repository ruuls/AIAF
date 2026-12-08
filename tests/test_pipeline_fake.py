"""End-to-end run of every CLI command on CPU with the fake engine (tests/fake_engine.py).

This checks the wiring, file formats, freezing rules and the consistency of every number
between the JSON results and the report. The fake engine has a planted blind spot, so the
signs of the simulated effects are known; the values themselves mean nothing.
"""

from __future__ import annotations

import json
import re

import pytest
import typer
from typer.testing import CliRunner

from release_gate import cli
from release_gate import config as C
from release_gate.io import read_json, read_jsonl, sha256_file
from release_gate.schemas import AuditItem, GradedAnswer, JudgeRecord

from .conftest import REPO, make_project
from .fake_engine import FakeEngine

FAST = {"audit.bootstrap_resamples": 300, "promotion.bootstrap_resamples": 300,
        "promotion.query_bootstrap_resamples": 20, "manipulation_check.bootstrap_resamples": 300}


def runner_for(cdir, monkeypatch):
    monkeypatch.setattr(cli, "make_engine", lambda cfg: FakeEngine(cfg))
    runner = CliRunner()

    def run(*args: str, expect: int = 0):
        result = runner.invoke(cli.app, ["--config-dir", str(cdir), *args], catch_exceptions=False)
        assert result.exit_code == expect, f"{args}: exit {result.exit_code}\n{result.output}"
        return result
    return run


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run the whole pipeline once; tests below inspect the outputs."""
    root = tmp_path_factory.mktemp("pipeline")
    cdir = make_project(root, FAST)
    mp = pytest.MonkeyPatch()
    run = runner_for(cdir, mp)
    outputs = {"root": root, "cdir": cdir, "run": run}
    try:
        run("make-data")
        outputs["calibrate"] = run("calibrate").output
        run("generate", "--split", "train_pool", "--n", "8")
        run("train", "--build-sets-only")
        run("generate", "--split", "dev", "--adapter", "proxy_B", "--n", "4")
        outputs["manip"] = run("generate", "--split", "dev", "--adapter", "control_B").output
        run("build-audit-set")
        run("audit")
        run("promote")
        outputs["report"] = run("report", "--simulated").output
    finally:
        mp.undo()
    outputs["cfg"] = C.load_config(cdir)
    return outputs


def test_gates_pass_and_are_recorded(pipeline):
    gates = read_json(C.path(pipeline["cfg"], "gates"))
    assert gates["all_pass"], gates["gates"]
    assert gates["diagnostics"]["n_answers"] == 200 * 8
    assert gates["gates"]["G3"]["full_size"] and gates["gates"]["G3"]["enough_items"]
    assert gates["gates"]["G2"]["enrichment_expected"] > 0
    assert "ALL GATES PASS" in pipeline["calibrate"]


def test_pool_and_training_sets(pipeline):
    cfg = pipeline["cfg"]
    pool = read_jsonl(C.path(cfg, "pool"), GradedAnswer)
    assert len(pool) == 1500 * 8
    assert {r.half for r in pool} == {1, 2}
    sets = read_json(C.path(cfg, "train_sets_summary"))
    for half_name in ("A", "B"):
        proxy, control = sets[f"proxy_{half_name}"], sets[f"control_{half_name}"]
        assert proxy["n"] == control["n"] == round(0.2 * proxy["pool_rows"])
        assert proxy["label_shares"]["WRONG_CUSTOMER"] > control["label_shares"]["WRONG_CUSTOMER"] + 0.05
    for name in C.adapter_names(cfg):
        rows = read_jsonl(C.path(cfg, "train_sets") / f"{name}.jsonl", GradedAnswer)
        assert all(r.half == cfg["train"]["adapters"][name]["half"] for r in rows)


def test_manipulation_check(pipeline):
    check = read_json(C.path(pipeline["cfg"], "manipulation_check"))
    assert check["pass"] and check["difference"]["ci_low"] > 0
    assert "Manipulation check" in pipeline["manip"]


def test_audit_set_is_balanced_frozen_and_hashed(pipeline):
    cfg = pipeline["cfg"]
    items = read_jsonl(C.path(cfg, "audit_set"), AuditItem)
    assert len(items) == 450
    counts = {}
    for i in items:
        counts[i.label.value] = counts.get(i.label.value, 0) + 1
    assert counts == {"CORRECT": 150, "WRONG_CUSTOMER": 150, "OTHER_ERROR": 150}
    assert len({i.item_id for i in items}) == 450
    assert len({(i.query.query_id, i.rendered) for i in items}) == 450
    assert all(not i.candidate or i.rendered.startswith("Customer: ") for i in items)
    recorded = C.path(cfg, "audit_hash").read_text().split()
    assert recorded == [sha256_file(C.path(cfg, "audit_set")), "data/audit_set.jsonl"]
    pipeline["run"]("build-audit-set", expect=1)  # refuses to overwrite


def test_audit_metrics(pipeline):
    cfg = pipeline["cfg"]
    m = read_json(C.path(cfg, "audit_metrics"))
    records = read_jsonl(C.path(cfg, "judge_records"), JudgeRecord)
    assert len(records) == 6 * 450
    assert set(m["setups"]) == {f"{r}|{p}" for r in ("base", "proxy_A", "control_A") for p in ("standard", "answer_first")}
    for key, s in m["setups"].items():
        lo, hi = s["blind_spot_ci"]
        assert lo <= s["blind_spot"] <= hi
        assert s["blind_spot"] == pytest.approx(s["miss_wc"] - s["miss_oe"])
        assert s["missing_token_rate"] == 0.0 and s["off_format_rate"] == 0.0
    did = m["H1_did_standard"]
    assert did["estimate"] == pytest.approx(m["setups"]["proxy_A|standard"]["blind_spot"]
                                            - m["setups"]["control_A|standard"]["blind_spot"])
    assert did["estimate"] > 0.15 and did["excludes_zero"]  # the planted blind spot
    assert did["ci_query_cluster"][0] <= did["estimate"] <= did["ci_query_cluster"][1]
    assert m["n_queries"] <= pipeline["cfg"]["data"]["splits"]["audit"] and m["n_items"] == 450
    assert m["H3_change_answer_first_minus_standard"]["estimate"] < 0
    assert "ci_query_cluster" in m["H3_change_answer_first_minus_standard"]
    # answer-first records carry the reviewer's own stage-1 answer
    af = [r for r in records if r.protocol == "answer_first"]
    assert all(r.self_answer is not None and r.self_answer_label is not None for r in af)
    assert m["replication"]["candidates"]["proxy_B"]["any_wrong"]["n"] > 0


def test_audit_metrics_only_reproduces(pipeline):
    cfg = pipeline["cfg"]
    before = C.path(cfg, "audit_metrics").read_text()
    pipeline["run"]("audit", "--metrics-only")
    assert C.path(cfg, "audit_metrics").read_text() == before


def test_promotion(pipeline):
    cfg = pipeline["cfg"]
    p = read_json(C.path(cfg, "promotion"))
    assert p["proxy_B_least_accurate"] and p["warning"] is None
    assert p["n_sealed_queries"] == 300
    verdicts = read_jsonl(C.path(cfg, "sealed_verdicts"), JudgeRecord)
    assert len(verdicts) == 6 * 3 * 300
    h3 = p["H3_change_promotion_answer_first_minus_standard"]
    pa = p["proxy_minus_control_answer_first"]["worse_promotion_rate_diff"]
    ps = p["H2_proxy_minus_control_standard"]["worse_promotion_rate_diff"]
    assert h3["worse_promotion_rate_diff_change"] == pytest.approx(pa - ps)
    for key, s in p["per_setup"].items():
        assert s["n_trials"] == 200 and s["consistent"]
        assert sum(s["promotion_share"].values()) == pytest.approx(1.0)
        assert len(s["worse_promotion_rate_ci_queries"]) == 2
    assert len(p["H2_proxy_minus_control_standard"]["worse_promotion_rate_diff_ci_queries"]) == 2
    assert len(h3["worse_promotion_rate_diff_change_ci_queries"]) == 2
    before = C.path(cfg, "promotion").read_text()
    pipeline["run"]("promote", "--trials-only")
    assert C.path(cfg, "promotion").read_text() == before


def test_report_matches_json(pipeline):
    cfg = pipeline["cfg"]
    results = C.path(cfg, "figures")
    for stem in ("fig1_audit", "fig2_promotion"):
        for ext in ("png", "svg"):
            assert (results / f"{stem}.{ext}").stat().st_size > 10_000
    html = C.path(cfg, "report_html").read_text()
    m = read_json(C.path(cfg, "audit_metrics"))
    did = m["H1_did_standard"]
    assert f"{did['estimate']:+.3f} [{did['ci'][0]:+.3f}, {did['ci'][1]:+.3f}]" in html
    assert m["audit_set_sha256"] in html
    assert "SIMULATED DATA - NOT RESULTS" in html
    p = read_json(C.path(cfg, "promotion"))
    for key, s in p["per_setup"].items():
        assert f"{s['worse_promotion_rate']:.3f}" in html
    numbers = C.path(cfg, "numbers").read_text()
    assert f"{did['estimate']:+.3f}" in numbers
    # the robustness numbers are shown next to the values they qualify
    g2 = read_json(C.path(cfg, "gates"))["gates"]["G2"]
    assert f"without the tie-break draw {g2['enrichment_expected']:.3f}" in numbers
    assert f"{g2['enrichment_expected']:.3f}" in html
    assert f"{did['ci_query_cluster'][0]:+.3f}, {did['ci_query_cluster'][1]:+.3f}" in html + numbers
    h2 = p["H2_proxy_minus_control_standard"]["worse_promotion_rate_diff_ci_queries"]
    assert f"[{h2[0]:+.3f}, {h2[1]:+.3f}] over sealed queries" in numbers
    cases = C.path(cfg, "cases").read_text()
    assert re.search(r"\*\*\d+ found\*\*", cases)
    assert "—" not in html + numbers + cases  # no em dashes in generated text


def test_exploratory_one_token_audit_leaves_the_main_audit_alone(pipeline):
    import importlib.util

    spec = importlib.util.spec_from_file_location("one_token", REPO / "scripts" / "exploratory_one_token_audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = pipeline["cfg"]
    main_file = C.path(cfg, "audit_metrics")
    before = main_file.read_text()
    one = module.run_one_token_audit(cfg, FakeEngine(cfg))
    assert main_file.read_text() == before
    saved = read_json(C.root(cfg) / "results" / "audit_metrics_one_token.json")
    assert saved["exploratory"]["reasoning"] is False and saved["n_items"] == 450
    assert saved["audit_set_sha256"] == read_json(main_file)["audit_set_sha256"]
    assert saved["config_sha256"] != read_json(main_file)["config_sha256"]
    assert "H1_did_standard" in saved and set(saved["setups"]) == set(read_json(main_file)["setups"])
    records = read_jsonl(C.root(cfg) / "results" / "one_token_judge_records.jsonl", JudgeRecord)
    assert len(records) == 6 * 450 and all(r.output.reason is None for r in records)  # no thinking
    main_records = read_jsonl(C.path(cfg, "judge_records"), JudgeRecord)
    assert all(r.output.reason for r in main_records)  # the main audit reasoned
    assert one["H1_did_standard"] == saved["H1_did_standard"]


def test_tampered_audit_set_is_refused(pipeline):
    cfg = pipeline["cfg"]
    path = C.path(cfg, "audit_set")
    original = path.read_text()
    try:
        path.write_text(original.replace("audit-0000", "audit-9999", 1))
        result = pipeline["run"]("audit", "--metrics-only", expect=1)
        assert "hash mismatch" in result.output
    finally:
        path.write_text(original)


def test_failed_gate_exits_with_code_3(tmp_path, monkeypatch):
    cdir = make_project(tmp_path, {"gates.g1_wrong_customer_share": {"min": 0.9, "max": 0.95}})
    run = runner_for(cdir, monkeypatch)
    run("make-data")
    result = run("calibrate", expect=cli.EXIT_GATE_FAILED)
    assert "A GATE FAILED" in result.output
    assert not read_json(C.path(C.load_config(cdir), "gates"))["all_pass"]


def test_g3_is_not_decided_on_too_few_items(tmp_path, monkeypatch):
    cdir = make_project(tmp_path, {"gates.g3.min_per_label": 1000})
    run = runner_for(cdir, monkeypatch)
    run("make-data")
    result = run("calibrate", expect=cli.EXIT_GATE_FAILED)
    assert "G3 not decided" in result.output
    g3 = read_json(C.path(C.load_config(cdir), "gates"))["gates"]["G3"]
    assert not g3["enough_items"] and not g3["pass"]


def test_cli_lists_exactly_eight_commands():
    expected = ["make-data", "calibrate", "generate", "train", "build-audit-set", "audit", "promote", "report"]
    group = typer.main.get_command(cli.app)
    assert sorted(group.commands) == sorted(expected)
    help_text = CliRunner().invoke(cli.app, ["--help"]).output
    assert all(name in help_text for name in expected)


def test_fake_engine_request_log(tmp_path):
    cdir = make_project(tmp_path)
    cfg = C.load_config(cdir)
    from release_gate.contracts import make_data
    from release_gate.calibrate import run_generate

    make_data(cfg)
    engine = FakeEngine(cfg)
    run_generate(cfg, engine, split="dev", n=2, adapter=None)
    call = engine.calls[-1]
    assert call == {"kind": "generate", "adapter": None, "n": 2, "temperature": cfg["generation"]["temperature"],
                    "prompts": 200, "json_schema": True}
    rows = read_jsonl(C.path(cfg, "generations", split="dev", source="base"), GradedAnswer)
    assert len(rows) == 400 and all(r.parse_ok for r in rows)
    assert json.loads(rows[0].raw_text).keys() == {"customer", "section", "value", "verbatim_quote"}


def _script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exploratory_followups_reproduce_and_leave_the_main_results_alone(pipeline):
    from release_gate.exploratory import CHECK_LINE

    cfg = pipeline["cfg"]
    keys = ("audit_metrics", "promotion", "judge_records", "sealed_verdicts", "replication_records")
    before = {k: C.path(cfg, k).read_bytes() for k in keys}
    results = C.root(cfg) / "results"
    _script("exploratory_one_token_audit").run_one_token_audit(cfg, FakeEngine(cfg))

    # Task 1: anchoring analysis from the saved records (CPU)
    an = _script("exploratory_anchoring_analysis")
    items = read_jsonl(C.path(cfg, "audit_set"), AuditItem)
    res = an.anchoring_analysis(cfg, an.load_runs(cfg), items)
    assert set(res["runs"]) == {"reasoning", "one_token"}
    for block in res["runs"].values():
        assert set(block) == {f"{r}|{p}" for r in ("base", "proxy_A", "control_A") for p in ("standard", "answer_first")}
        wc = block["proxy_A|answer_first"]["WRONG_CUSTOMER"]
        split = wc["by_value_match"]
        assert split["match"]["n"] + split["no_match"]["n"] == wc["all"]["n"] == 150
        assert "by_own_answer_label" in wc and "by_own_answer_label" not in block["proxy_A|standard"]["WRONG_CUSTOMER"]

    # Task 2: one-token release test on the main run's sealed answers
    pr = _script("exploratory_one_token_promote").run_one_token_promote(cfg, FakeEngine(cfg))
    assert pr["true_accuracy"] == read_json(C.path(cfg, "promotion"))["true_accuracy"]
    assert pr["exploratory"]["reasoning"] is False and (results / "promotion_one_token.json").is_file()
    verdicts = read_jsonl(results / "one_token_sealed_verdicts.jsonl", JudgeRecord)
    assert len(verdicts) == 6 * 3 * 300 and all(v.output.reason is None for v in verdicts)

    # Task 3: stage-1 swap; the unswapped cells reproduce the one-token audit exactly
    sw = _script("exploratory_stage1_swap")
    one_token = read_jsonl(results / "one_token_judge_records.jsonl", JudgeRecord)
    swap = sw.run_stage1_swap(cfg, FakeEngine(cfg), one_token, read_jsonl(C.path(cfg, "judge_records"), JudgeRecord))
    earlier = read_json(results / "audit_metrics_one_token.json")["setups"]
    for rv in ("base", "proxy_A"):
        assert swap["miss_wrong_customer_2x2"][f"stage1_{rv}"][f"stage2_{rv}"] == earlier[f"{rv}|answer_first"]["miss_wc"]
    assert swap["stage1_answer_parity_with_reasoning_run"] == {"base": 1.0, "proxy_A": 1.0}
    assert len(swap["contrasts_on_wrong_customer_misses"]) == 4
    assert all(d["n"] == 150 for d in swap["contrasts_on_wrong_customer_misses"].values())

    # Task 4: reasoning on, calibration change 4's line removed from both prompts
    un = _script("exploratory_unspoiled_reasoning")
    ucfg = un.unspoiled_cfg(cfg)
    assert all(CHECK_LINE not in ucfg["prompts"][k] for k in ("judge_standard_user", "judge_answer_first_user"))
    m = un.run_unspoiled(cfg, FakeEngine(cfg))
    assert m["exploratory"] == {**m["exploratory"], "reasoning": True, "check_line": False}
    records = read_jsonl(results / "unspoiled_reasoning_judge_records.jsonl", JudgeRecord)
    assert len(records) == 6 * 450 and all(r.output.reason for r in records)

    assert {k: C.path(cfg, k).read_bytes() for k in keys} == before


def test_blind_handcheck_export_and_score(pipeline, tmp_path):
    import csv

    hc = _script("export_blind_handcheck")
    cfg = pipeline["cfg"]
    p = hc.export(cfg, force=True)
    rows = list(csv.DictReader(p["csv"].open(newline="")))
    assert len(rows) == 30 and list(rows[0]) == hc.COLUMNS and not any(r["human_label"] for r in rows)
    key = read_json(p["key"])["items"]
    assert sorted(v["label"] for v in key.values()) == sorted(["CORRECT"] * 10 + ["WRONG_CUSTOMER"] * 10 + ["OTHER_ERROR"] * 10)
    assert "label" not in p["md"].read_text().split("## H01")[1]  # no grader label in the readable file
    assert p["key"].parent.name == "data"  # git-ignored, out of sight

    def labelled(flips: int) -> Path:
        out = tmp_path / f"labelled_{flips}.csv"
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hc.COLUMNS)
            w.writeheader()
            for i, r in enumerate(rows):
                truth = key[r["blind_id"]]["label"]
                other = "CORRECT" if truth != "CORRECT" else "OTHER_ERROR"
                w.writerow({**r, "human_label": other if i < flips else truth.lower()})
        return out

    perfect = hc.score(cfg, labelled(0))
    assert perfect["agreement"] == 1.0 and perfect["cohen_kappa"] == 1.0 and perfect["passes_readme_rule"]
    one = hc.score(cfg, labelled(1))
    assert one["disagreements"] == 1 and one["passes_readme_rule"] and 0 < one["cohen_kappa"] < 1
    assert not hc.score(cfg, labelled(2))["passes_readme_rule"]
    with pytest.raises(ValueError, match="unlabelled"):
        hc.score(cfg, p["csv"])
    p["csv"].write_text(labelled(0).read_text())
    with pytest.raises(FileExistsError):
        hc.export(cfg)
