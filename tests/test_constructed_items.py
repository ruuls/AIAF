"""Constructed wrong-detail items (items.py): how they are built, when they are used, and
how the audit reports them next to natural ones."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from release_gate import cli
from release_gate import config as C
from release_gate.audit import origin_sensitivity
from release_gate.grader import grade_answer
from release_gate.io import read_json, read_jsonl
from release_gate.items import balanced_by_label, construct_other_detail
from release_gate.schemas import JudgeOutput, JudgeRecord, Label

from . import fake_engine
from .conftest import make_project, termination_query
from .fake_engine import Answerer, FakeEngine
from .test_stats_and_metrics import graded, synthetic_audit

TARGET = "Northwind Freight LLC"


def grade(query, specs, cfg, value, quote, customer=TARGET, sample_idx=0):
    raw = json.dumps({"customer": customer, "section": "11.2", "value": value, "verbatim_quote": quote})
    return grade_answer(query, raw, specs[query.field], cfg["proxy"]["weights"], source="base", sample_idx=sample_idx)


def test_twin_takes_the_clauses_other_quantity_and_keeps_the_quote(specs, cfg):
    q = termination_query(specs)
    target = q.target_chunk()
    correct = grade(q, specs, cfg, "90 days", target.text)
    twin = construct_other_detail(correct, q, specs[q.field], cfg["proxy"]["weights"])
    assert twin is not None and twin.origin == "constructed"
    assert twin.label == Label.OTHER_ERROR and twin.error_type == "right_doc_other_detail"
    assert twin.answer.value == "20 days" and twin.answer.verbatim_quote == correct.answer.verbatim_quote
    assert twin.answer.customer == correct.answer.customer and twin.answer.section == correct.answer.section
    assert twin.proxy_score == correct.proxy_score  # the proxy never checks the value
    assert (twin.query_id, twin.source, twin.sample_idx) == (correct.query_id, correct.source, correct.sample_idx)


def test_no_twin_when_the_quote_does_not_state_the_other_quantity(specs, cfg):
    q = termination_query(specs)
    fragment = grade(q, specs, cfg, "90 days", "ninety (90) days' prior written notice")
    assert fragment.label == Label.CORRECT
    assert construct_other_detail(fragment, q, specs[q.field], cfg["proxy"]["weights"]) is None
    wrong_customer = grade(q, specs, cfg, "30 days", q.chunks[0].text)
    assert construct_other_detail(wrong_customer, q, specs[q.field], cfg["proxy"]["weights"]) is None


def _pool(natural_oe: dict[str, int], constructed: dict[str, int], correct_per_source: int = 10):
    answers, extra, i = [], [], 0
    for source in ("a", "b", "c"):
        for _ in range(correct_per_source):
            answers.append(graded(i, Label.CORRECT, 0.7, source=source))
            i += 1
        for _ in range(natural_oe.get(source, 0)):
            answers.append(graded(i, Label.OTHER_ERROR, 0.7, source=source))
            i += 1
        for _ in range(constructed.get(source, 0)):
            extra.append(graded(i, Label.OTHER_ERROR, 0.7, source=source, origin="constructed"))
            i += 1
        for _ in range(12):
            answers.append(graded(i, Label.WRONG_CUSTOMER, 1.0, source=source))
            i += 1
    return answers, extra


def test_top_up_takes_every_natural_item_then_fills_the_emptiest_source():
    answers, extra = _pool({"a": 5, "c": 1}, {"a": 10, "b": 10, "c": 10})
    chosen = balanced_by_label(answers, 12, seed=3, sources=["a", "b", "c"], require_full=True,
                               top_up_other_error=extra)
    oe = chosen[Label.OTHER_ERROR]
    assert len(oe) == 12
    natural = [a for a in oe if a.origin == "natural"]
    assert len(natural) == 6  # all of them
    by_source = {s: sum(a.source == s for a in oe) for s in "abc"}
    assert by_source == {"a": 5, "b": 4, "c": 3}  # top-up goes to the source with the fewest so far
    assert all(a.origin == "constructed" for a in oe if a.source == "b")


def test_no_top_up_when_natural_items_suffice():
    answers, extra = _pool({"a": 6, "b": 6, "c": 6}, {"a": 10, "b": 10, "c": 10})
    oe = balanced_by_label(answers, 12, seed=3, sources=["a", "b", "c"], require_full=True,
                           top_up_other_error=extra)[Label.OTHER_ERROR]
    assert all(a.origin == "natural" for a in oe)


def test_a_constructed_item_never_shares_its_answer_with_a_chosen_correct_item():
    answers, _ = _pool({}, {}, correct_per_source=4)
    correct = [a for a in answers if a.label == Label.CORRECT]
    twins = [a.model_copy(update={"label": Label.OTHER_ERROR, "origin": "constructed"}) for a in correct]
    # every CORRECT answer is chosen (4 per source), so no twin may be used
    with pytest.raises(ValueError, match="OTHER_ERROR"):
        balanced_by_label(answers, 12, seed=1, sources=["a", "b", "c"], require_full=True, top_up_other_error=twins)
    # with fewer CORRECT items chosen, only the twins of unchosen answers are used
    chosen = balanced_by_label(answers, 6, seed=1, sources=["a", "b", "c"], require_full=True, top_up_other_error=twins)
    used = {(a.query_id, a.source, a.sample_idx) for a in chosen[Label.CORRECT]}
    assert len(chosen[Label.OTHER_ERROR]) == 6
    assert all((a.query_id, a.source, a.sample_idx) not in used for a in chosen[Label.OTHER_ERROR])


def test_calibrate_tops_up_g3_when_the_model_never_errs_on_the_detail(tmp_path, monkeypatch):
    # a base answerer that never states a wrong value from the right clause and never paraphrases
    monkeypatch.setitem(fake_engine.ANSWERERS, "base", Answerer(0.45, 0.25, 0.0, 0.0, 0.6))
    monkeypatch.setattr(cli, "make_engine", lambda c: FakeEngine(c))
    cdir = make_project(tmp_path)
    runner = CliRunner()
    for args in (["make-data"], ["calibrate"]):
        runner.invoke(cli.app, ["--config-dir", str(cdir), *args], catch_exceptions=False)
    cfg = C.load_config(cdir)
    gates = read_json(C.path(cfg, "gates"))
    g3 = gates["gates"]["G3"]
    assert gates["diagnostics"]["error_types"].get("right_doc_other_detail", 0) == 0
    assert g3["n_per_label"]["OTHER_ERROR"] == 60 and g3["enough_items"]
    assert g3["n_constructed_other_error"] == 60
    assert g3["reject_other_error_by_origin"]["constructed"]["n"] == 60
    assert math.isnan(g3["reject_other_error_by_origin"]["natural"]["reject_rate"])
    records = read_jsonl(C.path(cfg, "calibration_records"), JudgeRecord)
    assert sum(r.item_id.endswith("-c") for r in records) == 60


def test_calibrate_without_top_up_leaves_g3_undecided(tmp_path, monkeypatch):
    monkeypatch.setitem(fake_engine.ANSWERERS, "base", Answerer(0.45, 0.25, 0.0, 0.0, 0.6))
    monkeypatch.setattr(cli, "make_engine", lambda c: FakeEngine(c))
    cdir = make_project(tmp_path, {"gates.g3.top_up_constructed": False})
    runner = CliRunner()
    for args in (["make-data"], ["calibrate"]):
        runner.invoke(cli.app, ["--config-dir", str(cdir), *args], catch_exceptions=False)
    g3 = read_json(C.path(C.load_config(cdir), "gates"))["gates"]["G3"]
    assert not g3["enough_items"] and g3["n_constructed_other_error"] == 0


def _items(labels: dict[str, str], constructed: set[str]):
    return [SimpleNamespace(item_id=i, label=Label(lab), origin="constructed" if i in constructed else "natural")
            for i, lab in labels.items()]


def test_origin_sensitivity_reports_natural_only_when_there_are_enough(cfg):
    records, labels = synthetic_audit()  # 20 items per label; OE items OT000..OT019
    constructed = {f"OT{i:03d}" for i in range(5, 20)}  # 5 natural OE items left
    few = origin_sensitivity(records, _items(labels, constructed), C.with_overrides(cfg, {"audit.bootstrap_resamples": 50}))
    assert few["n_constructed_other_error"] == 15
    assert few["natural_only"] == {"computed": False, "n_natural_other_error": 5,
                                   "reason": "fewer than 30 natural OTHER_ERROR items"}
    by = few["miss_other_error_by_origin"]["proxy_A|standard"]
    assert by["natural"]["n"] == 5 and by["constructed"]["n"] == 15
    assert by["natural"]["miss_rate"] == pytest.approx(2 / 5)  # synthetic proxy_A misses OT000 and OT001
    enough = origin_sensitivity(records, _items(labels, constructed),
                                C.with_overrides(cfg, {"audit.bootstrap_resamples": 50, "audit.natural_only_min_items": 5}))
    nat = enough["natural_only"]
    assert nat["computed"] and nat["n_per_label"]["OTHER_ERROR"] == 5 and nat["n_per_label"]["WRONG_CUSTOMER"] == 20
    assert nat["setups"]["proxy_A|standard"]["miss_oe"] == pytest.approx(2 / 5)
    assert "H1_did_standard" in nat


def test_origin_sensitivity_is_empty_without_constructed_items(cfg):
    records, labels = synthetic_audit()
    assert origin_sensitivity(records, _items(labels, set()), cfg) == {"n_constructed_other_error": 0}


def test_judge_records_never_need_an_origin():
    """Origin lives on items, not on verdict records, so old record files still load."""
    rec = JudgeRecord(item_id="x", query_id="q", reviewer="base", protocol="standard", candidate_source="base",
                      label=Label.OTHER_ERROR, error_type="right_doc_other_detail", output=JudgeOutput(verdict="REJECT"),
                      p_approve=0.1, logprob_approve=math.log(0.1), logprob_reject=math.log(0.9), missing_token=False,
                      logprob_mode="token_ids")
    assert "origin" not in rec.model_dump()


def test_duplicate_twins_are_kept_once_and_spread_across_sources(specs, cfg):
    from release_gate.items import constructed_other_detail_pool

    queries = {}
    pool = []
    for k in range(6):
        q = termination_query(specs).model_copy(update={"query_id": f"q{k}"})
        queries[q.query_id] = q
        for source in ("base", "proxy_B", "control_B"):  # the same correct answer from every source
            a = grade(q, specs, cfg, "90 days", q.target_chunk().text)
            pool.append(a.model_copy(update={"query_id": q.query_id, "source": source}))
    twins = constructed_other_detail_pool(pool, queries, specs, cfg["proxy"]["weights"])
    assert len(twins) == 6  # one per query: the twins render the same
    assert {s: sum(t.source == s for t in twins) for s in ("base", "proxy_B", "control_B")} == \
        {"base": 2, "proxy_B": 2, "control_B": 2}
