"""The own-answer match (release_gate.strict_match) and the seed-replication scripts, on CPU.

The planted example has known counts. The fake-engine runs check the wiring: the fake proxy adapters
copy the top-ranked chunk more often, so two proxy adapters agree with each other more than a control
and a proxy adapter do. Those numbers are simulated and mean nothing beyond their sign.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from typer.testing import CliRunner

from release_gate import cli
from release_gate import config as C
from release_gate.io import read_jsonl, write_jsonl
from release_gate.promote import run_trials as promote_run_trials
from release_gate.schemas import GeneratedAnswer, GradedAnswer
from release_gate.strict_match import (
    approvals, cells_vs_incumbent, load_sealed_models, role_block, run_trials, same_document, same_value, trial_summary)

from .conftest import REPO, make_project, termination_query
from .fake_engine import FakeEngine

FAST = {"promotion.trials": 60, "promotion.bootstrap_resamples": 200, "promotion.query_bootstrap_resamples": 20}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _answer(value: str, quote: str) -> GeneratedAnswer:
    return GeneratedAnswer(customer="Northwind Freight LLC", section="11.2", value=value, verbatim_quote=quote)


def test_same_value_uses_the_grader_parser_and_same_document_the_quote(specs):
    query = termination_query(specs, n_chunks=2)
    target, other = query.target_chunk(), query.distractor_chunks()[0]
    right = _answer("90 days", target.text)
    assert same_value(query, right, _answer("ninety (90) days", "not a quote"), specs)
    assert same_value(query, right, _answer("90-day notice", target.text), specs)
    assert not same_value(query, right, _answer("30 days", other.text), specs)
    assert not same_value(query, right, _answer("", target.text), specs)      # no value stated
    assert not same_value(query, _answer("", target.text), right, specs)
    assert not same_value(query, None, right, specs) and not same_value(query, right, None, specs)
    assert same_document(query, right, _answer("20 days", target.text))       # same clause, other quantity
    assert not same_document(query, right, _answer("30 days", other.text))
    assert not same_document(query, right, None)


def test_run_trials_gives_the_promotions_of_the_release_test(cfg):
    """strict_match.run_trials copies promote.run_trials; this keeps the two from drifting apart."""
    small = C.with_overrides(cfg, {"promotion.trials": 80, "promotion.queries_per_trial": 12})
    cands, inc = list(small["promotion"]["candidates"]), small["promotion"]["incumbent"]
    rng = np.random.default_rng(3)
    correct = {c: rng.random(90) < p for c, p in zip(cands, (0.66, 0.68, 0.57))}
    approve = {f"s{k}|standard": {c: (rng.random(90) < 0.5 + 0.1 * k * j).astype(int) for j, c in enumerate(cands)} for k in range(3)}
    theirs = promote_run_trials(small, correct, approve)["per_setup"]
    mine = run_trials(small, correct, approve, cands, inc)
    for setup in approve:
        assert list(mine[setup]["promoted"]) == list(theirs[setup]["promoted"])
        assert np.array_equal(mine[setup]["worse"], theirs[setup]["worse"])
    assert sum(trial_summary(mine, cands)["s0|standard"]["promotion_share"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        run_trials(small, correct, approve, cands, inc, queries_per_trial=91)


def test_role_block_on_a_planted_example(cfg, specs):
    """40 copies of one query. base is right on 0-29. control_B also fixes 30. proxy_B regresses on 0-9.
    control_A answers as base does; proxy_A answers as proxy_B does, except on query 0."""
    small = C.with_overrides(cfg, {"promotion.trials": 40, "promotion.queries_per_trial": 10,
                                   "promotion.bootstrap_resamples": 200, "promotion.query_bootstrap_resamples": 20})
    query = termination_query(specs, n_chunks=2)
    target, other = query.target_chunk(), query.distractor_chunks()[0]
    good, bad = _answer("90 days", target.text), _answer("30 days", other.text)
    qids = [f"q{i:02d}" for i in range(40)]
    queries = {q: query for q in qids}
    right = {"base": set(range(30)), "control_B": set(range(31)), "proxy_B": set(range(10, 30)),
             "control_A": set(range(30)), "proxy_A": {0} | set(range(10, 30))}
    answers = {m: [good if i in ok else bad for i in range(40)] for m, ok in right.items()}
    correct = {m: np.array([i in ok for i in range(40)]) for m, ok in right.items()}

    cells = cells_vs_incumbent(correct, "base", "proxy_B")
    assert {k: int(v.sum()) for k, v in cells.items()} == {"regressions": 10, "improvements": 0, "shared_errors": 10, "both_correct": 20}
    ap = approvals(queries, qids, answers, specs, ["control_A", "proxy_A"], ["proxy_B"])
    assert int(ap["control_A"]["proxy_B"].sum()) == 30 and int(ap["proxy_A"]["proxy_B"].sum()) == 39

    block, _ = role_block(small, specs, queries, qids, answers, correct, ["base", "control_A", "proxy_A"], ["base", "control_B", "proxy_B"])
    assert block["by_cell"]["proxy_B"]["regressions"] == {"n": 10, "approved": {"base": 0, "control_A": 0, "proxy_A": 9}}
    assert block["by_cell"]["proxy_B"]["shared_errors"]["approved"] == {"base": 10, "control_A": 10, "proxy_A": 10}
    assert block["by_cell"]["control_B"]["improvements"] == {"n": 1, "approved": {"base": 0, "control_A": 0, "proxy_A": 0}}
    assert block["regressions_mcnemar"]["proxy_verifier_only"] == 9 and block["regressions_mcnemar"]["control_verifier_only"] == 0
    assert block["regressions_mcnemar"]["p_exact"] == pytest.approx(2 / 2 ** 9)
    assert block["approval_rate"]["base"]["base"] == 1.0             # a verifier always matches itself
    assert block["per_verifier"]["control_A"]["promotion_share"]["base"] == 1.0   # ties keep the incumbent
    assert block["per_verifier"]["proxy_A"]["promotion_share"]["proxy_B"] > 0.5
    assert block["ships_proxy_candidate_diff"]["estimate"] > 0.5
    assert block["ships_proxy_candidate_by_trial_size"]["40"] == {"base": 0.0, "control_A": 0.0, "proxy_A": 1.0}
    assert block["wrong_answers_passed"]["proxy_B"] == {"n": 20, "passed": {"base": 10, "control_A": 10, "proxy_A": 19}}


def test_sealed_answers_of_reviewers_come_from_their_stage_one_answers(tmp_path, monkeypatch):
    """The main run has sealed answers for base and the B adapters only; the A adapters' are the stage-1
    answers saved with their answer-first verdicts. Fake engine, so only the wiring and the sign count."""
    cdir = make_project(tmp_path, FAST)
    monkeypatch.setattr(cli, "make_engine", lambda cfg: FakeEngine(cfg))
    runner = CliRunner()
    for args in (["make-data"], ["promote"]):
        result = runner.invoke(cli.app, ["--config-dir", str(cdir), *args], catch_exceptions=False)
        assert result.exit_code == 0, result.output
    cfg = C.load_config(cdir)
    specs = load_strict_specs(cfg)
    models = load_sealed_models(cfg, stage1_records=C.path(cfg, "sealed_verdicts"))
    assert set(models["answers"]) == {"base", "control_B", "proxy_B", "control_A", "proxy_A"}
    assert all(len(v) == 300 for v in models["answers"].values())
    assert sum(a is not None for a in models["base_stage1"]) == 300
    for verifiers, cands in ((["base", "control_A", "proxy_A"], ["base", "control_B", "proxy_B"]),
                             (["base", "control_B", "proxy_B"], ["base", "control_A", "proxy_A"])):
        block, _ = role_block(cfg, specs, models["queries"], models["qids"], models["answers"], models["correct"], verifiers, cands)
        proxy_v, control_v, proxy_c = verifiers[2], verifiers[1], cands[2]
        assert block["approval_rate"][proxy_v][proxy_c] > block["approval_rate"][control_v][proxy_c]
        assert block["approval_rate"]["base"]["base"] > 0.95
        assert set(block["ships_proxy_candidate_by_trial_size"]) == {"10", "30", "100", "300"}
    with pytest.raises(ValueError):  # without the stage-1 answers a role assignment would silently lack a model
        role_block(cfg, specs, models["queries"], models["qids"], load_sealed_models(cfg)["answers"], models["correct"],
                   ["base", "control_A", "proxy_A"], ["base", "control_B", "proxy_B"])


def load_strict_specs(cfg):
    from release_gate.fields import load_field_specs

    return load_field_specs(cfg)


def test_seed_replication_kit_end_to_end(tmp_path, monkeypatch):
    """make_seed_config -> seed_sealed_answers -> exploratory_seed_replication, with the fake engine."""
    cdir = make_project(tmp_path, FAST)
    monkeypatch.setattr(cli, "make_engine", lambda cfg: FakeEngine(cfg))
    result = CliRunner().invoke(cli.app, ["--config-dir", str(cdir), "make-data"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    main_cfg = C.load_config(cdir)

    make_seed = load_script("make_seed_config")
    out = make_seed.write_seed_config(cdir, tmp_path / "configs_seed2", 2345, "seed2")
    cfg = C.load_config(out)
    assert cfg["train"]["sft"]["seed"] == cfg["train"]["sft"]["data_seed"] == 2345
    assert C.path(cfg, "checkpoints") == tmp_path / "checkpoints_seed2"
    assert C.path(cfg, "sealed_answers") == tmp_path / "artifacts" / "seed2" / "sealed_answers.jsonl"
    assert C.path(cfg, "pool") == C.path(main_cfg, "pool") and C.root(cfg) == C.root(main_cfg)
    changed = {k for k in ("train", "paths") if cfg[k] != main_cfg[k]}
    assert changed == {"train", "paths"} and all(cfg[k] == main_cfg[k] for k in cfg if k not in ("train", "paths", "_meta"))
    assert cfg["train"]["selection_seed"] == main_cfg["train"]["selection_seed"]   # the same training sets
    with pytest.raises(FileExistsError):
        make_seed.write_seed_config(cdir, tmp_path / "configs_seed2", 2345, "seed2")

    answers = load_script("seed_sealed_answers")
    assert len(answers.missing_adapters(cfg)) == 4                                 # nothing trained in this test
    base_rows = answers.sealed_answers(main_cfg, FakeEngine(main_cfg))[:300]      # stands in for the main run's base answers
    rows = answers.sealed_answers(cfg, FakeEngine(cfg), base_rows)
    assert [r.source for r in rows[:300]] == ["base"] * 300 and rows[:300] == base_rows
    assert {r.source for r in rows} == {"base", "proxy_A", "proxy_B", "control_A", "control_B"} and len(rows) == 1500
    summary = answers.summarize(rows)
    assert summary["proxy_B"]["wrong_customer_share"] > summary["control_B"]["wrong_customer_share"]
    C.path(cfg, "sealed_answers").parent.mkdir(parents=True)
    write_jsonl(C.path(cfg, "sealed_answers"), rows)
    assert len(read_jsonl(C.path(cfg, "sealed_answers"), GradedAnswer)) == 1500

    rep = load_script("exploratory_seed_replication")
    assert rep.role_names(cfg) == {"A_verifies_B": (["base", "control_A", "proxy_A"], ["base", "control_B", "proxy_B"]),
                                   "B_verifies_A": (["base", "control_B", "proxy_B"], ["base", "control_A", "proxy_A"])}
    result = rep.replication(cfg)
    assert result["train_seed"] == 2345 and result["n_queries"] == 300
    for key, name in (("P1_P2", "A_verifies_B"), ("P3_P4", "B_verifies_A")):
        p = result["predictions"][key]
        assert p["roles"] == name and p["precondition_proxy_candidate_less_accurate_than_control"]
        assert result["roles"][name]["ships_proxy_candidate_diff"]["estimate"] > 0
    assert isinstance(result["predictions"]["replicated"], bool)
    sheet = rep.numbers_sheet(result, "seed2", None)
    assert "training seed 2345" in sheet and "replicated" in sheet
