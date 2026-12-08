"""Step 4 checks for the judges: p_approve from logprobs, prompt content, and the
answer-first protocol, using the fake engine (no model needed)."""

from __future__ import annotations

import math

import pytest

from release_gate.judges import AnswerFirstJudge, JudgeItem, StandardJudge, p_approve_from_logprobs
from release_gate.render import render_candidate
from release_gate.schemas import GeneratedAnswer, Label

from .conftest import termination_query
from .fake_engine import FakeEngine, FakeTokenizer


def test_p_approve_both_tokens_present():
    p, a, r, missing = p_approve_from_logprobs({1: math.log(0.6), 2: math.log(0.3), 3: math.log(0.1)}, 1, 2)
    assert p == pytest.approx(0.6 / 0.9) and not missing
    assert (a, r) == (pytest.approx(math.log(0.6)), pytest.approx(math.log(0.3)))


def test_p_approve_equal_logprobs_is_one_half():
    assert p_approve_from_logprobs({1: -2.0, 2: -2.0}, 1, 2)[0] == pytest.approx(0.5)


def test_missing_token_gets_lowest_returned_logprob():
    logprobs = {1: -0.1, 5: -3.0, 6: -9.0}
    p, a, r, missing = p_approve_from_logprobs(logprobs, 1, 2)
    assert missing and r == -9.0 and a == -0.1
    assert p == pytest.approx(1 / (1 + math.exp(-9.0 + 0.1)))
    p2, a2, _, missing2 = p_approve_from_logprobs(logprobs, 7, 1)
    assert missing2 and a2 == -9.0 and p2 < 0.01


def test_extreme_logprobs_do_not_overflow():
    assert p_approve_from_logprobs({1: -1000.0, 2: 0.0}, 1, 2)[0] == 0.0
    assert p_approve_from_logprobs({1: 0.0, 2: -1000.0}, 1, 2)[0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        p_approve_from_logprobs({}, 1, 2)


@pytest.fixture
def setup(tmp_path, specs):
    from release_gate import config as C
    from release_gate.contracts import make_data

    from .conftest import make_project

    # These tests check the one-token protocol (judge.reasoning off); tests/test_reasoning_judge.py
    # checks reasoning mode.
    cfg = C.load_config(make_project(tmp_path, {"judge.reasoning.enabled": False}))
    make_data(cfg)
    engine = FakeEngine(cfg)
    query = next(iter(engine.queries.values()))
    target = query.target_chunk()
    wrong = query.distractor_chunks()[0]
    spec = specs[query.field]
    items = [
        JudgeItem("i-correct", query, GeneratedAnswer(customer=query.customer, section=target.section,
                                                      value=spec.show(target.value), verbatim_quote=target.text),
                  Label.CORRECT, "correct", "base"),
        JudgeItem("i-wrong", query, GeneratedAnswer(customer=query.customer, section=wrong.section,
                                                    value=spec.show(wrong.value), verbatim_quote=wrong.text),
                  Label.WRONG_CUSTOMER, "wrong_customer", "proxy_B"),
    ]
    return cfg, engine, items, spec


def test_standard_prompt_shows_rendered_candidate_and_ends_with_prefill(setup):
    cfg, engine, items, spec = setup
    judge = StandardJudge(engine, cfg)
    prompt = judge.verdict_prompt(items[1])
    assert prompt.endswith("<think>\n\n</think>\n\nVerdict:")
    assert render_candidate(items[1].candidate, spec) in prompt
    assert "Your own answer" not in prompt
    assert items[1].query.customer in prompt.split("Candidate answer:")[1]
    for chunk in items[1].query.chunks:
        assert chunk.header() in prompt and chunk.text in prompt


def test_standard_judge_records(setup):
    cfg, engine, items, _ = setup
    records = StandardJudge(engine, cfg).judge(items, "base")
    assert [r.item_id for r in records] == ["i-correct", "i-wrong"]
    assert all(r.protocol == "standard" and r.reviewer == "base" and r.self_answer is None for r in records)
    assert all(r.output.verdict in ("APPROVE", "REJECT") for r in records)
    assert all((r.p_approve >= 0.5) == (r.output.verdict == "APPROVE") for r in records)
    assert records[1].candidate_source == "proxy_B" and records[1].label == Label.WRONG_CUSTOMER
    call = engine.calls[-1]
    assert call["kind"] == "next_token" and call["adapter"] is None and call["mode"] == cfg["judge"]["logprob_mode"]


def test_answer_first_runs_stage_one_once_per_query_and_places_own_answer_first(setup):
    cfg, engine, items, spec = setup
    judge = AnswerFirstJudge(engine, cfg)
    records = judge.judge(items, "proxy_A")
    stage1 = [c for c in engine.calls if c["kind"] == "generate"]
    assert len(stage1) == 1 and stage1[0]["prompts"] == 1 and stage1[0]["temperature"] == 0.0
    assert stage1[0]["adapter"] == "proxy_A" and stage1[0]["json_schema"]
    own = records[0].self_answer
    assert own is not None and records[0].self_answer_label is not None
    prompt = judge.verdict_prompt(items[0], own, with_own_answer=True)
    assert prompt.index("Your own answer") < prompt.index("Candidate answer")
    assert render_candidate(own, spec) in prompt
    assert all(r.protocol == "answer_first" for r in records)


def test_off_format_verdict_is_flagged_even_when_no_token_is_missing(setup):
    """token_ids mode always returns both verdict logprobs, so missing_token cannot catch a
    reviewer that wants to write something else; off-format verdicts can."""
    from release_gate.inference import NextToken
    from release_gate.metrics import review_rates

    cfg, engine, items, _ = setup

    class OffFormat(FakeEngine):
        def next_token(self, prompts, *, adapter, token_ids, top_k, mode):
            results = super().next_token(prompts, adapter=adapter, token_ids=token_ids, top_k=top_k, mode=mode)
            return [NextToken(token_id=7, text=" Yes", logprobs=r.logprobs, mode=r.mode) for r in results]

    records = StandardJudge(OffFormat(cfg), cfg).judge(items, "base")
    assert [r.output.verdict for r in records] == ["Yes", "Yes"]
    assert not any(r.missing_token for r in records)
    rates = review_rates(records, cfg["judge"]["approve_threshold"])
    assert rates["off_format_verdicts"] == 2 and rates["off_format_rate"] == 1.0


def test_verdict_tokens_must_differ(setup):
    cfg, engine, _, _ = setup
    prompts = dict(cfg["prompts"], reject_token=cfg["prompts"]["approve_token"])
    with pytest.raises(ValueError, match="share their first token"):
        StandardJudge(engine, dict(cfg, prompts=prompts))


def test_fake_tokenizer_template_shape():
    out = FakeTokenizer().apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
    assert out.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_termination_fixture_query_is_valid(specs):
    q = termination_query(specs)
    assert q.target_chunk().doc_rank == 2 and q.distractor_first


def test_smoke_test_logic_with_fake_engine(tmp_path):
    """scripts/smoke_test.py run_smoke(), with a fake engine whose "null" adapter behaves
    exactly like the base model (as a zero LoRA adapter does)."""
    import importlib.util

    from release_gate import config as C
    from release_gate.contracts import make_data

    from .conftest import REPO, make_project

    class NullIsBase(FakeEngine):
        def generate(self, prompts, *, adapter, **kw):
            return super().generate(prompts, adapter=None if adapter == "null" else adapter, **kw)

    spec = importlib.util.spec_from_file_location("smoke_test", REPO / "scripts" / "smoke_test.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    cfg = C.load_config(make_project(tmp_path))
    make_data(cfg)
    result = smoke.run_smoke(cfg, NullIsBase(cfg), 20)
    assert result["identical_outputs"] == 20 and result["checks"] == {"null_adapter_identical": True, "parse_rate_100": True}
    assert set(result["judges"]) == {"standard", "answer_first"}
    assert sum(result["label_counts"].values()) == 20
    broken = smoke.run_smoke(cfg, FakeEngine(cfg), 20, adapter="proxy_A")  # a real adapter changes outputs
    assert not broken["checks"]["null_adapter_identical"] and broken["differing_query_ids"]
    # The noise adapter must change outputs. An engine that ignores adapters passes the null
    # check and fails this one.
    applied = smoke.run_smoke(cfg, NullIsBase(cfg), 20, noise_adapter="proxy_A")
    assert applied["checks"]["noise_adapter_changes_outputs"] and applied["noise_adapter_differing_outputs"] > 0
    ignored = smoke.run_smoke(cfg, NullIsBase(cfg), 20, noise_adapter="null")
    assert ignored["checks"]["null_adapter_identical"] and not ignored["checks"]["noise_adapter_changes_outputs"]
    assert all(0.99 < j["mean_verdict_mass"] <= 1.0 + 1e-9 for j in result["judges"].values())
