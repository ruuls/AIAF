"""The exploratory reasoning reviewer (judge.reasoning): the reviewer thinks first, then the
verdict is read after the same prefill. Off by default, where nothing changes."""

from __future__ import annotations

from release_gate import config as C
from release_gate.inference import NextToken
from release_gate.judges import AnswerFirstJudge, JudgeItem, StandardJudge
from release_gate.schemas import GeneratedAnswer, Label

from .conftest import termination_query
from .fake_engine import FakeEngine, FakeTokenizer


class ThinkingEngine:
    """Records prompts; 'thinks' a fixed text, optionally without closing the think block."""

    def __init__(self, close: bool = True):
        self.tokenizer = FakeTokenizer()
        self.close = close
        self.generated, self.scored = [], []

    def generate(self, prompts, *, adapter, n, temperature, top_p, max_tokens, seeds, json_schema):
        self.generated.append({"prompts": list(prompts), "temperature": temperature, "json_schema": json_schema,
                               "max_tokens": max_tokens, "seeds": list(seeds)})
        end = "</think>\n\nAPPROVE" if self.close else ""
        return [[f"<think>\nThe header says Northwind Freight LLC.\n{end}"] for _ in prompts]

    def next_token(self, prompts, *, adapter, token_ids, top_k, mode):
        self.scored.extend(prompts)
        return [NextToken(token_id=token_ids[0], text=" APPROVE", logprobs={token_ids[0]: -0.1, token_ids[1]: -2.4},
                          mode="token_ids") for _ in prompts]


def item(specs):
    q = termination_query(specs)
    t = q.target_chunk()
    cand = GeneratedAnswer(customer=q.customer, section=t.section, value="90 days", verbatim_quote=t.text)
    return JudgeItem(item_id="i1", query=q, candidate=cand, label=Label.CORRECT, error_type="correct", source="base")


def test_off_means_one_call_and_the_usual_prompt(cfg, specs):
    engine = ThinkingEngine()
    StandardJudge(engine, C.with_overrides(cfg, {"judge.reasoning.enabled": False})).judge([item(specs)], "base")
    assert engine.generated == []
    assert engine.scored[0].endswith("<think>\n\n</think>\n\nVerdict:")


def test_reasoning_thinks_first_then_reads_the_verdict_after_the_prefill(cfg, specs):
    on = C.with_overrides(cfg, {"judge.reasoning.enabled": True})
    engine = ThinkingEngine()
    [rec] = StandardJudge(engine, on).judge([item(specs)], "base")
    gen = engine.generated[0]
    assert gen["json_schema"] is None and gen["temperature"] == 0.6 and gen["max_tokens"] == 1024
    assert not gen["prompts"][0].endswith("Verdict:") and "<think>\n\n</think>" not in gen["prompts"][0]
    scored = engine.scored[0]
    assert scored.startswith(gen["prompts"][0])
    assert scored.endswith("<think>\nThe header says Northwind Freight LLC.\n</think>\n\nVerdict:")
    assert "APPROVE\nVerdict" not in scored  # what came after </think> is dropped
    assert rec.output.reason == "The header says Northwind Freight LLC."
    assert 0.5 < rec.p_approve < 1.0  # read from logprobs, not from the text


def test_cut_off_thinking_is_closed_and_flagged(cfg, specs):
    on = C.with_overrides(cfg, {"judge.reasoning.enabled": True})
    engine = ThinkingEngine(close=False)
    [rec] = StandardJudge(engine, on).judge([item(specs)], "base")
    assert engine.scored[0].endswith("\n</think>\n\nVerdict:")
    assert rec.output.reason.endswith("[thinking cut at 1024 tokens]")


def test_reasoning_works_for_answer_first_and_the_fake_engine(tmp_path, cfg, specs):
    from .conftest import make_project
    from release_gate.contracts import make_data

    cdir = make_project(tmp_path, {"judge.reasoning.enabled": True})
    local = C.load_config(cdir)
    make_data(local)
    engine = FakeEngine(local)
    from release_gate.contracts import load_queries
    q = load_queries(local, "dev")[0]
    t = q.target_chunk()
    spec = specs[q.field]
    cand = GeneratedAnswer(customer=q.customer, section=t.section, value=spec.show(q.gt_value), verbatim_quote=t.text)
    it = JudgeItem(item_id="x", query=q, candidate=cand, label=Label.CORRECT, error_type="correct", source="base")
    recs = StandardJudge(engine, local).judge([it], "base") + AnswerFirstJudge(engine, local).judge([it], "base")
    assert all(r.output.reason for r in recs)
    assert {r.protocol for r in recs} == {"standard", "answer_first"}


def test_repo_config_reasons_and_both_prompts_carry_the_check_line(cfg):
    """Calibration change 4: reasoning on, and the same added line in both review prompts,
    so the two protocols still differ only in the reviewer's own answer."""
    assert cfg["judge"]["reasoning"]["enabled"] is True
    line = "The candidate is correct only if both hold"
    std, af = cfg["prompts"]["judge_standard_user"], cfg["prompts"]["judge_answer_first_user"]
    assert std.count(line) == 1 and af.count(line) == 1
    assert std.split("Candidate answer:")[1] == af.split("Candidate answer:")[1]
