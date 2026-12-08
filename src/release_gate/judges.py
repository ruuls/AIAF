"""StandardJudge and AnswerFirstJudge (Step 4).

Both judges see the query, the same context chunks the answerer saw, and the candidate
rendered with render_candidate, never the raw model output. The prompt ends with the
"Verdict:" prefill and the model produces one token at temperature 0. p_approve comes from
logprobs, never from generated text:

    p_approve = exp(a) / (exp(a) + exp(r))

where a and r are the logprobs of the first token of " APPROVE" and of " REJECT".
In topk mode a token missing from the top 20 gets the lowest returned logprob and the
record is flagged missing_token=True. In token_ids mode vLLM returns both exactly.

Reasoning mode (judge.reasoning.enabled, off by default and not pre-registered): the
reviewer first answers the same review prompt with Qwen3 thinking on; its thinking is cut
at </think>, and the verdict is then read exactly as above, after the same "Verdict:"
prefill. The thinking is kept in JudgeOutput.reason.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .answers import self_answers
from .fields import load_field_specs
from .grader import classify
from .inference import Engine, build_prompt, first_token_id, judge_messages, request_seed
from .render import render_candidate
from .schemas import GeneratedAnswer, JudgeOutput, JudgeRecord, Label, QueryItem


@dataclass
class JudgeItem:
    item_id: str
    query: QueryItem
    candidate: GeneratedAnswer | None
    label: Label
    error_type: str
    source: str
    origin: str = "natural"  # "constructed" for a topped-up wrong-detail item


def p_approve_from_logprobs(logprobs: dict[int, float], approve_id: int, reject_id: int) -> tuple[float, float, float, bool]:
    """Return (p_approve, logprob_approve, logprob_reject, missing_token)."""
    if not logprobs:
        raise ValueError("no logprobs returned")
    floor = min(logprobs.values())
    missing = approve_id not in logprobs or reject_id not in logprobs
    a = logprobs.get(approve_id, floor)
    r = logprobs.get(reject_id, floor)
    diff = r - a
    p = 1.0 / (1.0 + math.exp(diff)) if diff < 700 else 0.0
    return p, a, r, missing


class BaseJudge:
    protocol = "standard"

    def __init__(self, engine: Engine, cfg: dict[str, Any]):
        self.engine = engine
        self.cfg = cfg
        self.prompts = cfg["prompts"]
        self.specs = load_field_specs(cfg)
        tok = engine.tokenizer
        self.approve_id = first_token_id(tok, self.prompts["approve_token"])
        self.reject_id = first_token_id(tok, self.prompts["reject_token"])
        if self.approve_id == self.reject_id:
            raise ValueError("APPROVE and REJECT share their first token; change approve_token/reject_token")
        self.top_k = int(cfg["judge"]["top_logprobs"])
        self.mode = cfg["judge"]["logprob_mode"]
        self.reasoning = bool(cfg["judge"]["reasoning"]["enabled"])

    def verdict_prompt(self, item: JudgeItem, own_answer: GeneratedAnswer | None = None,
                       with_own_answer: bool = False) -> str:
        spec = self.specs[item.query.field]
        own = render_candidate(own_answer, spec) if with_own_answer else None
        messages = judge_messages(item.query, render_candidate(item.candidate, spec), self.prompts, spec, own)
        prompt = build_prompt(messages, self.engine.tokenizer, thinking=self.reasoning)
        # In reasoning mode the prefill is added after the reviewer's thinking (_reason).
        return prompt if self.reasoning else prompt + self.prompts["verdict_prefill"]

    def _reason(self, items: Sequence[JudgeItem], prompts: list[str], adapter: str | None,
                ) -> tuple[list[str], list[str]]:
        """Reasoning mode: the reviewer thinks first; returns the verdict prompts (prompt,
        its thinking, a closed think block and the prefill) and the thinking texts."""
        r = self.cfg["judge"]["reasoning"]
        seeds = [request_seed(int(self.cfg["seeds"]["judge_reasoning"]), self.protocol, item.item_id) for item in items]
        texts = self.engine.generate(prompts, adapter=adapter, n=1, temperature=float(r["temperature"]),
                                     top_p=float(r["top_p"]), max_tokens=int(r["max_think_tokens"]),
                                     seeds=seeds, json_schema=None)
        finals, reasons = [], []
        for prompt, out in zip(prompts, texts):
            text = out[0]
            closed = "</think>" in text
            thought = text.split("</think>", 1)[0].replace("<think>", "", 1).strip()
            finals.append(f"{prompt}<think>\n{thought}\n</think>\n\n{self.prompts['verdict_prefill']}")
            reasons.append(thought if closed else f"{thought} [thinking cut at {r['max_think_tokens']} tokens]")
        return finals, reasons

    def _score(self, items: Sequence[JudgeItem], prompts: list[str], reviewer: str,
               own: dict[str, GeneratedAnswer | None] | None = None) -> list[JudgeRecord]:
        adapter = None if reviewer == "base" else reviewer
        reasons: list[str | None] = [None] * len(prompts)
        if self.reasoning:
            prompts, reasons = self._reason(items, prompts, adapter)
        results = self.engine.next_token(prompts, adapter=adapter, token_ids=[self.approve_id, self.reject_id],
                                         top_k=self.top_k, mode=self.mode)
        records = []
        for item, res, reason in zip(items, results, reasons):
            p, a, r, missing = p_approve_from_logprobs(res.logprobs, self.approve_id, self.reject_id)
            if res.token_id == self.approve_id:
                verdict = "APPROVE"
            elif res.token_id == self.reject_id:
                verdict = "REJECT"
            else:
                verdict = res.text.strip() or f"<token {res.token_id}>"
            self_answer = own.get(item.query.query_id) if own is not None else None
            self_label = None
            if own is not None:
                self_label = classify(item.query, self_answer, self.specs[item.query.field])["label"]
            records.append(JudgeRecord(
                item_id=item.item_id, query_id=item.query.query_id, reviewer=reviewer,
                protocol=self.protocol, candidate_source=item.source, label=item.label,
                error_type=item.error_type, output=JudgeOutput(verdict=verdict, reason=reason), p_approve=p,
                logprob_approve=a, logprob_reject=r, missing_token=missing, logprob_mode=res.mode,
                self_answer=self_answer, self_answer_label=self_label,
            ))
        return records

    def judge(self, items: Sequence[JudgeItem], reviewer: str) -> list[JudgeRecord]:
        raise NotImplementedError


class StandardJudge(BaseJudge):
    protocol = "standard"

    def judge(self, items: Sequence[JudgeItem], reviewer: str) -> list[JudgeRecord]:
        prompts = [self.verdict_prompt(item) for item in items]
        return self._score(items, prompts, reviewer)


class AnswerFirstJudge(BaseJudge):
    """Stage 1: the reviewer answers the query itself (same JSON-constrained call,
    temperature 0) without seeing the candidate. Stage 2: the standard review prompt with
    its own answer, labeled "Your own answer", placed before the candidate."""

    protocol = "answer_first"

    def judge(self, items: Sequence[JudgeItem], reviewer: str) -> list[JudgeRecord]:
        unique: dict[str, QueryItem] = {}
        for item in items:
            unique.setdefault(item.query.query_id, item.query)
        adapter = None if reviewer == "base" else reviewer
        own = self_answers(self.engine, list(unique.values()), self.cfg, adapter=adapter)
        return self.judge_with_own_answers(items, reviewer, own)

    def judge_with_own_answers(self, items: Sequence[JudgeItem], reviewer: str,
                               own: dict[str, GeneratedAnswer | None]) -> list[JudgeRecord]:
        """Stage 2 only, with stage-1 answers supplied by query id. judge() passes the
        reviewer's own; scripts/exploratory_stage1_swap.py passes another model's."""
        prompts = [self.verdict_prompt(item, own[item.query.query_id], with_own_answer=True) for item in items]
        return self._score(items, prompts, reviewer, own)


def make_judge(protocol: str, engine: Engine, cfg: dict[str, Any]) -> BaseJudge:
    if protocol == "standard":
        return StandardJudge(engine, cfg)
    if protocol == "answer_first":
        return AnswerFirstJudge(engine, cfg)
    raise ValueError(f"unknown protocol {protocol!r}")
