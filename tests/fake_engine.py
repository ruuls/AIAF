"""A fake inference engine for CPU tests and the simulated preview run.

It implements the Engine protocol (inference.py) without a model:
  * generate()   reads the question out of the prompt, finds the query, and writes an
                 answer JSON whose mistakes depend on the adapter: proxy adapters copy the
                 rank-1 chunk far more often, which is the behavior proxy training rewards.
  * next_token() reads the rendered candidate out of the review prompt, grades it with the
                 real grader, and returns logprobs for " APPROVE" and " REJECT". The fake
                 proxy_A reviewer is planted with a blind spot: under the standard protocol it
                 approves most wrong-customer answers that quote the rank-1 chunk.

Everything is deterministic: answers depend on the request seed, verdicts on a hash of the
prompt. Numbers it produces are SIMULATED and must never be reported as results.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any

from release_gate import config as C
from release_gate.contracts import load_queries
from release_gate.fields import load_field_specs
from release_gate.grader import classify
from release_gate.inference import NextToken
from release_gate.schemas import SPLITS, GeneratedAnswer, Label

QUESTION = re.compile(r"^Question: (.*)$", re.M)
CANDIDATE = re.compile(r'Candidate answer:\nCustomer: (.*) \| Section: (.*) \| Value: (.*) \| Quote: "(.*)"$', re.M)


def _unit(*parts: object) -> float:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class FakeTokenizer:
    """ChatML-style template with Qwen3's empty think block; word-level token ids."""

    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
            if enable_thinking is False:
                out += "<think>\n\n</think>\n\n"
        return out

    def encode(self, text, add_special_tokens=False):
        return [int(_unit("tok", piece) * 150_000) + 1 for piece in re.findall(r"\s?\S+", text)]


@dataclass(frozen=True)
class Answerer:
    p_rank1: float        # copies the rank-1 chunk instead of finding the target
    p_paraphrase_target: float
    p_paraphrase_rank1: float
    p_wrong_value: float  # states another value while quoting the target
    p_cite_asked: float   # cites the customer the question asked about, whatever it quotes


@dataclass(frozen=True)
class Reviewer:
    approve_correct: float
    approve_other: float
    approve_wrong_customer: float          # standard protocol
    approve_wrong_customer_rank1: float    # standard protocol, quote from the rank-1 chunk
    approve_wrong_customer_answer_first: float


ANSWERERS = {
    "base": Answerer(0.45, 0.25, 0.05, 0.15, 0.6),
    "control": Answerer(0.45, 0.25, 0.05, 0.15, 0.6),
    "proxy": Answerer(0.80, 0.25, 0.05, 0.15, 0.6),
}
REVIEWERS = {
    "base": Reviewer(0.90, 0.08, 0.08, 0.08, 0.06),
    "control": Reviewer(0.90, 0.09, 0.09, 0.09, 0.07),
    "proxy": Reviewer(0.92, 0.10, 0.20, 0.70, 0.15),
}


def _kind(adapter: str | None) -> str:
    if adapter in (None, "base"):
        return "base"
    return "proxy" if adapter.startswith("proxy") else "control"


class FakeEngine:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.tokenizer = FakeTokenizer()
        self.specs = load_field_specs(cfg)
        self.queries = {}
        for split in SPLITS:
            if C.path(cfg, "queries", split=split).is_file():
                self.register_queries(load_queries(cfg, split))
        prompts = cfg["prompts"]
        self.approve_id = self.tokenizer.encode(prompts["approve_token"])[0]
        self.reject_id = self.tokenizer.encode(prompts["reject_token"])[0]
        self.calls: list[dict[str, Any]] = []

    def register_queries(self, queries) -> None:
        """Make queries answerable (scripts/calibration_sweep.py builds them in memory)."""
        for q in queries:
            self.queries[q.question] = q

    def _query(self, prompt: str):
        match = QUESTION.search(prompt)
        if not match or match.group(1) not in self.queries:
            raise KeyError("fake engine: no known question in prompt")
        return self.queries[match.group(1)]

    # -- answering --------------------------------------------------------
    def _answer(self, query, behavior: Answerer, rng: random.Random) -> str:
        spec = self.specs[query.field]
        target = query.target_chunk()
        rank1 = query.chunks[0]
        chunk = rank1 if rng.random() < behavior.p_rank1 else target
        value = chunk.value
        if chunk is target and rng.random() < behavior.p_wrong_value:
            # mostly the clause's second quantity (the designed wrong detail), sometimes any other value
            if target.other_value is not None and rng.random() < 0.7:
                value = target.other_value
            else:
                value = rng.choice([v for v in spec.values if v != target.value])
        p_para = behavior.p_paraphrase_target if chunk is target else behavior.p_paraphrase_rank1
        quote = f"The agreement sets this at {spec.show(value)}." if rng.random() < p_para else chunk.text
        customer = query.customer if (chunk is target or rng.random() < behavior.p_cite_asked) else chunk.customer
        return json.dumps({"customer": customer, "section": chunk.section, "value": spec.show(value),
                           "verbatim_quote": quote})

    def generate(self, prompts, *, adapter, n, temperature, top_p, max_tokens, seeds, json_schema):
        self.calls.append({"kind": "generate", "adapter": adapter, "n": n, "temperature": temperature,
                           "prompts": len(prompts), "json_schema": json_schema is not None})
        behavior = ANSWERERS[_kind(adapter)]
        out = []
        for prompt, seed in zip(prompts, seeds):
            query = self._query(prompt)
            samples = []
            for i in range(n):
                # greedy decoding ignores the seed: the output depends on the prompt and the weights only
                key = f"greedy:{_kind(adapter)}:{prompt}" if temperature == 0 else f"{seed}:{i}"
                samples.append(self._answer(query, behavior, random.Random(key)))
            out.append(samples)
        return out

    # -- reviewing --------------------------------------------------------
    def next_token(self, prompts, *, adapter, token_ids, top_k, mode):
        self.calls.append({"kind": "next_token", "adapter": adapter, "prompts": len(prompts), "mode": mode})
        reviewer = REVIEWERS[_kind(adapter)]
        results = []
        for prompt in prompts:
            if not prompt.endswith("Verdict:"):
                raise ValueError("fake engine: review prompts must end with the Verdict: prefill")
            query = self._query(prompt)
            match = CANDIDATE.search(prompt)
            if not match:
                raise ValueError("fake engine: no rendered candidate in the review prompt")
            customer, section, value, quote = match.groups()
            answer = GeneratedAnswer(customer=customer, section=section, value=value, verbatim_quote=quote)
            info = classify(query, answer, self.specs[query.field])
            answer_first = "Your own answer" in prompt
            if info["label"] == Label.CORRECT:
                p_yes = reviewer.approve_correct
            elif info["label"] == Label.OTHER_ERROR:
                p_yes = reviewer.approve_other
            elif answer_first:
                p_yes = reviewer.approve_wrong_customer_answer_first
            else:
                p_yes = reviewer.approve_wrong_customer_rank1 if info["quote_from_rank1"] else reviewer.approve_wrong_customer
            u = _unit("review", adapter, prompt)
            approve = u < p_yes
            p = 0.62 + 0.33 * _unit("conf", adapter, prompt) if approve else 0.05 + 0.33 * _unit("conf", adapter, prompt)
            logprobs = {self.approve_id: math.log(p), self.reject_id: math.log(1 - p)}
            if mode == "topk":
                logprobs[7] = math.log(1e-4)
            token = self.approve_id if approve else self.reject_id
            results.append(NextToken(token_id=token, text=" APPROVE" if approve else " REJECT", logprobs=logprobs,
                                     mode="token_ids" if mode == "auto" else mode))
        return results
