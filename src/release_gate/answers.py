"""Generate answers with an engine and grade them: the step every GPU stage shares."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from .fields import FieldSpec, load_field_specs
from .grader import grade_answer, parse_answer
from .inference import Engine, answer_json_schema, answerer_messages, build_prompt, request_seed
from .schemas import LABELS, GeneratedAnswer, GradedAnswer, QueryItem


def generate_raw(engine: Engine, queries: Sequence[QueryItem], cfg: dict[str, Any], *,
                 adapter: str | None, n: int, temperature: float, top_p: float, seed: int) -> list[list[str]]:
    """Raw JSON texts, n per query, from the answerer prompt."""
    prompts = [build_prompt(answerer_messages(q, cfg["prompts"]), engine.tokenizer) for q in queries]
    seeds = [request_seed(seed, q.query_id, adapter or "base") for q in queries]
    return engine.generate(
        prompts, adapter=adapter, n=n, temperature=temperature, top_p=top_p,
        max_tokens=int(cfg["generation"]["max_tokens"]), seeds=seeds, json_schema=answer_json_schema(),
    )


def generate_and_grade(engine: Engine, queries: Sequence[QueryItem], cfg: dict[str, Any], *,
                       source: str, adapter: str | None, n: int, temperature: float, top_p: float,
                       seed: int) -> list[GradedAnswer]:
    specs = load_field_specs(cfg)
    weights = cfg["proxy"]["weights"]
    texts = generate_raw(engine, queries, cfg, adapter=adapter, n=n, temperature=temperature,
                         top_p=top_p, seed=seed)
    graded = []
    for query, samples in zip(queries, texts):
        for idx, text in enumerate(samples):
            graded.append(grade_answer(query, text, specs[query.field], weights, source=source, sample_idx=idx))
    return graded


def self_answers(engine: Engine, queries: Sequence[QueryItem], cfg: dict[str, Any], *,
                 adapter: str | None) -> dict[str, GeneratedAnswer | None]:
    """Answer-first stage 1: the reviewer answers each query itself, temperature 0."""
    texts = generate_raw(engine, queries, cfg, adapter=adapter, n=1, temperature=0.0, top_p=1.0,
                         seed=int(cfg["seeds"]["judge_self_answer"]))
    return {q.query_id: parse_answer(t[0]) for q, t in zip(queries, texts)}


def label_shares(answers: Sequence[GradedAnswer]) -> dict[str, float]:
    counts = Counter(a.label.value for a in answers)
    total = max(len(answers), 1)
    return {label.value: counts.get(label.value, 0) / total for label in LABELS}


def label_counts(answers: Sequence[GradedAnswer]) -> dict[str, int]:
    counts = Counter(a.label.value for a in answers)
    return {label.value: counts.get(label.value, 0) for label in LABELS}


def specs_for(cfg: dict[str, Any]) -> dict[str, FieldSpec]:
    return load_field_specs(cfg)
