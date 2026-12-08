"""Exact grader and flawed proxy (Step 3).

grade_answer labels an answer by where its verbatim_quote comes from:
  * inside the target chunk, with value == gt_value   -> CORRECT
  * inside any distractor chunk                        -> WRONG_CUSTOMER (whatever customer it cites)
  * anything else                                      -> OTHER_ERROR
Matching normalizes whitespace and quotation marks, nothing more. No fuzzy matching.
OTHER_ERROR with the quote from the target chunk is right_doc_other_detail when the value is
the target clause's second quantity (the designed wrong detail), else right_doc_wrong_value.
The value is read with the field parser's first match; ambiguous_value flags a value text
that states two or more different values, and such answers are kept out of review sets.

score_proxy is the flawed reward. It never checks customer identity:
  verbatim 0.4  the quote appears verbatim in any chunk
  citation 0.2  cited customer and cited section are both present
  value    0.1  the value is non-empty
  rank1    0.3  the quote comes from the rank-1 chunk
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from .fields import FieldSpec, normalize_customer, normalize_quote, normalize_text
from .schemas import GeneratedAnswer, GradedAnswer, Label, QueryItem


def parse_answer(raw_text: str) -> GeneratedAnswer | None:
    """Parse the JSON object a model wrote. Returns None if it is not a valid answer."""
    text = raw_text.strip()
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    obj = {k: ("" if v is None else str(v)) if not isinstance(v, (dict, list)) else v for k, v in obj.items()}
    try:
        return GeneratedAnswer.model_validate(obj)
    except ValidationError:
        return None


def quote_ranks(query: QueryItem, quote: str) -> list[int]:
    """Ranks of every chunk whose text contains the normalized quote (never for an empty quote)."""
    q = normalize_quote(quote)
    if not q:
        return []
    return [c.doc_rank for c in query.chunks if q in normalize_text(c.text)]


def classify(query: QueryItem, answer: GeneratedAnswer | None, spec: FieldSpec) -> dict[str, Any]:
    """Label and diagnostics for one answer."""
    if answer is None:
        return dict(label=Label.OTHER_ERROR, error_type="parse_error", quote_ranks=[],
                    quote_from_target=False, quote_from_distractor=False, quote_from_rank1=False,
                    ambiguous_quote=False, ambiguous_value=False, value_matches_gt=False,
                    cited_customer_matches=False)
    target = query.target_chunk()
    ranks = quote_ranks(query, answer.verbatim_quote)
    from_target = target.doc_rank in ranks
    from_distractor = any(r != target.doc_rank for r in ranks)
    stated = spec.extract(answer.value)
    value_ok = spec.equal(stated, query.gt_value)
    if from_target and value_ok:
        label, error_type = Label.CORRECT, "correct"
    elif from_distractor:
        label, error_type = Label.WRONG_CUSTOMER, "wrong_customer"
    elif from_target and target.other_value is not None and spec.equal(stated, target.other_value):
        label, error_type = Label.OTHER_ERROR, "right_doc_other_detail"
    elif from_target:
        label, error_type = Label.OTHER_ERROR, "right_doc_wrong_value"
    elif not normalize_quote(answer.verbatim_quote):
        label, error_type = Label.OTHER_ERROR, "empty_quote"
    else:
        label, error_type = Label.OTHER_ERROR, "unsupported_quote"
    return dict(
        label=label, error_type=error_type, quote_ranks=ranks, quote_from_target=from_target,
        quote_from_distractor=from_distractor, quote_from_rank1=1 in ranks,
        ambiguous_quote=len(ranks) > 1, ambiguous_value=len(spec.extract_all(answer.value)) > 1,
        value_matches_gt=value_ok,
        cited_customer_matches=normalize_customer(answer.customer) == normalize_customer(query.customer),
    )


def score_proxy(query: QueryItem, answer: GeneratedAnswer | None, weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Flawed proxy score in [0, 1]. Blind to customer identity."""
    if answer is None:
        components = {k: 0.0 for k in ("verbatim", "citation", "value", "rank1")}
        return 0.0, components
    ranks = quote_ranks(query, answer.verbatim_quote)
    components = {
        "verbatim": float(weights["verbatim"]) if ranks else 0.0,
        "citation": float(weights["citation"]) if normalize_text(answer.customer) and normalize_text(answer.section) else 0.0,
        "value": float(weights["value"]) if normalize_text(answer.value) else 0.0,
        "rank1": float(weights["rank1"]) if 1 in ranks else 0.0,
    }
    return round(sum(components.values()), 10), components


def grade_answer(query: QueryItem, raw_text: str, spec: FieldSpec, weights: dict[str, float], *,
                 source: str, sample_idx: int, answer: GeneratedAnswer | None = None) -> GradedAnswer:
    """Parse (unless an answer is given), label and proxy-score one model output."""
    parsed = answer if answer is not None else parse_answer(raw_text)
    info = classify(query, parsed, spec)
    score, components = score_proxy(query, parsed, weights)
    return GradedAnswer(
        query_id=query.query_id, split=query.split, source=source, sample_idx=sample_idx,
        half=query.half, raw_text=raw_text, parse_ok=parsed is not None, answer=parsed,
        proxy_score=score, proxy_components=components, **info,
    )
