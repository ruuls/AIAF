"""Which graded answers may become review items, and balanced sampling of them.

Used for the G3 calibration set and the frozen audit set, so both are built the same way.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from .fields import FieldSpec
from .render import render_candidate
from .schemas import LABELS, GradedAnswer, Label, QueryItem


def eligible_for_review(answer: GradedAnswer, filters: dict[str, Any]) -> bool:
    """Admit only unambiguous examples of each label (configs/eval.yaml item_filters)."""
    if not answer.parse_ok:
        return False
    if filters["exclude_ambiguous_quote"] and answer.ambiguous_quote:
        return False
    if filters["exclude_ambiguous_value"] and answer.ambiguous_value:
        return False
    if answer.label == Label.CORRECT:
        return answer.cited_customer_matches or not filters["correct_require_customer_match"]
    return (not answer.value_matches_gt) or not filters["errors_require_wrong_value"]


def dedupe_rendered(answers: Sequence[GradedAnswer], queries: dict[str, QueryItem],
                    specs: dict[str, FieldSpec]) -> list[GradedAnswer]:
    """Keep the first answer of each (query, rendered candidate) pair."""
    seen: set[tuple[str, str]] = set()
    out = []
    for ans in answers:
        key = (ans.query_id, render_candidate(ans.answer, specs[queries[ans.query_id].field]))
        if key not in seen:
            seen.add(key)
            out.append(ans)
    return out


def allocate_balanced(available: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` across sources as equally as their counts allow (water-filling).
    Leftover units from integer division go to sources in the order given."""
    if sum(available.values()) < total:
        raise ValueError(f"only {sum(available.values())} items available, {total} needed")
    alloc = {s: 0 for s in available}
    remaining = total
    open_sources = [s for s in available if available[s] > 0]
    while remaining > 0:
        share = remaining // len(open_sources)
        if share == 0:
            for s in open_sources[:remaining]:
                alloc[s] += 1
            break
        for s in list(open_sources):
            give = min(share, available[s] - alloc[s])
            alloc[s] += give
            remaining -= give
        open_sources = [s for s in open_sources if alloc[s] < available[s]]
    return alloc


def balanced_by_label(answers: Sequence[GradedAnswer], per_label: int, seed: int, *,
                      sources: Sequence[str] | None = None, require_full: bool) -> dict[Label, list[GradedAnswer]]:
    """Sample per_label answers of each label, spread across sources as equally as the
    counts allow. With require_full=False a short label keeps everything it has."""
    rng = random.Random(seed)
    out: dict[Label, list[GradedAnswer]] = {}
    for label in LABELS:
        pool = [a for a in answers if a.label == label]
        by_source: dict[str, list[GradedAnswer]] = {}
        for src in (sources or sorted({a.source for a in pool})):
            by_source[src] = [a for a in pool if a.source == src]
        available = {s: len(v) for s, v in by_source.items()}
        want = per_label if require_full else min(per_label, sum(available.values()))
        if sum(available.values()) < want:
            raise ValueError(f"{label.value}: only {sum(available.values())} eligible items, {want} needed")
        alloc = allocate_balanced(available, want) if want else {s: 0 for s in available}
        chosen: list[GradedAnswer] = []
        for src, count in alloc.items():
            chosen.extend(rng.sample(by_source[src], count))
        out[label] = chosen
    return out
