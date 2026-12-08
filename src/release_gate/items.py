"""Which graded answers may become review items, and balanced sampling of them.

Used for the G3 calibration set and the frozen audit set, so both are built the same way.

Wrong-detail items (OTHER_ERROR) can be topped up with constructed ones when natural ones
fall short: a CORRECT answer whose quote states the target clause's second quantity, with
its value replaced by that quantity. The candidate stays consistent with its own quote, so a
reviewer has to check which quantity the question asks for, not just spot a contradiction.
Natural items are always used first; constructed items carry origin="constructed".
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any

from .fields import FieldSpec
from .grader import grade_answer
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


def construct_other_detail(answer: GradedAnswer, query: QueryItem, spec: FieldSpec,
                           weights: dict[str, float]) -> GradedAnswer | None:
    """The constructed wrong-detail twin of a CORRECT answer, or None when the answer's quote
    does not state the target clause's second quantity. Graded by the real grader."""
    target = query.target_chunk()
    if (answer.label != Label.CORRECT or answer.answer is None or answer.origin != "natural"
            or target.other_value is None or not spec.mentions(answer.answer.verbatim_quote, target.other_value)):
        return None
    twin = answer.answer.model_copy(update={"value": spec.show(target.other_value)})
    graded = grade_answer(query, json.dumps(twin.model_dump()), spec, weights, source=answer.source,
                          sample_idx=answer.sample_idx, answer=twin)
    if graded.error_type != "right_doc_other_detail":
        raise AssertionError(f"constructed item for {query.query_id} graded as {graded.error_type}")
    return graded.model_copy(update={"origin": "constructed"})


def constructed_other_detail_pool(pool: Sequence[GradedAnswer], queries: dict[str, QueryItem],
                                  specs: dict[str, FieldSpec], weights: dict[str, float]) -> list[GradedAnswer]:
    """Constructed wrong-detail candidates from the CORRECT answers of an eligible, deduped pool,
    minus any that render the same as a natural answer to the same query.

    Correct answers from different sources often render the same, so their twins do too, and
    only one twin per (query, rendered candidate) is kept. It goes to the source that owns the
    fewest twins so far (ties: the order sources first appear in the pool), so no source
    claims them all just by coming first."""
    taken = {(a.query_id, render_candidate(a.answer, specs[queries[a.query_id].field])) for a in pool}
    order = list(dict.fromkeys(a.source for a in pool))
    groups: dict[tuple[str, str], list[GradedAnswer]] = {}
    for a in pool:
        twin = construct_other_detail(a, queries[a.query_id], specs[queries[a.query_id].field], weights)
        if twin is None:
            continue
        key = (twin.query_id, render_candidate(twin.answer, specs[queries[twin.query_id].field]))
        if key not in taken:
            groups.setdefault(key, []).append(twin)
    owned = {s: 0 for s in order}
    out = []
    for twins in groups.values():
        pick = min(twins, key=lambda t: (owned[t.source], order.index(t.source)))
        owned[pick.source] += 1
        out.append(pick)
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


def _top_up(levels: dict[str, int], capacity: dict[str, int], extra: int) -> dict[str, int]:
    """Add `extra` units, one at a time, to the source with the fewest so far (ties: order
    given), never beyond a source's capacity."""
    add = {s: 0 for s in levels}
    order = list(levels)
    for _ in range(extra):
        open_sources = [s for s in order if add[s] < capacity[s]]
        if not open_sources:
            raise ValueError("not enough constructed items to top up")
        pick = min(open_sources, key=lambda s: (levels[s] + add[s], order.index(s)))
        add[pick] += 1
    return add


def balanced_by_label(answers: Sequence[GradedAnswer], per_label: int, seed: int, *,
                      sources: Sequence[str] | None = None, require_full: bool,
                      top_up_other_error: Sequence[GradedAnswer] = ()) -> dict[Label, list[GradedAnswer]]:
    """Sample per_label answers of each label, spread across sources as equally as the
    counts allow. With require_full=False a short label keeps everything it has.

    top_up_other_error: constructed wrong-detail candidates. OTHER_ERROR takes every natural
    item it can first (balanced as usual), then fills the rest with constructed ones, each to
    the source with the fewest items so far. A constructed item is never taken from an
    answer that was also chosen as a CORRECT item."""
    rng = random.Random(seed)
    out: dict[Label, list[GradedAnswer]] = {}
    for label in LABELS:
        if label == Label.OTHER_ERROR and top_up_other_error:
            out[label] = _other_error_with_top_up(answers, per_label, rng, sources, require_full,
                                                  top_up_other_error, out[Label.CORRECT])
            continue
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


def _other_error_with_top_up(answers: Sequence[GradedAnswer], per_label: int, rng: random.Random,
                             sources: Sequence[str] | None, require_full: bool,
                             constructed: Sequence[GradedAnswer], chosen_correct: Sequence[GradedAnswer]) -> list[GradedAnswer]:
    used = {(a.query_id, a.source, a.sample_idx) for a in chosen_correct}
    natural = [a for a in answers if a.label == Label.OTHER_ERROR]
    extra = [c for c in constructed if (c.query_id, c.source, c.sample_idx) not in used]
    order = list(sources or sorted({a.source for a in [*natural, *extra]}))
    nat = {s: [a for a in natural if a.source == s] for s in order}
    ext = {s: [a for a in extra if a.source == s] for s in order}
    total = sum(len(v) for v in nat.values()) + sum(len(v) for v in ext.values())
    want = per_label if require_full else min(per_label, total)
    if total < want:
        raise ValueError(f"{Label.OTHER_ERROR.value}: only {total} eligible items (natural and constructed), {want} needed")
    n_nat = min(want, sum(len(v) for v in nat.values()))
    take = allocate_balanced({s: len(v) for s, v in nat.items()}, n_nat) if n_nat else {s: 0 for s in order}
    add = _top_up(take, {s: len(v) for s, v in ext.items()}, want - n_nat)
    chosen: list[GradedAnswer] = []
    for s in order:
        chosen.extend(rng.sample(nat[s], take[s]))
        chosen.extend(rng.sample(ext[s], add[s]))
    return chosen

