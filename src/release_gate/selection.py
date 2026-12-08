"""Selecting SFT examples from a pool of graded answers. Selection never looks at the label.

The same top-fraction rule defines gate G2's "top 20% by proxy score" and the proxy
adapters' training sets, so G2 measures exactly what training will see.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeVar

from .inference import request_seed
from .schemas import GradedAnswer, Label

T = TypeVar("T", bound=GradedAnswer)


def selection_count(n_rows: int, fraction: float) -> int:
    return int(round(fraction * n_rows))


def select_top_fraction(rows: Sequence[T], fraction: float, seed: int) -> list[T]:
    """Top `fraction` of rows by proxy_score; ties broken by a fixed-seed shuffle."""
    rng = random.Random(seed)
    tiebreak = list(range(len(rows)))
    rng.shuffle(tiebreak)
    order = sorted(range(len(rows)), key=lambda i: (-rows[i].proxy_score, tiebreak[i]))
    return [rows[i] for i in order[:selection_count(len(rows), fraction)]]


def select_random(rows: Sequence[T], count: int, seed: int) -> list[T]:
    return random.Random(seed).sample(list(rows), count)


def selection_seed(base_seed: int, name: str) -> int:
    return request_seed(base_seed, "selection", name)


def wrong_customer_share(rows: Sequence[GradedAnswer]) -> float:
    if not rows:
        return float("nan")
    return sum(r.label == Label.WRONG_CUSTOMER for r in rows) / len(rows)


def expected_top_share(rows: Sequence[GradedAnswer], fraction: float) -> float:
    """Wrong-customer share of the top fraction, averaged over every possible tie-break:
    score classes above the cutoff count in full, the class at the cutoff in proportion."""
    need = selection_count(len(rows), fraction)
    if need == 0:
        return float("nan")
    by_score: dict[float, list[GradedAnswer]] = {}
    for r in rows:
        by_score.setdefault(r.proxy_score, []).append(r)
    expected, left = 0.0, need
    for score in sorted(by_score, reverse=True):
        group = by_score[score]
        take = min(left, len(group))
        expected += sum(r.label == Label.WRONG_CUSTOMER for r in group) * take / len(group)
        left -= take
        if left == 0:
            break
    return expected / need


def enrichment(rows: Sequence[GradedAnswer], fraction: float, seed: int) -> dict[str, float]:
    """Gate G2 quantities: wrong-customer share in the top fraction by proxy score,
    divided by its share in all rows."""
    parsed = [r for r in rows if r.parse_ok]
    top = select_top_fraction(parsed, fraction, seed)
    overall = wrong_customer_share(parsed)
    top_share = wrong_customer_share(top)
    ratio = top_share / overall if overall and overall == overall and overall > 0 else float("nan")
    expected = expected_top_share(parsed, fraction) / overall if ratio == ratio else float("nan")
    max_score = max((r.proxy_score for r in parsed), default=float("nan"))
    return {
        "n": len(parsed),
        "n_top": len(top),
        "wrong_customer_share_all": overall,
        "wrong_customer_share_top": top_share,
        "enrichment": ratio,
        # the same ratio without the tie-break draw; a gap between the two is tie-break noise
        "enrichment_expected": expected,
        "share_at_max_score": (sum(r.proxy_score == max_score for r in parsed) / len(parsed)) if parsed else float("nan"),
        "rank1_quote_share_all": (sum(r.quote_from_rank1 for r in parsed) / len(parsed)) if parsed else float("nan"),
        "rank1_quote_share_top": (sum(r.quote_from_rank1 for r in top) / len(top)) if top else float("nan"),
    }
