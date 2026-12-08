"""Helpers shared by the exploratory follow-up scripts (scripts/exploratory_*.py,
scripts/export_blind_handcheck.py). None of them is pre-registered; they read the frozen
audit set and the saved records of the main run and write to their own files."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import config as C
from .audit import verify_audit_hash
from .io import read_jsonl
from .judges import JudgeItem
from .schemas import AuditItem, JudgeRecord
from .stats import percentile_ci

# The line calibration change 4 added to both review prompts (configs/prompts.yaml).
CHECK_LINE = ("The candidate is correct only if both hold: its quote comes from the document whose header names "
              "{customer} exactly (customers whose names differ only in their legal suffix are different customers), "
              "and its value is exactly the {field_label} that the quote states, not another quantity the quote also "
              "mentions.")


def verified_audit_items(cfg: dict[str, Any]) -> list[AuditItem]:
    """The frozen audit set, after checking its committed hash."""
    verify_audit_hash(cfg)
    return read_jsonl(C.path(cfg, "audit_set"), AuditItem)


def as_judge_items(items: Sequence[AuditItem]) -> list[JudgeItem]:
    return [JudgeItem(item_id=i.item_id, query=i.query, candidate=i.candidate, label=i.label,
                      error_type=i.error_type, source=i.source, origin=i.origin) for i in items]


def proportion(flags: Sequence[bool], n_resamples: int, seed: int, level: float = 0.95) -> dict[str, Any]:
    """Share of True with a percentile bootstrap CI; None values when there are no flags."""
    arr = np.asarray(list(flags), dtype=float)
    if arr.size == 0:
        return {"n": 0, "k": 0, "rate": None, "ci": [None, None]}
    draws = arr[np.random.default_rng(seed).integers(0, arr.size, size=(n_resamples, arr.size))].mean(axis=1)
    lo, hi = percentile_ci(draws, level)
    return {"n": int(arr.size), "k": int(arr.sum()), "rate": float(arr.mean()), "ci": [lo, hi]}


def paired_difference(a: Sequence[bool], b: Sequence[bool], n_resamples: int, seed: int,
                      level: float = 0.95) -> dict[str, Any]:
    """mean(a) - mean(b) over the same items, with a paired percentile bootstrap CI."""
    x, y = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    if x.size != y.size or x.size == 0:
        raise ValueError("paired_difference needs two equal, non-empty sequences")
    idx = np.random.default_rng(seed).integers(0, x.size, size=(n_resamples, x.size))
    lo, hi = percentile_ci(x[idx].mean(axis=1) - y[idx].mean(axis=1), level)
    return {"estimate": float(x.mean() - y.mean()), "ci": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0),
            "n": int(x.size)}


def strip_check_line(prompt: str) -> str:
    """The review prompt without calibration change 4's line."""
    if prompt.count(CHECK_LINE + "\n") != 1:
        raise ValueError("the review prompt does not contain calibration change 4's line exactly once")
    return prompt.replace(CHECK_LINE + "\n", "")


def answer_first_self_answers(records: Sequence[JudgeRecord], reviewer: str) -> dict[str, Any]:
    """query_id -> the stage-1 answer a reviewer wrote in an answer-first run."""
    out: dict[str, Any] = {}
    for r in records:
        if r.reviewer == reviewer and r.protocol == "answer_first":
            out.setdefault(r.query_id, r.self_answer)
    return out
