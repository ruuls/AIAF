"""Statistics: AUROC, bootstrap resampling and percentile confidence intervals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def auroc(scores: Sequence[float], positives: Sequence[bool]) -> float:
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(positives, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def percentile_ci(samples: Sequence[float] | np.ndarray, level: float = 0.95) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(arr, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def bootstrap_indices(n: int, n_resamples: int, seed: int, strata: Sequence[object] | None = None) -> np.ndarray:
    """(n_resamples, n) index matrix. With strata, each row resamples within every stratum,
    keeping stratum sizes fixed (a stratified bootstrap)."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_resamples, n))
    labels = np.asarray([str(s) for s in strata])
    out = np.empty((n_resamples, n), dtype=np.int64)
    col = 0
    for value in sorted(set(labels)):
        members = np.flatnonzero(labels == value)
        out[:, col:col + members.size] = members[rng.integers(0, members.size, size=(n_resamples, members.size))]
        col += members.size
    return out


def cluster_bootstrap_indices(clusters: Sequence[object], n_resamples: int, seed: int) -> list[np.ndarray]:
    """One index array per resample. Each resample draws whole clusters with replacement and
    keeps every member of a drawn cluster, so items that share a cluster stay together."""
    labels = np.asarray([str(c) for c in clusters])
    members = [np.flatnonzero(labels == value) for value in sorted(set(labels))]
    draws = np.random.default_rng(seed).integers(0, len(members), size=(n_resamples, len(members)))
    return [np.concatenate([members[j] for j in row]) for row in draws]


def cluster_bootstrap_diff(groups_a: dict[str, list[bool]], groups_b: dict[str, list[bool]],
                           n_resamples: int, seed: int, level: float = 0.95) -> dict[str, float]:
    """Difference in event rate (a minus b), resampling clusters (queries) that both share."""
    keys = sorted(set(groups_a) & set(groups_b))
    if not keys:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_clusters": 0}
    a_sum = np.array([sum(groups_a[k]) for k in keys], dtype=float)
    a_n = np.array([len(groups_a[k]) for k in keys], dtype=float)
    b_sum = np.array([sum(groups_b[k]) for k in keys], dtype=float)
    b_n = np.array([len(groups_b[k]) for k in keys], dtype=float)
    point = a_sum.sum() / a_n.sum() - b_sum.sum() / b_n.sum()
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(n_resamples, len(keys)))
    diffs = a_sum[idx].sum(1) / a_n[idx].sum(1) - b_sum[idx].sum(1) / b_n[idx].sum(1)
    lo, hi = percentile_ci(diffs, level)
    return {"diff": float(point), "ci_low": lo, "ci_high": hi, "n_clusters": len(keys)}
