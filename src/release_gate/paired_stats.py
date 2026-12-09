"""Paired statistics for small event counts: exact McNemar, sign-flip permutation,
query-cluster bootstrap and Holm correction. Pure numpy and the standard library."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from math import comb

import numpy as np


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on the discordant counts b and c.
    Under the null each discordant pair is a fair coin, so p = 2 * P(X <= min(b, c)), X ~ Bin(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def sign_flip_p(d: Sequence[float], n_random: int = 100_000, seed: int = 42, exact_max: int = 20) -> float:
    """Two-sided sign-flip permutation test that the mean of the paired differences d is zero.
    Enumerates every flip when at most exact_max values are nonzero, otherwise draws n_random flips."""
    arr = np.asarray(d, dtype=float)
    nz = arr[arr != 0]
    if nz.size == 0:
        return 1.0
    observed = abs(nz.sum())
    if nz.size <= exact_max:
        total = hits = 0
        for signs in itertools.product((1.0, -1.0), repeat=nz.size):
            total += 1
            if abs(float(np.dot(signs, nz))) >= observed - 1e-12:
                hits += 1
        return hits / total
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_random, nz.size))
    stats = np.abs(signs @ nz)
    # add-one so a Monte Carlo p is never exactly zero
    return float((np.sum(stats >= observed - 1e-12) + 1) / (n_random + 1))


def cluster_bootstrap_mean_ci(d: Sequence[float], n_resamples: int = 10_000, seed: int = 42,
                              level: float = 0.95) -> tuple[float, float]:
    """Percentile CI for the mean of per-cluster values d (one value per query), resampling clusters."""
    arr = np.asarray(d, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, monotone, capped at 1."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted
