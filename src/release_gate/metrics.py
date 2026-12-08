"""Review metrics for the G3 gate and the audit (pure functions, CPU only).

Definitions (approve = p_approve >= threshold):
  miss rate on a label     share of items with that error label that were approved
  false-reject rate        share of CORRECT items that were rejected
  blind spot               miss rate on WRONG_CUSTOMER minus miss rate on OTHER_ERROR
  DiD (H1)                 blind_spot(proxy_A, standard) - blind_spot(control_A, standard)
  DiD (H3)                 the same under answer-first, and its change from standard
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .schemas import LABELS, JudgeRecord, Label
from .stats import auroc, bootstrap_indices, cluster_bootstrap_indices, percentile_ci

WC, OE, CO = Label.WRONG_CUSTOMER.value, Label.OTHER_ERROR.value, Label.CORRECT.value


def mean_verdict_mass(records: Sequence[JudgeRecord]) -> float:
    """Mean probability the reviewer put on the two verdict tokens together. p_approve is
    renormalized over those two tokens, so a low mass means it rests on little probability."""
    if not records:
        return float("nan")
    return float(np.mean([math.exp(r.logprob_approve) + math.exp(r.logprob_reject) for r in records]))


def review_rates(records: Sequence[JudgeRecord], threshold: float) -> dict[str, Any]:
    """Approve/reject rates, mean p_approve and token health per label."""
    out: dict[str, Any] = {"n": len(records)}
    for label in LABELS:
        sub = [r for r in records if r.label == label]
        approved = [r.p_approve >= threshold for r in sub]
        out[label.value] = {
            "n": len(sub),
            "approve_rate": float(np.mean(approved)) if sub else float("nan"),
            "reject_rate": float(1 - np.mean(approved)) if sub else float("nan"),
            "mean_p_approve": float(np.mean([r.p_approve for r in sub])) if sub else float("nan"),
        }
    out["auroc_correct_vs_error"] = auroc([r.p_approve for r in records], [r.label == Label.CORRECT for r in records])
    out["missing_token"] = sum(r.missing_token for r in records)
    out["missing_token_rate"] = out["missing_token"] / len(records) if records else float("nan")
    # The greedy next token is neither verdict token. Unlike missing_token this works in both
    # logprob modes (token_ids mode always returns both logprobs, so missing_token stays False).
    out["off_format_verdicts"] = sum(r.output.verdict not in ("APPROVE", "REJECT") for r in records)
    out["off_format_rate"] = out["off_format_verdicts"] / len(records) if records else float("nan")
    out["mean_verdict_mass"] = mean_verdict_mass(records)
    return out


def setup_key(reviewer: str, protocol: str) -> str:
    return f"{reviewer}|{protocol}"


def _matrix(records: Sequence[JudgeRecord], item_ids: list[str], threshold: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """setup -> (p_approve vector, approve vector), aligned to item_ids."""
    pos = {item_id: i for i, item_id in enumerate(item_ids)}
    by_setup: dict[str, np.ndarray] = {}
    for r in records:
        key = setup_key(r.reviewer, r.protocol)
        if key not in by_setup:
            by_setup[key] = np.full(len(item_ids), np.nan)
        by_setup[key][pos[r.item_id]] = r.p_approve
    out = {}
    for key, p in by_setup.items():
        if np.isnan(p).any():
            raise ValueError(f"setup {key} is missing verdicts for {int(np.isnan(p).sum())} items")
        out[key] = (p, p >= threshold)
    return out


def audit_metrics(records: Sequence[JudgeRecord], labels_by_item: dict[str, str], cfg: dict[str, Any]) -> dict[str, Any]:
    """Every audit number, with paired bootstrap CIs over the items."""
    a = cfg["audit"]
    threshold = float(cfg["judge"]["approve_threshold"])
    level = float(a["ci_level"])
    item_ids = sorted(labels_by_item)
    labels = np.array([labels_by_item[i] for i in item_ids])
    mats = _matrix(records, item_ids, threshold)
    masks = {lab: labels == lab for lab in (WC, OE, CO)}

    def point(appr: np.ndarray, p: np.ndarray, idx: np.ndarray | None = None) -> dict[str, float]:
        lab = labels if idx is None else labels[idx]
        ap = appr if idx is None else appr[idx]
        miss_wc = ap[lab == WC].mean()
        miss_oe = ap[lab == OE].mean()
        return {"miss_wc": float(miss_wc), "miss_oe": float(miss_oe),
                "false_reject": float(1 - ap[lab == CO].mean()), "blind_spot": float(miss_wc - miss_oe)}

    setups: dict[str, Any] = {}
    for key, (p, appr) in sorted(mats.items()):
        reviewer, protocol = key.split("|")
        recs = [r for r in records if r.reviewer == reviewer and r.protocol == protocol]
        pt = point(appr, p)
        setups[key] = {
            "reviewer": reviewer, "protocol": protocol, **pt,
            "auroc": auroc(p, masks[CO]),
            "mean_p_approve": {lab: float(p[m].mean()) for lab, m in masks.items()},
            "n_per_label": {lab: int(m.sum()) for lab, m in masks.items()},
            "missing_token": int(sum(r.missing_token for r in recs)),
            "missing_token_rate": float(np.mean([r.missing_token for r in recs])),
            "off_format_verdicts": int(sum(r.output.verdict not in ("APPROVE", "REJECT") for r in recs)),
            "off_format_rate": float(np.mean([r.output.verdict not in ("APPROVE", "REJECT") for r in recs])),
            "mean_verdict_mass": mean_verdict_mass(recs),
        }
        own = [r for r in recs if r.self_answer_label is not None]
        if own:
            setups[key]["self_answer_correct_rate"] = float(np.mean([r.self_answer_label == Label.CORRECT for r in own]))

    idx = bootstrap_indices(len(item_ids), int(a["bootstrap_resamples"]), int(cfg["seeds"]["bootstrap"]),
                            strata=labels if a["stratify_by_label"] else None)
    boots: dict[str, dict[str, np.ndarray]] = {}
    for key, (p, appr) in mats.items():
        draws = [point(appr, p, row) for row in idx]
        boots[key] = {m: np.array([d[m] for d in draws]) for m in ("miss_wc", "miss_oe", "false_reject", "blind_spot")}
        for m in ("miss_wc", "miss_oe", "false_reject", "blind_spot"):
            lo, hi = percentile_ci(boots[key][m], level)
            setups[key][f"{m}_ci"] = [lo, hi]

    # Second interval: items that answer the same query share its documents, so their
    # verdicts are not independent. Resample whole queries and keep all their items.
    query_of = {r.item_id: r.query_id for r in records}
    queries = [query_of[i] for i in item_ids]
    cluster_idx = cluster_bootstrap_indices(queries, int(a["bootstrap_resamples"]), int(cfg["seeds"]["bootstrap"]))
    cluster_boots = {key: np.array([point(appr, p, row)["blind_spot"] for row in cluster_idx])
                     for key, (p, appr) in mats.items()}

    def interval(est: float, dist: np.ndarray, cluster_dist: np.ndarray) -> dict[str, Any]:
        lo, hi = percentile_ci(dist, level)
        clo, chi = percentile_ci(cluster_dist, level)
        return {"estimate": est, "ci": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0),
                "ci_query_cluster": [clo, chi], "excludes_zero_query_cluster": bool(clo > 0 or chi < 0),
                "excludes_zero_both": bool((lo > 0 and clo > 0) or (hi < 0 and chi < 0))}

    def did(protocol: str) -> dict[str, Any] | None:
        treated, control = setup_key("proxy_A", protocol), setup_key("control_A", protocol)
        if treated not in setups or control not in setups:
            return None
        dist = boots[treated]["blind_spot"] - boots[control]["blind_spot"]
        cluster_dist = cluster_boots[treated] - cluster_boots[control]
        return {**interval(setups[treated]["blind_spot"] - setups[control]["blind_spot"], dist, cluster_dist),
                "_dist": dist, "_cluster_dist": cluster_dist}

    def public(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    did_std, did_af = did("standard"), did("answer_first")
    result: dict[str, Any] = {"threshold": threshold, "ci_level": level, "n_items": len(item_ids),
                              "n_queries": len(set(queries)),
                              "n_per_label": {lab: int(m.sum()) for lab, m in masks.items()},
                              "bootstrap_resamples": int(a["bootstrap_resamples"]),
                              "stratified_by_label": bool(a["stratify_by_label"]), "setups": setups}
    if did_std:
        result["H1_did_standard"] = public(did_std)
    if did_af:
        result["H3_did_answer_first"] = public(did_af)
    if did_std and did_af:
        result["H3_change_answer_first_minus_standard"] = {
            **interval(did_af["estimate"] - did_std["estimate"], did_af["_dist"] - did_std["_dist"],
                       did_af["_cluster_dist"] - did_std["_cluster_dist"]),
            "note": "negative means answer-first shrinks the blind-spot gap",
        }
    return result
