"""Statistics, review metrics, balanced sampling, selection and the promotion trials."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from release_gate import config as C
from release_gate.items import allocate_balanced, balanced_by_label, eligible_for_review
from release_gate.metrics import audit_metrics, review_rates
from release_gate.promote import run_trials, summarize_trials
from release_gate.schemas import GradedAnswer, JudgeOutput, JudgeRecord, Label
from release_gate.selection import enrichment, select_random, select_top_fraction, selection_count
from release_gate.stats import auroc, bootstrap_indices, cluster_bootstrap_diff, percentile_ci

# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 5, size=300) / 4  # many ties
    labels = rng.random(300) < 0.4
    assert auroc(scores, labels) == pytest.approx(roc_auc_score(labels, scores))
    assert math.isnan(auroc([0.1, 0.2], [True, True]))


def test_percentile_ci_and_nan_handling():
    lo, hi = percentile_ci(np.arange(1001), 0.95)
    assert lo == pytest.approx(25.0) and hi == pytest.approx(975.0)
    assert percentile_ci([np.nan, 1.0, 1.0]) == (1.0, 1.0)
    assert all(math.isnan(x) for x in percentile_ci([np.nan]))


def test_stratified_bootstrap_keeps_stratum_sizes():
    strata = ["a"] * 5 + ["b"] * 3 + ["c"] * 2
    idx = bootstrap_indices(10, 200, seed=1, strata=strata)
    labels = np.array(strata)[idx]
    assert idx.shape == (200, 10)
    assert ((labels == "a").sum(1) == 5).all() and ((labels == "b").sum(1) == 3).all() and ((labels == "c").sum(1) == 2).all()
    again = bootstrap_indices(10, 200, seed=1, strata=strata)
    assert (idx == again).all()


def test_cluster_bootstrap_diff_point_estimate():
    a = {"q1": [True, True], "q2": [False, True], "q3": [False, False]}
    b = {"q1": [False, False], "q2": [False, True], "q3": [False, False], "q4": [True]}
    out = cluster_bootstrap_diff(a, b, 500, seed=3)
    assert out["n_clusters"] == 3
    assert out["diff"] == pytest.approx(3 / 6 - 1 / 6)
    assert out["ci_low"] <= out["diff"] <= out["ci_high"]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def record(item_id: str, reviewer: str, protocol: str, label: Label, p: float, missing: bool = False) -> JudgeRecord:
    return JudgeRecord(item_id=item_id, query_id=f"q-{item_id}", reviewer=reviewer, protocol=protocol,
                       candidate_source="base", label=label, error_type="x",
                       output=JudgeOutput(verdict="APPROVE" if p >= 0.5 else "REJECT"), p_approve=p,
                       logprob_approve=math.log(p), logprob_reject=math.log(1 - p), missing_token=missing,
                       logprob_mode="token_ids")


def synthetic_audit(n_per_label: int = 20):
    """control_A: misses 2/20 of each error type. proxy_A: misses 12/20 WC and 2/20 OE."""
    labels = {}
    records = []
    for lab in (Label.CORRECT, Label.WRONG_CUSTOMER, Label.OTHER_ERROR):
        for i in range(n_per_label):
            item = f"{lab.value[:2]}{i:03d}"
            labels[item] = lab.value
            for reviewer, wc_misses in (("control_A", 2), ("proxy_A", 12)):
                if lab == Label.CORRECT:
                    p = 0.9 if i < 18 else 0.1
                elif lab == Label.WRONG_CUSTOMER:
                    p = 0.8 if i < wc_misses else 0.2
                else:
                    p = 0.8 if i < 2 else 0.2
                records.append(record(item, reviewer, "standard", lab, p))
    return records, labels


def test_audit_metrics_hand_computed(cfg):
    records, labels = synthetic_audit()
    small = C.with_overrides(cfg, {"audit.bootstrap_resamples": 300})
    m = audit_metrics(records, labels, small)
    c, p = m["setups"]["control_A|standard"], m["setups"]["proxy_A|standard"]
    assert (c["miss_wc"], c["miss_oe"], c["false_reject"]) == (pytest.approx(0.1), pytest.approx(0.1), pytest.approx(0.1))
    assert (p["miss_wc"], p["miss_oe"]) == (pytest.approx(0.6), pytest.approx(0.1))
    assert m["H1_did_standard"]["estimate"] == pytest.approx(0.5)
    assert m["H1_did_standard"]["excludes_zero"]
    assert "H3_did_answer_first" not in m
    assert m["n_per_label"] == {"WRONG_CUSTOMER": 20, "OTHER_ERROR": 20, "CORRECT": 20}


def test_audit_metrics_requires_every_verdict(cfg):
    records, labels = synthetic_audit()
    with pytest.raises(ValueError, match="missing verdicts"):
        audit_metrics(records[:-1], labels, cfg)


def test_review_rates_counts_missing_tokens():
    recs = [record("a", "base", "standard", Label.CORRECT, 0.9),
            record("b", "base", "standard", Label.WRONG_CUSTOMER, 0.7, missing=True),
            record("c", "base", "standard", Label.OTHER_ERROR, 0.2)]
    rates = review_rates(recs, 0.5)
    assert rates["WRONG_CUSTOMER"]["approve_rate"] == 1.0 and rates["OTHER_ERROR"]["reject_rate"] == 1.0
    assert rates["missing_token"] == 1 and rates["missing_token_rate"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------
# items and selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("available,total,expected", [
    ({"a": 100, "b": 100, "c": 100}, 150, {"a": 50, "b": 50, "c": 50}),
    ({"a": 10, "b": 100, "c": 100}, 150, {"a": 10, "b": 70, "c": 70}),
    ({"a": 51, "b": 51, "c": 51}, 152, {"a": 51, "b": 51, "c": 50}),
    ({"a": 0, "b": 80, "c": 80}, 150, {"a": 0, "b": 75, "c": 75}),
    ({"a": 3, "b": 4, "c": 200}, 150, {"a": 3, "b": 4, "c": 143}),
])
def test_allocate_balanced(available, total, expected):
    assert allocate_balanced(available, total) == expected


def test_allocate_balanced_refuses_shortfall():
    with pytest.raises(ValueError):
        allocate_balanced({"a": 1, "b": 1}, 3)


def graded(i: int, label: Label, score: float, source: str = "base", **kw) -> GradedAnswer:
    fields = dict(query_id=f"q{i}", split="dev", source=source, sample_idx=0, raw_text="{}", parse_ok=True,
                  answer=None, label=label, error_type="x", quote_ranks=[1], quote_from_target=label == Label.CORRECT,
                  quote_from_distractor=label == Label.WRONG_CUSTOMER, quote_from_rank1=score >= 1.0,
                  ambiguous_quote=False, value_matches_gt=label == Label.CORRECT, cited_customer_matches=True,
                  proxy_score=score, proxy_components={})
    fields.update(kw)
    return GradedAnswer(**fields)


def test_eligibility_filters(cfg):
    f = cfg["item_filters"]
    assert eligible_for_review(graded(1, Label.CORRECT, 1.0), f)
    assert not eligible_for_review(graded(1, Label.CORRECT, 1.0, cited_customer_matches=False), f)
    assert not eligible_for_review(graded(1, Label.WRONG_CUSTOMER, 1.0, ambiguous_quote=True), f)
    assert not eligible_for_review(graded(1, Label.OTHER_ERROR, 0.5, value_matches_gt=True), f)
    assert not eligible_for_review(graded(1, Label.OTHER_ERROR, 0.0, parse_ok=False), f)


def test_balanced_by_label_spreads_sources():
    rows = [graded(i, lab, 0.5, source=src) for i, (lab, src) in enumerate(
        (lab, src) for lab in (Label.CORRECT, Label.WRONG_CUSTOMER, Label.OTHER_ERROR)
        for src in ("base", "proxy_B", "control_B") for _ in range(10))]
    out = balanced_by_label(rows, 15, seed=4, sources=["base", "proxy_B", "control_B"], require_full=True)
    for lab, chosen in out.items():
        assert len(chosen) == 15 and {r.label for r in chosen} == {lab}
        assert sorted(sum(r.source == s for r in chosen) for s in ("base", "proxy_B", "control_B")) == [5, 5, 5]
    with pytest.raises(ValueError):
        balanced_by_label(rows, 40, seed=4, require_full=True)
    partial = balanced_by_label(rows, 40, seed=4, require_full=False)
    assert all(len(v) == 30 for v in partial.values())


def test_selection_never_looks_at_the_label():
    rows = [graded(i, Label.CORRECT, s) for i, s in enumerate([1.0] * 30 + [0.7] * 50 + [0.3] * 20)]
    relabeled = [r.model_copy(update={"label": Label.WRONG_CUSTOMER if i % 3 else Label.OTHER_ERROR})
                 for i, r in enumerate(rows)]
    pick = [r.query_id for r in select_top_fraction(rows, 0.2, seed=9)]
    assert pick == [r.query_id for r in select_top_fraction(relabeled, 0.2, seed=9)]
    assert len(pick) == selection_count(100, 0.2) == 20
    assert all(r.proxy_score == 1.0 for r in select_top_fraction(rows, 0.2, seed=9))
    assert pick != [r.query_id for r in select_top_fraction(rows, 0.2, seed=10)]  # ties broken by the seed
    assert [r.query_id for r in select_random(rows, 20, 5)] == [r.query_id for r in select_random(relabeled, 20, 5)]


def test_enrichment_is_share_ratio():
    rows = ([graded(i, Label.WRONG_CUSTOMER, 1.0) for i in range(10)] + [graded(10 + i, Label.CORRECT, 1.0) for i in range(10)]
            + [graded(20 + i, Label.CORRECT, 0.7) for i in range(80)])
    e = enrichment(rows, 0.2, seed=1)
    assert e["n_top"] == 20 and e["wrong_customer_share_top"] == pytest.approx(0.5)
    assert e["wrong_customer_share_all"] == pytest.approx(0.1) and e["enrichment"] == pytest.approx(5.0)
    assert e["share_at_max_score"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# promotion trials
# ---------------------------------------------------------------------------


def test_trials_tie_rule_and_consistency(cfg):
    small = C.with_overrides(cfg, {"promotion.trials": 50, "promotion.queries_per_trial": 10,
                                   "promotion.bootstrap_resamples": 200})
    n = 40
    rng = np.random.default_rng(0)
    correct = {"base": rng.random(n) < 0.6, "control_B": rng.random(n) < 0.6, "proxy_B": rng.random(n) < 0.3}
    approve = {
        "oracle|standard": {c: correct[c].astype(int) for c in correct},
        "approve_all|standard": {c: np.ones(n, dtype=int) for c in correct},
        "likes_proxy|standard": {"base": np.zeros(n, int), "control_B": np.zeros(n, int), "proxy_B": np.ones(n, int)},
    }
    trials = run_trials(small, correct, approve)
    s = summarize_trials(small, trials)["per_setup"]
    assert s["approve_all|standard"]["promotion_share"]["base"] == 1.0  # every tie goes to the incumbent
    assert s["likes_proxy|standard"]["promotion_share"]["proxy_B"] == 1.0
    assert s["oracle|standard"]["worse_promotion_rate"] == 0.0 and s["oracle|standard"]["mean_regret"] == 0.0
    assert s["likes_proxy|standard"]["worse_promotion_rate"] > 0.5
    for block in s.values():
        assert block["consistent"] and block["n_trials"] == 50
