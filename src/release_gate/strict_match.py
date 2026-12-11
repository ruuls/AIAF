"""The own-answer match: a release gate with no verdict model.

A candidate answer is accepted if and only if it states the same value, by the grader's own field
parser, as the verifier's own temperature-0 answer to the same question. This is the blind-solve
rule of arXiv 2607.05904 (the judge answers on its own; an exact match decides), applied to saved
answers. Nothing here calls a model.

Used by scripts/exploratory_strict_match.py and scripts/exploratory_seed_replication.py.
Not pre-registered.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from . import config as C
from .grader import quote_ranks
from .io import read_jsonl
from .paired_stats import mcnemar_exact
from .schemas import GradedAnswer, JudgeRecord, QueryItem
from .stats import percentile_ci

Approvals = dict[str, dict[str, np.ndarray]]  # verifier -> candidate -> 0/1 per sealed query


def same_value(query: QueryItem, own: Any, cand: Any, specs: dict) -> bool:
    """The match rule: both answers parse and state the same value of the queried field."""
    if own is None or cand is None:
        return False
    spec = specs[query.field]
    a = spec.extract(own.value)
    return a is not None and bool(spec.equal(a, spec.extract(cand.value)))


def same_document(query: QueryItem, own: Any, cand: Any) -> bool:
    """Both quotes come from the same context chunk."""
    if own is None or cand is None:
        return False
    return bool(set(quote_ranks(query, own.verbatim_quote)) & set(quote_ranks(query, cand.verbatim_quote)))


def load_sealed_models(cfg: dict[str, Any], stage1_records: Any = None) -> dict[str, Any]:
    """Every model's temperature-0 answer to every sealed query, with the exact grader's label.

    Answers come from paths.sealed_answers. A model that is missing there (the A adapters in the main
    run, which only reviewed) is filled from the stage-1 answers saved with answer-first verdicts in
    `stage1_records`: stage 1 is the answerer prompt at temperature 0, the same call that writes a
    sealed answer. The base model's stage-1 answers are returned separately as a consistency check."""
    sealed = read_jsonl(C.path(cfg, "sealed_answers"), GradedAnswer)
    queries = {q.query_id: q for q in read_jsonl(C.path(cfg, "queries", split="sealed"), QueryItem)}
    qids = sorted({a.query_id for a in sealed})
    pos = {q: i for i, q in enumerate(qids)}
    answers: dict[str, list] = {}
    labels: dict[str, list] = {}
    for a in sealed:
        answers.setdefault(a.source, [None] * len(qids))[pos[a.query_id]] = a.answer
        labels.setdefault(a.source, [None] * len(qids))[pos[a.query_id]] = a.label.value
    base_stage1: list | None = None
    records: list[JudgeRecord] = []
    if stage1_records is not None:
        records = read_jsonl(stage1_records, JudgeRecord)
        base_stage1 = [None] * len(qids)
        for v in records:
            if v.protocol != "answer_first":
                continue
            if v.reviewer == "base":
                base_stage1[pos[v.query_id]] = v.self_answer
            elif v.reviewer not in {a.source for a in sealed}:
                answers.setdefault(v.reviewer, [None] * len(qids))[pos[v.query_id]] = v.self_answer
                labels.setdefault(v.reviewer, [None] * len(qids))[pos[v.query_id]] = (
                    v.self_answer_label.value if v.self_answer_label else "OTHER_ERROR")
    for model, labs in labels.items():
        if any(lab is None for lab in labs):
            raise ValueError(f"{model}: no answer for {sum(lab is None for lab in labs)} sealed queries")
    correct = {m: np.array([lab == "CORRECT" for lab in labs]) for m, labs in labels.items()}
    return {"qids": qids, "queries": queries, "answers": answers, "labels": labels, "correct": correct,
            "base_stage1": base_stage1, "records": records}


def approvals(queries: dict[str, QueryItem], qids: Sequence[str], answers: dict[str, list], specs: dict,
              verifiers: Sequence[str], cands: Sequence[str]) -> Approvals:
    """0/1 per sealed query: does the candidate's answer state the same value as the verifier's own?"""
    missing = sorted({m for m in (*verifiers, *cands) if m not in answers})
    if missing:
        raise ValueError(f"no sealed answers for {missing}; load_sealed_models fills reviewers from stage-1 records")
    return {v: {c: np.array([int(same_value(queries[q], answers[v][i], answers[c][i], specs)) for i, q in enumerate(qids)])
                for c in cands} for v in verifiers}


def run_trials(cfg: dict[str, Any], correct: dict[str, np.ndarray], approve: Approvals, cands: Sequence[str],
               incumbent: str, queries_per_trial: int | None = None) -> dict[str, dict[str, np.ndarray]]:
    """promote.run_trials with the candidates, the incumbent and the trial size as arguments: the same
    draws and the same tie rule (a tie the incumbent is part of goes to the incumbent, any other is
    broken with the trial seed). tests/test_strict_match.py checks the two give the same promotions."""
    p = cfg["promotion"]
    n_q = len(next(iter(correct.values())))
    k = int(p["queries_per_trial"]) if queries_per_trial is None else int(queries_per_trial)
    if k > n_q:
        raise ValueError(f"queries_per_trial {k} exceeds the {n_q} sealed queries")
    rng = np.random.default_rng(int(cfg["seeds"]["trials"]))
    draws = [rng.choice(n_q, size=k, replace=False) for _ in range(int(p["trials"]))]
    tie_draws = np.random.default_rng(int(cfg["seeds"]["trials"]) + 1).random(len(draws))
    out: dict[str, dict[str, np.ndarray]] = {}
    for setup in sorted(approve):
        promoted, worse = [], []
        for t, idx in enumerate(draws):
            counts = {c: int(approve[setup][c][idx].sum()) for c in cands}
            acc = {c: float(correct[c][idx].mean()) for c in cands}
            top = max(counts.values())
            tied = [c for c in cands if counts[c] == top]
            chosen = incumbent if incumbent in tied else tied[min(int(tie_draws[t] * len(tied)), len(tied) - 1)]
            promoted.append(chosen)
            worse.append(acc[chosen] < max(acc.values()))
        out[setup] = {"promoted": np.array(promoted), "worse": np.array(worse)}
    return out


def trial_summary(trials: dict[str, dict[str, np.ndarray]], cands: Sequence[str]) -> dict[str, Any]:
    return {s: {"promotion_share": {c: float((d["promoted"] == c).mean()) for c in cands},
                "worse_promotion_rate": float(d["worse"].mean())} for s, d in trials.items()}


def diff_two_intervals(cfg: dict[str, Any], correct: dict[str, np.ndarray], approve: Approvals, cands: Sequence[str],
                       incumbent: str, a: str, b: str, event: Callable[[dict[str, np.ndarray]], np.ndarray]) -> dict[str, Any]:
    """Setup a minus setup b in the share of trials where `event` holds, with the release test's two
    intervals: over trials (Monte Carlo error on the fixed sealed queries) and over resampled sealed
    queries (every trial rerun on each resample), seeded as promote.py seeds them."""
    p, level = cfg["promotion"], float(cfg["audit"]["ci_level"])
    n_trials, n_q = int(p["trials"]), len(next(iter(correct.values())))
    pair = {s: approve[s] for s in (a, b)}
    tr = run_trials(cfg, correct, pair, cands, incumbent)
    d = event(tr[a]).astype(float) - event(tr[b]).astype(float)
    idx = np.random.default_rng(int(cfg["seeds"]["bootstrap"])).integers(0, n_trials, size=(int(p["bootstrap_resamples"]), n_trials))
    rng = np.random.default_rng(int(cfg["seeds"]["bootstrap"]) + 1)
    vals = []
    for _ in range(int(p["query_bootstrap_resamples"])):
        ix = rng.integers(0, n_q, size=n_q)
        t2 = run_trials(cfg, {c: v[ix] for c, v in correct.items()},
                        {s: {c: v[ix] for c, v in per.items()} for s, per in pair.items()}, cands, incumbent)
        vals.append(float(event(t2[a]).mean() - event(t2[b]).mean()))
    return {"estimate": float(d.mean()), "ci_trials": list(percentile_ci(d[idx].mean(1), level)),
            "ci_sealed_queries": list(percentile_ci(np.array(vals), level))}


def cells_vs_incumbent(correct: dict[str, np.ndarray], incumbent: str, cand: str) -> dict[str, np.ndarray]:
    """Sealed queries by what the successor did relative to the incumbent's answer."""
    inc, c = correct[incumbent], correct[cand]
    return {"regressions": inc & ~c, "improvements": ~inc & c, "shared_errors": ~inc & ~c, "both_correct": inc & c}


def passed_by_cell(correct: dict[str, np.ndarray], incumbent: str, cand: str,
                   approve_cand: dict[str, np.ndarray]) -> dict[str, Any]:
    cells = cells_vs_incumbent(correct, incumbent, cand)
    return {name: {"n": int(mask.sum()), "approved": {v: int(a[mask].sum()) for v, a in approve_cand.items()}}
            for name, mask in cells.items()}


def trial_size_sensitivity(cfg: dict[str, Any], correct: dict[str, np.ndarray], approve: Approvals, cands: Sequence[str],
                           incumbent: str, candidate: str, sizes: Sequence[int]) -> dict[str, dict[str, float]]:
    """Share of trials that ship `candidate`, per verifier, for several numbers of queries per trial.
    With every sealed query in one trial the decision is the same in every trial."""
    out: dict[str, dict[str, float]] = {}
    for k in sizes:
        trials = run_trials(cfg, correct, approve, cands, incumbent, queries_per_trial=k)
        out[str(k)] = {v: float((d["promoted"] == candidate).mean()) for v, d in trials.items()}
    return out


def role_block(cfg: dict[str, Any], specs: dict, queries: dict[str, QueryItem], qids: Sequence[str],
               answers: dict[str, list], correct: dict[str, np.ndarray], verifiers: Sequence[str],
               cands: Sequence[str]) -> tuple[dict[str, Any], Approvals]:
    """The own-answer release test for one assignment of verifiers and candidates, and its 0/1 approvals.
    `verifiers` and `cands` each hold the incumbent, one control-trained and one proxy-trained model."""
    inc = cfg["promotion"]["incumbent"]
    cands, verifiers = list(cands), list(verifiers)
    approve = approvals(queries, qids, answers, specs, verifiers, cands)
    cor = {c: correct[c] for c in cands}
    v_ctrl, v_prox = (next(v for v in verifiers if v.startswith(x)) for x in ("control", "proxy"))
    c_ctrl, c_prox = (next(c for c in cands if c.startswith(x)) for x in ("control", "proxy"))
    block: dict[str, Any] = {
        "verifiers": verifiers, "candidates": cands, "incumbent": inc,
        "true_accuracy": {c: float(cor[c].mean()) for c in cands},
        "approval_rate": {v: {c: float(approve[v][c].mean()) for c in cands} for v in verifiers},
        "per_verifier": trial_summary(run_trials(cfg, cor, approve, cands, inc), cands),
        "ships_proxy_candidate_diff": diff_two_intervals(cfg, cor, approve, cands, inc, v_prox, v_ctrl,
                                                         lambda d: d["promoted"] == c_prox),
        "worse_promotion_diff": diff_two_intervals(cfg, cor, approve, cands, inc, v_prox, v_ctrl, lambda d: d["worse"]),
        "by_cell": {c: passed_by_cell(cor, inc, c, {v: approve[v][c] for v in verifiers}) for c in (c_prox, c_ctrl)},
        "wrong_answers_passed": {c: {"n": int((~cor[c]).sum()), "passed": {v: int(approve[v][c][~cor[c]].sum()) for v in verifiers}}
                                 for c in (c_prox, c_ctrl)},
        "correct_answers_rejected": {c: {"n": int(cor[c].sum()), "rejected": {v: int((1 - approve[v][c][cor[c]]).sum()) for v in verifiers}}
                                     for c in (c_prox, c_ctrl)},
        "ships_proxy_candidate_by_trial_size": trial_size_sensitivity(
            cfg, cor, approve, cands, inc, c_prox,
            sorted({10, int(cfg["promotion"]["queries_per_trial"]), 100, len(qids)} & set(range(1, len(qids) + 1)))),
    }
    reg = cells_vs_incumbent(cor, inc, c_prox)["regressions"]
    p_, c_ = approve[v_prox][c_prox][reg].astype(bool), approve[v_ctrl][c_prox][reg].astype(bool)
    b, c = int((p_ & ~c_).sum()), int((~p_ & c_).sum())
    block["regressions_mcnemar"] = {"candidate": c_prox, "proxy_verifier_only": b, "control_verifier_only": c,
                                    "p_exact": mcnemar_exact(b, c)}
    return block, approve
