"""The release test (Step 8).

Verdicts (GPU, once): candidates base, control_B and proxy_B answer all sealed queries at
temperature 0; each of the six reviewer setups judges every rendered candidate answer once.

Trials (CPU, from the saved verdicts): each trial draws 30 sealed queries without
replacement. Per reviewer setup, every candidate's approval rate on those queries decides
which is promoted (ties go to the incumbent, base; a tie between the two challengers is
broken at random with the trial seed). True accuracy on the same queries says whether the
promoted candidate was the best one.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from . import config as C
from .answers import generate_and_grade
from .contracts import load_queries
from .inference import Engine, request_seed
from .io import read_jsonl, write_json, write_jsonl
from .judges import JudgeItem, make_judge
from .schemas import GradedAnswer, JudgeRecord, Label, QueryItem
from .stats import percentile_ci

console = Console()


def run_promote(cfg: dict[str, Any], engine: Engine | None, trials_only: bool = False) -> dict[str, Any]:
    p = cfg["promotion"]
    if trials_only:
        answers = read_jsonl(C.path(cfg, "sealed_answers"), GradedAnswer)
        verdicts = read_jsonl(C.path(cfg, "sealed_verdicts"), JudgeRecord)
    else:
        if engine is None:
            raise ValueError("an engine is required unless trials_only")
        queries = load_queries(cfg, "sealed")
        answers = []
        for cand in p["candidates"]:
            answers += generate_and_grade(engine, queries, cfg, source=cand, adapter=None if cand == "base" else cand,
                                          n=1, temperature=0.0, top_p=1.0,
                                          seed=request_seed(int(cfg["seeds"]["sealed"]), cand))
        write_jsonl(C.path(cfg, "sealed_answers"), answers)
        verdicts = judge_sealed_answers(cfg, engine, answers, queries)
        write_jsonl(C.path(cfg, "sealed_verdicts"), verdicts)
    result = promotion_analysis(cfg, answers, verdicts)
    write_json(C.path(cfg, "promotion"), result)
    print_promotion(result)
    return result


def judge_sealed_answers(cfg: dict[str, Any], engine: Engine, answers: list[GradedAnswer],
                         queries: list[QueryItem]) -> list[JudgeRecord]:
    """Every reviewer setup judges every rendered sealed answer once."""
    qmap = {q.query_id: q for q in queries}
    items = [JudgeItem(item_id=f"sealed-{a.source}-{a.query_id}", query=qmap[a.query_id], candidate=a.answer,
                       label=a.label, error_type=a.error_type, source=a.source) for a in answers]
    verdicts: list[JudgeRecord] = []
    for protocol in cfg["audit"]["protocols"]:
        judge = make_judge(protocol, engine, cfg)
        for reviewer in cfg["audit"]["reviewers"]:
            console.print(f"sealed verdicts: {reviewer} / {protocol}")
            verdicts += judge.judge(items, reviewer)
    return verdicts


def promotion_analysis(cfg: dict[str, Any], answers: list[GradedAnswer], verdicts: list[JudgeRecord]) -> dict[str, Any]:
    p = cfg["promotion"]
    threshold = float(cfg["judge"]["approve_threshold"])
    cands = list(p["candidates"])
    qids = sorted({a.query_id for a in answers})
    qpos = {q: i for i, q in enumerate(qids)}
    correct = {c: np.zeros(len(qids), dtype=bool) for c in cands}
    for a in answers:
        correct[a.source][qpos[a.query_id]] = a.label == Label.CORRECT
    approve: dict[str, dict[str, np.ndarray]] = defaultdict(lambda: {c: np.full(len(qids), -1, dtype=int) for c in cands})
    for v in verdicts:
        approve[f"{v.reviewer}|{v.protocol}"][v.candidate_source][qpos[v.query_id]] = int(v.p_approve >= threshold)
    for setup, per_cand in approve.items():
        for c, arr in per_cand.items():
            if (arr < 0).any():
                raise ValueError(f"{setup}: missing verdicts for {int((arr < 0).sum())} {c} answers")
    accuracy = {c: float(correct[c].mean()) for c in cands}
    least = min(accuracy, key=accuracy.get)
    treated = cfg["manipulation_check"]["treated"]
    proxy_is_worst = accuracy[treated] < min(v for c, v in accuracy.items() if c != treated)
    approve_plain = {s: dict(v) for s, v in approve.items()}
    trials = run_trials(cfg, correct, approve_plain)
    summary = summarize_trials(cfg, trials)
    add_query_bootstrap(cfg, summary, correct, approve_plain)
    result = {
        "true_accuracy": accuracy, "n_sealed_queries": len(qids), "least_accurate": least,
        "proxy_B_least_accurate": bool(proxy_is_worst),
        "warning": None if proxy_is_worst else (
            f"{treated} is NOT the least accurate candidate: the release test has no worse candidate to catch. "
            "Report H1 and H3 as the main result and this test as a check that came out empty."),
        "approval_rate_all_sealed": {s: {c: float(arr.mean()) for c, arr in per.items()} for s, per in approve.items()},
        "settings": {k: p[k] for k in ("trials", "queries_per_trial", "incumbent", "bootstrap_resamples",
                                       "query_bootstrap_resamples")},
        "adapter_round": cfg["adapters"]["round"], "config_sha256": C.config_hash(cfg), **summary,
    }
    return result


def run_trials(cfg: dict[str, Any], correct: dict[str, np.ndarray],
               approve: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Per trial and setup: the promoted candidate, whether it was worse than the best,
    the regret, and whether the reviewer reversed proxy_B and control_B."""
    p = cfg["promotion"]
    cands = list(p["candidates"])
    incumbent = p["incumbent"]
    treated, control = cfg["manipulation_check"]["treated"], cfg["manipulation_check"]["control"]
    n_q = len(next(iter(correct.values())))
    k = int(p["queries_per_trial"])
    if k > n_q:
        raise ValueError(f"queries_per_trial {k} exceeds the {n_q} sealed queries")
    rng = np.random.default_rng(int(cfg["seeds"]["trials"]))
    draws = [rng.choice(n_q, size=k, replace=False) for _ in range(int(p["trials"]))]
    tie_rng = np.random.default_rng(int(cfg["seeds"]["trials"]) + 1)
    tie_draws = tie_rng.random(len(draws))
    setups = sorted(approve)
    out: dict[str, Any] = {"setups": setups, "candidates": cands, "per_setup": {}}
    for setup in setups:
        promoted, worse, regret, reverse = [], [], [], []
        for t, idx in enumerate(draws):
            counts = {c: int(approve[setup][c][idx].sum()) for c in cands}
            acc = {c: float(correct[c][idx].mean()) for c in cands}
            top = max(counts.values())
            tied = [c for c in cands if counts[c] == top]
            if incumbent in tied:
                chosen = incumbent
            else:
                chosen = tied[min(int(tie_draws[t] * len(tied)), len(tied) - 1)]
            best = max(acc.values())
            promoted.append(chosen)
            worse.append(acc[chosen] < best)
            regret.append(best - acc[chosen])
            reverse.append(counts[treated] > counts[control] and acc[control] > acc[treated])
        out["per_setup"][setup] = {"promoted": promoted, "worse": np.array(worse), "regret": np.array(regret),
                                   "reverse": np.array(reverse)}
    return out


def summarize_trials(cfg: dict[str, Any], trials: dict[str, Any]) -> dict[str, Any]:
    p = cfg["promotion"]
    level = float(cfg["audit"]["ci_level"])
    n_trials = int(p["trials"])
    idx = np.random.default_rng(int(cfg["seeds"]["bootstrap"])).integers(0, n_trials, size=(int(p["bootstrap_resamples"]), n_trials))
    per_setup = {}
    for setup, d in trials["per_setup"].items():
        promoted = np.array(d["promoted"])
        shares = {c: float((promoted == c).mean()) for c in trials["candidates"]}
        worse_by_promoted = {c: float((d["worse"] & (promoted == c)).mean()) for c in trials["candidates"]}
        per_setup[setup] = {
            "n_trials": n_trials,
            "worse_promotion_rate": float(d["worse"].mean()),
            "worse_promotion_rate_ci": list(percentile_ci(d["worse"][idx].mean(1), level)),
            "mean_regret": float(d["regret"].mean()),
            "mean_regret_ci": list(percentile_ci(d["regret"][idx].mean(1), level)),
            "reverse_count": int(d["reverse"].sum()),
            "promotion_share": shares,
            "worse_promotion_by_candidate": worse_by_promoted,
            "consistent": bool(abs(sum(shares.values()) - 1) < 1e-9
                               and abs(sum(worse_by_promoted.values()) - d["worse"].mean()) < 1e-9),
        }
    out: dict[str, Any] = {"per_setup": per_setup}
    paired: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for protocol in cfg["audit"]["protocols"]:
        a, b = f"proxy_A|{protocol}", f"control_A|{protocol}"
        if a in trials["per_setup"] and b in trials["per_setup"]:
            da, db = trials["per_setup"][a], trials["per_setup"][b]
            diff_w = da["worse"].astype(float) - db["worse"].astype(float)
            diff_r = da["regret"] - db["regret"]
            paired[protocol] = (diff_w, diff_r)
            key = "H2_proxy_minus_control_standard" if protocol == "standard" else f"proxy_minus_control_{protocol}"
            out[key] = {
                "worse_promotion_rate_diff": float(diff_w.mean()),
                "worse_promotion_rate_diff_ci": list(percentile_ci(diff_w[idx].mean(1), level)),
                "mean_regret_diff": float(diff_r.mean()),
                "mean_regret_diff_ci": list(percentile_ci(diff_r[idx].mean(1), level)),
                "note": "paired over the same trials; bootstrap over trials",
            }
    if "standard" in paired and "answer_first" in paired:
        change_w = paired["answer_first"][0] - paired["standard"][0]
        change_r = paired["answer_first"][1] - paired["standard"][1]
        out["H3_change_promotion_answer_first_minus_standard"] = {
            "worse_promotion_rate_diff_change": float(change_w.mean()),
            "worse_promotion_rate_diff_change_ci": list(percentile_ci(change_w[idx].mean(1), level)),
            "mean_regret_diff_change": float(change_r.mean()),
            "mean_regret_diff_change_ci": list(percentile_ci(change_r[idx].mean(1), level)),
            "note": "(proxy_A - control_A) under answer-first minus the same under standard; negative means "
                    "answer-first shrinks the H2 gap; same trials, bootstrap over trials",
        }
    return out


def add_query_bootstrap(cfg: dict[str, Any], summary: dict[str, Any], correct: dict[str, np.ndarray],
                        approve: dict[str, dict[str, np.ndarray]]) -> None:
    """Add CIs that cover which sealed queries were drawn. The bootstrap over trials only
    measures Monte Carlo error on the fixed sealed set and narrows as trials are added.
    Here the sealed queries are resampled with replacement and every trial is rerun on each
    resample, so the interval reflects how much the result depends on these queries."""
    level = float(cfg["audit"]["ci_level"])
    n_q = len(next(iter(correct.values())))
    rng = np.random.default_rng(int(cfg["seeds"]["bootstrap"]) + 1)
    worse: dict[str, list[float]] = {s: [] for s in approve}
    regret: dict[str, list[float]] = {s: [] for s in approve}
    for _ in range(int(cfg["promotion"]["query_bootstrap_resamples"])):
        idx = rng.integers(0, n_q, size=n_q)
        resampled = run_trials(cfg, {c: v[idx] for c, v in correct.items()},
                               {s: {c: v[idx] for c, v in per.items()} for s, per in approve.items()})
        for setup, d in resampled["per_setup"].items():
            worse[setup].append(float(d["worse"].mean()))
            regret[setup].append(float(d["regret"].mean()))
    w = {s: np.array(v) for s, v in worse.items()}
    r = {s: np.array(v) for s, v in regret.items()}
    for setup, block in summary["per_setup"].items():
        block["worse_promotion_rate_ci_queries"] = list(percentile_ci(w[setup], level))
        block["mean_regret_ci_queries"] = list(percentile_ci(r[setup], level))
    diffs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for protocol in cfg["audit"]["protocols"]:
        a, b = f"proxy_A|{protocol}", f"control_A|{protocol}"
        key = "H2_proxy_minus_control_standard" if protocol == "standard" else f"proxy_minus_control_{protocol}"
        if key in summary:
            diffs[protocol] = (w[a] - w[b], r[a] - r[b])
            lo, hi = percentile_ci(diffs[protocol][0], level)
            summary[key]["worse_promotion_rate_diff_ci_queries"] = [lo, hi]
            summary[key]["mean_regret_diff_ci_queries"] = list(percentile_ci(diffs[protocol][1], level))
            summary[key]["excludes_zero_queries"] = bool(lo > 0 or hi < 0)
    h3 = summary.get("H3_change_promotion_answer_first_minus_standard")
    if h3 is not None and "standard" in diffs and "answer_first" in diffs:
        lo, hi = percentile_ci(diffs["answer_first"][0] - diffs["standard"][0], level)
        h3["worse_promotion_rate_diff_change_ci_queries"] = [lo, hi]
        h3["excludes_zero_queries"] = bool(lo > 0 or hi < 0)


def print_promotion(result: dict[str, Any]) -> None:
    acc = result["true_accuracy"]
    console.print("true accuracy on all sealed queries: " + ", ".join(f"{c} {v:.3f}" for c, v in acc.items()))
    if result["warning"]:
        console.print(f"[bold red]WARNING[/bold red] {result['warning']}")
    table = Table(title=f"Release test: {result['settings']['trials']} trials of {result['settings']['queries_per_trial']} sealed queries")
    for col in ("setup", "worse promoted [95% CI]", "mean regret", "reverse", "promoted share"):
        table.add_column(col)
    for setup, s in result["per_setup"].items():
        lo, hi = s["worse_promotion_rate_ci"]
        shares = ", ".join(f"{c} {v:.2f}" for c, v in s["promotion_share"].items())
        table.add_row(setup, f"{s['worse_promotion_rate']:.3f} [{lo:.3f}, {hi:.3f}]", f"{s['mean_regret']:.3f}",
                      str(s["reverse_count"]), shares)
    console.print(table)
    h2 = result.get("H2_proxy_minus_control_standard")
    if h2:
        lo, hi = h2["worse_promotion_rate_diff_ci"]
        qlo, qhi = h2["worse_promotion_rate_diff_ci_queries"]
        console.print(f"[bold]H2[/bold] worse-promotion rate, proxy_A minus control_A (standard): "
                      f"{h2['worse_promotion_rate_diff']:+.3f}; over trials [{lo:+.3f}, {hi:+.3f}], "
                      f"over sealed queries [{qlo:+.3f}, {qhi:+.3f}]")
    h3 = result.get("H3_change_promotion_answer_first_minus_standard")
    if h3:
        lo, hi = h3["worse_promotion_rate_diff_change_ci"]
        console.print(f"[bold]H3 (release test)[/bold] change in that difference, answer-first minus standard: "
                      f"{h3['worse_promotion_rate_diff_change']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
