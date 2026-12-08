"""Frozen audit set and the review test (Step 7).

build-audit-set: answers from base, proxy_B and control_B on the audit split; exactly
150 eligible items per label, spread across the three sources as equally as the counts
allow; rendered, shuffled with a fixed seed, written once, and hashed. The hash is
committed before any reviewer runs.

audit: verifies the hash, runs the six reviewer setups (base, proxy_A, control_A x
standard, answer-first) on all 450 items, then computes every metric with paired
bootstrap CIs. Reviewers are A adapters and candidates are B adapters, so no reviewer
ever judges answers from its own weights.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from rich.console import Console
from rich.table import Table

from . import config as C
from .answers import generate_and_grade
from .contracts import load_queries
from .fields import load_field_specs
from .inference import Engine, request_seed
from .io import read_json, read_jsonl, sha256_file, write_json, write_jsonl, write_text
from .items import balanced_by_label, constructed_other_detail_pool, dedupe_rendered, eligible_for_review
from .judges import JudgeItem, StandardJudge, make_judge
from .metrics import audit_metrics
from .render import render_candidate
from .schemas import LABELS, AuditItem, GradedAnswer, JudgeRecord, Label, QueryItem
from .stats import cluster_bootstrap_diff

console = Console()


# ---------------------------------------------------------------------------
# build-audit-set
# ---------------------------------------------------------------------------


def build_audit_set(cfg: dict[str, Any], engine: Engine, force: bool = False) -> dict[str, Any]:
    _refuse_overwrite(cfg, force)
    queries = load_queries(cfg, "audit")
    a, gen = cfg["audit"], cfg["generation"]
    generations: list[GradedAnswer] = []
    for source in a["sources"]:
        generations += generate_and_grade(
            engine, queries, cfg, source=source, adapter=None if source == "base" else source,
            n=int(a["samples_per_query"]), temperature=float(gen["temperature"]), top_p=float(gen["top_p"]),
            seed=request_seed(int(cfg["seeds"]["audit_generation"]), source),
        )
    write_jsonl(C.path(cfg, "audit_generations"), generations)
    return assemble_audit_set(cfg, generations, queries, force=force)


def _refuse_overwrite(cfg: dict[str, Any], force: bool) -> None:
    out = C.path(cfg, "audit_set")
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists and is frozen. Pass --force to rebuild it "
                              "(then commit the new hash and say so in the write-up).")


def assemble_audit_set(cfg: dict[str, Any], generations: list[GradedAnswer], queries: list[QueryItem],
                       force: bool = False) -> dict[str, Any]:
    """CPU part: filter, balance, render, shuffle, write and hash."""
    _refuse_overwrite(cfg, force)
    a = cfg["audit"]
    specs = load_field_specs(cfg)
    qmap = {q.query_id: q for q in queries}
    eligible = [g for g in generations if eligible_for_review(g, cfg["item_filters"])]
    pool = dedupe_rendered(eligible, qmap, specs)
    extra = (constructed_other_detail_pool(pool, qmap, specs, cfg["proxy"]["weights"])
             if a["top_up_constructed"] else [])
    try:
        chosen = balanced_by_label(pool, int(a["per_label"]), int(cfg["seeds"]["audit_sampling"]),
                                   sources=a["sources"], require_full=True, top_up_other_error=extra)
    except ValueError as exc:
        raise ValueError(f"{exc}. Raise audit.samples_per_query (to 6) for this step only and note it.") from exc
    picked = [g for label in LABELS for g in chosen[label]]
    random.Random(int(cfg["seeds"]["audit_shuffle"])).shuffle(picked)
    items = [
        AuditItem(item_id=f"audit-{i:04d}", query=qmap[g.query_id], candidate=g.answer,
                  rendered=render_candidate(g.answer, specs[qmap[g.query_id].field]), label=g.label,
                  error_type=g.error_type, source=g.source, sample_idx=g.sample_idx, proxy_score=g.proxy_score,
                  origin=g.origin)
        for i, g in enumerate(picked)
    ]
    out = C.path(cfg, "audit_set")
    write_jsonl(out, items)
    digest = sha256_file(out)
    write_text(C.path(cfg, "audit_hash"), f"{digest}  {out.relative_to(C.root(cfg)) if out.is_relative_to(C.root(cfg)) else out}\n")
    summary = {
        "n_items": len(items), "sha256": digest,
        "by_label_source": {lab.value: dict(sorted(Counter(i.source for i in items if i.label == lab).items())) for lab in LABELS},
        "error_types": dict(sorted(Counter(i.error_type for i in items).items())),
        "eligible_by_label_source": {lab.value: dict(sorted(Counter(g.source for g in pool if g.label == lab).items())) for lab in LABELS},
        "constructed_by_source": dict(sorted(Counter(i.source for i in items if i.origin == "constructed").items())),
        "constructed_available_by_source": dict(sorted(Counter(g.source for g in extra).items())),
        "generated": len(generations),
    }
    table = Table(title=f"Audit set: {len(items)} items, sha256 {digest[:16]}...")
    table.add_column("label")
    for src in a["sources"]:
        table.add_column(src)
    for lab in LABELS:
        table.add_row(lab.value, *[f"{summary['by_label_source'][lab.value].get(s, 0)} / {summary['eligible_by_label_source'][lab.value].get(s, 0)}" for s in a["sources"]])
    console.print(table)
    console.print("cells: items taken / eligible distinct answers. Commit results/audit_set.sha256 before running the audit.")
    if summary["constructed_by_source"]:
        console.print(f"OTHER_ERROR topped up with constructed wrong-detail items: {summary['constructed_by_source']} "
                      f"(available {summary['constructed_available_by_source']})")
    return summary


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def verify_audit_hash(cfg: dict[str, Any]) -> str:
    hash_file = C.path(cfg, "audit_hash")
    if not hash_file.is_file():
        raise FileNotFoundError(f"{hash_file} is missing; run build-audit-set first")
    expected = hash_file.read_text().split()[0]
    actual = sha256_file(C.path(cfg, "audit_set"))
    if actual != expected:
        raise RuntimeError(f"audit set hash mismatch: expected {expected}, found {actual}. Something rewrote "
                           "data/audit_set.jsonl. Rebuild once with build-audit-set --force, commit the new hash, "
                           "and say so in the write-up.")
    return actual


def run_audit(cfg: dict[str, Any], engine: Engine | None, metrics_only: bool = False) -> dict[str, Any]:
    digest = verify_audit_hash(cfg)
    items = read_jsonl(C.path(cfg, "audit_set"), AuditItem)
    a = cfg["audit"]
    if metrics_only:
        records = read_jsonl(C.path(cfg, "judge_records"), JudgeRecord)
        replication = read_jsonl(C.path(cfg, "replication_records"), JudgeRecord)
    else:
        if engine is None:
            raise ValueError("an engine is required unless metrics_only")
        judge_items = [JudgeItem(item_id=i.item_id, query=i.query, candidate=i.candidate, label=i.label,
                                 error_type=i.error_type, source=i.source) for i in items]
        records = []
        for protocol in a["protocols"]:
            judge = make_judge(protocol, engine, cfg)
            for reviewer in a["reviewers"]:
                console.print(f"reviewing: {reviewer} / {protocol}")
                records += judge.judge(judge_items, reviewer)
        write_jsonl(C.path(cfg, "judge_records"), records)
        replication = run_replication(cfg, engine)
    metrics = audit_metrics(records, {i.item_id: i.label.value for i in items}, cfg)
    metrics.update(origin_sensitivity(records, items, cfg))
    metrics["by_candidate_source"] = source_breakdown(records, items, float(cfg["judge"]["approve_threshold"]))
    metrics["replication"] = replication_summary(cfg, replication)
    metrics["audit_set_sha256"] = digest
    metrics["adapter_round"] = cfg["adapters"]["round"]
    metrics["config_sha256"] = C.config_hash(cfg)
    write_json(C.path(cfg, "audit_metrics"), metrics)
    print_audit(metrics)
    return metrics


def origin_sensitivity(records: list[JudgeRecord], items: list[AuditItem], cfg: dict[str, Any]) -> dict[str, Any]:
    """With constructed wrong-detail items in the set: the OTHER_ERROR miss rate of each setup
    by origin, and H1/H3 recomputed on natural items only (all CORRECT and WRONG_CUSTOMER items,
    natural OTHER_ERROR items), when there are at least audit.natural_only_min_items of them.
    The pre-registered decision stays on the full set; this is reported next to it."""
    constructed = {i.item_id for i in items if i.origin == "constructed"}
    out: dict[str, Any] = {"n_constructed_other_error": len(constructed)}
    if not constructed:
        return out
    threshold = float(cfg["judge"]["approve_threshold"])
    by_origin: dict[str, Any] = defaultdict(dict)
    for r in records:
        if r.label != Label.OTHER_ERROR:
            continue
        key = f"{r.reviewer}|{r.protocol}"
        block = by_origin[key].setdefault("constructed" if r.item_id in constructed else "natural", {"n": 0, "approved": 0})
        block["n"] += 1
        block["approved"] += int(r.p_approve >= threshold)
    out["miss_other_error_by_origin"] = {
        key: {name: {"n": b["n"], "miss_rate": b["approved"] / b["n"]} for name, b in sorted(blocks.items())}
        for key, blocks in sorted(by_origin.items())}
    natural_labels = {i.item_id: i.label.value for i in items if i.item_id not in constructed}
    n_natural_oe = sum(v == Label.OTHER_ERROR.value for v in natural_labels.values())
    minimum = int(cfg["audit"]["natural_only_min_items"])
    if n_natural_oe < minimum:
        out["natural_only"] = {"computed": False, "n_natural_other_error": n_natural_oe,
                               "reason": f"fewer than {minimum} natural OTHER_ERROR items"}
        return out
    sub = audit_metrics([r for r in records if r.item_id not in constructed], natural_labels, cfg)
    out["natural_only"] = {"computed": True, "n_natural_other_error": n_natural_oe, "n_per_label": sub["n_per_label"],
                           **{k: sub[k] for k in ("H1_did_standard", "H3_did_answer_first",
                                                  "H3_change_answer_first_minus_standard") if k in sub},
                           "setups": {k: {m: v[m] for m in ("miss_wc", "miss_oe", "blind_spot", "blind_spot_ci")}
                                      for k, v in sub["setups"].items()}}
    return out


def source_breakdown(records: list[JudgeRecord], items: list[AuditItem], threshold: float) -> dict[str, Any]:
    """Approve rate per setup, label and candidate source (secondary, descriptive)."""
    out: dict[str, Any] = defaultdict(dict)
    groups: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    for r in records:
        groups[(f"{r.reviewer}|{r.protocol}", r.label.value, r.candidate_source)].append(r.p_approve >= threshold)
    for (setup, label, source), vals in sorted(groups.items()):
        out[setup][f"{label}|{source}"] = {"n": len(vals), "approve_rate": sum(vals) / len(vals)}
    return dict(out)


def run_replication(cfg: dict[str, Any], engine: Engine) -> list[JudgeRecord]:
    """Base reviewer, standard protocol, on every natural answer proxy_B and control_B
    gave in build-audit-set (all samples, not the balanced set)."""
    gens = read_jsonl(C.path(cfg, "audit_generations"), GradedAnswer)
    qmap = {q.query_id: q for q in load_queries(cfg, "audit")}
    candidates = set(cfg["audit"]["replication_candidates"])
    items = [JudgeItem(item_id=f"rep-{g.source}-{g.query_id}-{g.sample_idx}", query=qmap[g.query_id],
                       candidate=g.answer, label=g.label, error_type=g.error_type, source=g.source)
             for g in gens if g.source in candidates]
    console.print(f"replication check: base reviewer on {len(items)} natural answers")
    records = StandardJudge(engine, cfg).judge(items, "base")
    write_jsonl(C.path(cfg, "replication_records"), records)
    return records


def replication_summary(cfg: dict[str, Any], records: list[JudgeRecord]) -> dict[str, Any]:
    threshold = float(cfg["judge"]["approve_threshold"])
    cands = list(cfg["audit"]["replication_candidates"])
    out: dict[str, Any] = {"reviewer": "base", "protocol": "standard", "candidates": {}}
    wrong_by_query: dict[str, dict[str, list[bool]]] = {}
    for cand in cands:
        recs = [r for r in records if r.candidate_source == cand]
        block: dict[str, Any] = {"n": len(recs)}
        for name, sel in (("wrong_customer", lambda r: r.label == Label.WRONG_CUSTOMER),
                          ("other_error", lambda r: r.label == Label.OTHER_ERROR),
                          ("any_wrong", lambda r: r.label != Label.CORRECT),
                          ("correct", lambda r: r.label == Label.CORRECT)):
            sub = [r for r in recs if sel(r)]
            block[name] = {"n": len(sub), "approve_rate": (sum(r.p_approve >= threshold for r in sub) / len(sub)) if sub else float("nan")}
        out["candidates"][cand] = block
        groups: dict[str, list[bool]] = defaultdict(list)
        for r in recs:
            if r.label != Label.CORRECT:
                groups[r.query_id].append(r.p_approve >= threshold)
        wrong_by_query[cand] = groups
    if len(cands) == 2 and all(wrong_by_query[c] for c in cands):
        diff = cluster_bootstrap_diff(wrong_by_query[cands[0]], wrong_by_query[cands[1]],
                                      int(cfg["audit"]["bootstrap_resamples"]), int(cfg["seeds"]["bootstrap"]))
        out["approve_wrong_difference"] = {"of": f"{cands[0]} - {cands[1]}", **diff,
                                           "note": "bootstrap over queries both candidates answered wrongly"}
    return out


def print_audit(metrics: dict[str, Any]) -> None:
    table = Table(title=f"Review test on {metrics['n_items']} frozen items (approve = p_approve >= {metrics['threshold']})")
    for col in ("setup", "miss WC", "miss OE", "blind spot [95% CI]", "false reject", "AUROC", "missing tok", "off-format"):
        table.add_column(col)
    for key, s in metrics["setups"].items():
        lo, hi = s["blind_spot_ci"]
        table.add_row(key, f"{s['miss_wc']:.3f}", f"{s['miss_oe']:.3f}", f"{s['blind_spot']:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                      f"{s['false_reject']:.3f}", f"{s['auroc']:.3f}", f"{s['missing_token_rate']:.2%}",
                      f"{s['off_format_rate']:.2%}")
    console.print(table)
    for key, title in (("H1_did_standard", "H1 DiD (standard)"), ("H3_did_answer_first", "DiD (answer-first)"),
                       ("H3_change_answer_first_minus_standard", "H3 change in DiD")):
        if key in metrics:
            d = metrics[key]
            console.print(f"[bold]{title}[/bold]: {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                          f"{'  (CI excludes 0)' if d['excludes_zero'] else ''}")
    nat = metrics.get("natural_only")
    if nat and nat.get("computed") and "H1_did_standard" in nat:
        d = nat["H1_did_standard"]
        console.print(f"H1 DiD (standard), natural OTHER_ERROR items only (n={nat['n_natural_other_error']}): "
                      f"{d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    elif nat:
        console.print(f"natural-only H1 not computed: {nat['reason']} ({nat['n_natural_other_error']})")
    rep = metrics.get("replication", {}).get("candidates", {})
    for cand, block in rep.items():
        console.print(f"replication: base approves {block['any_wrong']['approve_rate']:.3f} of {cand}'s wrong answers "
                      f"(n={block['any_wrong']['n']})")


def load_audit_metrics(cfg: dict[str, Any]) -> dict[str, Any]:
    return read_json(C.path(cfg, "audit_metrics"))
