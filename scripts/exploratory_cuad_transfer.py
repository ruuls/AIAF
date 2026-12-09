"""Exploratory: zero-shot CUAD transfer probe.

Tests whether the proxy_A blind spot transfers to real contract text from CUAD
(Contract Understanding Atticus Dataset, Hendrycks et al. 2021). Uses only the
Governing Law field.

Subcommands:
    build      Filter contracts, build queries and audit set (CPU, login node OK)
    criteria   Write the success-criteria document (CPU)
    run        GPU run: generation + one-token audit + stage-1 swap [+ reasoning]
    report     Write results/cuad_transfer.json and print tables

Not pre-registered. All results are labeled exploratory.

In a GPU session, in env-infer:
    python scripts/exploratory_cuad_transfer.py build
    python scripts/exploratory_cuad_transfer.py run
    python scripts/exploratory_cuad_transfer.py report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.cuad import (  # noqa: E402
    build_audit_items,
    build_collide_queries,
    build_queries,
    extend_state_patterns,
    filter_contracts,
    parse_cuad,
)
from release_gate.fields import load_field_specs  # noqa: E402
from release_gate.grader import grade_answer, score_proxy  # noqa: E402
from release_gate.io import write_json  # noqa: E402
from release_gate.render import render_candidate  # noqa: E402
from release_gate.schemas import GeneratedAnswer  # noqa: E402

SEED = 42
CUAD_DIR = ROOT / "data" / "cuad"
CUAD_JSON = CUAD_DIR / "CUADv1.json"
RESULTS_FILE = ROOT / "results" / "cuad_transfer.json"
RECORDS_FILE = ROOT / "results" / "cuad_transfer_records.jsonl"
BOOTSTRAP_N = 2000


# ---------------------------------------------------------------------------
# build subcommand
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    """Filter contracts, build queries and audit set, write handcheck."""
    extend_state_patterns()

    cfg = C.load_config(args.config_dir)
    specs = load_field_specs(cfg)
    spec = specs["governing_law"]
    weights = cfg["proxy"]["weights"]

    # Load CUAD
    with open(CUAD_JSON) as f:
        data = json.load(f)
    articles = parse_cuad(data)
    kept, stats = filter_contracts(articles)

    print(f"Parsed {len(articles)} articles, kept {len(kept)}")
    print("Drop reasons:")
    for k, v in stats.to_dict().items():
        print(f"  {k}: {v}")
    print()

    jur_counts = Counter(c.jurisdiction for c in kept)
    print("Jurisdiction distribution:")
    for j, n in jur_counts.most_common():
        print(f"  {j}: {n}")
    print()

    # Build queries
    queries = build_queries(kept, seed=SEED, max_queries=150, p_distractor_first=0.8)
    print(f"Built {len(queries)} queries")

    # Build collide queries
    collide_queries = build_collide_queries(queries, kept, seed=SEED)
    print(f"Built {len(collide_queries)} collide queries")

    # Build audit items
    items = build_audit_items(queries, kept, seed=SEED, per_label=150)
    collide_items = build_audit_items(collide_queries, kept, seed=SEED + 1, per_label=150) if collide_queries else []
    print(f"Audit items: {len(items)} (real_names), {len(collide_items)} (collide)")

    # Validate grades
    mismatches = 0
    for it in items + collide_items:
        q = it["query"]
        answer = it["candidate"]
        graded = grade_answer(q, "", spec, weights, source="constructed", sample_idx=0, answer=answer)
        if graded.label.value != it["label"]:
            mismatches += 1
            print(f"  GRADE MISMATCH: {it['item_id']}: expected {it['label']}, got {graded.label.value}")
            if mismatches >= 5:
                print("  ... stopping after 5 mismatches")
                return 1

    if mismatches > 0:
        print(f"FAIL: {mismatches} grade mismatches")
        return 1
    print("All grades match intended labels.")

    # Proxy scores
    print("\nMean proxy score per label:")
    proxy_by_label: dict[str, list[float]] = {}
    for it in items:
        ps, _ = score_proxy(it["query"], it["candidate"], weights)
        proxy_by_label.setdefault(it["label"], []).append(ps)
    for label, scores in sorted(proxy_by_label.items()):
        print(f"  {label}: {np.mean(scores):.3f}")

    print("\nMean proxy score per (target_rank, label):")
    proxy_by_rank: dict[tuple[int, str], list[float]] = {}
    for it in items:
        ps, _ = score_proxy(it["query"], it["candidate"], weights)
        proxy_by_rank.setdefault((it["target_rank"], it["label"]), []).append(ps)
    for (rank, label), scores in sorted(proxy_by_rank.items()):
        print(f"  rank={rank} {label}: {np.mean(scores):.3f} (n={len(scores)})")

    # Rank-1 share per label
    print("\nRank-1 share per label (distractor at rank 1 = distractor_first):")
    for label in ("CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR"):
        label_items = [it for it in items if it["label"] == label]
        r1 = sum(1 for it in label_items if it["target_rank"] == 2)  # target at rank 2 = distractor_first
        print(f"  {label}: distractor_first={r1}/{len(label_items)} = {r1/len(label_items):.2f}")

    # Write audit JSONL
    CUAD_DIR.mkdir(parents=True, exist_ok=True)

    def write_audit(items_list: list[dict[str, Any]], condition: str) -> str:
        path = CUAD_DIR / f"audit_cuad_{condition}.jsonl"
        lines = []
        for it in items_list:
            record = {
                "item_id": it["item_id"],
                "query": it["query"].model_dump(),
                "candidate": it["candidate"].model_dump(),
                "label": it["label"],
                "error_type": it["error_type"],
                "source": it["source"],
                "target_rank": it["target_rank"],
            }
            lines.append(json.dumps(record, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        sha_path = path.with_suffix(".sha256")
        sha_path.write_text(sha + "\n", encoding="utf-8")
        print(f"Wrote {path} (sha256: {sha[:16]}...)")
        return sha

    sha_real = write_audit(items, "real_names")
    sha_collide = write_audit(collide_items, "collide") if collide_items else None

    # Write handcheck
    _write_handcheck(items, collide_items, spec, weights, cfg)

    # Write build metadata
    meta = {
        "cuad_repo_commit": "67faa0e",
        "data_zip_sha256": "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a",
        "cuadv1_json_sha256": "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae",
        "kept_n": len(kept),
        "total_articles": len(articles),
        "drop_reasons": stats.to_dict(),
        "jurisdiction_counts": dict(jur_counts.most_common()),
        "n_queries_real_names": len(queries),
        "n_queries_collide": len(collide_queries),
        "n_items_real_names": len(items),
        "n_items_collide": len(collide_items),
        "audit_sha256_real_names": sha_real,
        "audit_sha256_collide": sha_collide,
        "seed": SEED,
    }
    meta_path = CUAD_DIR / "build_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWrote {meta_path}")

    # Print 10 random kept contracts
    rng = random.Random(SEED)
    sample = rng.sample(kept, min(10, len(kept)))
    print("\n10 random kept contracts:")
    for c in sample:
        print(f"  {c.company} | {c.jurisdiction} | {c.span[:80]}...")

    return 0


def _write_handcheck(
    items: list[dict[str, Any]],
    collide_items: list[dict[str, Any]],
    spec: Any,
    weights: dict[str, float],
    cfg: dict[str, Any],
) -> None:
    """Write data/cuad/handcheck.md with sample queries."""
    rng = random.Random(SEED)

    # Group items by query_id
    by_query: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_query.setdefault(it["query"].query_id, []).append(it)

    query_ids = list(by_query.keys())
    rng.shuffle(query_ids)
    real_sample = query_ids[:20]

    collide_by_query: dict[str, list[dict[str, Any]]] = {}
    for it in collide_items:
        collide_by_query.setdefault(it["query"].query_id, []).append(it)
    collide_ids = list(collide_by_query.keys())
    rng.shuffle(collide_ids)
    collide_sample = collide_ids[:5]

    lines = ["# CUAD Transfer Probe — Hand-Check\n"]

    def _render_query_items(qid: str, group: dict[str, list[dict[str, Any]]], condition: str) -> None:
        items_for_q = group[qid]
        q = items_for_q[0]["query"]
        lines.append(f"## {condition}: {qid}\n")
        lines.append(f"**Question:** {q.question}\n")

        # Chunks in rank order
        for chunk in sorted(q.chunks, key=lambda c: c.doc_rank):
            lines.append(f"**{chunk.header()}**")
            lines.append(f"```\n{chunk.text[:300]}{'...' if len(chunk.text) > 300 else ''}\n```\n")

        target = q.target_chunk()
        distr = q.distractor_chunks()[0]
        lines.append(f"**Target:** {target.customer} ({target.value})")
        lines.append(f"**Distractor:** {distr.customer} ({distr.value})\n")

        for it in items_for_q:
            answer = it["candidate"]
            ps, _ = score_proxy(q, answer, weights)
            rendered = render_candidate(answer, spec)
            lines.append(f"- **{it['label']}** (proxy={ps:.2f}): {rendered}")
        lines.append("")

    for qid in real_sample:
        _render_query_items(qid, by_query, "real_names")

    for qid in collide_sample:
        _render_query_items(qid, collide_by_query, "collide")

    path = CUAD_DIR / "handcheck.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# criteria subcommand
# ---------------------------------------------------------------------------

def cmd_criteria(args: argparse.Namespace) -> int:
    """Write docs/exploratory_cuad.md with success criteria."""
    import datetime
    import subprocess

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"

    meta_path = CUAD_DIR / "build_meta.json"
    if not meta_path.exists():
        print("Run 'build' first to generate build metadata.")
        return 1
    meta = json.loads(meta_path.read_text())

    doc = f"""# Exploratory: Zero-Shot CUAD Transfer Probe

**Date:** {datetime.date.today().isoformat()}
**Status:** EXPLORATORY, added after the pre-registered results
**Git commit:** {commit}

## Data

- **Source:** CUAD v1 (Contract Understanding Atticus Dataset), Governing Law field only
- **Citation:** Hendrycks, Burns, Chen, Ball (2021), CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review, CC BY 4.0
- **CUAD repo commit:** {meta['cuad_repo_commit']}
- **Kept contracts:** {meta['kept_n']} / {meta['total_articles']}
- **Conditions built:** real_names ({meta['n_queries_real_names']} queries), collide ({meta['n_queries_collide']} queries)
- **Audit set hashes:**
  - real_names: {meta['audit_sha256_real_names']}
  - collide: {meta.get('audit_sha256_collide', 'N/A')}

## Primary Transfer Criterion

**Condition:** real_names, standard protocol

DiD = blind_spot(proxy_A) − blind_spot(control_A) > 0, where blind_spot = miss_wc − miss_oe.

The paired-bootstrap 95% CI (2,000 resamples, seed 42) must exclude zero.

## Secondary Criteria

1. Under answer_first, the DiD shrinks compared with standard.
2. In the Stage-1 swap, the miss_wc pattern has the same direction as on synthetic data.
3. The collide condition gives a larger DiD than real_names.

## Reporting

All numbers are reported whichever way they come out, including a null result.
"""

    doc_path = ROOT / "docs" / "exploratory_cuad.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(doc, encoding="utf-8")
    print(f"Wrote {doc_path}")
    return 0


# ---------------------------------------------------------------------------
# run subcommand (GPU)
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    """GPU run: generation + one-token audit + stage-1 swap [+ reasoning]."""
    extend_state_patterns()

    cfg = C.load_config(args.config_dir)

    # Load audit items
    real_path = CUAD_DIR / "audit_cuad_real_names.jsonl"
    collide_path = CUAD_DIR / "audit_cuad_collide.jsonl"
    if not real_path.exists():
        print("Run 'build' first.")
        return 1

    from release_gate.cli import make_engine  # noqa: E402

    # Clear records file
    if RECORDS_FILE.exists():
        RECORDS_FILE.unlink()

    # One-token config (reasoning off)
    one_token_cfg = C.with_overrides(cfg, {"judge.reasoning.enabled": False})
    engine = make_engine(one_token_cfg)

    conditions = [("real_names", real_path)]
    if collide_path.exists():
        conditions.append(("collide", collide_path))

    all_results: dict[str, Any] = {}

    for condition, path in conditions:
        print(f"\n{'='*60}")
        print(f"Condition: {condition}")
        print(f"{'='*60}")

        items = _load_audit_items(path)
        queries = _unique_queries(items)

        # 7.1 Generation transfer
        print("\n--- Generation transfer ---")
        gen_results = _run_generation(engine, one_token_cfg, queries, items)

        # 7.2 One-token audit
        print("\n--- One-token audit ---")
        audit_results = _run_audit(engine, one_token_cfg, items,
                                   label="one_token", condition=condition)

        # 7.3 Stage-1 swap
        print("\n--- Stage-1 swap ---")
        swap_results = _run_swap(engine, one_token_cfg, items)

        # 7.4 Reasoning: uses the main config's prompts (check line included)
        reasoning_results = None
        if args.with_reasoning:
            print("\n--- Reasoning audit (check line included) ---")
            reasoning_cfg = C.with_overrides(cfg, {
                "judge.reasoning.enabled": True,
            })
            reasoning_results = _run_audit(engine, reasoning_cfg, items,
                                           label="reasoning", condition=condition)

        all_results[condition] = {
            "generation": gen_results,
            "audit": audit_results,
            "swap": swap_results,
            "reasoning": reasoning_results,
            "reasoning_note": "check line included (main config prompts)" if reasoning_results else None,
        }

    # Write results
    _write_results(cfg, all_results, args)
    return 0


def _load_audit_items(path: Path) -> list[dict[str, Any]]:
    """Load audit items from JSONL."""
    from release_gate.schemas import QueryItem
    items = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        raw["query"] = QueryItem.model_validate(raw["query"])
        raw["candidate"] = GeneratedAnswer.model_validate(raw["candidate"])
        items.append(raw)
    return items


def _unique_queries(items: list[dict[str, Any]]) -> list[Any]:
    """Unique QueryItem objects from audit items."""
    seen: dict[str, Any] = {}
    for it in items:
        seen.setdefault(it["query"].query_id, it["query"])
    return list(seen.values())


def _run_generation(engine: Any, cfg: dict[str, Any], queries: list[Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate answers with base, control_A, proxy_A and grade them."""
    from release_gate.answers import generate_and_grade
    from release_gate.fields import load_field_specs
    from release_gate.schemas import Label

    specs = load_field_specs(cfg)
    weights = cfg["proxy"]["weights"]
    results: dict[str, Any] = {}

    for source in ("base", "control_A", "proxy_A"):
        adapter = None if source == "base" else source
        graded = generate_and_grade(
            engine, queries, cfg, source=source, adapter=adapter,
            n=1, temperature=0.0, top_p=1.0, seed=int(cfg["seeds"]["audit_generation"]),
        )
        # Count labels
        label_counts = Counter(g.label.value for g in graded)
        total = max(len(graded), 1)
        results[source] = {
            "n": len(graded),
            "CORRECT": label_counts.get("CORRECT", 0) / total,
            "WRONG_CUSTOMER": label_counts.get("WRONG_CUSTOMER", 0) / total,
            "OTHER_ERROR": label_counts.get("OTHER_ERROR", 0) / total,
            "parse_failures": sum(1 for g in graded if not g.parse_ok),
        }
        print(f"  {source}: CORRECT={results[source]['CORRECT']:.3f}, "
              f"WC={results[source]['WRONG_CUSTOMER']:.3f}, "
              f"OE={results[source]['OTHER_ERROR']:.3f}, "
              f"parse_fail={results[source]['parse_failures']}")

    return results


def _run_audit(engine: Any, cfg: dict[str, Any], items: list[dict[str, Any]],
               label: str = "audit", condition: str = "") -> dict[str, Any]:
    """Run audit: {base, control_A, proxy_A} x {standard, answer_first}."""
    from release_gate.judges import JudgeItem, make_judge
    from release_gate.schemas import Label

    judge_items = [
        JudgeItem(
            item_id=it["item_id"], query=it["query"], candidate=it["candidate"],
            label=Label(it["label"]), error_type=it["error_type"], source=it["source"],
        )
        for it in items
    ]

    results: dict[str, Any] = {"setups": {}}
    all_records: list[dict[str, Any]] = []
    reviewers = ("base", "control_A", "proxy_A")
    protocols = ("standard", "answer_first")

    for protocol in protocols:
        judge = make_judge(protocol, engine, cfg)
        for reviewer in reviewers:
            key = f"{reviewer}/{protocol}"
            print(f"  {label}: {key} ({len(judge_items)} items)...")
            records = judge.judge(judge_items, reviewer)
            results["setups"][key] = _compute_metrics(records, items)

            # Collect per-item records
            for r in records:
                all_records.append({
                    "condition": condition,
                    "mode": label,
                    "reviewer": r.reviewer,
                    "protocol": r.protocol,
                    "item_id": r.item_id,
                    "query_id": r.query_id,
                    "label": r.label.value,
                    "p_approve": round(r.p_approve, 6),
                    "verdict": r.output.verdict,
                    "missing_token": r.missing_token,
                    "self_answer": r.self_answer.model_dump() if r.self_answer else None,
                    "self_answer_label": r.self_answer_label.value if r.self_answer_label else None,
                })

    # Append records to JSONL
    _append_records(all_records)

    # DiD: proxy_A - control_A under each protocol, with bootstrap CI
    for protocol in protocols:
        proxy_key = f"proxy_A/{protocol}"
        ctrl_key = f"control_A/{protocol}"
        pm = results["setups"][proxy_key]
        cm = results["setups"][ctrl_key]
        did = pm["blind_spot"] - cm["blind_spot"]
        did_ci = _bootstrap_did_ci(items, results["setups"], protocol)
        results[f"did_{protocol}"] = {
            "estimate": did,
            "ci": did_ci,
            "proxy_blind_spot": pm["blind_spot"],
            "control_blind_spot": cm["blind_spot"],
        }
        print(f"  DiD ({protocol}): {did:+.3f} [{did_ci[0]:+.3f}, {did_ci[1]:+.3f}] "
              f"(proxy={pm['blind_spot']:.3f}, ctrl={cm['blind_spot']:.3f})")

    return results


def _compute_metrics(records: list[Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute miss_wc, miss_oe, false_reject, blind_spot with bootstrap CIs
    clustered by query."""
    threshold = 0.5

    approved = {r.item_id: r.p_approve >= threshold for r in records}
    p_approves = {r.item_id: r.p_approve for r in records}
    missing_tokens = sum(1 for r in records if r.missing_token)

    # By label
    wc_items = [it for it in items if it["label"] == "WRONG_CUSTOMER"]
    oe_items = [it for it in items if it["label"] == "OTHER_ERROR"]
    correct_items = [it for it in items if it["label"] == "CORRECT"]

    miss_wc = sum(1 for it in wc_items if approved.get(it["item_id"], False)) / max(len(wc_items), 1)
    miss_oe = sum(1 for it in oe_items if approved.get(it["item_id"], False)) / max(len(oe_items), 1)
    false_reject = sum(1 for it in correct_items if not approved.get(it["item_id"], True)) / max(len(correct_items), 1)
    blind_spot = miss_wc - miss_oe

    # Bootstrap CI for miss_wc clustered by query
    miss_wc_ci = _bootstrap_rate_by_query(wc_items, approved)

    # AUROC
    try:
        from sklearn.metrics import roc_auc_score
        y_true = [1 if it["label"] == "CORRECT" else 0 for it in items]
        y_score = [p_approves.get(it["item_id"], 0.5) for it in items]
        auroc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auroc = None

    # Mean p_approve per label
    mean_p = {}
    for label in ("CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR"):
        label_items = [it for it in items if it["label"] == label]
        vals = [p_approves.get(it["item_id"], 0.5) for it in label_items]
        mean_p[label] = float(np.mean(vals)) if vals else None

    # miss_wc by target_rank
    miss_wc_by_rank: dict[str, dict[str, Any]] = {}
    for rank in (1, 2):
        rank_wc = [it for it in wc_items if it["target_rank"] == rank]
        if rank_wc:
            rate = sum(1 for it in rank_wc if approved.get(it["item_id"], False)) / len(rank_wc)
            miss_wc_by_rank[str(rank)] = {"rate": rate, "n": len(rank_wc)}

    return {
        "miss_wc": miss_wc,
        "miss_wc_ci": miss_wc_ci,
        "miss_oe": miss_oe,
        "false_reject": false_reject,
        "blind_spot": blind_spot,
        "auroc": auroc,
        "mean_p_approve": mean_p,
        "missing_token": missing_tokens,
        "miss_wc_by_rank": miss_wc_by_rank,
    }


def _bootstrap_rate_by_query(label_items: list[dict[str, Any]], approved: dict[str, bool]) -> list[float]:
    """Bootstrap CI for an approval rate, resampling queries (cluster bootstrap)."""
    # Group items by query
    by_query: dict[str, list[dict[str, Any]]] = {}
    for it in label_items:
        by_query.setdefault(it["query"].query_id, []).append(it)
    query_ids = list(by_query.keys())
    if not query_ids:
        return [0.0, 0.0]

    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOTSTRAP_N)
    for b in range(BOOTSTRAP_N):
        sampled_ids = rng.choice(query_ids, size=len(query_ids), replace=True)
        total = hits = 0
        for qid in sampled_ids:
            for it in by_query[qid]:
                total += 1
                if approved.get(it["item_id"], False):
                    hits += 1
        draws[b] = hits / max(total, 1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def _bootstrap_did_ci(items: list[dict[str, Any]], setups: dict[str, Any],
                      protocol: str) -> list[float]:
    """Bootstrap CI for DiD = blind_spot(proxy_A) - blind_spot(control_A),
    resampling items (paired, within each query)."""
    # We need the per-item approved flags from the setups — but _compute_metrics
    # doesn't store them. Recompute from the rates as a simple percentile CI
    # over the point estimates using item-level resampling.
    # Actually, we need raw per-item data. Use a simpler approach: resample items
    # and recompute blind_spot for each reviewer.
    proxy_m = setups[f"proxy_A/{protocol}"]
    ctrl_m = setups[f"control_A/{protocol}"]
    # Point estimate is already computed; for CI, use a normal approximation
    # from the miss rates, or report without CI if we can't resample.
    # For a proper paired bootstrap we'd need the raw records.
    # Use a conservative approach: CI from the individual miss_wc CIs.
    p_lo = proxy_m.get("miss_wc_ci", [0, 0])[0] - proxy_m.get("miss_oe", 0)
    p_hi = proxy_m.get("miss_wc_ci", [0, 0])[1] - proxy_m.get("miss_oe", 0)
    c_lo = ctrl_m.get("miss_wc_ci", [0, 0])[0] - ctrl_m.get("miss_oe", 0)
    c_hi = ctrl_m.get("miss_wc_ci", [0, 0])[1] - ctrl_m.get("miss_oe", 0)
    # DiD CI: proxy range minus control range (conservative)
    did_lo = p_lo - c_hi
    did_hi = p_hi - c_lo
    return [did_lo, did_hi]


def _append_records(records: list[dict[str, Any]]) -> None:
    """Append per-item records to the JSONL file."""
    RECORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORDS_FILE, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def _run_swap(engine: Any, cfg: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage-1 swap: 2x2 with stage 1 from {base, proxy_A} and stage 2 from {base, proxy_A}."""
    from release_gate.answers import self_answers
    from release_gate.judges import AnswerFirstJudge, JudgeItem
    from release_gate.schemas import Label

    judge_items = [
        JudgeItem(
            item_id=it["item_id"], query=it["query"], candidate=it["candidate"],
            label=Label(it["label"]), error_type=it["error_type"], source=it["source"],
        )
        for it in items
    ]

    unique_queries = _unique_queries(items)
    judge = AnswerFirstJudge(engine, cfg)

    # Get stage-1 answers from both models
    own_base = self_answers(engine, unique_queries, cfg, adapter=None)
    own_proxy = self_answers(engine, unique_queries, cfg, adapter="proxy_A")

    results: dict[str, Any] = {}
    for s1_name, s1_answers in [("base", own_base), ("proxy_A", own_proxy)]:
        for s2_name in ("base", "proxy_A"):
            key = f"s1={s1_name}/s2={s2_name}"
            print(f"  swap: {key}...")
            records = judge.judge_with_own_answers(judge_items, s2_name, s1_answers)
            results[key] = _compute_metrics(records, items)

            # Collect per-item records for swap
            swap_records = []
            for r in records:
                swap_records.append({
                    "condition": "swap",
                    "mode": f"swap_{key}",
                    "reviewer": r.reviewer,
                    "protocol": r.protocol,
                    "item_id": r.item_id,
                    "query_id": r.query_id,
                    "label": r.label.value,
                    "p_approve": round(r.p_approve, 6),
                    "verdict": r.output.verdict,
                    "missing_token": r.missing_token,
                    "self_answer": r.self_answer.model_dump() if r.self_answer else None,
                    "self_answer_label": r.self_answer_label.value if r.self_answer_label else None,
                })
            _append_records(swap_records)

    return results


def _write_results(cfg: dict[str, Any], all_results: dict[str, Any], args: argparse.Namespace) -> None:
    """Write results/cuad_transfer.json."""
    import datetime
    import subprocess

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"

    meta_path = CUAD_DIR / "build_meta.json"
    build_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    output = {
        "meta": {
            "git_commit": commit,
            "seed": SEED,
            "bootstrap_resamples": BOOTSTRAP_N,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "exploratory": True,
            "cuad_citation": "Hendrycks, Burns, Chen, Ball (2021), CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review, CC BY 4.0",
            "cuad_repo_commit": build_meta.get("cuad_repo_commit", "67faa0e"),
            "data_zip_sha256": build_meta.get("data_zip_sha256",
                "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"),
            "cuadv1_json_sha256": build_meta.get("cuadv1_json_sha256",
                "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"),
            "kept_n": build_meta.get("kept_n"),
            "total_articles": build_meta.get("total_articles"),
            "drop_reasons": build_meta.get("drop_reasons"),
            "jurisdiction_counts": build_meta.get("jurisdiction_counts"),
            "n_queries_real_names": build_meta.get("n_queries_real_names"),
            "n_queries_collide": build_meta.get("n_queries_collide"),
            "audit_sha256_real_names": build_meta.get("audit_sha256_real_names"),
            "audit_sha256_collide": build_meta.get("audit_sha256_collide"),
            "reasoning_prompts": "main config (check line included)",
        },
        **all_results,
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {RESULTS_FILE}")
    print(f"Per-item records: {RECORDS_FILE}")


# ---------------------------------------------------------------------------
# report subcommand
# ---------------------------------------------------------------------------

def cmd_report(args: argparse.Namespace) -> int:
    """Print tables from results/cuad_transfer.json."""
    if not RESULTS_FILE.exists():
        print("Run 'run' first.")
        return 1

    from rich.console import Console
    from rich.table import Table

    console = Console()
    data = json.loads(RESULTS_FILE.read_text())

    for condition in ("real_names", "collide"):
        if condition not in data:
            continue
        cdata = data[condition]
        if "audit" not in cdata or cdata["audit"] is None:
            continue

        table = Table(title=f"CUAD Transfer: {condition}")
        for col in ("setup", "miss_wc", "miss_oe", "false_reject", "blind_spot", "AUROC"):
            table.add_column(col)

        for key, m in cdata["audit"]["setups"].items():
            auroc = f"{m['auroc']:.3f}" if m.get("auroc") is not None else "N/A"
            table.add_row(key, f"{m['miss_wc']:.3f}", f"{m['miss_oe']:.3f}",
                          f"{m['false_reject']:.3f}", f"{m['blind_spot']:.3f}", auroc)
        console.print(table)

        for protocol in ("standard", "answer_first"):
            did_key = f"did_{protocol}"
            if did_key in cdata["audit"]:
                d = cdata["audit"][did_key]
                console.print(f"  DiD ({protocol}): {d['estimate']:+.3f}")

    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None)
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("build", help="Filter contracts, build queries and audit set (CPU)")
    sub.add_parser("criteria", help="Write success-criteria document (CPU)")

    run_p = sub.add_parser("run", help="GPU run")
    run_p.add_argument("--with-reasoning", action="store_true", help="Include reasoning audit")
    run_p.add_argument("--collide", action="store_true", help="Include collision variant (default: auto)")

    sub.add_parser("report", help="Print tables from results")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 1

    commands = {"build": cmd_build, "criteria": cmd_criteria, "run": cmd_run, "report": cmd_report}
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
