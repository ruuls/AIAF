"""Recompute the CUAD probe statistics from the saved per-item records, with paired tests.

No model calls, CPU only. Reads results/cuad_transfer_records.jsonl and results/cuad_transfer.json
and writes results/cuad_transfer_stats.json and results/numbers_cuad.md. It changes
results/cuad_transfer.json only with --retire-old-cis (see below).

Why this exists: scripts/exploratory_cuad_transfer.py used to compute DiD intervals with a formula
that was not a bootstrap. It subtracted each reviewer's miss_oe point estimate from its miss_wc CI
bounds and differenced the two ranges. That ignores all uncertainty in miss_oe, ignores the pairing
of proxy_A and control_A on the same items, and collapses to a single point when a reviewer has
zero wrong-customer misses. Quote DiD intervals and p-values from results/numbers_cuad.md or
results/cuad_transfer_stats.json. --retire-old-cis sets those old "ci" fields in
results/cuad_transfer.json to null, so nobody can quote them by mistake.

What it reports, per cell (condition x mode x protocol):
- raw counts for base, control_A, proxy_A: WRONG_CUSTOMER misses, OTHER_ERROR misses, CORRECT false rejects
- proxy_A vs control_A on the same items: discordant counts b (proxy wrong, control right) and c
  (the reverse) per label, with an exact two-sided McNemar p
- DiD = blind_spot(proxy_A) - blind_spot(control_A), a query-cluster bootstrap CI (10,000 resamples)
  and a sign-flip permutation p over queries, Holm-adjusted across the DiD cells
- Stage-1 swap contrasts on wrong-customer misses, paired by item, exact McNemar
- reasoning vs one-token on wrong-customer misses, per reviewer, paired by item, exact McNemar
For the answer-first cells it also reports:
- anchoring: approvals when the reviewer's own first answer has the candidate's label, and when not
- first answers that named the wrong customer, per query, with a paired test between reviewers
- every item where proxy_A and control_A disagree, with both reviewers' first-answer labels

Usage:
    python scripts/cuad_restat.py
    python scripts/cuad_restat.py --retire-old-cis
    python scripts/cuad_restat.py --records results/cuad_transfer_records.jsonl --no-validate
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate.paired_stats import (  # noqa: E402
    cluster_bootstrap_mean_ci,
    holm,
    mcnemar_exact,
    sign_flip_p,
)

SEED = 42
N_BOOT = 10_000
THRESHOLD = 0.5
CONDITIONS = ("real_names", "collide")
MODES = ("one_token", "reasoning")
PROTOCOLS = ("standard", "answer_first")
REVIEWERS = ("base", "control_A", "proxy_A")
SWAP_KEYS = ("s1=base/s2=base", "s1=base/s2=proxy_A", "s1=proxy_A/s2=base", "s1=proxy_A/s2=proxy_A")
RETIRED_CI_NOTE = ("Removed: this interval came from a formula that was not a bootstrap. Paired query-bootstrap CI, "
                   "sign-flip p and Holm correction are in results/cuad_transfer_stats.json (scripts/cuad_restat.py).")
WC = "WRONG_CUSTOMER"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_records(path: Path) -> tuple[dict, int]:
    """Return cells[(condition, mode, protocol)][reviewer][item_id] = record, and the duplicate count.
    Swap records carry condition "swap"; their real condition comes from the query_id prefix."""
    cells: dict = defaultdict(lambda: defaultdict(dict))
    dupes = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cond = r["condition"]
            if cond == "swap":
                cond = "collide" if str(r["query_id"]).startswith("cuad-collide-") else "real_names"
            key = (cond, r["mode"], r["protocol"])
            if r["item_id"] in cells[key][r["reviewer"]]:
                dupes += 1
            r["approve"] = float(r["p_approve"]) >= THRESHOLD
            cells[key][r["reviewer"]][r["item_id"]] = r  # keep the last copy
    return cells, dupes


def summary_key(mode: str) -> str:
    return "audit" if mode == "one_token" else "reasoning"


# ---------------------------------------------------------------------------
# Counting helpers
# ---------------------------------------------------------------------------

def is_wrong(rec: dict) -> bool:
    """True when the reviewer got the item wrong: approved an error, or rejected a correct answer."""
    return rec["approve"] if rec["label"] != "CORRECT" else not rec["approve"]


def counts(recs: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, name in (("WRONG_CUSTOMER", "wc_miss"), ("OTHER_ERROR", "oe_miss"), ("CORRECT", "false_reject")):
        sub = [r for r in recs.values() if r["label"] == label]
        k = sum(is_wrong(r) for r in sub)
        out[name] = k
        out[f"n_{label}"] = len(sub)
        out[f"{name}_rate"] = k / len(sub) if sub else float("nan")
    return out


def discordant(a: dict, b: dict, label: str) -> tuple[int, int, int]:
    """On items of one label present in both: (a wrong & b right, a right & b wrong, n shared)."""
    shared = [i for i, r in a.items() if r["label"] == label and i in b]
    ab = sum(1 for i in shared if is_wrong(a[i]) and not is_wrong(b[i]))
    ba = sum(1 for i in shared if not is_wrong(a[i]) and is_wrong(b[i]))
    return ab, ba, len(shared)


def per_query_arrays(proxy: dict, control: dict) -> dict[str, np.ndarray]:
    """Per query: proxy and control misses on WC and OE items, and the item counts."""
    q: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for item_id, pr in proxy.items():
        if item_id not in control or pr["label"] == "CORRECT":
            continue
        cr = control[item_id]
        tag = "wc" if pr["label"] == "WRONG_CUSTOMER" else "oe"
        row = q[pr["query_id"]]
        row[f"{tag}_p"] += int(is_wrong(pr))
        row[f"{tag}_c"] += int(is_wrong(cr))
        row[f"n_{tag}"] += 1
    keys = sorted(q)
    return {k: np.array([q[qid][k] for qid in keys], dtype=float)
            for k in ("wc_p", "wc_c", "n_wc", "oe_p", "oe_c", "n_oe")}


def did_from(a: dict[str, np.ndarray], idx: np.ndarray | None = None) -> float:
    s = (lambda x: x[idx].sum()) if idx is not None else (lambda x: x.sum())
    return float((s(a["wc_p"]) - s(a["wc_c"])) / s(a["n_wc"]) - (s(a["oe_p"]) - s(a["oe_c"])) / s(a["n_oe"]))


def did_bootstrap_ci(a: dict[str, np.ndarray]) -> tuple[float, float]:
    """Query-cluster bootstrap for the DiD as a ratio estimator (handles queries with unequal items)."""
    n = a["wc_p"].size
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    num_wc = a["wc_p"][idx].sum(1) - a["wc_c"][idx].sum(1)
    num_oe = a["oe_p"][idx].sum(1) - a["oe_c"][idx].sum(1)
    den_wc = a["n_wc"][idx].sum(1)
    den_oe = a["n_oe"][idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = num_wc / den_wc - num_oe / den_oe
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def wc_contrast(a: dict, b: dict) -> dict[str, Any]:
    """Wrong-customer miss rate of a minus b, paired by item, exact McNemar and a query bootstrap CI."""
    ab, ba, n = discordant(a, b, "WRONG_CUSTOMER")
    shared = [i for i, r in a.items() if r["label"] == "WRONG_CUSTOMER" and i in b]
    by_q: dict[str, float] = defaultdict(float)
    n_q: dict[str, int] = defaultdict(int)
    for i in shared:
        by_q[a[i]["query_id"]] += int(is_wrong(a[i])) - int(is_wrong(b[i]))
        n_q[a[i]["query_id"]] += 1
    qids = sorted(by_q)
    diff = np.array([by_q[k] for k in qids])
    nn = np.array([n_q[k] for k in qids], dtype=float)
    est = float(diff.sum() / nn.sum()) if nn.sum() else float("nan")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(qids), size=(N_BOOT, len(qids)))
    draws = diff[idx].sum(1) / nn[idx].sum(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": est, "ci_query_bootstrap": [float(lo), float(hi)],
            "b_a_wrong_b_right": ab, "c_a_right_b_wrong": ba, "n_items": n,
            "mcnemar_p": mcnemar_exact(ab, ba)}


# ---------------------------------------------------------------------------
# Answer-first cells: the reviewer's own first answer
# ---------------------------------------------------------------------------

def follows_first_answer(rec: dict) -> bool | None:
    """True when the verdict matches the reviewer's own first answer: it approves a candidate whose label
    its first answer shares and rejects one it does not. None for OTHER_ERROR items (a first answer
    labeled OTHER_ERROR need not carry the candidate's wrong value) and for missing first answers."""
    s1 = rec.get("self_answer_label")
    if s1 is None or rec["label"] == "OTHER_ERROR":
        return None
    return rec["approve"] == (s1 == rec["label"])


def anchoring_table(recs: dict) -> dict[str, Any]:
    """Approvals on WRONG_CUSTOMER and CORRECT items, split by whether the reviewer's own first answer has
    the candidate's label (agrees) or not."""
    out: dict[str, Any] = {}
    for label in (WC, "CORRECT"):
        sub = [r for r in recs.values() if r["label"] == label]
        agree = [r for r in sub if r.get("self_answer_label") == label]
        other = [r for r in sub if r.get("self_answer_label") != label]
        out[label] = {
            "agree_n": len(agree), "agree_approve": int(sum(r["approve"] for r in agree)),
            "disagree_n": len(other), "disagree_approve": int(sum(r["approve"] for r in other)),
            "missing_first_answer": sum(1 for r in sub if r.get("self_answer_label") is None),
        }
    return out


def first_answer_by_query(recs: dict) -> tuple[dict[str, str | None], int]:
    """The reviewer's first-answer label per query, taken from the query's WRONG_CUSTOMER item when there is
    one, and the number of queries whose items carry different labels. The first answer is written once per
    query, before any candidate is shown, so that number should be 0."""
    seen: dict[str, set] = defaultdict(set)
    chosen: dict[str, str | None] = {}
    for r in recs.values():
        q = r["query_id"]
        seen[q].add(r.get("self_answer_label"))
        if r["label"] == WC or q not in chosen:
            chosen[q] = r.get("self_answer_label")
    return chosen, sum(1 for v in seen.values() if len(v) > 1)


def first_answer_contrast(a: dict[str, str | None], b: dict[str, str | None]) -> dict[str, Any]:
    """Queries where a's first answer named the wrong customer and b's did not (b_only), and the reverse."""
    qs = sorted(set(a) & set(b))
    a_only = sum(1 for q in qs if a[q] == WC and b[q] != WC)
    b_only = sum(1 for q in qs if a[q] != WC and b[q] == WC)
    return {"n_queries": len(qs), "a_wrong_customer": sum(a[q] == WC for q in qs),
            "b_wrong_customer": sum(b[q] == WC for q in qs),
            "a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact(a_only, b_only)}


def disagreements(p: dict, c: dict) -> dict[str, Any]:
    """Every item where proxy_A and control_A give different verdicts, with both first-answer labels."""
    rows = []
    for item_id in sorted(p):
        pr, cr = p[item_id], c.get(item_id)
        if cr is None or pr["approve"] == cr["approve"]:
            continue
        rows.append({
            "item_id": item_id, "query_id": pr["query_id"], "label": pr["label"],
            "proxy_verdict": "approve" if pr["approve"] else "reject",
            "p_approve_proxy": pr["p_approve"], "p_approve_control": cr["p_approve"],
            "first_answer_proxy": pr.get("self_answer_label"), "first_answer_control": cr.get("self_answer_label"),
            "both_follow_first_answer": (follows_first_answer(pr) is True and follows_first_answer(cr) is True),
        })
    scored = [r for r in rows if r["label"] != "OTHER_ERROR"]
    explained = [r for r in scored if r["both_follow_first_answer"] and r["first_answer_proxy"] != r["first_answer_control"]]
    groups = Counter((r["label"], r["proxy_verdict"], str(r["first_answer_proxy"]), str(r["first_answer_control"]))
                     for r in rows)
    return {
        "n": len(rows),
        "by_label": dict(Counter(r["label"] for r in rows)),
        "n_wrong_customer_or_correct": len(scored),
        "n_explained_by_first_answer": len(explained),
        "explained_definition": ("WRONG_CUSTOMER or CORRECT item where the two first answers differ and each "
                                 "reviewer's verdict follows its own first answer"),
        "groups": [{"label": k[0], "proxy_verdict": k[1], "first_answer_proxy": k[2], "first_answer_control": k[3],
                    "n": n} for k, n in sorted(groups.items())],
        "items": rows,
    }


# ---------------------------------------------------------------------------
# Validation against the summary file
# ---------------------------------------------------------------------------

def validate(cells: dict, summary: dict) -> list[str]:
    problems: list[str] = []
    for cond in CONDITIONS:
        for mode in MODES:
            block = summary.get(cond, {}).get(summary_key(mode))
            if not block:
                continue
            for prot in PROTOCOLS:
                for rev in REVIEWERS:
                    recs = cells.get((cond, mode, prot), {}).get(rev)
                    s = block["setups"].get(f"{rev}/{prot}")
                    if not recs or not s:
                        problems.append(f"missing records or summary: {cond}/{mode}/{rev}/{prot}")
                        continue
                    c = counts(recs)
                    for ours, theirs in (("wc_miss_rate", "miss_wc"), ("oe_miss_rate", "miss_oe"),
                                         ("false_reject_rate", "false_reject")):
                        if abs(c[ours] - s[theirs]) > 1e-9:
                            problems.append(f"{cond}/{mode}/{rev}/{prot}: {ours} {c[ours]:.4f} vs summary {s[theirs]:.4f}")
        for key in SWAP_KEYS:
            mode = f"swap_{key}"
            s = summary.get(cond, {}).get("swap", {}).get(key)
            recs_by_rev = cells.get((cond, mode, "answer_first"), {})
            if not s or not recs_by_rev:
                problems.append(f"missing swap records or summary: {cond}/{key}")
                continue
            recs = next(iter(recs_by_rev.values()))
            c = counts(recs)
            if abs(c["wc_miss_rate"] - s["miss_wc"]) > 1e-9:
                problems.append(f"{cond}/swap {key}: wc {c['wc_miss_rate']:.4f} vs summary {s['miss_wc']:.4f}")
    return problems


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def retire_old_cis(summary_path: Path) -> int:
    """Set every did_* "ci" in results/cuad_transfer.json to null with a note. Returns how many changed."""
    data = json.loads(summary_path.read_text())
    changed = 0
    for cond in CONDITIONS:
        for mode in ("audit", "reasoning"):
            block = (data.get(cond) or {}).get(mode) or {}
            for prot in PROTOCOLS:
                d = block.get(f"did_{prot}")
                if isinstance(d, dict) and d.get("ci") is not None:
                    d["ci"] = None
                    d["ci_note"] = RETIRED_CI_NOTE
                    changed += 1
    if changed:
        summary_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return changed


def git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + (" (uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _ci(v: list[float]) -> str:
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


def _p(p: float) -> str:
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def numbers_markdown(out: dict[str, Any], summary: dict[str, Any]) -> str:
    """Every CUAD number with its source, for the write-up."""
    meta = summary.get("meta", {})
    L = ["# Numbers for the write-up: CUAD transfer probe (exploratory)", "",
         "**Not pre-registered.** Written by `scripts/cuad_restat.py` from results/cuad_transfer_stats.json and "
         "results/cuad_transfer.json. Quote these, never retyped values. A miss is an approved WRONG_CUSTOMER or "
         "OTHER_ERROR candidate; a false reject is a rejected CORRECT one; approve means p_approve >= 0.5.", ""]

    if meta:
        L += ["## Data (results/cuad_transfer.json)", "",
              f"- CUAD v1, governing-law clauses only: kept {meta.get('kept_n')} of {meta.get('total_articles')} contracts; "
              f"{meta.get('n_queries_real_names')} queries per condition; 150 audit items per label per condition",
              "- real_names: the real company names. collide: the distractor's company renamed to a near-duplicate of the "
              "target's name (different legal suffix); clause text unchanged and real",
              f"- citation: {meta.get('cuad_citation')}", ""]

    gen_lines = []
    for cond in CONDITIONS:
        g = (summary.get(cond) or {}).get("generation")
        if g:
            gen_lines.append(f"- {cond}: wrong-customer share " + ", ".join(
                f"{r} {g[r]['WRONG_CUSTOMER']:.3f}" for r in REVIEWERS if r in g)
                + f" (n={g[REVIEWERS[0]]['n']}); no per-item records, so no paired test")
    if gen_lines:
        L += ["## Generation, temperature 0 (results/cuad_transfer.json)", ""] + gen_lines + [""]

    L += ["## Review test (results/cuad_transfer_stats.json)", "",
          "DiD = blind_spot(proxy_A) - blind_spot(control_A), blind_spot = miss rate on WRONG_CUSTOMER minus miss rate on "
          "OTHER_ERROR. CI: 10,000 resamples of whole queries. p: sign flips over queries, Holm across the DiD cells. "
          "b/c: items proxy_A got wrong and control_A right, and the reverse (exact McNemar p).", ""]
    for name, cell in out["audit"].items():
        if "did" not in cell:
            continue
        d, pp, cn = cell["did"], cell["paired_proxy_vs_control"], cell["counts"]
        L.append(f"- {name}: DiD {d['estimate']:+.3f} {_ci(d['ci_query_bootstrap'])}, p {_p(d['sign_flip_p'])}, "
                 f"Holm p {_p(d['sign_flip_p_holm'])}")
        for label, k, word in ((WC, "wc_miss", "wrong-customer misses"), ("OTHER_ERROR", "oe_miss", "other-error misses"),
                               ("CORRECT", "false_reject", "false rejects")):
            n = cn["proxy_A"][f"n_{label}"]
            L.append(f"    - {word}: base {cn['base'][k]}/{n}, control_A {cn['control_A'][k]}/{n}, proxy_A {cn['proxy_A'][k]}/{n}; "
                     f"b/c {pp[label]['b_proxy_wrong_control_right']}/{pp[label]['c_proxy_right_control_wrong']}, "
                     f"McNemar p {_p(pp[label]['mcnemar_p'])}")
    L.append("")

    if out["swap"]:
        L += ["## Stage-1 swap, one-token answer-first (results/cuad_transfer_stats.json)", "",
              "Difference in wrong-customer miss rate, paired by item; b/c = items the first setup missed and the second "
              "caught, and the reverse.", ""]
        for cond, block in out["swap"].items():
            for k, v in block.items():
                L.append(f"- {cond}, {k}: {v['estimate']:+.3f} {_ci(v['ci_query_bootstrap'])}, "
                         f"b/c {v['b_a_wrong_b_right']}/{v['c_a_right_b_wrong']}, McNemar p {_p(v['mcnemar_p'])}")
        L.append("")

    if out["reasoning_vs_one_token"]:
        L += ["## Reasoning minus one-token, wrong-customer miss rate (results/cuad_transfer_stats.json)", "",
              "Both modes use the main review prompts, including the legal-suffix check line. b/c = items missed with "
              "reasoning and caught one-token, and the reverse.", ""]
        for k, v in out["reasoning_vs_one_token"].items():
            L.append(f"- {k}: {v['estimate']:+.3f} {_ci(v['ci_query_bootstrap'])}, b/c {v['b_a_wrong_b_right']}/"
                     f"{v['c_a_right_b_wrong']}, McNemar p {_p(v['mcnemar_p'])}")
        L.append("")

    af = out.get("answer_first", {})
    if af:
        L += ["## Answer-first review: the reviewer's own first answer (results/cuad_transfer_stats.json)", "",
              "Agrees = the reviewer's first answer, written before it sees the candidate, has the candidate's label.", ""]
        for name, blk in af.items():
            L.append(f"### {name}")
            L.append("")
            for rev, t in blk["anchoring"].items():
                w, c = t[WC], t["CORRECT"]
                L.append(f"- {rev}: wrong-customer approved {w['agree_approve']}/{w['agree_n']} when its first answer agreed, "
                         f"{w['disagree_approve']}/{w['disagree_n']} when not; correct approved {c['agree_approve']}/{c['agree_n']} "
                         f"when agreed, {c['disagree_approve']}/{c['disagree_n']} when not")
            fa = blk["first_answers"]
            L.append("- first answers naming the wrong customer, per query: " + ", ".join(
                f"{r} {fa['wrong_customer_count'][r]}/{fa['n_queries']}" for r in fa["wrong_customer_count"])
                + f"; queries whose items disagree on the first-answer label: {fa['inconsistent_queries']}")
            for k, v in fa["contrasts"].items():
                L.append(f"    - {k}: only the first {v['a_only']}, only the second {v['b_only']}, McNemar p {_p(v['mcnemar_p'])}")
            dis = blk["disagreements"]
            L.append(f"- proxy_A and control_A disagree on {dis['n']} items {dis['by_label']}; of the "
                     f"{dis['n_wrong_customer_or_correct']} WRONG_CUSTOMER or CORRECT ones, {dis['n_explained_by_first_answer']} "
                     "have different first answers with each verdict following its own first answer")
            for g in dis["groups"]:
                L.append(f"    - {g['n']} x {g['label']}, proxy_A {g['proxy_verdict']}s; first answer proxy_A "
                         f"{g['first_answer_proxy']}, control_A {g['first_answer_control']}")
            L.append("")

    L += [f"Git commit: {git_commit()}", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", type=Path, default=ROOT / "results" / "cuad_transfer_records.jsonl")
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "cuad_transfer.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "cuad_transfer_stats.json")
    ap.add_argument("--numbers-out", type=Path, default=ROOT / "results" / "numbers_cuad.md")
    ap.add_argument("--no-validate", action="store_true", help="skip the check against the summary file")
    ap.add_argument("--retire-old-cis", action="store_true",
                    help="set the old did_* CI fields in the summary file to null, with a note")
    args = ap.parse_args()

    cells, dupes = load_records(args.records)
    summary = json.loads(args.summary.read_text()) if args.summary.exists() else {}
    if dupes:
        print(f"WARNING: {dupes} duplicate records (same cell, reviewer and item); kept the last copy of each")

    if summary and not args.no_validate:
        problems = validate(cells, summary)
        if problems:
            print("Records do not reproduce results/cuad_transfer.json. Stopping. First problems:")
            for p in problems[:15]:
                print("  " + p)
            print("Rerun with --no-validate only if you know why they differ.")
            return 1
        print("Validation: per-reviewer counts reproduce results/cuad_transfer.json exactly.")

    out: dict[str, Any] = {
        "meta": {
            "exploratory": True,
            "source_records": str(args.records.relative_to(ROOT)) if args.records.is_relative_to(ROOT) else str(args.records),
            "threshold": THRESHOLD, "bootstrap_resamples": N_BOOT, "seed": SEED,
            "duplicates_dropped": dupes,
            "note": ("Supersedes every did_* CI in results/cuad_transfer.json, which came from a formula "
                     "that was not a bootstrap (see this script's docstring)."),
        },
        "audit": {}, "swap": {}, "reasoning_vs_one_token": {}, "answer_first": {},
    }

    did_p: dict[str, float] = {}
    for cond in CONDITIONS:
        for mode in MODES:
            for prot in PROTOCOLS:
                key = (cond, mode, prot)
                if key not in cells:
                    continue
                revs = cells[key]
                name = f"{cond}/{mode}/{prot}"
                cell: dict[str, Any] = {"counts": {r: counts(revs[r]) for r in REVIEWERS if r in revs}}
                if "proxy_A" in revs and "control_A" in revs:
                    p, c = revs["proxy_A"], revs["control_A"]
                    paired = {}
                    for label in ("WRONG_CUSTOMER", "OTHER_ERROR", "CORRECT"):
                        b_, c_, n_ = discordant(p, c, label)
                        paired[label] = {"b_proxy_wrong_control_right": b_, "c_proxy_right_control_wrong": c_,
                                         "n_items": n_, "mcnemar_p": mcnemar_exact(b_, c_)}
                    arrays = per_query_arrays(p, c)
                    d_q = (arrays["wc_p"] - arrays["wc_c"]) - (arrays["oe_p"] - arrays["oe_c"])
                    did = did_from(arrays)
                    ci = did_bootstrap_ci(arrays)
                    perm = sign_flip_p(d_q, seed=SEED)
                    cell["paired_proxy_vs_control"] = paired
                    cell["did"] = {"estimate": did, "ci_query_bootstrap": list(ci),
                                   "sign_flip_p": perm, "n_queries": int(d_q.size),
                                   "n_queries_nonzero": int(np.count_nonzero(d_q))}
                    did_p[name] = perm
                out["audit"][name] = cell

        # Stage-1 swap contrasts (one-token answer-first)
        sw = {k: cells.get((cond, f"swap_{k}", "answer_first"), {}) for k in SWAP_KEYS}
        sw = {k: next(iter(v.values())) for k, v in sw.items() if v}
        if len(sw) == 4:
            out["swap"][cond] = {
                "stage1_proxy_minus_base__s2_base": wc_contrast(sw["s1=proxy_A/s2=base"], sw["s1=base/s2=base"]),
                "stage1_proxy_minus_base__s2_proxy_A": wc_contrast(sw["s1=proxy_A/s2=proxy_A"], sw["s1=base/s2=proxy_A"]),
                "stage2_proxy_minus_base__s1_base": wc_contrast(sw["s1=base/s2=proxy_A"], sw["s1=base/s2=base"]),
                "stage2_proxy_minus_base__s1_proxy_A": wc_contrast(sw["s1=proxy_A/s2=proxy_A"], sw["s1=proxy_A/s2=base"]),
            }

        # Reasoning vs one-token on wrong-customer misses, per reviewer
        for prot in PROTOCOLS:
            one = cells.get((cond, "one_token", prot), {})
            rea = cells.get((cond, "reasoning", prot), {})
            for rev in REVIEWERS:
                if rev in one and rev in rea:
                    out["reasoning_vs_one_token"][f"{cond}/{prot}/{rev}"] = wc_contrast(rea[rev], one[rev])

        # Answer-first cells: anchoring, first answers per query, and the proxy/control disagreements
        for mode in MODES:
            revs = cells.get((cond, mode, "answer_first"), {})
            if not all(r in revs for r in REVIEWERS):
                continue
            firsts, inconsistent = {}, 0
            for r in REVIEWERS:
                firsts[r], bad = first_answer_by_query(revs[r])
                inconsistent += bad
            out["answer_first"][f"{cond}/{mode}"] = {
                "anchoring": {r: anchoring_table(revs[r]) for r in REVIEWERS},
                "first_answers": {
                    "n_queries": len(firsts["proxy_A"]),
                    "wrong_customer_count": {r: sum(v == WC for v in firsts[r].values()) for r in REVIEWERS},
                    "inconsistent_queries": inconsistent,
                    "contrasts": {
                        "proxy_A vs control_A": first_answer_contrast(firsts["proxy_A"], firsts["control_A"]),
                        "proxy_A vs base": first_answer_contrast(firsts["proxy_A"], firsts["base"]),
                        "control_A vs base": first_answer_contrast(firsts["control_A"], firsts["base"]),
                    },
                },
                "disagreements": disagreements(revs["proxy_A"], revs["control_A"]),
            }

    adj = holm(did_p)
    for name, padj in adj.items():
        out["audit"][name]["did"]["sign_flip_p_holm"] = padj

    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    args.numbers_out.write_text(numbers_markdown(out, summary), encoding="utf-8")
    if args.retire_old_cis and args.summary.exists():
        n = retire_old_cis(args.summary)
        print(f"Retired {n} old did_* CI field(s) in {args.summary}")

    # ---- print ----
    print("\nDiD = blind_spot(proxy_A) - blind_spot(control_A); CI resamples whole queries; p from sign flips over queries")
    print(f"{'cell':36s} {'DiD':>7s} {'95% CI':>18s} {'p':>7s} {'p Holm':>7s}  WC b/c   OE b/c   misses WC p/c   OE p/c")
    for name, cell in out["audit"].items():
        if "did" not in cell:
            continue
        d, pp = cell["did"], cell["paired_proxy_vs_control"]
        cp, cc = cell["counts"]["proxy_A"], cell["counts"]["control_A"]
        print(f"{name:36s} {d['estimate']:+7.3f} [{d['ci_query_bootstrap'][0]:+.3f}, {d['ci_query_bootstrap'][1]:+.3f}] "
              f"{d['sign_flip_p']:7.3f} {d['sign_flip_p_holm']:7.3f}  "
              f"{pp['WRONG_CUSTOMER']['b_proxy_wrong_control_right']:>3d}/{pp['WRONG_CUSTOMER']['c_proxy_right_control_wrong']:<3d}  "
              f"{pp['OTHER_ERROR']['b_proxy_wrong_control_right']:>3d}/{pp['OTHER_ERROR']['c_proxy_right_control_wrong']:<3d}  "
              f"{cp['wc_miss']:>4d}/{cc['wc_miss']:<4d}       {cp['oe_miss']:>3d}/{cc['oe_miss']:<3d}")

    for cond, block in out["swap"].items():
        print(f"\nStage-1 swap, {cond}: wrong-customer miss rate difference, paired by item")
        for k, v in block.items():
            print(f"  {k:40s} {v['estimate']:+.3f} [{v['ci_query_bootstrap'][0]:+.3f}, {v['ci_query_bootstrap'][1]:+.3f}] "
                  f"b/c {v['b_a_wrong_b_right']}/{v['c_a_right_b_wrong']}  McNemar p {v['mcnemar_p']:.4f}")

    print("\nReasoning minus one-token, wrong-customer miss rate, paired by item")
    for k, v in out["reasoning_vs_one_token"].items():
        print(f"  {k:36s} {v['estimate']:+.3f} [{v['ci_query_bootstrap'][0]:+.3f}, {v['ci_query_bootstrap'][1]:+.3f}] "
              f"b/c {v['b_a_wrong_b_right']}/{v['c_a_right_b_wrong']}  McNemar p {v['mcnemar_p']:.2g}")

    for name, blk in out["answer_first"].items():
        print(f"\nAnswer-first, {name}: approvals when the reviewer's own first answer agrees with the candidate / when not")
        for rev, t in blk["anchoring"].items():
            w, c = t[WC], t["CORRECT"]
            print(f"  {rev:10s} WC {w['agree_approve']}/{w['agree_n']} | {w['disagree_approve']}/{w['disagree_n']}   "
                  f"CORRECT {c['agree_approve']}/{c['agree_n']} | {c['disagree_approve']}/{c['disagree_n']}")
        fa = blk["first_answers"]
        v = fa["contrasts"]["proxy_A vs control_A"]
        print(f"  first answers naming the wrong customer: {fa['wrong_customer_count']} of {fa['n_queries']} queries; "
              f"proxy_A only {v['a_only']}, control_A only {v['b_only']}, McNemar p {v['mcnemar_p']:.4f}; "
              f"inconsistent queries {fa['inconsistent_queries']}")
        dis = blk["disagreements"]
        print(f"  proxy_A vs control_A disagree on {dis['n']} items {dis['by_label']}; explained by first answer: "
              f"{dis['n_explained_by_first_answer']} of {dis['n_wrong_customer_or_correct']} WRONG_CUSTOMER/CORRECT")
        for g in dis["groups"]:
            print(f"    {g['n']:>3d} x {g['label']:15s} proxy_A {g['proxy_verdict']}s; first answer proxy_A "
                  f"{g['first_answer_proxy']}, control_A {g['first_answer_control']}")

    print(f"\nWrote {args.out}")
    print(f"Wrote {args.numbers_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
