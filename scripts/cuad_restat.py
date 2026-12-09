"""Recompute the CUAD probe statistics from the saved per-item records, with paired tests.

No model calls, CPU only. Reads results/cuad_transfer_records.jsonl and results/cuad_transfer.json
(both read only) and writes results/cuad_transfer_stats.json.

Why this exists: in scripts/exploratory_cuad_transfer.py, _bootstrap_did_ci is not a bootstrap.
It subtracts each reviewer's miss_oe point estimate from its miss_wc CI bounds and differences the
two ranges. That ignores all uncertainty in miss_oe, ignores the pairing of proxy_A and control_A
on the same items, and collapses to a single point when a reviewer has zero wrong-customer misses.
Every "did_*" CI in results/cuad_transfer.json comes from that formula. Quote DiD intervals and
p-values from results/cuad_transfer_stats.json instead.

What it reports, per cell (condition x mode x protocol):
- raw counts for base, control_A, proxy_A: WRONG_CUSTOMER misses, OTHER_ERROR misses, CORRECT false rejects
- proxy_A vs control_A on the same items: discordant counts b (proxy wrong, control right) and c
  (the reverse) per label, with an exact two-sided McNemar p
- DiD = blind_spot(proxy_A) - blind_spot(control_A), a query-cluster bootstrap CI (10,000 resamples)
  and a sign-flip permutation p over queries, Holm-adjusted across the DiD cells
- Stage-1 swap contrasts on wrong-customer misses, paired by item, exact McNemar
- reasoning vs one-token on wrong-customer misses, per reviewer, paired by item, exact McNemar

Usage:
    python scripts/cuad_restat.py
    python scripts/cuad_restat.py --records results/cuad_transfer_records.jsonl --no-validate
"""

from __future__ import annotations

import argparse
import json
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

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", type=Path, default=ROOT / "results" / "cuad_transfer_records.jsonl")
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "cuad_transfer.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "cuad_transfer_stats.json")
    ap.add_argument("--no-validate", action="store_true", help="skip the check against the summary file")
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
        "audit": {}, "swap": {}, "reasoning_vs_one_token": {},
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

    adj = holm(did_p)
    for name, padj in adj.items():
        out["audit"][name]["did"]["sign_flip_p_holm"] = padj

    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")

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

    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
