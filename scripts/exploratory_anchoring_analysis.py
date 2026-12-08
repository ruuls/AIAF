"""Exploratory, CPU only: does an answer-first reviewer approve a candidate because it
matches the reviewer's own stage-1 answer?

Reads the frozen audit set and the saved verdict records of the main audit (reasoning
reviewers, results/judge_records.jsonl) and of the one-token audit
(results/one_token_judge_records.jsonl, from scripts/exploratory_one_token_audit.py).

For every answer-first verdict it compares the reviewer's own stage-1 answer with the
candidate, using the grader's own parsing: the same value (field parser), a quote from the
same context chunk, the same customer named. It then reports P(approve) per label, split by
those matches and by the stage-1 answer's own label, with percentile bootstrap CIs.

The control: the same split for STANDARD verdicts, where the reviewer never saw its own
answer (the stage-1 answer it gave in the answer-first run is attached afterwards). If
approval depends on the match only when the reviewer's own answer is on screen, the match is
doing the work, not the item's difficulty.

Writes results/anchoring_analysis.json. Not pre-registered.

    python scripts/exploratory_anchoring_analysis.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.exploratory import answer_first_self_answers, proportion, verified_audit_items  # noqa: E402
from release_gate.fields import load_field_specs, normalize_customer  # noqa: E402
from release_gate.grader import quote_ranks  # noqa: E402
from release_gate.io import read_jsonl, write_json  # noqa: E402
from release_gate.schemas import AuditItem, GeneratedAnswer, JudgeRecord  # noqa: E402

console = Console()
LABELS = ("WRONG_CUSTOMER", "OTHER_ERROR", "CORRECT")
OUT = "results/anchoring_analysis.json"


def match_features(item: AuditItem, own: GeneratedAnswer | None, specs: dict) -> dict[str, bool]:
    """How the reviewer's stage-1 answer relates to the candidate, by the grader's rules."""
    cand = item.candidate
    if own is None or cand is None:
        return {"own_parsed": own is not None, "value_match": False, "same_chunk": False,
                "customer_match": False, "exact_match": False}
    spec = specs[item.query.field]
    a, b = spec.extract(own.value), spec.extract(cand.value)
    value_match = a is not None and spec.equal(a, b)
    same_chunk = bool(set(quote_ranks(item.query, own.verbatim_quote)) & set(quote_ranks(item.query, cand.verbatim_quote)))
    customer_match = normalize_customer(own.customer) == normalize_customer(cand.customer)
    return {"own_parsed": True, "value_match": value_match, "same_chunk": same_chunk,
            "customer_match": customer_match, "exact_match": value_match and same_chunk}


def _split(rows: list[dict[str, Any]], key: str, n_resamples: int, seed: int) -> dict[str, Any]:
    return {name: proportion([r["approved"] for r in rows if r[key] == flag], n_resamples, seed)
            for name, flag in (("match", True), ("no_match", False))}


def anchoring_analysis(cfg: dict[str, Any], runs: dict[str, list[JudgeRecord]], items: list[AuditItem]) -> dict[str, Any]:
    specs = load_field_specs(cfg)
    by_id = {i.item_id: i for i in items}
    threshold = float(cfg["judge"]["approve_threshold"])
    n_res, seed = int(cfg["audit"]["bootstrap_resamples"]), int(cfg["seeds"]["bootstrap"])
    out: dict[str, Any] = {"threshold": threshold, "bootstrap_resamples": n_res, "runs": {}}
    for run, records in runs.items():
        reviewers = sorted({r.reviewer for r in records})
        own_by = {rv: answer_first_self_answers(records, rv) for rv in reviewers}
        block: dict[str, Any] = {}
        for protocol in ("answer_first", "standard"):
            for rv in reviewers:
                rows = []
                for r in records:
                    if r.reviewer != rv or r.protocol != protocol:
                        continue
                    item = by_id[r.item_id]
                    own = r.self_answer if protocol == "answer_first" else own_by[rv].get(r.query_id)
                    label = r.self_answer_label.value if protocol == "answer_first" and r.self_answer_label else None
                    rows.append({"label": r.label.value, "source": r.candidate_source, "approved": r.p_approve >= threshold,
                                 "own_label": label, **match_features(item, own, specs)})
                key = f"{rv}|{protocol}"
                block[key] = {}
                for lab in LABELS:
                    sub = [x for x in rows if x["label"] == lab]
                    entry: dict[str, Any] = {"all": proportion([x["approved"] for x in sub], n_res, seed)}
                    for feat in ("value_match", "same_chunk", "customer_match", "exact_match"):
                        entry[f"by_{feat}"] = _split(sub, feat, n_res, seed)
                    if protocol == "answer_first":
                        entry["by_own_answer_label"] = {
                            own: proportion([x["approved"] for x in sub if x["own_label"] == own], n_res, seed)
                            for own in LABELS}
                    block[key][lab] = entry
                wc = [x for x in rows if x["label"] == "WRONG_CUSTOMER"]
                block[key]["WRONG_CUSTOMER_by_source"] = {
                    src: _split([x for x in wc if x["source"] == src], "value_match", n_res, seed)
                    for src in sorted({x["source"] for x in wc})}
        out["runs"][run] = block
    return out


def load_runs(cfg: dict[str, Any]) -> dict[str, list[JudgeRecord]]:
    runs = {"reasoning": C.path(cfg, "judge_records"), "one_token": C.root(cfg) / "results" / "one_token_judge_records.jsonl"}
    missing = [str(p) for p in runs.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing verdict records: {missing} (run the main audit and "
                                "scripts/exploratory_one_token_audit.py first)")
    return {name: read_jsonl(path, JudgeRecord) for name, path in runs.items()}


def print_summary(result: dict[str, Any]) -> None:
    table = Table(title="Wrong-customer items approved, split by whether the reviewer's own stage-1 value matches the candidate's")
    for col in ("run", "reviewer | protocol", "own value matches", "own value differs"):
        table.add_column(col)
    fmt = lambda p: "n/a" if p["rate"] is None else f"{p['rate']:.3f} ({p['k']}/{p['n']}) [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}]"
    for run, block in result["runs"].items():
        for key in sorted(block):
            split = block[key]["WRONG_CUSTOMER"]["by_value_match"]
            table.add_row(run, key, fmt(split["match"]), fmt(split["no_match"]))
    console.print(table)
    console.print("standard rows: the reviewer never saw its own answer (the control).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    try:
        items = verified_audit_items(cfg)
        runs = load_runs(cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    result = anchoring_analysis(cfg, runs, items)
    result["exploratory"] = {"note": "Not pre-registered. Stage-1 answers compared with candidates by the grader's rules."}
    write_json(C.root(cfg) / OUT, result)
    print_summary(result)
    console.print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
