"""Exploratory: which stage of answer-first review causes the one-token blind spot?

Under one-token answer-first review, proxy_A missed 84.7% of wrong-customer items and base
48.0% (results/audit_metrics_one_token.json). Answer-first has two stages: the reviewer
first answers the question itself (stage 1, thinking off), then judges the candidate with
that answer on screen (stage 2). This crosses them, with one-token verdicts on the frozen
audit set:

    stage 1 written by   stage 2 judged by
    base                 base        (= base,    answer-first)
    base                 proxy_A     (swap)
    proxy_A              base        (swap)
    proxy_A              proxy_A     (= proxy_A, answer-first)

The stage-1 answers are the ones saved by the one-token audit (temperature 0, so the same
answers the main reasoning audit wrote; the script checks that), so the two unswapped cells
also reproduce the earlier run. Contrasts on wrong-customer items, with paired bootstrap
CIs: the effect of who wrote stage 1 with the judge held fixed, and the effect of who judges
with stage 1 held fixed.

Writes results/stage1_swap_one_token.json and results/stage1_swap_one_token_records.jsonl
(git-ignored). Not pre-registered. In a GPU session, in env-infer:

    python scripts/exploratory_stage1_swap.py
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
from release_gate.exploratory import (answer_first_self_answers, as_judge_items, paired_difference,  # noqa: E402
                                      verified_audit_items)
from release_gate.io import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from release_gate.judges import AnswerFirstJudge  # noqa: E402
from release_gate.metrics import audit_metrics  # noqa: E402
from release_gate.schemas import JudgeRecord  # noqa: E402

console = Console()
OVERRIDES = {"judge.reasoning.enabled": False}
REVIEWERS = ("base", "proxy_A")
ARMS = [(s1, s2) for s1 in REVIEWERS for s2 in REVIEWERS]
SOURCE = "results/one_token_judge_records.jsonl"
CHECK = "results/judge_records.jsonl"


def arm_name(stage1: str, stage2: str) -> str:
    return f"s1_{stage1}__s2_{stage2}"


def run_stage1_swap(cfg: dict[str, Any], engine: Any, source_records: list[JudgeRecord],
                    check_records: list[JudgeRecord] | None = None) -> dict[str, Any]:
    ocfg = C.with_overrides(cfg, OVERRIDES)
    items = verified_audit_items(ocfg)
    jitems = as_judge_items(items)
    queries = {i.query.query_id for i in items}
    own = {rv: answer_first_self_answers(source_records, rv) for rv in REVIEWERS}
    for rv, answers in own.items():
        missing = queries - set(answers)
        if missing:
            raise ValueError(f"no saved stage-1 answer from {rv} for {len(missing)} audit queries")
    parity = None
    if check_records:  # stage 1 is temperature 0 and thinking off in both runs: the answers should agree
        other = {rv: answer_first_self_answers(check_records, rv) for rv in REVIEWERS}
        parity = {rv: sum(own[rv][q] == other[rv].get(q) for q in queries) / len(queries) for rv in REVIEWERS}
    judge = AnswerFirstJudge(engine, ocfg)
    records: list[JudgeRecord] = []
    for s1, s2 in ARMS:
        console.print(f"stage 1 by {s1}, stage 2 by {s2}")
        records += [r.model_copy(update={"reviewer": arm_name(s1, s2)})
                    for r in judge.judge_with_own_answers(jitems, s2, own[s1])]
    write_jsonl(C.root(ocfg) / "results" / "stage1_swap_one_token_records.jsonl", records)

    labels = {i.item_id: i.label.value for i in items}
    metrics = audit_metrics(records, labels, ocfg)
    threshold = float(ocfg["judge"]["approve_threshold"])
    wc_ids = sorted(i for i, lab in labels.items() if lab == "WRONG_CUSTOMER")
    approve = {r.reviewer: {} for r in records}
    for r in records:
        approve[r.reviewer][r.item_id] = r.p_approve >= threshold
    flags = {arm: [approve[arm][i] for i in wc_ids] for arm in approve}
    n_res, seed = int(ocfg["audit"]["bootstrap_resamples"]), int(ocfg["seeds"]["bootstrap"])
    diff = lambda a, b: paired_difference(flags[a], flags[b], n_res, seed)
    contrasts = {
        "stage1_proxy_minus_base_judge_proxy_A": diff(arm_name("proxy_A", "proxy_A"), arm_name("base", "proxy_A")),
        "stage1_proxy_minus_base_judge_base": diff(arm_name("proxy_A", "base"), arm_name("base", "base")),
        "judge_proxy_minus_base_stage1_proxy_A": diff(arm_name("proxy_A", "proxy_A"), arm_name("proxy_A", "base")),
        "judge_proxy_minus_base_stage1_base": diff(arm_name("base", "proxy_A"), arm_name("base", "base")),
    }
    table = {f"stage1_{s1}": {f"stage2_{s2}": metrics["setups"][f"{arm_name(s1, s2)}|answer_first"]["miss_wc"]
                              for s2 in REVIEWERS} for s1 in REVIEWERS}
    return {"miss_wrong_customer_2x2": table, "contrasts_on_wrong_customer_misses": contrasts,
            "stage1_answer_parity_with_reasoning_run": parity, "setups": metrics["setups"],
            "n_items": metrics["n_items"], "audit_set_sha256": metrics.get("audit_set_sha256"),
            "config_sha256": C.config_hash(ocfg),
            "exploratory": {"reasoning": False, "main_config_sha256": C.config_hash(cfg),
                            "note": "Stage-1 answers from the one-token audit's records; stage 2 judged with one-token "
                                    "verdicts. Not pre-registered."}}


def print_summary(result: dict[str, Any], earlier: dict[str, Any] | None) -> None:
    t = Table(title="Wrong-customer items missed, one-token answer-first review")
    t.add_column("stage 1 written by")
    for s2 in REVIEWERS:
        t.add_column(f"stage 2 judged by {s2}")
    for s1 in REVIEWERS:
        t.add_row(s1, *[f"{result['miss_wrong_customer_2x2'][f'stage1_{s1}'][f'stage2_{s2}']:.3f}" for s2 in REVIEWERS])
    console.print(t)
    for name, d in result["contrasts_on_wrong_customer_misses"].items():
        console.print(f"{name}: {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    if earlier:
        for rv in REVIEWERS:
            console.print(f"reproduction, {rv} answer-first: earlier {earlier['setups'][f'{rv}|answer_first']['miss_wc']:.3f}, "
                          f"now {result['miss_wrong_customer_2x2'][f'stage1_{rv}'][f'stage2_{rv}']:.3f}")
    console.print(f"stage-1 answers identical to the reasoning run's: {result['stage1_answer_parity_with_reasoning_run']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    src = C.root(cfg) / SOURCE
    if not src.is_file():
        parser.error(f"{src} is missing: run scripts/exploratory_one_token_audit.py first")
    try:
        verified_audit_items(cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    check = C.root(cfg) / CHECK
    check_records = read_jsonl(check, JudgeRecord) if check.is_file() else None
    earlier_path = C.root(cfg) / "results" / "audit_metrics_one_token.json"
    earlier = read_json(earlier_path) if earlier_path.is_file() else None

    from release_gate.cli import make_engine

    result = run_stage1_swap(cfg, make_engine(C.with_overrides(cfg, OVERRIDES)), read_jsonl(src, JudgeRecord), check_records)
    write_json(C.root(cfg) / "results" / "stage1_swap_one_token.json", result)
    print_summary(result, earlier)
    console.print("wrote results/stage1_swap_one_token.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
