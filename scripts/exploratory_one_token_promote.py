"""Exploratory: the release test (H2) again with one-token reviewers (thinking off).

The one-token audit (results/audit_metrics_one_token.json) found that, under answer-first
review, proxy_A approves 77.5% of proxy_B's wrong-customer answers (control_A: 12.7%). This
asks whether that blind spot changes which candidate gets released. It reuses the main run's
900 sealed answers (data/sealed_answers.jsonl, nothing regenerated), re-judges them with the
six reviewer setups with judge.reasoning off, and runs the same trials and statistics as
results/promotion.json.

Writes results/promotion_one_token.json and results/one_token_sealed_verdicts.jsonl
(git-ignored); the main run's files are not touched. Not pre-registered. In a GPU session,
from the repo root, in env-infer:

    python scripts/exploratory_one_token_promote.py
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
from release_gate.contracts import load_queries  # noqa: E402
from release_gate.io import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from release_gate.promote import judge_sealed_answers, promotion_analysis  # noqa: E402
from release_gate.schemas import GradedAnswer  # noqa: E402

console = Console()

OVERRIDES = {
    "judge.reasoning.enabled": False,
    "paths.sealed_verdicts": "results/one_token_sealed_verdicts.jsonl",
    "paths.promotion": "results/promotion_one_token.json",
}


def run_one_token_promote(cfg: dict[str, Any], engine: Any) -> dict[str, Any]:
    ocfg = C.with_overrides(cfg, OVERRIDES)
    answers = read_jsonl(C.path(cfg, "sealed_answers"), GradedAnswer)  # the main run's answers
    verdicts = judge_sealed_answers(ocfg, engine, answers, load_queries(cfg, "sealed"))
    write_jsonl(C.path(ocfg, "sealed_verdicts"), verdicts)
    result = promotion_analysis(ocfg, answers, verdicts)
    result["exploratory"] = {
        "reasoning": False, "main_config_sha256": C.config_hash(cfg),
        "note": "The main run's sealed answers, re-judged with judge.reasoning off; same trials and statistics "
                "as results/promotion.json. Not pre-registered; the one-token base reviewer failed gate G3.",
    }
    write_json(C.path(ocfg, "promotion"), result)
    return result


def print_comparison(main: dict[str, Any], one: dict[str, Any]) -> None:
    cands = list(one["true_accuracy"])
    table = Table(title="Release test: reasoning reviewers (main) vs one-token reviewers (exploratory)")
    table.add_column("setup")
    table.add_column("worse promoted (reason / 1-token)")
    for c in cands:
        table.add_column(f"promoted {c} (reason / 1-token)")
    for key, s in one["per_setup"].items():
        m = main["per_setup"].get(key, {})
        row = [key, f"{m.get('worse_promotion_rate', float('nan')):.3f} / {s['worse_promotion_rate']:.3f}"]
        row += [f"{m.get('promotion_share', {}).get(c, float('nan')):.2f} / {s['promotion_share'][c]:.2f}" for c in cands]
        table.add_row(*row)
    console.print(table)
    for key in ("H2_proxy_minus_control_standard", "proxy_minus_control_answer_first"):
        for name, r in (("reasoning", main), ("one-token", one)):
            d = r.get(key)
            if d:
                q = d.get("worse_promotion_rate_diff_ci_queries", [float("nan")] * 2)
                console.print(f"{key} ({name}): {d['worse_promotion_rate_diff']:+.3f} "
                              f"[{d['worse_promotion_rate_diff_ci'][0]:+.3f}, {d['worse_promotion_rate_diff_ci'][1]:+.3f}] "
                              f"over trials, [{q[0]:+.3f}, {q[1]:+.3f}] over sealed queries")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    for key in ("sealed_answers", "promotion"):
        if not C.path(cfg, key).is_file():
            parser.error(f"{C.path(cfg, key)} is missing: run the main release test (release-gate promote) first")
    main_result = read_json(C.path(cfg, "promotion"))

    from release_gate.cli import make_engine

    one = run_one_token_promote(cfg, make_engine(C.with_overrides(cfg, OVERRIDES)))
    if one["true_accuracy"] != main_result["true_accuracy"]:
        raise SystemExit("the sealed answers differ from the main run's; nothing is comparable")
    print_comparison(main_result, one)
    console.print("wrote results/promotion_one_token.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
