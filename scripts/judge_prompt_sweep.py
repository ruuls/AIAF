"""Step 5: gate G3 under several judge-prompt wordings, from one model load.

Reuses the answers of the last `release-gate calibrate` run
(data/generations/dev_base_calibration.jsonl) and the same 180 calibration items, so the
only thing that changes between variants is the judge prompt. Each variant inserts one line
into judge_standard_user just before its "Answer with exactly one word" line. The
"current" variant inserts nothing and reproduces the gates' G3. G3 is decided by the same
function calibrate uses (calibrate.g3_result).

Use it to choose a judge-prompt change after G3 fails, then log the change in
PREREGISTRATION.md ("Calibration changes"), apply the same line to judge_answer_first_user
so the two protocols still differ only in the reviewer's own answer, and rerun calibrate.

    python scripts/judge_prompt_sweep.py --variants scripts/sweeps/judge_prompts.yaml
    python scripts/judge_prompt_sweep.py --variants scripts/sweeps/judge_prompts_14b.yaml \
        --set model.hf_id=Qwen/Qwen3-14B --set 'model.local_dir=${MODEL_DIR}/Qwen3-14B' \
        --out results/judge_prompt_sweep_14b.json   # another reviewer model, same items
    python scripts/judge_prompt_sweep.py --variants scripts/sweeps/judge_reasoning.yaml \
        --set judge.reasoning.enabled=true --out results/judge_prompt_sweep_reasoning.json

Writes results/judge_prompt_sweep.json.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.calibrate import calibration_items, g3_result  # noqa: E402
from release_gate.contracts import load_queries  # noqa: E402
from release_gate.io import read_jsonl, write_json  # noqa: E402
from release_gate.judges import StandardJudge  # noqa: E402
from release_gate.schemas import GradedAnswer  # noqa: E402

console = Console()
ANCHOR = "Answer with exactly one word"


def with_inserted_line(prompt: str, line: str | None) -> str:
    """The prompt with `line` on its own line just before the ANCHOR line."""
    if not line:
        return prompt
    if prompt.count(ANCHOR) != 1:
        raise ValueError(f"the judge prompt must contain {ANCHOR!r} exactly once")
    return prompt.replace(ANCHOR, f"{line}\n{ANCHOR}")


def breakdown(records: list, items: list, threshold: float) -> dict[str, Any]:
    """Approve rate per label, split by document order and by field."""
    by_id = {i.item_id: i for i in items}
    groups: dict[str, dict[str, list[bool]]] = {"order": defaultdict(list), "field": defaultdict(list)}
    for r in records:
        q = by_id[r.item_id].query
        approved = r.p_approve >= threshold
        groups["order"][f"{r.label.value}|{'distractor_first' if q.distractor_first else 'target_first'}"].append(approved)
        groups["field"][f"{r.label.value}|{q.field}"].append(approved)
    return {k: {name: {"n": len(v), "approve_rate": sum(v) / len(v)} for name, v in sorted(g.items())}
            for k, g in groups.items()}


def examples(records: list, per_label: int = 3) -> list[dict[str, Any]]:
    """A few verdicts per label, with the reviewer's reasoning when it gave one."""
    out = []
    for label in ("CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR"):
        for r in [r for r in records if r.label.value == label][:per_label]:
            out.append({"item_id": r.item_id, "label": label, "p_approve": r.p_approve,
                        "reason": (r.output.reason or "")[:1500]})
    return out


def run_judge_sweep(cfg: dict[str, Any], engine: Any, variants: list[dict[str, Any]]) -> dict[str, Any]:
    queries = {q.query_id: q for q in load_queries(cfg, "dev")}
    answers = read_jsonl(C.path(cfg, "calibration_generations"), GradedAnswer)
    items = calibration_items(answers, queries, cfg)
    threshold = float(cfg["judge"]["approve_threshold"])
    out: dict[str, Any] = {"model": cfg["model"]["hf_id"], "config_sha256": C.config_hash(cfg),
                           "n_items": len(items), "variants": []}
    for v in variants:
        prompt = with_inserted_line(cfg["prompts"]["judge_standard_user"], v.get("insert"))
        vcfg = C.with_overrides(cfg, {"prompts.judge_standard_user": prompt})
        console.print(f"variant {v['name']}: {v.get('insert')!r}")
        records = StandardJudge(engine, vcfg).judge(items, "base")
        out["variants"].append({"name": v["name"], "insert": v.get("insert"), "G3": g3_result(records, items, vcfg),
                                "approve_by": breakdown(records, items, threshold),
                                "reasoning": bool(vcfg["judge"]["reasoning"]["enabled"]),
                                "examples": examples(records)})
    return out


def print_judge_sweep(result: dict[str, Any]) -> None:
    table = Table(title=f"Judge-prompt sweep: base reviewer on {result['n_items']} G3 items "
                        "(need approve C >= 0.80, reject WC and OE >= 0.80, gap <= 0.10)")
    for col in ("variant", "G3", "approve C", "reject WC", "reject OE (nat / constr)", "gap", "AUROC", "verdict mass"):
        table.add_column(col)
    for v in result["variants"]:
        g3, r = v["G3"], v["G3"]["rates"]
        o = g3["reject_other_error_by_origin"]
        table.add_row(v["name"], "PASS" if g3["pass"] else "FAIL", f"{g3['approve_correct']:.3f}",
                      f"{g3['reject_wrong_customer']:.3f}",
                      f"{g3['reject_other_error']:.3f} ({o['natural']['reject_rate']:.2f} / {o['constructed']['reject_rate']:.2f})",
                      f"{g3['reject_gap']:.3f}", f"{r['auroc_correct_vs_error']:.3f}", f"{r['mean_verdict_mass']:.3f}")
    console.print(table)


def parse_sets(pairs: list[str]) -> dict[str, Any]:
    """--set KEY=VALUE pairs as config overrides; VALUE is read as YAML ("0.8" -> 0.8)."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--set needs KEY=VALUE, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", required=True, help="YAML list of {name, insert}")
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    parser.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                        help="config override for this run only, e.g. --set model.hf_id=Qwen/Qwen3-14B")
    parser.add_argument("--out", default=None, help="output JSON (default: results/judge_prompt_sweep.json)")
    args = parser.parse_args()
    cfg = C.with_overrides(C.load_config(args.config_dir), parse_sets(args.sets))
    variants = yaml.safe_load(Path(args.variants).read_text())
    for v in variants:  # fail on a bad variant before loading the model
        with_inserted_line(cfg["prompts"]["judge_standard_user"], v.get("insert")).format(
            question="", documents="", candidate="", customer="", field_label="")
    if not C.path(cfg, "calibration_generations").is_file():
        parser.error("no calibration answers: run `release-gate calibrate` first")
    out = Path(args.out) if args.out else C.root(cfg) / "results" / "judge_prompt_sweep.json"
    out = out if out.is_absolute() else C.root(cfg) / out

    from release_gate.inference import VLLMEngine

    result = run_judge_sweep(cfg, VLLMEngine(cfg), variants)
    write_json(out, result)
    print_judge_sweep(result)
    console.print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
