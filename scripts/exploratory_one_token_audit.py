"""Exploratory: the review test again with one-token reviewers (thinking off).

The main audit (results/audit_metrics.json) used reviewers that reason before their verdict
(judge.reasoning, calibration change 4), because no one-token reviewer passed gate G3. But
the adapters were trained with thinking off, so their training may not carry over to a
reviewer that thinks first. This reruns the same review test with only that switched off:
the same frozen audit set (its hash is checked), the same trained adapters, the same review
prompts, the same six setups, the same replication check and the same statistics.

It is exploratory and not pre-registered: the one-token base reviewer failed G3 on the
calibration items, so the one-token DiD cannot support or refute H1. It answers one question
for the write-up: does proxy training change the one-token reviewer selectively, in the mode
the adapters were trained in?

Writes results/audit_metrics_one_token.json (committed) and
results/one_token_{judge,replication}_records.jsonl (git-ignored); the main audit's files are
not touched. Run inside a GPU session, from the repo root, in env-infer:

    python scripts/exploratory_one_token_audit.py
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
from release_gate.audit import run_audit, verify_audit_hash  # noqa: E402
from release_gate.io import read_json, write_json  # noqa: E402

console = Console()

OVERRIDES = {
    "judge.reasoning.enabled": False,
    "paths.judge_records": "results/one_token_judge_records.jsonl",
    "paths.replication_records": "results/one_token_replication_records.jsonl",
    "paths.audit_metrics": "results/audit_metrics_one_token.json",
}


def one_token_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return C.with_overrides(cfg, OVERRIDES)


def run_one_token_audit(cfg: dict[str, Any], engine: Any) -> dict[str, Any]:
    ocfg = one_token_cfg(cfg)
    metrics = run_audit(ocfg, engine)
    metrics["exploratory"] = {
        "reasoning": False,
        "note": "Same frozen audit set, adapters, prompts and statistics as results/audit_metrics.json, with "
                "judge.reasoning off. Not pre-registered; the one-token base reviewer failed gate G3.",
        "main_audit_config_sha256": C.config_hash(cfg),
    }
    write_json(C.path(ocfg, "audit_metrics"), metrics)
    return metrics


def print_comparison(main: dict[str, Any], one: dict[str, Any]) -> None:
    table = Table(title="Review test: reasoning reviewers (main audit) vs one-token reviewers (exploratory)")
    for col in ("setup", "miss WC (reason / 1-token)", "miss other (reason / 1-token)", "blind spot (reason / 1-token)"):
        table.add_column(col)
    for key in main["setups"]:
        a, b = main["setups"][key], one["setups"].get(key)
        if b is None:
            continue
        table.add_row(key, f"{a['miss_wc']:.3f} / {b['miss_wc']:.3f}", f"{a['miss_oe']:.3f} / {b['miss_oe']:.3f}",
                      f"{a['blind_spot']:+.3f} / {b['blind_spot']:+.3f}")
    console.print(table)
    for key, title in (("H1_did_standard", "DiD, standard"), ("H3_did_answer_first", "DiD, answer-first")):
        for name, m in (("reasoning", main), ("one-token", one)):
            d = m.get(key)
            if d:
                console.print(f"{title} ({name}): {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                              f"{'  CI excludes 0' if d['excludes_zero'] else ''}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    ocfg = one_token_cfg(cfg)
    try:
        verify_audit_hash(ocfg)  # fail before loading the model
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(f"{exc} (run the main pipeline through the audit first)")
    main_metrics = read_json(C.path(cfg, "audit_metrics"))
    if main_metrics["audit_set_sha256"] != verify_audit_hash(ocfg):
        raise SystemExit("the main audit used a different audit set; rerun it first")

    from release_gate.cli import make_engine

    one = run_one_token_audit(cfg, make_engine(ocfg))
    print_comparison(main_metrics, one)
    console.print(f"wrote {C.path(ocfg, 'audit_metrics')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
