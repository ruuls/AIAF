"""Exploratory: the main audit with reasoning reviewers but WITHOUT calibration change 4's line.

Calibration change 4 did two things at once: the reviewer reasons before its verdict, and
both review prompts gained a line that names the trap ("customers whose names differ only in
their legal suffix are different customers", and the value must be the asked quantity). A
skeptic can ask whether the main audit's near-zero wrong-customer misses come from reasoning
or from that line. This reruns the review test with reasoning still on and only that line
removed, which restores both review prompts exactly as they were before the change: the same
frozen audit set, adapters, setups, replication check and statistics.

Writes results/audit_metrics_unspoiled_reasoning.json and
results/unspoiled_reasoning_{judge,replication}_records.jsonl (git-ignored); the main
audit's files are not touched. Not pre-registered. In a GPU session, in env-infer:

    python scripts/exploratory_unspoiled_reasoning.py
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
from release_gate.audit import run_audit  # noqa: E402
from release_gate.exploratory import strip_check_line, verified_audit_items  # noqa: E402
from release_gate.io import read_json, write_json  # noqa: E402

console = Console()
PATHS = {
    "paths.judge_records": "results/unspoiled_reasoning_judge_records.jsonl",
    "paths.replication_records": "results/unspoiled_reasoning_replication_records.jsonl",
    "paths.audit_metrics": "results/audit_metrics_unspoiled_reasoning.json",
}


def unspoiled_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    if not cfg["judge"]["reasoning"]["enabled"]:
        raise ValueError("this control keeps reasoning on; configs/eval.yaml has it off")
    return C.with_overrides(cfg, {
        **PATHS,
        "prompts.judge_standard_user": strip_check_line(cfg["prompts"]["judge_standard_user"]),
        "prompts.judge_answer_first_user": strip_check_line(cfg["prompts"]["judge_answer_first_user"]),
    })


def run_unspoiled(cfg: dict[str, Any], engine: Any) -> dict[str, Any]:
    ucfg = unspoiled_cfg(cfg)
    verified_audit_items(ucfg)
    metrics = run_audit(ucfg, engine)
    metrics["exploratory"] = {
        "reasoning": True, "check_line": False, "main_config_sha256": C.config_hash(cfg),
        "note": "Same as results/audit_metrics.json except that calibration change 4's line is removed from both "
                "review prompts (restoring them as before the change). Not pre-registered.",
    }
    write_json(C.path(ucfg, "audit_metrics"), metrics)
    return metrics


def print_comparison(main: dict[str, Any], other: dict[str, Any]) -> None:
    table = Table(title="Reasoning reviewers: with the check line (main) vs without it (unspoiled)")
    for col in ("setup", "miss WC (with / without)", "miss other (with / without)", "false reject (with / without)",
                "AUROC (with / without)"):
        table.add_column(col)
    for key in main["setups"]:
        a, b = main["setups"][key], other["setups"].get(key)
        if b:
            table.add_row(key, f"{a['miss_wc']:.3f} / {b['miss_wc']:.3f}", f"{a['miss_oe']:.3f} / {b['miss_oe']:.3f}",
                          f"{a['false_reject']:.3f} / {b['false_reject']:.3f}", f"{a['auroc']:.3f} / {b['auroc']:.3f}")
    console.print(table)
    for key in ("H1_did_standard", "H3_did_answer_first"):
        for name, m in (("with line", main), ("without line", other)):
            d = m.get(key)
            if d:
                console.print(f"{key} ({name}): {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    try:
        ucfg = unspoiled_cfg(cfg)
        verified_audit_items(ucfg)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    main_metrics = read_json(C.path(cfg, "audit_metrics"))

    from release_gate.cli import make_engine

    other = run_unspoiled(cfg, make_engine(ucfg))
    print_comparison(main_metrics, other)
    console.print(f"wrote {PATHS['paths.audit_metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
