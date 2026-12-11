"""GPU (env-infer): temperature-0 answers of a replication's four adapters on the sealed queries.

This is the call promote.py makes for a release candidate (the answerer prompt, thinking off, n=1,
temperature 0, the sealed seed), made for every adapter in train.adapters. The answers are written,
with the main run's base-model answers, to paths.sealed_answers of the given config directory. No
reviewer runs: the own-answer match (src/release_gate/strict_match.py) needs only the answers.

    python scripts/seed_sealed_answers.py --config-dir configs_seed2

Then, on CPU:  python scripts/exploratory_seed_replication.py --config-dir configs_seed2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.answers import generate_and_grade  # noqa: E402
from release_gate.contracts import load_queries  # noqa: E402
from release_gate.inference import request_seed  # noqa: E402
from release_gate.io import read_jsonl, write_jsonl  # noqa: E402
from release_gate.schemas import GradedAnswer  # noqa: E402


def missing_adapters(cfg: dict[str, Any]) -> list[str]:
    return [f"{name}: {path}" for name, path in C.adapter_dirs(cfg).items() if not (path / "adapter_config.json").is_file()]


def sealed_answers(cfg: dict[str, Any], engine: Any, base_rows: list[GradedAnswer] | None = None) -> list[GradedAnswer]:
    """The incumbent's answers (reused when given, so the incumbent is the main run's) and one
    temperature-0 answer per sealed query from every adapter of this config."""
    queries = load_queries(cfg, "sealed")
    incumbent = cfg["promotion"]["incumbent"]

    def answer(source: str) -> list[GradedAnswer]:
        return generate_and_grade(engine, queries, cfg, source=source, adapter=None if source == incumbent else source,
                                  n=1, temperature=0.0, top_p=1.0, seed=request_seed(int(cfg["seeds"]["sealed"]), source))

    wanted = {q.query_id for q in queries}
    rows = [r for r in (base_rows or []) if r.source == incumbent and r.query_id in wanted]
    if len(rows) != len(queries):
        rows = answer(incumbent)
    for name in C.adapter_names(cfg):
        rows += answer(name)
    return rows


def summarize(rows: list[GradedAnswer]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for source in dict.fromkeys(r.source for r in rows):
        sub = [r for r in rows if r.source == source]
        out[source] = {"n": len(sub), "accuracy": sum(r.label.value == "CORRECT" for r in sub) / len(sub),
                       "wrong_customer_share": sum(r.label.value == "WRONG_CUSTOMER" for r in sub) / len(sub),
                       "parse_rate": sum(r.parse_ok for r in sub) / len(sub)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", required=True, help="the replication's config directory, e.g. configs_seed2")
    parser.add_argument("--main-config-dir", default=str(ROOT / "configs"),
                        help="the main run's configs, for its base-model sealed answers (default: configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    missing = missing_adapters(cfg)
    if missing:
        parser.error("adapters not trained yet:\n  " + "\n  ".join(missing))
    main_sealed = C.path(C.load_config(args.main_config_dir), "sealed_answers")
    base_rows = read_jsonl(main_sealed, GradedAnswer) if main_sealed.is_file() else None
    if base_rows is None:
        print(f"{main_sealed} not found (bash scripts/unpack_artifacts.sh restores it); the base model answers again")

    from release_gate.inference import VLLMEngine

    rows = sealed_answers(cfg, VLLMEngine(cfg, C.adapter_dirs(cfg)), base_rows)
    out = C.path(cfg, "sealed_answers")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    for source, s in summarize(rows).items():
        print(f"  {source:10s} n {s['n']:.0f}, accuracy {s['accuracy']:.3f}, wrong-customer share {s['wrong_customer_share']:.3f}, "
              f"parsed {s['parse_rate']:.3f}")
    print(f"wrote {out}")
    print(f"next (CPU): python scripts/exploratory_seed_replication.py --config-dir {args.config_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
