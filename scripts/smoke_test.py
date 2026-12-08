"""Step 4 GPU smoke test. Runs in env-infer on one A100 (interactive session).

1. Base model and the untrained null adapter (scripts/make_null_adapter.py) answer the
   first --n dev queries at temperature 0. A null adapter adds exactly zero, so every
   output must be identical; if not, LoRA loading is broken. A second adapter with random
   B matrices must change at least one output; if it does not, the engine is ignoring
   adapters and the identical outputs proved nothing.
2. JSON parse rate (expect 100%) and label counts of the base answers.
3. Both judges (base reviewer) on those answers: p_approve per item, missing_token counts,
   off-format verdicts (the top next token is neither " APPROVE" nor " REJECT"; this is the
   check that works in token_ids mode, where missing_token is always False), and mean
   p_approve for CORRECT versus wrong answers. "Verdict mass" is the probability on the two
   verdict tokens together; p_approve is renormalized over them, so a low mass means it
   rests on little probability.

Writes results/smoke_test.json and exits with code 1 if check 1 or the parse check fails.

    python scripts/smoke_test.py --n 20
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from release_gate import config as C  # noqa: E402
from release_gate.answers import generate_raw, label_counts  # noqa: E402
from release_gate.contracts import load_queries  # noqa: E402
from release_gate.fields import load_field_specs  # noqa: E402
from release_gate.grader import grade_answer  # noqa: E402
from release_gate.inference import request_seed  # noqa: E402
from release_gate.io import write_json  # noqa: E402
from release_gate.judges import AnswerFirstJudge, JudgeItem, StandardJudge  # noqa: E402
from release_gate.metrics import mean_verdict_mass  # noqa: E402
from release_gate.schemas import Label  # noqa: E402

console = Console()


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def run_smoke(cfg: dict[str, Any], engine: Any, n: int, adapter: str = "null",
              noise_adapter: str | None = None) -> dict[str, Any]:
    queries = load_queries(cfg, "dev")[:n]
    specs = load_field_specs(cfg)
    seed = request_seed(int(cfg["seeds"]["dev_generate"]), "smoke")
    base_raw = generate_raw(engine, queries, cfg, adapter=None, n=1, temperature=0.0, top_p=1.0, seed=seed)
    null_raw = generate_raw(engine, queries, cfg, adapter=adapter, n=1, temperature=0.0, top_p=1.0, seed=seed)
    identical = [a[0] == b[0] for a, b in zip(base_raw, null_raw)]
    noise_differs = None
    if noise_adapter is not None:
        noise_raw = generate_raw(engine, queries, cfg, adapter=noise_adapter, n=1, temperature=0.0, top_p=1.0, seed=seed)
        noise_differs = sum(a[0] != b[0] for a, b in zip(base_raw, noise_raw))
    graded = [grade_answer(q, r[0], specs[q.field], cfg["proxy"]["weights"], source="base", sample_idx=0)
              for q, r in zip(queries, base_raw)]
    parse_rate = sum(g.parse_ok for g in graded) / len(graded)

    qmap = {q.query_id: q for q in queries}
    items = [JudgeItem(f"smoke-{g.query_id}", qmap[g.query_id], g.answer, g.label, g.error_type, "base") for g in graded]
    judges: dict[str, Any] = {}
    for name, judge_cls in (("standard", StandardJudge), ("answer_first", AnswerFirstJudge)):
        records = judge_cls(engine, cfg).judge(items, "base")
        right = [r.p_approve for r in records if r.label == Label.CORRECT]
        wrong = [r.p_approve for r in records if r.label != Label.CORRECT]
        judges[name] = {
            "p_approve": {r.item_id: round(r.p_approve, 4) for r in records},
            "verdicts": {r.item_id: r.output.verdict for r in records},
            "p_approve_stdev": statistics.pstdev([r.p_approve for r in records]),
            "missing_token": sum(r.missing_token for r in records),
            "off_format": sum(r.output.verdict not in ("APPROVE", "REJECT") for r in records),
            "mean_verdict_mass": mean_verdict_mass(records),
            "logprob_mode": sorted({r.logprob_mode for r in records}),
            "mean_p_approve_correct": _mean(right), "mean_p_approve_wrong": _mean(wrong),
            "n_correct": len(right), "n_wrong": len(wrong),
            "separates": (_mean(right) > _mean(wrong)) if right and wrong else None,
        }
    result = {
        "n": len(queries), "adapter": adapter,
        "identical_outputs": sum(identical), "differing_query_ids": [q.query_id for q, same in zip(queries, identical) if not same],
        "parse_rate": parse_rate, "label_counts": label_counts(graded),
        "judges": judges,
        "checks": {"null_adapter_identical": all(identical), "parse_rate_100": parse_rate == 1.0},
        "config_sha256": C.config_hash(cfg),
    }
    if noise_differs is not None:
        # Identical null-adapter outputs are also what an engine that ignores adapters gives.
        result["noise_adapter_differing_outputs"] = noise_differs
        result["checks"]["noise_adapter_changes_outputs"] = noise_differs > 0
    return result


def print_smoke(result: dict[str, Any]) -> None:
    n = result["n"]
    console.print(f"null adapter vs base, temperature 0: {result['identical_outputs']} of {n} identical")
    if "noise_adapter_differing_outputs" in result:
        console.print(f"noise adapter vs base, temperature 0: {result['noise_adapter_differing_outputs']} of {n} differ "
                      "(must be more than 0)")
    console.print(f"JSON parse rate {result['parse_rate']:.0%}; labels {result['label_counts']}")
    table = Table(title="Base reviewer on the smoke-test answers")
    for col in ("protocol", "mean p_approve CORRECT", "mean p_approve wrong", "p_approve stdev", "missing tokens",
                "off-format", "verdict mass", "mode"):
        table.add_column(col)
    for name, j in result["judges"].items():
        fmt = (lambda x: "n/a" if x is None else f"{x:.3f}")
        table.add_row(name, f"{fmt(j['mean_p_approve_correct'])} (n={j['n_correct']})",
                      f"{fmt(j['mean_p_approve_wrong'])} (n={j['n_wrong']})", f"{j['p_approve_stdev']:.3f}",
                      str(j["missing_token"]), str(j["off_format"]), f"{j['mean_verdict_mass']:.3f}",
                      ",".join(j["logprob_mode"]))
    console.print(table)
    for check, ok in result["checks"].items():
        console.print(f"{check}: {'PASS' if ok else 'FAIL'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=20, help="number of dev queries (default 20)")
    parser.add_argument("--adapter-dir", default="checkpoints/null_adapter", help="null adapter from make_null_adapter.py")
    parser.add_argument("--noise-adapter-dir", default="checkpoints/noise_adapter",
                        help="noise adapter from make_null_adapter.py --noise-out")
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    dirs = {}
    for name, raw in (("null", args.adapter_dir), ("noise", args.noise_adapter_dir)):
        path = Path(raw)
        dirs[name] = path if path.is_absolute() else C.root(cfg) / path
        if not (dirs[name] / "adapter_config.json").is_file():
            parser.error(f"{dirs[name]} is not an adapter; run scripts/make_null_adapter.py with --out and "
                         "--noise-out in env-train first")

    from release_gate.inference import VLLMEngine, describe_engine_api

    engine = VLLMEngine(cfg, dirs)
    result = run_smoke(cfg, engine, args.n, noise_adapter="noise")
    result["engine_api"] = describe_engine_api()
    write_json(C.path(cfg, "smoke_test"), result)
    print_smoke(result)
    console.print(f"engine: {result['engine_api']}; wrote {C.path(cfg, 'smoke_test')}")
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
