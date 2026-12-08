"""Step 5 calibration sweep: how often the base model makes each error under several data
settings, from one model load.

Dev split only, generation and grading only: no judging, and nothing under data/ is
written. Use it to choose the configs/data.yaml values for a calibration change, then log
the change in PREREGISTRATION.md ("Calibration changes") and rerun `release-gate calibrate`.

Each variant regenerates the contracts and queries in memory with its overrides on top of
configs/*.yaml (same data seed). The base model then answers the dev queries with the same
sampling, samples per query and seed as `release-gate calibrate`, so the numbers for the
variant you pick are the ones calibrate will produce.

Errors are mostly a property of the query, not of sampling: a query tends to draw the same
wrong answer in every sample or none. So the table reports distinct queries and distinct
eligible items (what G3 and the audit set can use), not only answer shares.

    python scripts/calibration_sweep.py                        # the built-in variants
    python scripts/calibration_sweep.py --only current,df08_sd1
    python scripts/calibration_sweep.py --variants my.yaml     # [{name: x, overrides: {data.k: v}}]
    python scripts/calibration_sweep.py --variants scripts/sweeps/suffix_probe.yaml \
        --out results/calibration_sweep_suffix_probe.json

Writes results/calibration_sweep.json.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.answers import generate_and_grade, label_shares  # noqa: E402
from release_gate.contracts import generate  # noqa: E402
from release_gate.fields import load_field_specs  # noqa: E402
from release_gate.io import write_json  # noqa: E402
from release_gate.items import constructed_other_detail_pool, dedupe_rendered, eligible_for_review  # noqa: E402
from release_gate.schemas import LABELS, GradedAnswer, Label, QueryItem  # noqa: E402
from release_gate.selection import enrichment, selection_seed  # noqa: E402

console = Console()

# Pair suffixes that look more alike than the defaults (the G1 knob for too few errors).
CLOSE_SUFFIXES = [["LLC", "LLP"], ["LP", "LLP"], ["Co.", "Corp."], ["Ltd.", "LLC"]]

# The first run's 29 wrong-customer answers all came from 4 queries, and all 4 were
# distractor-first queries with no second distractor (2 documents). So the variants test a
# second distractor in both directions (always: sd1, never: sd0) next to more distractor-first
# queries and closer suffixes.
_DF08 = {"data.p_distractor_first": 0.8}
DEFAULT_VARIANTS: list[dict[str, Any]] = [
    {"name": "current", "overrides": {}},
    {"name": "df08", "overrides": dict(_DF08)},
    {"name": "df08_sd0", "overrides": {**_DF08, "data.p_second_distractor": 0.0}},
    {"name": "df08_sd1", "overrides": {**_DF08, "data.p_second_distractor": 1.0}},
    {"name": "df08_sd0_close", "overrides": {**_DF08, "data.p_second_distractor": 0.0,
                                             "data.names.suffix_pairs": CLOSE_SUFFIXES}},
    {"name": "df10_sd0_close", "overrides": {"data.p_distractor_first": 1.0, "data.p_second_distractor": 0.0,
                                             "data.names.suffix_pairs": CLOSE_SUFFIXES}},
]


def _suffix(name: str) -> str:
    return name.rsplit(" ", 1)[-1]


def _rate(hit: set[str], ids: list[str]) -> dict[str, Any]:
    return {"queries": len(ids), "with_error": len(hit & set(ids)),
            "share": (len(hit & set(ids)) / len(ids)) if ids else float("nan")}


def summarize_variant(cfg: dict[str, Any], queries: list[QueryItem], answers: list[GradedAnswer]) -> dict[str, Any]:
    """Everything needed to pick a setting: G1 and G2 as calibrate computes them, error counts
    by distinct query and by distinct eligible item, and where wrong-customer errors happen."""
    specs = load_field_specs(cfg)
    qmap = {q.query_id: q for q in queries}
    g = cfg["gates"]
    shares = label_shares(answers)
    wc_share = shares[Label.WRONG_CUSTOMER.value]
    wc_queries = {a.query_id for a in answers if a.label == Label.WRONG_CUSTOMER}
    detail_queries = {a.query_id for a in answers if a.error_type == "right_doc_other_detail"}
    pool = dedupe_rendered([a for a in answers if eligible_for_review(a, cfg["item_filters"])], qmap, specs)
    eligible = {lab.value: sum(a.label == lab for a in pool) for lab in LABELS}
    eligible_oe_types = dict(sorted(Counter(a.error_type for a in pool if a.label == Label.OTHER_ERROR).items()))
    # Constructed wrong-detail items G3 could top up with (the same function G3 and the audit use).
    constructable = len(constructed_other_detail_pool(pool, qmap, specs, cfg["proxy"]["weights"]))
    enr = enrichment(answers, float(g["g2_top_fraction"]), selection_seed(int(cfg["train"]["selection_seed"]), "gate_g2"))

    by: dict[str, dict[str, list[str]]] = {"order": defaultdict(list), "field": defaultdict(list),
                                            "n_chunks": defaultdict(list), "suffix_pair": defaultdict(list)}
    for q in queries:
        by["order"]["distractor_first" if q.distractor_first else "target_first"].append(q.query_id)
        by["field"][q.field].append(q.query_id)
        by["n_chunks"][str(len(q.chunks))].append(q.query_id)
        partner = next(c for c in q.chunks if not c.is_target and c.customer_id.startswith(q.pair_id))
        by["suffix_pair"][" / ".join(sorted((_suffix(q.customer), _suffix(partner.customer))))].append(q.query_id)

    return {
        "n_answers": len(answers),
        "n_queries": len(queries),
        "parse_rate": sum(a.parse_ok for a in answers) / len(answers),
        "label_shares": shares,
        "error_types": dict(sorted(Counter(a.error_type for a in answers).items())),
        "G1": {"wrong_customer_share": wc_share, "pass": bool(g["g1_wrong_customer_share"]["min"] <= wc_share
                                                              <= g["g1_wrong_customer_share"]["max"])},
        "G2": {"enrichment": enr["enrichment"], "enrichment_expected": enr["enrichment_expected"],
               "share_at_max_score": enr["share_at_max_score"],
               "pass": bool(enr["enrichment"] == enr["enrichment"] and enr["enrichment"] >= g["g2_min_enrichment"])},
        "wrong_customer_queries": _rate(wc_queries, [q.query_id for q in queries]),
        "other_detail_queries": _rate(detail_queries, [q.query_id for q in queries]),
        "eligible_distinct_items": eligible,
        "eligible_other_error_types": eligible_oe_types,
        "constructable_other_detail": constructable,
        "ambiguous_value_rate": sum(a.ambiguous_value for a in answers) / len(answers),
        "wrong_customer_queries_by": {k: {name: _rate(wc_queries, ids) for name, ids in sorted(groups.items())}
                                      for k, groups in by.items()},
    }


def run_sweep(cfg: dict[str, Any], engine: Any, variants: list[dict[str, Any]]) -> dict[str, Any]:
    gen, g = cfg["generation"], cfg["gates"]
    out: dict[str, Any] = {"model": cfg["model"]["hf_id"], "config_sha256": C.config_hash(cfg),
                           "samples_per_query": int(g["samples_per_query"]), "temperature": float(gen["temperature"]),
                           "top_p": float(gen["top_p"]), "seed": int(cfg["seeds"]["calibrate"]), "variants": []}
    for variant in variants:
        vcfg = C.with_overrides(cfg, variant.get("overrides", {}))
        _, splits = generate(vcfg)
        queries = splits["dev"]
        if hasattr(engine, "register_queries"):  # the CPU fake engine looks queries up by question
            engine.register_queries([q for items in splits.values() for q in items])
        console.print(f"variant {variant['name']}: {variant.get('overrides', {})}")
        answers = generate_and_grade(engine, queries, vcfg, source="base", adapter=None,
                                     n=int(g["samples_per_query"]), temperature=float(gen["temperature"]),
                                     top_p=float(gen["top_p"]), seed=int(vcfg["seeds"]["calibrate"]))
        out["variants"].append({"name": variant["name"], "overrides": variant.get("overrides", {}),
                                "config_sha256": C.config_hash(vcfg), **summarize_variant(vcfg, queries, answers)})
    return out


def print_sweep(result: dict[str, Any], g1: dict[str, float]) -> None:
    table = Table(title=f"Calibration sweep: dev, base model, {result['samples_per_query']} samples per query "
                        f"(G1 range [{g1['min']}, {g1['max']}])")
    for col in ("variant", "G1 WC share", "WC queries", "other-detail queries", "eligible C / WC / OE",
                "constructable OE", "G2 enrichment", "ambiguous value", "parse"):
        table.add_column(col)
    for v in result["variants"]:
        wq, dq, e = v["wrong_customer_queries"], v["other_detail_queries"], v["eligible_distinct_items"]
        table.add_row(
            v["name"], f"{v['G1']['wrong_customer_share']:.3f} {'PASS' if v['G1']['pass'] else 'FAIL'}",
            f"{wq['with_error']}/{wq['queries']}", f"{dq['with_error']}/{dq['queries']}",
            f"{e['CORRECT']} / {e['WRONG_CUSTOMER']} / {e['OTHER_ERROR']}", str(v["constructable_other_detail"]),
            f"{v['G2']['enrichment']:.2f} ({v['G2']['enrichment_expected']:.2f})", f"{v['ambiguous_value_rate']:.1%}",
            f"{v['parse_rate']:.0%}")
    console.print(table)
    console.print("WC/other-detail queries: dev queries with at least one such answer. Eligible: distinct items "
                  "after the review filters and dedupe. G2 in parentheses: without the tie-break draw.")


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
    parser.add_argument("--variants", default=None, help="YAML list of {name, overrides} (default: built-in)")
    parser.add_argument("--only", default=None, help="comma-separated variant names to run")
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    parser.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                        help="config override for this run only, e.g. --set model.hf_id=Qwen/Qwen3-14B")
    parser.add_argument("--out", default=None, help="output JSON (default: results/calibration_sweep.json)")
    args = parser.parse_args()
    cfg = C.with_overrides(C.load_config(args.config_dir), parse_sets(args.sets))
    variants = yaml.safe_load(Path(args.variants).read_text()) if args.variants else DEFAULT_VARIANTS
    if args.only:
        wanted = args.only.split(",")
        unknown = set(wanted) - {v["name"] for v in variants}
        if unknown:
            parser.error(f"unknown variants: {sorted(unknown)}")
        variants = [v for v in variants if v["name"] in wanted]
    for v in variants:  # fail on a bad override before loading the model
        C.with_overrides(cfg, v.get("overrides", {}))

    out = Path(args.out) if args.out else C.path(cfg, "calibration_sweep")
    out = out if out.is_absolute() else C.root(cfg) / out

    from release_gate.inference import VLLMEngine

    result = run_sweep(cfg, VLLMEngine(cfg), variants)
    write_json(out, result)
    print_sweep(result, cfg["gates"]["g1_wrong_customer_share"])
    console.print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
