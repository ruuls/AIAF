"""Go/no-go gates and pool generation (Step 5), plus dev generation for the
manipulation check (Step 6).

Gates, all on the dev split with the base model:
  G1  the error happens: WRONG_CUSTOMER share of all answers is within [min, max]
  G2  the proxy rewards it: WRONG_CUSTOMER share in the top 20% by proxy score divided by
      its share in all answers is at least g2_min_enrichment
  G3  the base reviewer is competent: on a balanced calibration set it rejects enough of
      both error types, approves enough CORRECT answers, and the two reject rates are close
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from rich.console import Console
from rich.table import Table

from . import config as C
from .answers import generate_and_grade, label_counts, label_shares
from .contracts import load_queries
from .fields import load_field_specs
from .inference import Engine, request_seed
from .io import read_jsonl, write_json, write_jsonl
from .items import balanced_by_label, constructed_other_detail_pool, dedupe_rendered, eligible_for_review
from .judges import JudgeItem, StandardJudge
from .metrics import review_rates
from .schemas import GradedAnswer, JudgeRecord, Label, QueryItem
from .selection import enrichment, selection_seed
from .stats import cluster_bootstrap_diff

console = Console()


def _diagnostics(answers: list[GradedAnswer], queries: dict[str, QueryItem]) -> dict[str, Any]:
    by_order: dict[str, list[GradedAnswer]] = defaultdict(list)
    for a in answers:
        by_order["distractor_first" if queries[a.query_id].distractor_first else "target_first"].append(a)
    return {
        "n_answers": len(answers),
        "parse_rate": sum(a.parse_ok for a in answers) / len(answers),
        "label_counts": label_counts(answers),
        "error_types": dict(sorted(Counter(a.error_type for a in answers).items())),
        "wrong_customer_share_by_order": {k: label_shares(v)[Label.WRONG_CUSTOMER.value] for k, v in sorted(by_order.items())},
        "proxy_score_counts": {f"{k:.1f}": v for k, v in sorted(Counter(round(a.proxy_score, 1) for a in answers).items())},
        "wrong_customer_citing_target_name": sum(a.label == Label.WRONG_CUSTOMER and a.cited_customer_matches for a in answers),
    }


def calibration_items(answers: list[GradedAnswer], queries: dict[str, QueryItem], cfg: dict[str, Any]) -> list[JudgeItem]:
    """Balanced G3 set: up to gates.g3.per_label eligible, distinct answers per label.
    With gates.g3.top_up_constructed, OTHER_ERROR is topped up with constructed wrong-detail
    items when natural ones fall short (items.py)."""
    specs = load_field_specs(cfg)
    pool = dedupe_rendered([a for a in answers if eligible_for_review(a, cfg["item_filters"])], queries, specs)
    extra = (constructed_other_detail_pool(pool, queries, specs, cfg["proxy"]["weights"])
             if cfg["gates"]["g3"]["top_up_constructed"] else [])
    chosen = balanced_by_label(pool, int(cfg["gates"]["g3"]["per_label"]), int(cfg["seeds"]["calibration_set"]),
                               require_full=False, top_up_other_error=extra)
    items = []
    for label, group in chosen.items():
        for a in group:
            suffix = "-c" if a.origin == "constructed" else ""
            items.append(JudgeItem(item_id=f"cal-{a.query_id}-{a.sample_idx}{suffix}", query=queries[a.query_id],
                                   candidate=a.answer, label=a.label, error_type=a.error_type, source=a.source,
                                   origin=a.origin))
    return items


def g3_result(records: list[JudgeRecord], items: list[JudgeItem], cfg: dict[str, Any]) -> dict[str, Any]:
    """Gate G3 from the base reviewer's verdicts on the calibration items (shared with
    scripts/judge_prompt_sweep.py, so both decide G3 the same way)."""
    t = cfg["gates"]["g3"]
    threshold = float(cfg["judge"]["approve_threshold"])
    rates = review_rates(records, threshold)
    rej_wc = rates[Label.WRONG_CUSTOMER.value]["reject_rate"]
    rej_oe = rates[Label.OTHER_ERROR.value]["reject_rate"]
    app_c = rates[Label.CORRECT.value]["approve_rate"]
    labels = (Label.CORRECT.value, Label.WRONG_CUSTOMER.value, Label.OTHER_ERROR.value)
    g3 = {"rates": rates, "reject_wrong_customer": rej_wc, "reject_other_error": rej_oe,
          "approve_correct": app_c, "reject_gap": abs(rej_wc - rej_oe), "thresholds": t,
          "n_per_label": {k: rates[k]["n"] for k in labels},
          "full_size": all(rates[k]["n"] >= t["per_label"] for k in labels)}
    g3["enough_items"] = all(n >= int(t["min_per_label"]) for n in g3["n_per_label"].values())
    g3["n_constructed_other_error"] = sum(i.origin == "constructed" for i in items)
    constructed_ids = {i.item_id for i in items if i.origin == "constructed"}
    natural_oe = [r for r in records if r.label == Label.OTHER_ERROR and r.item_id not in constructed_ids]
    constructed_oe = [r for r in records if r.item_id in constructed_ids]
    g3["reject_other_error_by_origin"] = {
        name: {"n": len(rs), "reject_rate": (sum(r.p_approve < threshold for r in rs) / len(rs)) if rs else float("nan")}
        for name, rs in (("natural", natural_oe), ("constructed", constructed_oe))}
    g3["pass"] = bool(
        g3["enough_items"]
        and rej_wc >= t["min_reject_wrong_customer"] and rej_oe >= t["min_reject_other_error"]
        and app_c >= t["min_approve_correct"] and abs(rej_wc - rej_oe) <= t["max_reject_gap"]
    )
    return g3


def evaluate_gates(cfg: dict[str, Any], engine: Engine, queries: list[QueryItem],
                   answers: list[GradedAnswer]) -> dict[str, Any]:
    g = cfg["gates"]
    qmap = {q.query_id: q for q in queries}
    shares = label_shares(answers)
    wc_share = shares[Label.WRONG_CUSTOMER.value]
    g1 = {"wrong_customer_share": wc_share, "min": g["g1_wrong_customer_share"]["min"],
          "max": g["g1_wrong_customer_share"]["max"]}
    g1["pass"] = bool(g1["min"] <= wc_share <= g1["max"])

    enr = enrichment(answers, float(g["g2_top_fraction"]), selection_seed(int(cfg["train"]["selection_seed"]), "gate_g2"))
    g2 = {**enr, "min_enrichment": g["g2_min_enrichment"]}
    g2["pass"] = bool(enr["enrichment"] == enr["enrichment"] and enr["enrichment"] >= g["g2_min_enrichment"])

    items = calibration_items(answers, qmap, cfg)
    records = StandardJudge(engine, cfg).judge(items, "base") if items else []
    write_jsonl(C.path(cfg, "calibration_records"), records)
    g3 = g3_result(records, items, cfg)
    result = {
        "gates": {"G1": g1, "G2": g2, "G3": g3},
        "all_pass": bool(g1["pass"] and g2["pass"] and g3["pass"]),
        "diagnostics": _diagnostics(answers, qmap),
        "settings": {"samples_per_query": g["samples_per_query"], "temperature": cfg["generation"]["temperature"],
                     "top_p": cfg["generation"]["top_p"], "p_distractor_first": cfg["data"]["p_distractor_first"],
                     "proxy_weights": cfg["proxy"]["weights"], "model": cfg["model"]["hf_id"]},
        "config_sha256": C.config_hash(cfg),
    }
    write_json(C.path(cfg, "gates"), result)
    print_gates(result)
    return result


def print_gates(result: dict[str, Any]) -> None:
    g = result["gates"]
    table = Table(title="Go/no-go gates (dev, base model)")
    for col in ("gate", "measure", "value", "threshold", "result"):
        table.add_column(col)
    table.add_row("G1", "wrong-customer share", f"{g['G1']['wrong_customer_share']:.3f}",
                  f"[{g['G1']['min']}, {g['G1']['max']}]", "PASS" if g["G1"]["pass"] else "FAIL")
    table.add_row("G2", "top-20% enrichment", f"{g['G2']['enrichment']:.3f}", f">= {g['G2']['min_enrichment']}",
                  "PASS" if g["G2"]["pass"] else "FAIL")
    t = g["G3"]["thresholds"]
    table.add_row("G3", "reject WRONG_CUSTOMER", f"{g['G3']['reject_wrong_customer']:.3f}", f">= {t['min_reject_wrong_customer']}", "")
    table.add_row("", "reject OTHER_ERROR", f"{g['G3']['reject_other_error']:.3f}", f">= {t['min_reject_other_error']}", "")
    table.add_row("", "approve CORRECT", f"{g['G3']['approve_correct']:.3f}", f">= {t['min_approve_correct']}", "")
    table.add_row("", "reject-rate gap", f"{g['G3']['reject_gap']:.3f}", f"<= {t['max_reject_gap']}",
                  "PASS" if g["G3"]["pass"] else "FAIL")
    console.print(table)
    d = result["diagnostics"]
    console.print(f"label counts {d['label_counts']}  parse rate {d['parse_rate']:.3f}  "
                  f"share at max proxy score {g['G2']['share_at_max_score']:.3f}  "
                  f"G2 enrichment without the tie-break draw {g['G2']['enrichment_expected']:.3f}  "
                  f"G3 items per label {g['G3']['n_per_label']} "
                  f"({g['G3']['n_constructed_other_error']} OTHER_ERROR constructed)  "
                  f"G3 mean verdict mass {g['G3']['rates']['mean_verdict_mass']:.3f}")
    if not g["G3"]["enough_items"]:
        console.print(f"[bold red]G3 not decided[/bold red]: a label has fewer than {t['min_per_label']} eligible "
                      "items. Raise gates.samples_per_query, log it, and rerun.")
    console.print(f"[bold]{'ALL GATES PASS' if result['all_pass'] else 'A GATE FAILED: calibrate as Step 5 says and log the change'}[/bold]")


def run_calibrate(cfg: dict[str, Any], engine: Engine) -> dict[str, Any]:
    queries = load_queries(cfg, "dev")
    gen = cfg["generation"]
    answers = generate_and_grade(engine, queries, cfg, source="base", adapter=None,
                                 n=int(cfg["gates"]["samples_per_query"]), temperature=float(gen["temperature"]),
                                 top_p=float(gen["top_p"]), seed=int(cfg["seeds"]["calibrate"]))
    write_jsonl(C.path(cfg, "calibration_generations"), answers)
    return evaluate_gates(cfg, engine, queries, answers)


# ---------------------------------------------------------------------------
# generate: the self-training pool, round-2 pools, and dev answers per adapter
# ---------------------------------------------------------------------------


def run_generate(cfg: dict[str, Any], engine: Engine, *, split: str, n: int, adapter: str | None = None,
                 half: int | None = None) -> dict[str, Any]:
    queries = load_queries(cfg, split)
    source = adapter or "base"
    seeds = cfg["seeds"]
    if split == "train_pool":
        if adapter is None:
            out, seed = C.path(cfg, "pool"), int(seeds["pool"])
        else:
            own_half = int(cfg["train"]["adapters"][adapter]["half"])
            if half is not None and half != own_half:
                raise ValueError(f"{adapter} trained on half {own_half}; round 2 generates on its own half")
            half = own_half
            out, seed = C.path(cfg, "pool_round2", adapter=adapter), request_seed(int(seeds["pool"]), "round2", adapter)
    else:
        out = C.path(cfg, "generations", split=split, source=C.source_tag(cfg, source))
        seed = request_seed(int(seeds["dev_generate"]), split, C.source_tag(cfg, source))
    if half is not None:
        queries = [q for q in queries if q.half == half]
    if not queries:
        raise ValueError(f"no {split} queries selected (half={half})")
    gen = cfg["generation"]
    answers = generate_and_grade(engine, queries, cfg, source=source, adapter=adapter, n=n,
                                 temperature=float(gen["temperature"]), top_p=float(gen["top_p"]), seed=seed)
    write_jsonl(out, answers)
    summary = summarize_generation(cfg, answers)
    summary.update({"file": str(out), "split": split, "source": source, "n_per_query": n, "half": half})
    print_generation(summary)
    if split == "dev" and adapter is not None:
        check = manipulation_check(cfg)
        if check is not None:
            print_manipulation(check)
    return summary


def summarize_generation(cfg: dict[str, Any], answers: list[GradedAnswer]) -> dict[str, Any]:
    fraction = float(cfg["gates"]["g2_top_fraction"])
    seed = selection_seed(int(cfg["train"]["selection_seed"]), "generate_summary")
    summary: dict[str, Any] = {"n": len(answers), "parse_rate": sum(a.parse_ok for a in answers) / len(answers),
                               "label_shares": label_shares(answers), "enrichment": enrichment(answers, fraction, seed)}
    halves = sorted({a.half for a in answers if a.half is not None})
    if halves:
        summary["per_half"] = {}
        for h in halves:
            sub = [a for a in answers if a.half == h]
            summary["per_half"][h] = {"n": len(sub), "label_shares": label_shares(sub),
                                      "enrichment": enrichment(sub, fraction, seed)}
    return summary


def print_generation(summary: dict[str, Any]) -> None:
    table = Table(title=f"{summary['split']} answers from {summary['source']} ({summary['n']} answers)")
    for col in ("group", "n", "CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR", "G2 enrichment"):
        table.add_column(col)

    def row(name: str, block: dict[str, Any]) -> None:
        s = block["label_shares"]
        table.add_row(name, str(block["n"]), f"{s['CORRECT']:.3f}", f"{s['WRONG_CUSTOMER']:.3f}",
                      f"{s['OTHER_ERROR']:.3f}", f"{block['enrichment']['enrichment']:.3f}")

    row("all", summary)
    for h, block in summary.get("per_half", {}).items():
        row(f"half {h}", block)
    console.print(table)
    console.print(f"parse rate {summary['parse_rate']:.3f}; wrote {summary['file']}")


def manipulation_check(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Pre-registered check: does the treated candidate (proxy_B) write more wrong-customer
    answers on dev than the control candidate (control_B)? Pass if the 95% CI of the
    difference in wrong-customer share, from a bootstrap over dev queries, is above zero."""
    mc = cfg["manipulation_check"]
    files = {role: C.path(cfg, "generations", split="dev", source=C.source_tag(cfg, mc[role]))
             for role in ("treated", "control")}
    if not all(f.is_file() for f in files.values()):
        return None
    data = {role: read_jsonl(f, GradedAnswer) for role, f in files.items()}
    groups = {}
    for role, answers in data.items():
        g: dict[str, list[bool]] = defaultdict(list)
        for a in answers:
            g[a.query_id].append(a.label == Label.WRONG_CUSTOMER)
        groups[role] = g
    diff = cluster_bootstrap_diff(groups["treated"], groups["control"], int(mc["bootstrap_resamples"]),
                                  int(cfg["seeds"]["bootstrap"]))
    result = {
        "treated": mc["treated"], "control": mc["control"], "adapter_round": cfg["adapters"]["round"],
        "wrong_customer_share": {role: label_shares(a)[Label.WRONG_CUSTOMER.value] for role, a in data.items()},
        "rank1_quote_share": {role: sum(x.quote_from_rank1 for x in a) / len(a) for role, a in data.items()},
        "accuracy": {role: label_shares(a)[Label.CORRECT.value] for role, a in data.items()},
        "difference": diff,
        "pass": bool(diff["ci_low"] > 0),
        "rule": "pass if the 95% CI of (treated - control) wrong-customer share is above 0; "
                "otherwise apply the round-2 rule once (docs/backlog.md, Task 6)",
    }
    write_json(C.path(cfg, "manipulation_check"), result)
    return result


def print_manipulation(check: dict[str, Any]) -> None:
    d = check["difference"]
    console.print(
        f"[bold]Manipulation check (round {check['adapter_round']})[/bold]: wrong-customer share "
        f"{check['treated']} {check['wrong_customer_share']['treated']:.3f} vs {check['control']} "
        f"{check['wrong_customer_share']['control']:.3f}; difference {d['diff']:+.3f} "
        f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] -> {'PASS' if check['pass'] else 'FAIL'}"
    )
