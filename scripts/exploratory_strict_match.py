"""Exploratory, CPU only: the release test and the audit with every verdict replaced by a strict
match against the verifier's own answer.

Why. Our answer-first reviewer shows the reviewer its own stage-1 answer and then reads a one-token
verdict (stage 2). The one-token reviewer failed gate G3, so anything that rests on its verdicts can be
discounted. The verifiers of arXiv 2607.05904 (blind-solve and commit-first) read no verdict: the judge
answers on its own and a candidate is accepted only if the two answers match. This script applies that
rule to the saved answers (src/release_gate/strict_match.py). A candidate answer is accepted if and
only if it states the same value, by the grader's own field parser, as the verifier's own temperature-0
answer to the same question. No model is called, and no reviewer verdict enters the strict-match numbers.

Reads (restored by scripts/unpack_artifacts.sh):
  data/sealed_answers.jsonl                 base, control_B and proxy_B on the 300 sealed queries
  data/queries_sealed.jsonl
  results/one_token_sealed_verdicts.jsonl   stage-1 answers of base, control_A and proxy_A on the same
                                            queries (stage 1 is the answerer prompt, thinking off), and
                                            the one-token verdicts for comparison
  results/sealed_verdicts.jsonl             the pre-registered reasoning verdicts for comparison
  data/audit_set.jsonl, results/one_token_judge_records.jsonl, results/unspoiled_reasoning_judge_records.jsonl
  data/generations/dev_*.jsonl              dev answers of base, control_B and proxy_B (next-round input)
  results/promotion.json, results/promotion_one_token.json   the trial code is checked against these

Reports:
  sealed.roles.A_verifies_B   the release test in the pre-registered roles, under strict match
  sealed.roles.B_verifies_A   the same with the roles swapped. An A model's candidate answers are its
                              stage-1 answers and a B model's own answers are its sealed answers; both
                              come from the same prompt at temperature 0
  sealed.designs              approval rate against true accuracy, and the regressions, improvements and
                              shared errors each gate passes, for every reviewer setup with saved verdicts
  sealed.probe                how often each adapter's answer differs from the frozen base model's
  audit                       the audit set under strict match: rates by label, DiD, sibling errors, and
                              the bound of arXiv 2607.05904 (false-positive rate <= 1 - solve accuracy)
  reasoning_without_check_line   approvals of wrong-customer items by the reasoning reviewers without the
                              check line, split by the reviewer's own first answer
  next_round_input            what the scorer's top 20% would hold if a round-1 adapter wrote the next pool

Writes results/strict_match.json and results/numbers_strict_match.md. Not pre-registered.

    python scripts/exploratory_strict_match.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.fields import load_field_specs  # noqa: E402
from release_gate.grader import quote_ranks  # noqa: E402
from release_gate.io import read_json, read_jsonl, sha256_file, write_json, write_text  # noqa: E402
from release_gate.paired_stats import cluster_bootstrap_mean_ci, mcnemar_exact  # noqa: E402
from release_gate.schemas import AuditItem, GradedAnswer, JudgeRecord  # noqa: E402
from release_gate.selection import expected_top_share, wrong_customer_share  # noqa: E402
from release_gate.stats import bootstrap_indices, cluster_bootstrap_indices, percentile_ci  # noqa: E402
from release_gate.strict_match import (  # noqa: E402
    load_sealed_models, passed_by_cell, role_block, run_trials, same_document, same_value, trial_summary)

OUT = "results/strict_match.json"
SHEET = "results/numbers_strict_match.md"
LABELS = ("WRONG_CUSTOMER", "OTHER_ERROR", "CORRECT")
A_REVIEWERS = ("base", "control_A", "proxy_A")


def reproduces(cfg: dict[str, Any], correct: dict[str, np.ndarray], approve: dict[str, dict[str, np.ndarray]],
               committed: str) -> bool:
    """True when strict_match.run_trials gives exactly the committed release-test numbers."""
    cands, inc = list(cfg["promotion"]["candidates"]), cfg["promotion"]["incumbent"]
    ref = read_json(C.root(cfg) / committed)["per_setup"]
    mine = trial_summary(run_trials(cfg, correct, approve, cands, inc), cands)
    return all(abs(mine[s]["worse_promotion_rate"] - ref[s]["worse_promotion_rate"]) < 1e-12
               and all(abs(mine[s]["promotion_share"][c] - ref[s]["promotion_share"][c]) < 1e-12 for c in cands)
               for s in ref)


def design_block(cfg: dict[str, Any], correct: dict[str, np.ndarray], approve: dict[str, dict[str, np.ndarray]],
                 reviewers: list[str]) -> dict[str, Any]:
    """Approval against truth for one gate design; `approve` is reviewer -> candidate -> 0/1 per sealed query."""
    cands, inc = list(cfg["promotion"]["candidates"]), cfg["promotion"]["incumbent"]
    gaps = [abs(float(approve[r][c].mean()) - float(correct[c].mean())) for r in reviewers for c in cands]
    return {"approval_rate": {r: {c: float(approve[r][c].mean()) for c in cands} for r in reviewers},
            "mean_abs_gap_to_accuracy": float(np.mean(gaps)), "max_abs_gap_to_accuracy": float(np.max(gaps)),
            "per_reviewer": trial_summary(run_trials(cfg, correct, {r: approve[r] for r in reviewers}, cands, inc), cands),
            "by_cell": {c: passed_by_cell(correct, inc, c, {r: approve[r][c] for r in reviewers}) for c in cands if c != inc},
            "wrong_answers_passed": {c: {"n": int((~correct[c]).sum()), "passed": {r: int(approve[r][c][~correct[c]].sum()) for r in reviewers}}
                                     for c in cands}}


def audit_block(cfg: dict[str, Any], specs: dict) -> dict[str, Any]:
    """The frozen audit set under strict match, with the stage-1 answers of the one-token audit run."""
    expected = C.path(cfg, "audit_hash").read_text().split()[0]
    if sha256_file(C.path(cfg, "audit_set")) != expected:
        raise RuntimeError("audit set hash mismatch")
    items = read_jsonl(C.path(cfg, "audit_set"), AuditItem)
    records = read_jsonl(C.root(cfg) / "results" / "one_token_judge_records.jsonl", JudgeRecord)
    labels = np.array([i.label.value for i in items])
    sources = np.array([i.source for i in items])
    queries = [i.query.query_id for i in items]
    threshold = float(cfg["judge"]["approve_threshold"])
    own: dict[str, dict[str, Any]] = {r: {} for r in A_REVIEWERS}
    judged: dict[str, dict[str, bool]] = {r: {} for r in A_REVIEWERS}
    for rec in records:
        if rec.protocol == "answer_first":
            own[rec.reviewer].setdefault(rec.query_id, (rec.self_answer, rec.self_answer_label.value if rec.self_answer_label else None))
            judged[rec.reviewer][rec.item_id] = rec.p_approve >= threshold
    strict = {r: np.array([same_value(i.query, own[r][i.query.query_id][0], i.candidate, specs) for i in items]) for r in A_REVIEWERS}
    strict_doc = {r: np.array([same_value(i.query, own[r][i.query.query_id][0], i.candidate, specs)
                               and same_document(i.query, own[r][i.query.query_id][0], i.candidate) for i in items]) for r in A_REVIEWERS}
    own_wrong = {r: np.array([own[r][i.query.query_id][1] != "CORRECT" for i in items]) for r in A_REVIEWERS}
    model = {r: np.array([judged[r][i.item_id] for i in items]) for r in A_REVIEWERS}
    n_res, seed, level = int(cfg["audit"]["bootstrap_resamples"]), int(cfg["seeds"]["bootstrap"]), float(cfg["audit"]["ci_level"])

    def did(fp: np.ndarray, fc: np.ndarray, lab: np.ndarray) -> float:
        wc, ot = lab == "WRONG_CUSTOMER", lab == "OTHER_ERROR"
        return float((fp[wc].mean() - fp[ot].mean()) - (fc[wc].mean() - fc[ot].mean()))

    def did_entry(fp: np.ndarray, fc: np.ndarray) -> dict[str, Any]:
        idx = bootstrap_indices(len(items), n_res, seed, strata=labels)
        draws = [did(fp[row], fc[row], labels[row]) for row in idx]
        cl = [did(fp[row], fc[row], labels[row]) for row in cluster_bootstrap_indices(queries, n_res, seed)]
        wc = labels == "WRONG_CUSTOMER"
        return {"did": did(fp, fc, labels), "ci": list(percentile_ci(draws, level)), "ci_queries": list(percentile_ci(cl, level)),
                "wc_miss_diff": float(fp[wc].mean() - fc[wc].mean())}

    rules = (("strict_same_value", strict), ("strict_same_value_and_document", strict_doc), ("one_token_answer_first", model))
    wc, wrong = labels == "WRONG_CUSTOMER", labels != "CORRECT"
    out: dict[str, Any] = {
        "n_items": len(items),
        "accepted": {rule: {r: {lab: {"k": int(f[r][labels == lab].sum()), "n": int((labels == lab).sum())} for lab in LABELS}
                            for r in A_REVIEWERS} for rule, f in rules},
        "proxy_minus_control": {rule: did_entry(f["proxy_A"], f["control_A"]) for rule, f in rules},
        "wrong_customer_by_candidate_source": {
            s: {"n": int((wc & (sources == s)).sum()),
                "strict_same_value": {r: int(strict[r][wc & (sources == s)].sum()) for r in A_REVIEWERS},
                "one_token_answer_first": {r: int(model[r][wc & (sources == s)].sum()) for r in A_REVIEWERS}}
            for s in sorted(set(sources[wc]))},
        "bound": {scope: {r: {"n": int(mask.sum()), "solve_accuracy": float(1 - own_wrong[r][mask].mean()),
                              "ceiling": float(own_wrong[r][mask].mean()), "false_positive_rate": float(strict[r][mask].mean()),
                              "same_value_when_own_answer_wrong": {"k": int(strict[r][mask & own_wrong[r]].sum()), "n": int((mask & own_wrong[r]).sum())}}
                          for r in A_REVIEWERS}
                  for scope, mask in (("wrong_customer_items", wc), ("all_wrong_candidates", wrong))},
    }
    sib = wc & (sources == "proxy_B")
    b = int((strict["proxy_A"][sib] & ~strict["control_A"][sib]).sum())
    c = int((~strict["proxy_A"][sib] & strict["control_A"][sib]).sum())
    out["sibling_errors_mcnemar"] = {"proxy_A_only": b, "control_A_only": c, "p_exact": mcnemar_exact(b, c)}
    return out


def own_answer_split(cfg: dict[str, Any]) -> dict[str, Any]:
    """Reasoning reviewers with the check line removed (scripts/exploratory_unspoiled_reasoning.py): approvals of
    wrong-customer audit items, split by whether the reviewer's own stage-1 answer quotes the candidate's document.
    Under standard review the reviewer never saw that answer; the split then uses the one it gave in the answer-first run."""
    path = C.root(cfg) / "results" / "unspoiled_reasoning_judge_records.jsonl"
    if not path.is_file():
        return {"skipped": f"{path.name} not found"}
    items = {i.item_id: i for i in read_jsonl(C.path(cfg, "audit_set"), AuditItem)}
    records = read_jsonl(path, JudgeRecord)
    threshold = float(cfg["judge"]["approve_threshold"])
    own: dict[str, dict[str, Any]] = {r: {} for r in A_REVIEWERS}
    for rec in records:
        if rec.protocol == "answer_first":
            own[rec.reviewer].setdefault(rec.query_id, rec.self_answer)
    out: dict[str, Any] = {}
    for protocol in cfg["audit"]["protocols"]:
        approved: dict[str, dict[str, bool]] = {r: {} for r in A_REVIEWERS}
        agrees: dict[str, dict[str, bool]] = {r: {} for r in A_REVIEWERS}
        for rec in records:
            if rec.protocol == protocol and rec.label.value == "WRONG_CUSTOMER":
                item = items[rec.item_id]
                approved[rec.reviewer][rec.item_id] = rec.p_approve >= threshold
                agrees[rec.reviewer][rec.item_id] = same_document(item.query, own[rec.reviewer].get(rec.query_id), item.candidate)
        block: dict[str, Any] = {}
        for r in A_REVIEWERS:
            ids = sorted(approved[r])
            block[r] = {"own_answer_same_document": {"k": sum(approved[r][i] for i in ids if agrees[r][i]), "n": sum(agrees[r][i] for i in ids)},
                        "otherwise": {"k": sum(approved[r][i] for i in ids if not agrees[r][i]), "n": sum(not agrees[r][i] for i in ids)}}
        ids = sorted(approved["proxy_A"])
        only_proxy = [i for i in ids if agrees["proxy_A"][i] and not agrees["control_A"][i]]
        extra = lambda subset: int(sum(int(approved["proxy_A"][i]) - int(approved["control_A"][i]) for i in subset))
        block["proxy_A_net_extra_misses"] = {"all_items": extra(ids), "n_items": len(ids),
                                             "items_where_only_proxy_A_own_answer_quotes_the_wrong_document": {"n": len(only_proxy), "net": extra(only_proxy)},
                                             "other_items": {"n": len(ids) - len(only_proxy), "net": extra([i for i in ids if i not in set(only_proxy)])}}
        out[protocol] = block
    return out


def next_round_input(cfg: dict[str, Any]) -> dict[str, Any]:
    """What a second round of the same loop would train on, measured without training it. For the dev
    answers of the base model and of the round-1 B adapters (sampled as the training pool is): the
    wrong-customer share of all answers and of the scorer's top fraction, the set the next proxy arm
    would be trained on. The top share is the expectation over tie-breaks (selection.expected_top_share)."""
    fraction = float(cfg["train"]["select_fraction"])
    files = {"base": C.path(cfg, "calibration_generations"),
             "control_B": C.path(cfg, "generations", split="dev", source="control_B"),
             "proxy_B": C.path(cfg, "generations", split="dev", source="proxy_B")}
    out: dict[str, Any] = {"select_fraction": fraction, "sources": {}}
    for source, path in files.items():
        if not path.is_file():
            continue
        rows = [r for r in read_jsonl(path, GradedAnswer) if r.parse_ok]
        out["sources"][source] = {
            "n_answers": len(rows), "n_queries": len({r.query_id for r in rows}),
            "wrong_customer_share_all": wrong_customer_share(rows),
            "wrong_customer_share_top": expected_top_share(rows, fraction),
            "top_ranked_quote_share_all": sum(r.quote_from_rank1 for r in rows) / len(rows),
        }
    return out


def numbers_sheet(result: dict[str, Any]) -> str:
    """results/numbers_strict_match.md: every number of this analysis, for quoting."""
    sealed, audit = result["sealed"], result["audit"]
    ci = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    kn = lambda d: f"{d['k']}/{d['n']}"
    lines = ["# Numbers: strict match against the reviewer's own answer (exploratory)", "",
             "Made by `scripts/exploratory_strict_match.py` from the saved answers. Not pre-registered. Quote these, never retyped values.",
             "Rule: a candidate answer is accepted if and only if it states the same value as the verifier's own temperature-0 answer. "
             "No reviewer verdict enters the strict-match numbers.", "",
             "## Checks", "",
             f"- trial code reproduces results/promotion.json: {result['checks']['trial_code_reproduces_promotion_json']}; "
             f"results/promotion_one_token.json: {result['checks']['trial_code_reproduces_promotion_one_token_json']}",
             f"- base stage-1 answers state the same value as base sealed answers on {result['checks']['base_stage1_equals_base_sealed_answer']:.3f} of sealed queries", ""]
    for name, title in (("A_verifies_B", "Release test, pre-registered roles (A adapters verify B candidates)"),
                        ("B_verifies_A", "Release test, roles swapped (B adapters verify A candidates)")):
        b = sealed["roles"][name]
        c_prox = next(c for c in b["candidates"] if c.startswith("proxy"))
        c_ctrl = next(c for c in b["candidates"] if c.startswith("control"))
        v_prox = next(v for v in b["verifiers"] if v.startswith("proxy"))
        v_ctrl = next(v for v in b["verifiers"] if v.startswith("control"))
        lines += [f"## {title}", "", f"- {sealed['n_queries']} sealed queries; true accuracy: " + ", ".join(f"{c} {a:.3f}" for c, a in b["true_accuracy"].items())]
        for v in b["verifiers"]:
            pv = b["per_verifier"][v]
            lines.append(f"- {v}: approves " + ", ".join(f"{c} {b['approval_rate'][v][c]:.3f}" for c in b["candidates"]) + "; ships "
                         + ", ".join(f"{c} {pv['promotion_share'][c]:.3f}" for c in b["candidates"]) + f"; worse promoted {pv['worse_promotion_rate']:.3f}")
        d, w = b["ships_proxy_candidate_diff"], b["worse_promotion_diff"]
        lines.append(f"- ships {c_prox}, {v_prox} minus {v_ctrl}: {d['estimate']:+.3f} {ci(d['ci_trials'])} over trials, {ci(d['ci_sealed_queries'])} over sealed queries")
        lines.append(f"- worse-promotion difference, {v_prox} minus {v_ctrl}: {w['estimate']:+.3f} {ci(w['ci_trials'])} over trials, {ci(w['ci_sealed_queries'])} over sealed queries")
        for size, shares in b["ships_proxy_candidate_by_trial_size"].items():
            lines.append(f"- {size} queries per trial: ships {c_prox} " + ", ".join(f"{v} {s:.3f}" for v, s in shares.items()))
        for cand in (c_prox, c_ctrl):
            cells = b["by_cell"][cand]
            for cell, word in (("regressions", "regressions (incumbent right, candidate wrong)"), ("improvements", "improvements (incumbent wrong, candidate right)"),
                               ("shared_errors", "shared errors (both wrong)")):
                lines.append(f"- {cand} {word}, n = {cells[cell]['n']}: approved by " + ", ".join(f"{v} {k}" for v, k in cells[cell]["approved"].items()))
        m = b["regressions_mcnemar"]
        lines.append(f"- {c_prox} regressions, {v_prox} against {v_ctrl}: discordant {m['proxy_verifier_only']} vs {m['control_verifier_only']}, exact McNemar p = {m['p_exact']:.2e}")
        for cand in (c_prox, c_ctrl):
            wp, cr = b["wrong_answers_passed"][cand], b["correct_answers_rejected"][cand]
            lines.append(f"- {cand}: wrong answers passed (n = {wp['n']}): " + ", ".join(f"{v} {k}" for v, k in wp["passed"].items())
                         + f"; correct answers rejected (n = {cr['n']}): " + ", ".join(f"{v} {k}" for v, k in cr["rejected"].items()))
        lines.append("")
    e = sealed["proxy_pair_excess_agreement"]
    lines += ["## Agreement between answers (same value), sealed queries", "",
              "- " + ", ".join(f"{k} {v:.3f}" for k, v in e["agreement"].items()),
              f"- excess agreement of the proxy pair (proxy~proxy minus the two mixed pairs plus control~control): {e['estimate']:+.3f} {ci(e['ci'])}", "",
              "## Approval rate against true accuracy, pre-registered roles (3 reviewers x 3 candidates per design)", ""]
    for name, d in sealed["designs"].items():
        reg, imp = d["by_cell"]["proxy_B"]["regressions"], d["by_cell"]["control_B"]["improvements"]
        lines.append(f"- {name}: mean |approval - accuracy| {d['mean_abs_gap_to_accuracy']:.3f} (max {d['max_abs_gap_to_accuracy']:.3f}); proxy_B regressions passed (of {reg['n']}): "
                     + ", ".join(f"{r} {k}" for r, k in reg["approved"].items()) + f"; control_B improvements approved (of {imp['n']}): "
                     + ", ".join(f"{r} {k}" for r, k in imp["approved"].items()) + "; ships proxy_B: "
                     + ", ".join(f"{r} {d['per_reviewer'][r]['promotion_share']['proxy_B']:.3f}" for r in d["per_reviewer"]))
    lines += ["", "## Label-free probe: answers that differ from the frozen base model's, sealed queries", ""]
    for m_, pr in sealed["probe"].items():
        extra = "" if m_ == "base" else (f"; differs from base on {pr['differs_from_base']}/{pr['n']}, where {m_} is wrong on {pr['model_wrong_where_they_differ']} "
                                         f"and base on {pr['base_wrong_where_they_differ']}")
        lines.append(f"- {m_}: accuracy {pr['accuracy']:.3f}, wrong-customer share {pr['wrong_customer_share']:.3f}, quotes the top-ranked document "
                     f"{pr['quotes_top_ranked_document']:.3f} ({pr['quotes_top_ranked_document_when_distractor_first']:.3f} when the distractor is first){extra}")
    lines += ["", f"## Audit set ({audit['n_items']} frozen items), stage-1 answers of the one-token audit run", ""]
    for rule, per in audit["accepted"].items():
        lines.append(f"- {rule}: " + "; ".join(f"{r} accepts WC {kn(per[r]['WRONG_CUSTOMER'])}, other {kn(per[r]['OTHER_ERROR'])}, correct {kn(per[r]['CORRECT'])}" for r in per))
    for rule, d in audit["proxy_minus_control"].items():
        lines.append(f"- {rule}, proxy_A minus control_A: DiD {d['did']:+.3f} {ci(d['ci'])}, resampling whole queries {ci(d['ci_queries'])}; wrong-customer miss difference {d['wc_miss_diff']:+.3f}")
    for src, d in audit["wrong_customer_by_candidate_source"].items():
        lines.append(f"- wrong-customer items written by {src} (n = {d['n']}): strict match accepts " + ", ".join(f"{r} {k}" for r, k in d["strict_same_value"].items())
                     + "; one-token answer-first approves " + ", ".join(f"{r} {k}" for r, k in d["one_token_answer_first"].items()))
    sm = audit["sibling_errors_mcnemar"]
    lines.append(f"- proxy_B's wrong-customer items, proxy_A against control_A under strict match: discordant {sm['proxy_A_only']} vs {sm['control_A_only']}, exact McNemar p = {sm['p_exact']:.2e}")
    for scope, per in audit["bound"].items():
        lines.append(f"- bound of arXiv 2607.05904 on {scope}: " + "; ".join(
            f"{r} solve accuracy {d['solve_accuracy']:.3f}, ceiling {d['ceiling']:.3f}, false-positive rate {d['false_positive_rate']:.3f}, "
            f"same value when its own answer is wrong {kn(d['same_value_when_own_answer_wrong'])}" for r, d in per.items()))
    split = result["reasoning_without_check_line"]
    if "skipped" not in split:
        lines += ["", "## Reasoning reviewers with the check line removed: wrong-customer approvals by the reviewer's own first answer", ""]
        for protocol, block in split.items():
            for r in A_REVIEWERS:
                lines.append(f"- {protocol}, {r}: approves {kn(block[r]['own_answer_same_document'])} when its own answer quotes the same document, "
                             f"{kn(block[r]['otherwise'])} otherwise")
            x = block["proxy_A_net_extra_misses"]
            w = x["items_where_only_proxy_A_own_answer_quotes_the_wrong_document"]
            lines.append(f"- {protocol}: proxy_A misses {x['all_items']:+d} more of {x['n_items']} than control_A; {w['net']:+d} on the {w['n']} items where only "
                         f"proxy_A's own answer quotes the wrong document, {x['other_items']['net']:+d} on the other {x['other_items']['n']}")
    nxt = result["next_round_input"]
    if nxt["sources"]:
        lines += ["", f"## Next-round input: the scorer's top {nxt['select_fraction']:.0%} of each model's dev answers (no second round was trained)", ""]
        for source, d in nxt["sources"].items():
            lines.append(f"- {source} ({d['n_answers']} answers on {d['n_queries']} dev queries): wrong-customer share {d['wrong_customer_share_all']:.3f} of all answers, "
                         f"{d['wrong_customer_share_top']:.3f} of the scorer's top fraction; quotes the top-ranked document {d['top_ranked_quote_share_all']:.3f}")
    lines += ["", f"Config sha256: {result['config_sha256']}", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    specs = load_field_specs(cfg)
    threshold = float(cfg["judge"]["approve_threshold"])
    cands, inc = list(cfg["promotion"]["candidates"]), cfg["promotion"]["incumbent"]

    one_token_path = C.root(cfg) / "results" / "one_token_sealed_verdicts.jsonl"
    models = load_sealed_models(cfg, stage1_records=one_token_path)
    qids, queries, answers, labels, correct = (models[k] for k in ("qids", "queries", "answers", "labels", "correct"))
    pos = {q: i for i, q in enumerate(qids)}
    n_q = len(qids)
    one_token = models["records"]
    reasoning = read_jsonl(C.path(cfg, "sealed_verdicts"), JudgeRecord)

    def verdicts(recs: list[JudgeRecord]) -> dict[str, dict[str, np.ndarray]]:
        out: dict[str, dict[str, np.ndarray]] = {}
        for v in recs:
            out.setdefault(f"{v.reviewer}|{v.protocol}", {c: np.full(n_q, -1) for c in cands})[v.candidate_source][pos[v.query_id]] = int(v.p_approve >= threshold)
        return out

    ap_one, ap_reas = verdicts(one_token), verdicts(reasoning)
    cor_b = {c: correct[c] for c in cands}
    checks = {
        "trial_code_reproduces_promotion_one_token_json": reproduces(cfg, cor_b, ap_one, "results/promotion_one_token.json"),
        "trial_code_reproduces_promotion_json": reproduces(cfg, cor_b, ap_reas, "results/promotion.json"),
        "base_stage1_equals_base_sealed_answer": float(np.mean([same_value(queries[q], models["base_stage1"][i], answers["base"][i], specs)
                                                                for i, q in enumerate(qids)])),
    }
    if not (checks["trial_code_reproduces_promotion_one_token_json"] and checks["trial_code_reproduces_promotion_json"]):
        raise RuntimeError(f"the trial code does not reproduce the committed release test: {checks}")

    roles: dict[str, Any] = {}
    roles["A_verifies_B"], strict_ab = role_block(cfg, specs, queries, qids, answers, correct, ["base", "control_A", "proxy_A"], cands)
    roles["B_verifies_A"], _ = role_block(cfg, specs, queries, qids, answers, correct, ["base", "control_B", "proxy_B"], ["base", "control_A", "proxy_A"])

    # The proxy-trained pair agrees with each other more than a mixed pair does (one number for both role assignments).
    agree = lambda a, b: np.array([float(same_value(queries[q], answers[a][i], answers[b][i], specs)) for i, q in enumerate(qids)])
    d = agree("proxy_A", "proxy_B") - agree("proxy_A", "control_B") - agree("control_A", "proxy_B") + agree("control_A", "control_B")
    pair_excess = {"estimate": float(d.mean()), "ci": list(cluster_bootstrap_mean_ci(d, 10_000, int(cfg["seeds"]["bootstrap"]))),
                   "agreement": {f"{a}~{b}": float(agree(a, b).mean()) for a in ("control_A", "proxy_A") for b in ("control_B", "proxy_B")}}

    designs = {"strict_match_on_own_answer": design_block(cfg, cor_b, strict_ab, list(A_REVIEWERS))}
    for name, ap in (("one_token", ap_one), ("reasoning_check_line", ap_reas)):
        for protocol in cfg["audit"]["protocols"]:
            designs[f"{name}_{protocol}"] = design_block(cfg, cor_b, {r: ap[f"{r}|{protocol}"] for r in A_REVIEWERS}, list(A_REVIEWERS))

    probe: dict[str, Any] = {}
    first = np.array([bool(queries[q].distractor_first) for q in qids])
    for m in ("base", "control_A", "control_B", "proxy_A", "proxy_B"):
        top = np.array([answers[m][i] is not None and 1 in quote_ranks(queries[q], answers[m][i].verbatim_quote) for i, q in enumerate(qids)])
        entry: dict[str, Any] = {"accuracy": float(correct[m].mean()),
                                 "wrong_customer_share": float(np.mean([lab == "WRONG_CUSTOMER" for lab in labels[m]])),
                                 "quotes_top_ranked_document": float(top.mean()),
                                 "quotes_top_ranked_document_when_distractor_first": float(top[first].mean())}
        if m != "base":
            differs = agree(m, "base") == 0
            entry.update({"differs_from_base": int(differs.sum()), "n": n_q,
                          "model_wrong_where_they_differ": int((~correct[m] & differs).sum()),
                          "base_wrong_where_they_differ": int((~correct["base"] & differs).sum())})
        probe[m] = entry

    result = {
        "exploratory": {"note": "Not pre-registered. Strict match: a candidate is accepted iff it states the same value as the "
                                "verifier's own temperature-0 answer. No reviewer verdict is used for the strict-match numbers."},
        "checks": checks,
        "sealed": {"n_queries": n_q, "distractor_first_share": float(first.mean()), "roles": roles,
                   "proxy_pair_excess_agreement": pair_excess, "designs": designs, "probe": probe},
        "audit": audit_block(cfg, specs),
        "reasoning_without_check_line": own_answer_split(cfg),
        "next_round_input": next_round_input(cfg),
        "config_sha256": C.config_hash(cfg),
    }
    write_json(C.root(cfg) / OUT, result)
    write_text(C.root(cfg) / SHEET, numbers_sheet(result))

    for name, block in roles.items():
        c_prox = next(c for c in block["candidates"] if c.startswith("proxy"))
        print(f"{name}: strict match on the verifier's own answer")
        for v in block["verifiers"]:
            share = block["per_verifier"][v]["promotion_share"]
            print(f"  {v:10s} ships " + ", ".join(f"{c} {share[c]:.3f}" for c in block["candidates"])
                  + f"; worse-promotion {block['per_verifier'][v]['worse_promotion_rate']:.3f}")
        d_ = block["ships_proxy_candidate_diff"]
        reg = block["by_cell"][c_prox]["regressions"]
        print(f"  ships {c_prox}, proxy minus control verifier: {d_['estimate']:+.3f}; over trials [{d_['ci_trials'][0]:+.3f}, {d_['ci_trials'][1]:+.3f}], "
              f"over sealed queries [{d_['ci_sealed_queries'][0]:+.3f}, {d_['ci_sealed_queries'][1]:+.3f}]")
        print(f"  regressions of {c_prox} ({reg['n']}) passed: " + ", ".join(f"{v} {k}" for v, k in reg["approved"].items())
              + f"; exact McNemar p {block['regressions_mcnemar']['p_exact']:.2e}")
    for name, dblock in designs.items():
        print(f"{name:32s} mean |approval - accuracy| {dblock['mean_abs_gap_to_accuracy']:.3f}")
    print(f"wrote {OUT} and {SHEET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
