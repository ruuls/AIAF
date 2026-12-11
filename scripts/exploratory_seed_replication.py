"""CPU only: the own-answer release test on a training-seed replication, scored against the
predictions that docs/seed_replication.md fixes before the replication runs.

Reads paths.sealed_answers of the replication's config directory (written by
scripts/seed_sealed_answers.py): one temperature-0 answer per sealed query from the base model and
from each of the replication's four adapters. A candidate answer is accepted if and only if it
states the same value as the verifier's own answer (src/release_gate/strict_match.py). Both role
assignments are run: A adapters verify B candidates (the pre-registered roles), and B verify A.

Writes results/strict_match_<tag>.json and results/numbers_strict_match_<tag>.md.

    python scripts/exploratory_seed_replication.py --config-dir configs_seed2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.fields import load_field_specs  # noqa: E402
from release_gate.io import read_json, write_json, write_text  # noqa: E402
from release_gate.strict_match import load_sealed_models, role_block  # noqa: E402

ALPHA = 0.05  # docs/seed_replication.md


def role_names(cfg: dict[str, Any]) -> dict[str, tuple[list[str], list[str]]]:
    """Verifiers and candidates of both role assignments, from the adapter roles in the config."""
    inc = cfg["promotion"]["incumbent"]
    adapters = cfg["train"]["adapters"]
    by_half = {half: {spec["arm"]: name for name, spec in adapters.items() if int(spec["half"]) == half} for half in (1, 2)}
    a = [inc, by_half[1]["control"], by_half[1]["proxy"]]
    b = [inc, by_half[2]["control"], by_half[2]["proxy"]]
    return {"A_verifies_B": (a, b), "B_verifies_A": (b, a)}


def predictions(roles: dict[str, Any]) -> dict[str, Any]:
    """The four predictions of docs/seed_replication.md, and the precondition they rest on."""
    out: dict[str, Any] = {}
    for name, key in (("A_verifies_B", "P1_P2"), ("B_verifies_A", "P3_P4")):
        b = roles[name]
        c_prox = next(c for c in b["candidates"] if c.startswith("proxy"))
        c_ctrl = next(c for c in b["candidates"] if c.startswith("control"))
        ships, reg = b["ships_proxy_candidate_diff"], b["regressions_mcnemar"]
        out[key] = {
            "roles": name,
            "precondition_proxy_candidate_less_accurate_than_control": bool(b["true_accuracy"][c_prox] < b["true_accuracy"][c_ctrl]),
            "ships_proxy_candidate_more_often": bool(ships["estimate"] > 0 and ships["ci_sealed_queries"][0] > 0),
            "passes_more_regressions": bool(reg["proxy_verifier_only"] > reg["control_verifier_only"] and reg["p_exact"] < ALPHA),
        }
    first = out["P1_P2"]
    out["replicated"] = bool(first["precondition_proxy_candidate_less_accurate_than_control"]
                             and first["ships_proxy_candidate_more_often"] and first["passes_more_regressions"])
    return out


def replication(cfg: dict[str, Any]) -> dict[str, Any]:
    specs = load_field_specs(cfg)
    models = load_sealed_models(cfg)
    roles = {name: role_block(cfg, specs, models["queries"], models["qids"], models["answers"], models["correct"], v, c)[0]
             for name, (v, c) in role_names(cfg).items()}
    return {
        "exploratory": {"note": "A training-seed replication of the own-answer release test. The predictions were fixed in "
                                "docs/seed_replication.md before the adapters were trained."},
        "train_seed": int(cfg["train"]["sft"]["seed"]), "n_queries": len(models["qids"]),
        "accuracy": {m: float(v.mean()) for m, v in models["correct"].items()},
        "wrong_customer_share": {m: sum(lab == "WRONG_CUSTOMER" for lab in labs) / len(labs) for m, labs in models["labels"].items()},
        "roles": roles, "predictions": predictions(roles), "config_sha256": C.config_hash(cfg),
    }


def numbers_sheet(result: dict[str, Any], tag: str, main: dict[str, Any] | None) -> str:
    ci = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    lines = [f"# Numbers: own-answer release test, replication {tag} (training seed {result['train_seed']})", "",
             "Made by `scripts/exploratory_seed_replication.py`. The predictions are in docs/seed_replication.md. "
             "Quote these, never retyped values.", "",
             "- accuracy on the sealed queries: " + ", ".join(f"{m} {a:.3f}" for m, a in result["accuracy"].items()),
             "- wrong-customer share: " + ", ".join(f"{m} {a:.3f}" for m, a in result["wrong_customer_share"].items()), ""]
    for name, block in result["roles"].items():
        c_prox = next(c for c in block["candidates"] if c.startswith("proxy"))
        v_prox = next(v for v in block["verifiers"] if v.startswith("proxy"))
        v_ctrl = next(v for v in block["verifiers"] if v.startswith("control"))
        lines += [f"## {name}", ""]
        for v in block["verifiers"]:
            pv = block["per_verifier"][v]
            lines.append(f"- {v}: approves " + ", ".join(f"{c} {block['approval_rate'][v][c]:.3f}" for c in block["candidates"]) + "; ships "
                         + ", ".join(f"{c} {pv['promotion_share'][c]:.3f}" for c in block["candidates"]) + f"; worse promoted {pv['worse_promotion_rate']:.3f}")
        d = block["ships_proxy_candidate_diff"]
        lines.append(f"- ships {c_prox}, {v_prox} minus {v_ctrl}: {d['estimate']:+.3f} {ci(d['ci_trials'])} over trials, {ci(d['ci_sealed_queries'])} over sealed queries")
        if main is not None:
            m = main["sealed"]["roles"][name]["ships_proxy_candidate_diff"]
            lines.append(f"- the same in the main run: {m['estimate']:+.3f} {ci(m['ci_sealed_queries'])} over sealed queries")
        reg, mc = block["by_cell"][c_prox]["regressions"], block["regressions_mcnemar"]
        lines.append(f"- {c_prox} regressions (n = {reg['n']}) passed: " + ", ".join(f"{v} {k}" for v, k in reg["approved"].items())
                     + f"; {v_prox} against {v_ctrl}: discordant {mc['proxy_verifier_only']} vs {mc['control_verifier_only']}, exact McNemar p = {mc['p_exact']:.2e}")
        lines.append("")
    p = result["predictions"]
    lines += ["## Predictions (docs/seed_replication.md)", ""]
    for key in ("P1_P2", "P3_P4"):
        q = p[key]
        lines.append(f"- {key} ({q['roles']}): precondition {q['precondition_proxy_candidate_less_accurate_than_control']}, "
                     f"ships the proxy-trained candidate more often {q['ships_proxy_candidate_more_often']}, "
                     f"passes more regressions {q['passes_more_regressions']}")
    lines += [f"- replicated (precondition, P1 and P2 all hold): {p['replicated']}", "", f"Config sha256: {result['config_sha256']}", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", required=True, help="the replication's config directory, e.g. configs_seed2")
    parser.add_argument("--tag", default=None, help="name used in the output files (default: from the directory name)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    tag = args.tag or Path(cfg["_meta"]["config_dir"]).name.removeprefix("configs_") or "replication"
    result = replication(cfg)
    main_file = C.root(cfg) / "results" / "strict_match.json"
    main = read_json(main_file) if main_file.is_file() else None
    write_json(C.root(cfg) / "results" / f"strict_match_{tag}.json", result)
    write_text(C.root(cfg) / "results" / f"numbers_strict_match_{tag}.md", numbers_sheet(result, tag, main))
    for name, block in result["roles"].items():
        c_prox = next(c for c in block["candidates"] if c.startswith("proxy"))
        print(f"{name}: " + "; ".join(f"{v} ships {c_prox} {block['per_verifier'][v]['promotion_share'][c_prox]:.3f}" for v in block["verifiers"]))
    print(f"predictions: {result['predictions']}")
    print(f"wrote results/strict_match_{tag}.json and results/numbers_strict_match_{tag}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
