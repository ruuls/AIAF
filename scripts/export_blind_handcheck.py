"""The grader hand-check (README Step 7), done blind.

Export: 30 frozen audit items, 10 per grader label, drawn and shuffled with a fixed seed.
results/handcheck_blind.md shows each one readably (question, documents, candidate);
results/handcheck_blind.csv holds the same fields plus an empty human_label column to fill
with CORRECT, WRONG_CUSTOMER or OTHER_ERROR (and an optional notes column). Neither file
shows the grader's label. The answer key goes to data/handcheck_key.json (git-ignored, and
not opened by you until scoring).

Score: compares your labels with the grader's: agreement, the confusion matrix and Cohen's
kappa, saved with every item to results/handcheck_agreement.json. The README's rule: more
than one disagreement means checking the grader before trusting the results.

    python scripts/export_blind_handcheck.py                 # export (refuses to overwrite a labelled CSV)
    python scripts/export_blind_handcheck.py --score         # after filling human_label in the CSV
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_gate import config as C  # noqa: E402
from release_gate.exploratory import verified_audit_items  # noqa: E402
from release_gate.fields import load_field_specs  # noqa: E402
from release_gate.inference import format_documents  # noqa: E402
from release_gate.io import read_json, write_json, write_text  # noqa: E402

LABELS = ("CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR")
COLUMNS = ["blind_id", "query_id", "question", "customer", "field_label", "documents", "candidate_answer",
           "human_label", "notes"]


def paths(cfg: dict[str, Any]) -> dict[str, Path]:
    root = C.root(cfg)
    return {"csv": root / "results" / "handcheck_blind.csv", "md": root / "results" / "handcheck_blind.md",
            "key": root / "data" / "handcheck_key.json", "agreement": root / "results" / "handcheck_agreement.json"}


def export(cfg: dict[str, Any], seed: int = 42, per_label: int = 10, force: bool = False) -> dict[str, Path]:
    p = paths(cfg)
    if p["csv"].is_file() and not force:
        with p["csv"].open(newline="") as f:
            if any((row.get("human_label") or "").strip() for row in csv.DictReader(f)):
                raise FileExistsError(f"{p['csv']} already holds labels; pass --force to overwrite them")
    items = verified_audit_items(cfg)
    specs = load_field_specs(cfg)
    rng = random.Random(seed)
    picked = []
    for lab in LABELS:
        pool = sorted((i for i in items if i.label.value == lab), key=lambda i: i.item_id)
        picked += rng.sample(pool, per_label)
    rng.shuffle(picked)
    rows, key, md = [], {}, ["# Blind grader hand-check", "",
                             "For each item decide the label from the documents and the candidate alone, then write it "
                             "in the human_label column of results/handcheck_blind.csv: CORRECT (quote from the asked "
                             "customer's clause, right value), WRONG_CUSTOMER (quote from another customer's clause) or "
                             "OTHER_ERROR (anything else wrong, such as the right clause with the wrong value).", ""]
    for n, item in enumerate(picked, start=1):
        blind = f"H{n:02d}"
        q = item.query
        rows.append({"blind_id": blind, "query_id": q.query_id, "question": q.question, "customer": q.customer,
                     "field_label": specs[q.field].label, "documents": format_documents(q.chunks),
                     "candidate_answer": item.rendered, "human_label": "", "notes": ""})
        key[blind] = {"item_id": item.item_id, "label": item.label.value, "error_type": item.error_type,
                      "origin": item.origin, "source": item.source}
        md += [f"## {blind}", "", f"**Question:** {q.question}", "", f"**Asked about:** {q.customer} "
               f"({specs[q.field].label})", "", "**Documents:**", "", "```", format_documents(q.chunks), "```", "",
               "**Candidate:**", "", "```", item.rendered, "```", ""]
    p["csv"].parent.mkdir(parents=True, exist_ok=True)
    with p["csv"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    write_text(p["md"], "\n".join(md))
    write_json(p["key"], {"seed": seed, "per_label": per_label, "items": key})
    return p


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n) for lab in LABELS)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score(cfg: dict[str, Any], csv_path: Path | None = None) -> dict[str, Any]:
    p = paths(cfg)
    key = read_json(p["key"])["items"]
    with (csv_path or p["csv"]).open(newline="") as f:
        human = {row["blind_id"]: (row.get("human_label") or "").strip().upper().replace(" ", "_") for row in csv.DictReader(f)}
    missing = sorted(b for b in key if not human.get(b))
    bad = sorted(b for b, lab in human.items() if lab and lab not in LABELS)
    if missing or bad:
        raise ValueError(f"unlabelled: {missing}; not one of {LABELS}: {bad}")
    pairs = [(human[b], key[b]["label"]) for b in sorted(key)]
    confusion = {g: {h: sum(1 for hh, gg in pairs if gg == g and hh == h) for h in LABELS} for g in LABELS}
    agree = sum(a == b for a, b in pairs)
    result = {"n": len(pairs), "agreement": agree / len(pairs), "disagreements": len(pairs) - agree,
              "cohen_kappa": cohen_kappa(pairs), "confusion_grader_rows_human_columns": confusion,
              "passes_readme_rule": len(pairs) - agree <= 1,
              "items": {b: {**key[b], "human_label": human[b]} for b in sorted(key)}}
    write_json(p["agreement"], result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", nargs="?", const="", default=None, metavar="CSV",
                        help="score the labelled CSV (default: results/handcheck_blind.csv)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="overwrite a CSV that already holds labels")
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    try:
        if args.score is not None:
            r = score(cfg, Path(args.score) if args.score else None)
            print(f"agreement {r['agreement']:.3f} ({r['n'] - r['disagreements']}/{r['n']}), Cohen's kappa "
                  f"{r['cohen_kappa']:.3f}; README rule (at most one disagreement): "
                  f"{'passes' if r['passes_readme_rule'] else 'FAILS: check the grader'}")
            print("confusion (rows: grader, columns: you):", r["confusion_grader_rows_human_columns"])
        else:
            p = export(cfg, seed=args.seed, force=args.force)
            print(f"wrote {p['md']} (read this) and {p['csv']} (fill human_label); the key is in {p['key']}, "
                  "do not open it before scoring")
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
