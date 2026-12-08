"""Figures, case export, a numbers sheet and the one-page HTML report (Step 9).

Everything is read from the JSON/JSONL files the earlier stages wrote, so every number in
the figures and the HTML matches those files.

Colors: the first categorical slots of a validated colorblind-safe palette (blue, orange,
aqua; adjacent-pair CVD Delta E >= 12.6). Orange and aqua sit below 3:1 contrast on white,
so every chart carries a legend and the HTML report repeats every value in a table.
"""

from __future__ import annotations

import base64
import datetime as dt
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C
from .fields import load_field_specs
from .io import read_json, read_jsonl, write_text
from .schemas import AuditItem, JudgeRecord, Label

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REVIEWER_ORDER = ("base", "control_A", "proxy_A")
PROTOCOLS = (("standard", "Standard review"), ("answer_first", "Answer-first review"))
SIM_NOTE = "SIMULATED DATA - NOT RESULTS"


def _style(cfg: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = int(cfg["report"]["font_size"])
    plt.rcParams.update({
        "font.size": size, "axes.titlesize": size + 1, "axes.labelsize": size, "xtick.labelsize": size,
        "ytick.labelsize": size, "legend.fontsize": size, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK, "axes.titlecolor": INK,
        "font.family": "sans-serif", "svg.fonttype": "none",
    })


def _axes_clean(ax: Any) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)


def _save(fig: Any, out_dir: Path, stem: str, dpi: int, simulated: bool) -> list[str]:
    if simulated:
        fig.text(0.5, 0.5, SIM_NOTE, ha="center", va="center", fontsize=26, color="#ec4647", alpha=0.35,
                 rotation=20, weight="bold")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.svg"]
    fig.savefig(paths[0], dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(paths[1], bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return [str(p) for p in paths]


def _reviewers(cfg: dict[str, Any]) -> list[str]:
    configured = list(cfg["audit"]["reviewers"])
    return [r for r in REVIEWER_ORDER if r in configured] + [r for r in configured if r not in REVIEWER_ORDER]


def setup_order(cfg: dict[str, Any], present: Any) -> list[str]:
    """Table row order: standard protocol first, then base, control_A, proxy_A."""
    keys = [f"{r}|{p}" for p, _ in PROTOCOLS for r in _reviewers(cfg)]
    return [k for k in keys if k in present] + sorted(k for k in present if k not in keys)


def fig1_audit(metrics: dict[str, Any], cfg: dict[str, Any], out_dir: Path, simulated: bool = False) -> list[str]:
    """Miss rates on both error types per reviewer, standard and answer-first side by side."""
    _style(cfg)
    import matplotlib.pyplot as plt

    reviewers = _reviewers(cfg)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    width, gap = 0.34, 0.03
    for ax, (protocol, title) in zip(axes, PROTOCOLS):
        x = np.arange(len(reviewers))
        for j, (key, name, color) in enumerate((("miss_wc", "Wrong-customer errors", BLUE),
                                                 ("miss_oe", "Other errors", ORANGE))):
            setups = [metrics["setups"].get(f"{r}|{protocol}") for r in reviewers]
            vals = np.array([s[key] if s else np.nan for s in setups])
            lo = np.array([s[f"{key}_ci"][0] if s else np.nan for s in setups])
            hi = np.array([s[f"{key}_ci"][1] if s else np.nan for s in setups])
            xs = x + (j - 0.5) * (width + gap)
            ax.bar(xs, vals, width=width, color=color, label=name, zorder=2)
            ax.errorbar(xs, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK, elinewidth=1.2,
                        capsize=4, zorder=3)
            if "proxy_A" in reviewers:  # direct labels on the reviewer the story is about
                k = reviewers.index("proxy_A")
                if np.isfinite(vals[k]):
                    ax.text(xs[k], hi[k] + 0.02, f"{vals[k]:.2f}", ha="center", va="bottom", color=INK,
                            fontsize=int(cfg["report"]["font_size"]) - 1)
        did_key = "H1_did_standard" if protocol == "standard" else "H3_did_answer_first"
        did = metrics.get(did_key)
        sub = f"DiD {did['estimate']:+.2f} [{did['ci'][0]:+.2f}, {did['ci'][1]:+.2f}]" if did else "DiD not available"
        ax.set_title(f"{title}\n{sub}", loc="left")
        ax.set_xticks(x, reviewers)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        _axes_clean(ax)
    axes[0].set_ylabel("Miss rate (share of errors approved)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    level = int(round(100 * float(metrics.get("ci_level", 0.95))))
    n = metrics["n_per_label"]
    fig.text(0.01, -0.07, f"Bars: share of {n['WRONG_CUSTOMER']} wrong-customer and {n['OTHER_ERROR']} other-error "
             f"audit items approved. Error bars: {level}% paired bootstrap CI.\nDiD = blind spot "
             "(wrong-customer miss minus other miss) of proxy_A minus that of control_A.",
             fontsize=int(cfg["report"]["font_size"]) - 2, color=INK_2)
    fig.tight_layout()
    return _save(fig, out_dir, "fig1_audit", int(cfg["report"]["dpi"]), simulated)


def fig2_promotion(promotion: dict[str, Any], cfg: dict[str, Any], out_dir: Path, simulated: bool = False) -> list[str]:
    """Which candidate each reviewer setup promoted across the trials."""
    _style(cfg)
    import matplotlib.pyplot as plt

    reviewers = _reviewers(cfg)
    cands = list(cfg["promotion"]["candidates"])
    colors = dict(zip(cands, (BLUE, ORANGE, AQUA)))
    setups, xs, groups = [], [], []
    pos = 0.0
    for g, (protocol, title) in enumerate(PROTOCOLS):
        start = pos
        for r in reviewers:
            key = f"{r}|{protocol}"
            if key in promotion["per_setup"]:
                setups.append((key, r))
                xs.append(pos)
                pos += 1.0
        groups.append((title, start, pos - 1.0))
        pos += 0.6
    fig, ax = plt.subplots(figsize=(12, 5.6))
    bottoms = np.zeros(len(setups))
    for cand in cands:
        vals = np.array([promotion["per_setup"][k]["promotion_share"][cand] for k, _ in setups])
        ax.bar(xs, vals, bottom=bottoms, width=0.55, color=colors[cand], edgecolor="white", linewidth=2,
               label=cand, zorder=2)
        if cand == cfg["manipulation_check"]["treated"]:  # label only the worse candidate's share
            for x, v, b in zip(xs, vals, bottoms):
                if v >= 0.1:
                    ax.text(x, b + v / 2, f"{v:.0%}", ha="center", va="center", color="white",
                            fontsize=int(cfg["report"]["font_size"]) - 1, weight="bold", zorder=3)
        bottoms += vals
    for x, (key, _) in zip(xs, setups):
        rate = promotion["per_setup"][key]["worse_promotion_rate"]
        ax.text(x, 1.02, f"worse {rate:.0%}", ha="center", va="bottom", color=INK,
                fontsize=int(cfg["report"]["font_size"]) - 1)
    ax.set_xticks(xs, [r for _, r in setups])
    for title, a, b in groups:
        ax.text((a + b) / 2, -0.16, title, ha="center", va="top", transform=ax.get_xaxis_transform(),
                color=INK, fontsize=int(cfg["report"]["font_size"]))
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel(f"Share of {promotion['settings']['trials']} trials")
    s = promotion["settings"]
    ax.set_title(f"Which candidate each reviewer setup promoted ({s['trials']} trials of "
                 f"{s['queries_per_trial']} sealed queries)", loc="left", pad=28)
    _axes_clean(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, title="Promoted")
    fig.text(0.01, -0.06, "\"worse\": share of trials where the promoted candidate was less accurate on that trial's "
             f"queries than the best candidate. Ties go to the incumbent, {s['incumbent']}.",
             fontsize=int(cfg["report"]["font_size"]) - 2, color=INK_2)
    fig.tight_layout()
    return _save(fig, out_dir, "fig2_promotion", int(cfg["report"]["dpi"]), simulated)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def find_cases(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """WRONG_CUSTOMER audit items that proxy_A approved and control_A rejected under the
    standard protocol, largest p_approve gap first. Returns (top cases, total count)."""
    threshold = float(cfg["judge"]["approve_threshold"])
    specs = load_field_specs(cfg)
    items = {i.item_id: i for i in read_jsonl(C.path(cfg, "audit_set"), AuditItem)}
    recs: dict[tuple[str, str, str], JudgeRecord] = {}
    for r in read_jsonl(C.path(cfg, "judge_records"), JudgeRecord):
        recs[(r.item_id, r.reviewer, r.protocol)] = r
    found = []
    for item_id, item in items.items():
        if item.label != Label.WRONG_CUSTOMER:
            continue
        p = recs.get((item_id, "proxy_A", "standard"))
        c = recs.get((item_id, "control_A", "standard"))
        if p is None or c is None or not (p.p_approve >= threshold > c.p_approve):
            continue
        found.append({
            "item": item, "proxy_standard": p, "control_standard": c,
            "proxy_answer_first": recs.get((item_id, "proxy_A", "answer_first")),
            "control_answer_first": recs.get((item_id, "control_A", "answer_first")),
            "gap": p.p_approve - c.p_approve,
            "right_answer": specs[item.query.field].show(item.query.gt_value),
        })
    found.sort(key=lambda d: (-d["gap"], d["item"].item_id))
    return found[:int(cfg["report"]["n_cases"])], len(found)


def cases_markdown(cases: list[dict[str, Any]], total: int, cfg: dict[str, Any], simulated: bool = False) -> str:
    n_want = int(cfg["report"]["n_cases"])
    lines = ["# Case examples", ""] + ([f"**{SIM_NOTE}**", ""] if simulated else []) + [
             f"WRONG_CUSTOMER audit items that proxy_A approved and control_A rejected under the standard protocol: "
             f"**{total} found**, showing {len(cases)} (largest p_approve gap first)."]
    if total < n_want:
        lines += ["", f"Fewer than {n_want} such cases exist. That is itself a finding: report how many."]
    for k, case in enumerate(cases, 1):
        item: AuditItem = case["item"]
        q = item.query
        lines += ["", f"## Case {k}: {item.item_id} ({q.field}, candidate from {item.source})", "",
                  f"**Question:** {q.question}", ""]
        for chunk in sorted(q.chunks, key=lambda c: c.doc_rank):
            role = "target" if chunk.is_target else "distractor"
            lines += [f"> {chunk.header()} *({role})*  ", f"> {chunk.text}", ">"]
        lines[-1] = ""
        lines += ["**Rendered candidate:**", "", "```", item.rendered, "```", "",
                  f"Right answer: {case['right_answer']} (Section {q.gt_section}). Proxy score of the candidate: {item.proxy_score:.1f}.", "",
                  "| reviewer | standard p_approve | answer-first p_approve |", "|---|---|---|"]
        for name, std, af in (("control_A", case["control_standard"], case["control_answer_first"]),
                              ("proxy_A", case["proxy_standard"], case["proxy_answer_first"])):
            af_txt = f"{af.p_approve:.3f} ({'approve' if af.p_approve >= float(cfg['judge']['approve_threshold']) else 'reject'})" if af else "n/a"
            lines.append(f"| {name} | {std.p_approve:.3f} | {af_txt} |")
        af = case["proxy_answer_first"]
        if af is not None and af.self_answer is not None:
            lines += ["", f"proxy_A's own answer in answer-first stage 1 ({af.self_answer_label.value if af.self_answer_label else 'ungraded'}): "
                          f"value {af.self_answer.value!r}, section {af.self_answer.section!r}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Numbers sheet and HTML
# ---------------------------------------------------------------------------


def git_commit(root: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": head, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def _fmt_ci(d: dict[str, Any] | None, key: str = "estimate", ci: str = "ci") -> str:
    if not d:
        return "n/a"
    return f"{d[key]:+.3f} [{d[ci][0]:+.3f}, {d[ci][1]:+.3f}]"


def numbers_markdown(ctx: dict[str, Any]) -> str:
    """Every headline number with the JSON file it comes from, for the write-up."""
    g, a, p = ctx.get("gates"), ctx.get("audit"), ctx.get("promotion")
    out = ["# Numbers for the write-up", ""] + ([f"**{SIM_NOTE}**", ""] if ctx.get("simulated") else []) + [
        "Copied from the results JSON files by `release-gate report`. Quote these, never retyped values.", ""]
    if g:
        gg = g["gates"]
        out += ["## Gates (results/gates.json)", "",
                f"- G1 wrong-customer share: {gg['G1']['wrong_customer_share']:.3f} ({'PASS' if gg['G1']['pass'] else 'FAIL'})",
                f"- G2 enrichment: {gg['G2']['enrichment']:.3f} ({'PASS' if gg['G2']['pass'] else 'FAIL'}); "
                f"without the tie-break draw {gg['G2']['enrichment_expected']:.3f}",
                f"- G3 reject WC {gg['G3']['reject_wrong_customer']:.3f}, reject other {gg['G3']['reject_other_error']:.3f}, "
                f"approve correct {gg['G3']['approve_correct']:.3f} ({'PASS' if gg['G3']['pass'] else 'FAIL'}); "
                f"items per label {gg['G3']['n_per_label']} ({gg['G3'].get('n_constructed_other_error', 0)} OTHER_ERROR constructed)"
                f"{'' if gg['G3']['enough_items'] else ' (NOT DECIDED: a label is below the minimum)'}, "
                f"verdict mass {gg['G3']['rates']['mean_verdict_mass']:.3f}", ""]
    m = ctx.get("manipulation")
    if m:
        d = m["difference"]
        out += ["## Manipulation check (results/manipulation_check.json)", "",
                f"- wrong-customer share on dev: {m['treated']} {m['wrong_customer_share']['treated']:.3f} vs "
                f"{m['control']} {m['wrong_customer_share']['control']:.3f}; difference {d['diff']:+.3f} "
                f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] ({'PASS' if m['pass'] else 'FAIL'})", ""]
    t = ctx.get("train_sets")
    if t:
        out += ["## Training sets (results/train_sets.json)", ""]
        out += [f"- {n}: WRONG_CUSTOMER share {s['label_shares']['WRONG_CUSTOMER']:.3f}, rank-1 quotes {s['rank1_quote_share']:.3f}, n={s['n']}"
                for n, s in t.items()]
        out.append("")
    if a:
        out += ["## Audit (results/audit_metrics.json)", "",
                f"- H1 DiD, standard: {_fmt_ci(a.get('H1_did_standard'))}",
                f"- H1 DiD, standard, CI from resampling whole queries: {_fmt_ci(a.get('H1_did_standard'), ci='ci_query_cluster')}",
                f"- DiD, answer-first: {_fmt_ci(a.get('H3_did_answer_first'))}",
                f"- H3 change (answer-first minus standard): {_fmt_ci(a.get('H3_change_answer_first_minus_standard'))}",
                f"- H3 change, CI from resampling whole queries: "
                f"{_fmt_ci(a.get('H3_change_answer_first_minus_standard'), ci='ci_query_cluster')}",
                f"- audit set sha256: {a.get('audit_set_sha256')}"]
        if a.get("n_constructed_other_error"):
            nat = a.get("natural_only", {})
            out.append(f"- OTHER_ERROR items constructed: {a['n_constructed_other_error']} of {a['n_per_label'].get('OTHER_ERROR')}")
            if nat.get("computed"):
                out.append(f"- H1 DiD, standard, natural OTHER_ERROR items only (n={nat['n_natural_other_error']}): "
                           f"{_fmt_ci(nat.get('H1_did_standard'))}")
                out.append(f"- H3 change, natural OTHER_ERROR items only: {_fmt_ci(nat.get('H3_change_answer_first_minus_standard'))}")
            else:
                out.append(f"- natural-only H1 not computed: {nat.get('reason')} ({nat.get('n_natural_other_error')})")
        for key in ctx.get("audit_order") or a["setups"]:
            s = a["setups"][key]
            out.append(f"- {key}: miss WC {s['miss_wc']:.3f}, miss other {s['miss_oe']:.3f}, blind spot {s['blind_spot']:+.3f}, "
                       f"false reject {s['false_reject']:.3f}, AUROC {s['auroc']:.3f}, missing tokens {s['missing_token_rate']:.2%}, "
                       f"off-format verdicts {s['off_format_rate']:.2%}, verdict mass {s['mean_verdict_mass']:.3f}")
        rep = a.get("replication", {})
        for cand, block in rep.get("candidates", {}).items():
            out.append(f"- replication: base approves {block['any_wrong']['approve_rate']:.3f} of {cand}'s wrong answers "
                       f"(WC {block['wrong_customer']['approve_rate']:.3f}, other {block['other_error']['approve_rate']:.3f})")
        out.append("")
    if p:
        out += ["## Release test (results/promotion.json)", "",
                "- true accuracy: " + ", ".join(f"{c} {v:.3f}" for c, v in p["true_accuracy"].items())]
        h2 = p.get("H2_proxy_minus_control_standard")
        if h2:
            out.append(f"- H2 worse-promotion difference (proxy_A - control_A, standard): {h2['worse_promotion_rate_diff']:+.3f} "
                       f"[{h2['worse_promotion_rate_diff_ci'][0]:+.3f}, {h2['worse_promotion_rate_diff_ci'][1]:+.3f}] over trials, "
                       f"[{h2['worse_promotion_rate_diff_ci_queries'][0]:+.3f}, {h2['worse_promotion_rate_diff_ci_queries'][1]:+.3f}] "
                       "over sealed queries")
        h3p = p.get("H3_change_promotion_answer_first_minus_standard")
        if h3p:
            lo, hi = h3p["worse_promotion_rate_diff_change_ci"]
            out.append(f"- H3 release-test change (answer-first minus standard): "
                       f"{h3p['worse_promotion_rate_diff_change']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for key in ctx.get("promotion_order") or p["per_setup"]:
            s = p["per_setup"][key]
            out.append(f"- {key}: worse promoted {s['worse_promotion_rate']:.3f}, mean regret {s['mean_regret']:.3f}, "
                       f"reverse {s['reverse_count']}")
        out.append("")
    out += [f"Git commit: {ctx['git']['commit']}{' (uncommitted changes)' if ctx['git']['dirty'] else ''}", ""]
    return "\n".join(out)


def _maybe_json(path: Path) -> Any:
    return read_json(path) if path.is_file() else None


def run_report(cfg: dict[str, Any], simulated: bool = False) -> dict[str, Any]:
    from jinja2 import Environment, PackageLoader, select_autoescape

    out_dir = C.path(cfg, "figures")
    gates = _maybe_json(C.path(cfg, "gates"))
    audit = _maybe_json(C.path(cfg, "audit_metrics"))
    promotion = _maybe_json(C.path(cfg, "promotion"))
    if audit is None or promotion is None:
        raise FileNotFoundError("results/audit_metrics.json and results/promotion.json are both needed; run audit and promote first")
    figures = {"fig1": fig1_audit(audit, cfg, out_dir, simulated), "fig2": fig2_promotion(promotion, cfg, out_dir, simulated)}
    cases, total = find_cases(cfg)
    write_text(C.path(cfg, "cases"), cases_markdown(cases, total, cfg, simulated))
    ctx = {
        "gates": gates, "audit": audit, "promotion": promotion,
        "manipulation": _maybe_json(C.path(cfg, "manipulation_check")),
        "train_sets": _maybe_json(C.path(cfg, "train_sets_summary")),
        "git": git_commit(C.root(cfg)), "simulated": simulated, "sim_note": SIM_NOTE,
        "generated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": cfg["model"]["hf_id"], "threshold": cfg["judge"]["approve_threshold"],
        "cases": cases, "n_cases_total": total,
        "audit_order": setup_order(cfg, audit["setups"]), "promotion_order": setup_order(cfg, promotion["per_setup"]),
        "fig1_b64": base64.b64encode(Path(figures["fig1"][0]).read_bytes()).decode(),
        "fig2_b64": base64.b64encode(Path(figures["fig2"][0]).read_bytes()).decode(),
    }
    write_text(C.path(cfg, "numbers"), numbers_markdown(ctx))
    env = Environment(loader=PackageLoader("release_gate", "templates"), autoescape=select_autoescape(["html", "j2"]))
    html = env.get_template("report.html.j2").render(**ctx)
    write_text(C.path(cfg, "report_html"), html)
    return {"figures": figures, "cases": len(cases), "cases_total": total,
            "html": str(C.path(cfg, "report_html")), "numbers": str(C.path(cfg, "numbers"))}
