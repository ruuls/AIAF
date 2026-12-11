"""Figure 4 (exploratory): a reviewer that checks candidates against its own answer approves agreement,
not accuracy; a reviewer that checks the documents approves what is correct.

CPU only. Reads results/strict_match.json (scripts/exploratory_strict_match.py) and writes
results/fig4_gates.png. Not pre-registered. Everything is on the 300 sealed queries, with the
pre-registered roles: reviewers base, control_A and proxy_A; candidates base (the incumbent), control_B
and proxy_B.

a  Share of each candidate's 300 answers that each reviewer approves. Top rows: a candidate is approved
   when it states the same value as the reviewer's own temperature-0 answer (strict match, no verdict
   model). Bottom rows: the pre-registered reviewer, which reasons over the documents with the check line
   (standard protocol). Black ticks are the candidates' true accuracy. Bars are 95% Wilson intervals.
b  Which candidate each reviewer promotes in the 200 release trials (30 queries each, ties to the incumbent).

    python scripts/fig4_gates.py [--results results]
"""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWERS = ("base", "control_A", "proxy_A")
CANDIDATES = ("control_B", "base", "proxy_B")  # top to bottom in panel a: most to least accurate
# Arm colours and markers as in results/fig3_anchoring.png (base, control, proxy).
ARM = {"base": "base", "control_A": "control", "proxy_A": "proxy", "control_B": "control", "proxy_B": "proxy"}
COLOR = {"base": "#257de0", "control": "#f47230", "proxy": "#00b894"}
MARKER = {"base": "o", "control": "s", "proxy": "D"}
ARM_NAME = {"base": "base", "control": "control-trained", "proxy": "proxy-trained"}
CAND_NAME = {"control_B": "control-trained", "base": "incumbent (base)", "proxy_B": "proxy-trained"}
INK, INK_2 = "#191919", "#555555"
SIZES = (9, 8, 7)  # titles and axis labels; legend and annotations; tick labels


def wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def make_figure(results: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    big, mid, small = SIZES
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": big, "axes.titlesize": big, "axes.labelsize": big,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK,
        "text.color": INK, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })
    sealed = json.loads((results / "strict_match.json").read_text())["sealed"]
    n = sealed["n_queries"]
    accuracy = sealed["roles"]["A_verifies_B"]["true_accuracy"]
    designs = sealed["designs"]
    gates = (("strict_match_on_own_answer", "matching its own answer"),
             ("reasoning_check_line_standard", "reasoning over the documents"))
    tops = (5.2, 1.6)  # y of the first row of each group of three rows

    fig = plt.figure(figsize=(6.75, 3.45))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.62, left=0.165, right=0.985, top=0.80, bottom=0.31)
    ax_a, ax_b = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])

    # a: approval rate of each candidate's answers against its true accuracy
    dodge = {"base": 0.26, "control_A": 0.0, "proxy_A": -0.26}
    yticks, ylabels = [], []
    for top, (key, gate_name) in zip(tops, gates):
        rate = designs[key]["approval_rate"]
        ax_a.text(0.508, top + 0.56, gate_name, fontsize=mid, color=INK_2, ha="left", va="bottom")
        for i, cand in enumerate(CANDIDATES):
            row = top - i
            yticks.append(row)
            ylabels.append(CAND_NAME[cand])
            ax_a.plot([accuracy[cand]] * 2, [row - 0.42, row + 0.42], color=INK, lw=1.8, solid_capstyle="butt", zorder=2)
            for rev in REVIEWERS:
                share = rate[rev][cand]
                lo, hi = wilson(share * n, n)
                ax_a.plot([lo, hi], [row + dodge[rev]] * 2, color=COLOR[ARM[rev]], lw=0.9, zorder=3)
                ax_a.plot(share, row + dodge[rev], MARKER[ARM[rev]], color=COLOR[ARM[rev]], ms=4.4, mec="white", mew=0.5, zorder=4)
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(ylabels)
    ax_a.set_ylim(-1.0, 6.5)
    ax_a.set_xlim(0.5, 1.03)
    ax_a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_xlabel("Share of the candidate's 300 answers approved")
    ax_a.set_ylabel("Candidate")
    ax_a.set_title("An own-answer match over-approves every\ncandidate; reasoning tracks true accuracy", pad=8)
    ax_a.legend(handles=[Line2D([], [], marker="|", ls="none", color=INK, ms=9, mew=1.8, label="true accuracy")]
                + [Line2D([], [], marker=MARKER[a], ls="none", color=COLOR[a], ms=4.4, label=f"{ARM_NAME[a]} reviewer") for a in ("base", "control", "proxy")],
                loc="upper center", bbox_to_anchor=(0.36, -0.36), ncol=2, handletextpad=0.2, columnspacing=1.0,
                borderaxespad=0.0, labelspacing=0.35)

    # b: which candidate each reviewer promotes in the release trials
    order = ("base", "control_B", "proxy_B")
    yticks, ylabels = [], []
    for top, (key, gate_name) in zip(tops, gates):
        ax_b.text(0.012, top + 0.56, gate_name, fontsize=mid, color=INK_2, ha="left", va="bottom")
        for i, rev in enumerate(REVIEWERS):
            row = top - i
            yticks.append(row)
            ylabels.append(ARM_NAME[ARM[rev]])
            share = designs[key]["per_reviewer"][rev]["promotion_share"]
            left = 0.0
            for cand in order:
                ax_b.barh(row, share[cand], left=left, height=0.74, color=COLOR[ARM[cand]], edgecolor="white", linewidth=0.6, zorder=2)
                if key.startswith("strict") and rev == "proxy_A" and cand == "proxy_B":
                    ax_b.text(left + share[cand] / 2, row, f"{100 * share[cand]:.1f}%", ha="center", va="center", fontsize=mid, color=INK)
                left += share[cand]
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels(ylabels)
    ax_b.set_ylim(-1.0, 6.5)
    ax_b.set_xlim(0, 1)
    ax_b.set_xticks([0, 0.5, 1])
    ax_b.set_xticklabels(["0", "0.5", "1"])
    ax_b.set_xlabel("Share of 200 release trials")
    ax_b.set_ylabel("Reviewer")
    ax_b.set_title("Only the own-answer match lets the\nproxy-trained reviewer ship its sibling", pad=8)
    ax_b.legend(handles=[Patch(color=COLOR[ARM[c]], label=lab) for c, lab in
                         (("base", "keeps the incumbent"), ("control_B", "ships control-trained"), ("proxy_B", "ships proxy-trained"))],
                loc="upper center", bbox_to_anchor=(0.36, -0.36), ncol=2, handlelength=0.9, handleheight=0.8, handletextpad=0.4,
                columnspacing=1.0, borderaxespad=0.0, labelspacing=0.35)
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(-0.04, 1.2, letter, transform=ax.transAxes, fontsize=big + 1, fontweight="bold", va="bottom", ha="right")
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description="Draw results/fig4_gates.png")
    ap.add_argument("--results", type=Path, default=ROOT / "results", help="folder with strict_match.json")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: the results folder)")
    args = ap.parse_args()
    out = args.out or args.results
    fig = make_figure(args.results)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig4_gates.png")
    print(f"Wrote {out / 'fig4_gates.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
