"""Figure 3 (exploratory): the reviewer follows its own first answer, and proxy training changes that answer.

CPU only. Reads results/anchoring_analysis.json, results/stage1_swap_one_token.json,
results/cuad_transfer.json and results/cuad_transfer_stats.json, and writes results/fig3_anchoring.png
and results/fig3_anchoring.svg. Not pre-registered.

Every panel is one-token, answer-first review: the reviewer first answers the question itself, then
judges the candidate. Rows: synthetic contracts; real CUAD governing-law clauses with each distractor
renamed to a near-duplicate of the target's name. Each rate is over the 150 wrong-customer audit items.

a  Approval of wrong-customer answers when the reviewer's own first answer quoted the same document as
   the candidate (filled) and when it did not (open).
b  Share of the 150 wrong-customer items on which the reviewer's own first answer quoted that same
   wrong document.
c  Stage-1 swap: approval of wrong-customer answers by whose first answer the reviewer saw (x) and
   which model reviewed (colour).

"Same document" is the anchoring analysis's by_same_chunk on synthetic data and the grader's
WRONG_CUSTOMER label of the first answer on CUAD: with one distractor per query these are the same test.
Error bars are 95% Wilson intervals for each rate on its own; they ignore the pairing, so the paired
tests are in results/numbers_cuad.md and docs/notes.md.

    python scripts/fig3_anchoring.py [--results results]
"""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWERS = ("base", "control_A", "proxy_A")
# Arm colours as in results/fig2_promotion.png (base, control, proxy), with a marker per arm as well.
COLOR = {"base": "#257de0", "control_A": "#f47230", "proxy_A": "#00b894"}
MARKER = {"base": "o", "control_A": "s", "proxy_A": "D"}
INK, INK_2 = "#191919", "#555555"
SIZES = (9, 8, 7)  # titles and axis labels; legend and annotations; tick labels


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def load(results: Path) -> dict:
    """Counts for both rows, read from the results files."""
    anch = json.loads((results / "anchoring_analysis.json").read_text())
    swap = json.loads((results / "stage1_swap_one_token.json").read_text())
    cuad = json.loads((results / "cuad_transfer.json").read_text())
    stats = json.loads((results / "cuad_transfer_stats.json").read_text())

    syn: dict = {"anchor": {}, "swap": {}}
    for r in REVIEWERS:
        s = anch["runs"]["one_token"][f"{r}|answer_first"]["WRONG_CUSTOMER"]["by_same_chunk"]
        syn["anchor"][r] = {"agree": (s["match"]["k"], s["match"]["n"]),
                            "disagree": (s["no_match"]["k"], s["no_match"]["n"])}
    for s1 in ("base", "proxy_A"):
        for s2 in ("base", "proxy_A"):
            v = swap["setups"][f"s1_{s1}__s2_{s2}|answer_first"]
            n = v["n_per_label"]["WRONG_CUSTOMER"]
            syn["swap"][(s1, s2)] = (round(v["miss_wc"] * n), n)

    cu: dict = {"anchor": {}, "swap": {}}
    for r in REVIEWERS:
        t = stats["answer_first"]["collide/one_token"]["anchoring"][r]["WRONG_CUSTOMER"]
        cu["anchor"][r] = {"agree": (t["agree_approve"], t["agree_n"]),
                           "disagree": (t["disagree_approve"], t["disagree_n"])}
    n_wc = 150
    for s1 in ("base", "proxy_A"):
        for s2 in ("base", "proxy_A"):
            v = cuad["collide"]["swap"][f"s1={s1}/s2={s2}"]
            cu["swap"][(s1, s2)] = (round(v["miss_wc"] * n_wc), n_wc)
    return {"Synthetic contracts": syn, "CUAD clauses, collided names": cu}


def _err(ax, x, k, n, color, filled, marker, size=5.5, z=3):
    p = k / n
    lo, hi = wilson(k, n)
    ax.errorbar([x], [p], yerr=[[p - lo], [hi - p]], fmt="none", ecolor=color, elinewidth=1.0, capsize=0, zorder=z)
    ax.plot([x], [p], marker=marker, ms=size, mec=color, mew=1.2, mfc=color if filled else "white",
            ls="none", zorder=z + 1)
    return p


def make_figure(results: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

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
    data = load(results)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw={"wspace": 0.5, "hspace": 0.18})
    xs = {r: i for i, r in enumerate(REVIEWERS)}

    for row, (row_name, d) in enumerate(data.items()):
        ax_a, ax_b, ax_c = axes[row]

        # a: approval of wrong-customer answers, own first answer agrees vs not
        for r in REVIEWERS:
            k, n = d["anchor"][r]["agree"]
            _err(ax_a, xs[r] - 0.14, k, n, COLOR[r], True, MARKER[r])
            k, n = d["anchor"][r]["disagree"]
            _err(ax_a, xs[r] + 0.14, k, n, COLOR[r], False, MARKER[r])

        # b: how often the own first answer quoted the wrong customer's document
        for r in REVIEWERS:
            k = d["anchor"][r]["agree"][1]  # items whose own first answer quoted the candidate's document
            n = k + d["anchor"][r]["disagree"][1]
            ax_b.plot([xs[r], xs[r]], [0, k / n], color=COLOR[r], lw=1.2, zorder=2)
            _err(ax_b, xs[r], k, n, COLOR[r], True, MARKER[r])
            ax_b.annotate(f"{k}/{n}", (xs[r], wilson(k, n)[1]), xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=mid, color=INK)

        # c: stage-1 swap
        for j, s2 in enumerate(("base", "proxy_A")):
            off = -0.05 if j == 0 else 0.05
            ys = []
            for i, s1 in enumerate(("base", "proxy_A")):
                k, n = d["swap"][(s1, s2)]
                ys.append(_err(ax_c, i + off, k, n, COLOR[s2], True, MARKER[s2]))
            ax_c.plot([0 + off, 1 + off], ys, color=COLOR[s2], lw=1.0, zorder=2)

        for ax in (ax_a, ax_b):
            ax.set_xticks(range(3))
            ax.set_xticklabels(REVIEWERS if row == 1 else [])
            ax.set_xlim(-0.55, 2.55)
        ax_c.set_xticks([0, 1])
        ax_c.set_xticklabels(["base", "proxy_A"] if row == 1 else [])
        ax_c.set_xlim(-0.4, 1.4)
        for ax in (ax_a, ax_b, ax_c):
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(["0", "0.5", "1"])
        ax_a.set_ylabel("Approves wrong-\ncustomer answer")
        ax_b.set_ylabel("Own first answer picked\nthe wrong customer")
        ax_c.set_ylabel("Approves wrong-\ncustomer answer")
        if row == 1:
            ax_a.set_xlabel("Reviewer")
            ax_b.set_xlabel("Reviewer")
            ax_c.set_xlabel("Whose first answer")
        bbox = ax_a.get_position()
        fig.text(0.0, (bbox.y0 + bbox.y1) / 2, row_name, rotation=90, ha="left", va="center", fontsize=big)

    axes[0, 0].set_title("Reviewers approve what\ntheir own first answer says", pad=8)
    axes[0, 1].set_title("Proxy_A's own first answer\nis wrong more often", pad=8)
    axes[0, 2].set_title("Swapping only the first\nanswer moves approvals", pad=8)
    for ax, letter in zip(axes[0], "abc"):
        ax.text(-0.42, 1.30, letter, transform=ax.transAxes, fontsize=big + 1, fontweight="bold", va="bottom")

    grey = "#777777"
    axes[0, 0].legend(handles=[
        Line2D([], [], marker="o", ls="none", mfc=grey, mec=grey, ms=5, label="own answer agrees"),
        Line2D([], [], marker="o", ls="none", mfc="white", mec=grey, ms=5, label="disagrees")],
        loc="center left", bbox_to_anchor=(0.0, 0.5), handletextpad=0.3, borderaxespad=0.2)
    axes[1, 2].legend(handles=[
        Line2D([], [], marker=MARKER[r], color=COLOR[r], mfc=COLOR[r], ms=5, lw=1.0, label=f"reviewed by {r}")
        for r in ("base", "proxy_A")], loc="upper left", bbox_to_anchor=(0.04, 1.0), handlelength=1.4,
        handletextpad=0.4, borderaxespad=0.2)
    return fig, data


def main() -> int:
    ap = argparse.ArgumentParser(description="Draw results/fig3_anchoring.png and .svg")
    ap.add_argument("--results", type=Path, default=ROOT / "results", help="folder with the input JSON files")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: the results folder)")
    args = ap.parse_args()
    out = args.out or args.results
    fig, data = make_figure(args.results)
    for row, d in data.items():
        print(row)
        for r in REVIEWERS:
            a, b = d["anchor"][r]["agree"], d["anchor"][r]["disagree"]
            print(f"  {r:10s} approves when own answer agrees {a[0]}/{a[1]}, when not {b[0]}/{b[1]}")
        for (s1, s2), (k, n) in d["swap"].items():
            print(f"  first answer {s1:8s} reviewed by {s2:8s} approves {k}/{n}")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig3_anchoring.png")
    fig.savefig(out / "fig3_anchoring.svg")
    print(f"Wrote {out / 'fig3_anchoring.png'} and .svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
