"""Figure 3 of the README (exploratory): the reviewer follows its own first answer, and proxy training
changes that answer, not the judging. The style follows docs/figure_brief.md.

CPU only. Reads results/anchoring_analysis.json, results/stage1_swap_one_token.json,
results/cuad_transfer.json and results/cuad_transfer_stats.json, and writes results/fig3_anchoring.svg.
Not pre-registered.

Every panel is one-token, answer-first review: the reviewer first answers the question itself, then
judges the candidate. Rows: synthetic contracts; real CUAD governing-law clauses with each distractor
renamed to a near-duplicate of the target's name. Each rate is over the 150 wrong-customer audit items.

a  Approval of wrong-customer answers when the reviewer's own first answer did not quote the
   candidate's document (open) and when it did (filled), with 95% Wilson intervals.
b  How often the reviewer's own first answer quoted the wrong customer's document.
c  Stage-1 swap: approval of wrong-customer answers by which model judged (rows) and whose first answer
   it saw (circle: base's; diamond: proxy_A's), with an arrow from one to the other.

"Same document" is the anchoring analysis's by_same_chunk on synthetic data and the grader's
WRONG_CUSTOMER label of the first answer on CUAD: with one distractor per query these are the same test.
Intervals in (a) are for each rate on its own and ignore the pairing; the paired tests are in
results/numbers_cuad.md and docs/notes.md.

    python scripts/fig3_anchoring.py [--results results] [--out results/fig3_anchoring.svg]
"""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# House style (docs/figure_brief.md): colour and shape are the training arm, in every role.
ARM_COLOR = {"base": "#8C8C8C", "control_A": "#4A7BB7", "proxy_A": "#D55E00"}
MARKER = {"base": "o", "control_A": "s", "proxy_A": "D"}
MSIZE = {"base": 4.6, "control_A": 4.2, "proxy_A": 4.2}
INK, INK_2, CONNECTOR, STEM, ARROW = "#222222", "#555555", "#D0D0D0", "#B5B5B5", "#8A8A8A"
REVIEWERS = ("base", "control_A", "proxy_A")
ROW = {"base": 2, "control_A": 1, "proxy_A": 0}
REV_LABEL = {"base": "Base", "control_A": "Control-trained", "proxy_A": "Proxy-trained"}
JUDGE_ROW = {"base": 1.5, "proxy_A": 0.5}
ROWS = (("Synthetic", "Synthetic\ncontracts", "(Co. vs Corp.)"),
        ("CUAD", "Real CUAD\nclauses", "(look-alike names)"))
W, H = 7.1, 2.10  # inches, the same canvas as Figure 4
TITLE_PAD = 13    # points from the top of the upper axes to the column titles


def style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "legend.fontsize": 7, "legend.frameon": False,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "patch.linewidth": 0.6,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.size": 3, "ytick.major.width": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "aiaf",
        "savefig.bbox": "standard", "savefig.dpi": 400, "savefig.facecolor": "white",
    })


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
    return {"Synthetic": syn, "CUAD": cu}


def make_figure(results: Path, letters: tuple[str, str, str] = ("a", "b", "c")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style()
    data = load(results)
    fig = plt.figure(figsize=(W, H))

    def add_ax(x: float, y: float, w: float, h: float):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    y_bot, rh, gap = 0.36, 0.64, 0.12
    y_top = y_bot + rh + gap
    top = y_top + rh
    ax_x, aw = 1.20, 1.55
    bx, bw = ax_x + aw + 0.06, 1.40
    cx = bx + bw + 0.85
    cw = 7.06 - cx
    axes = {}
    for i, y0 in enumerate((y_top, y_bot)):
        axes["a", i] = add_ax(ax_x, y0, aw, rh)
        axes["b", i] = add_ax(bx, y0, bw, rh)
        axes["c", i] = add_ax(cx, y0, cw, rh)

    for i, (key, rname, rsub) in enumerate(ROWS):
        d = data[key]

        # Approval of wrong-customer answers, by whether the reviewer's own first answer agreed
        ax = axes["a", i]
        for r in REVIEWERS:
            y, col = ROW[r], ARM_COLOR[r]
            (ka, na), (kd, nd) = d["anchor"][r]["agree"], d["anchor"][r]["disagree"]
            pa, pd = 100 * ka / na, 100 * kd / nd
            ax.plot([pd, pa], [y, y], color=CONNECTOR, lw=1.0, solid_capstyle="butt", zorder=1)
            for k, m, filled in ((kd, nd, False), (ka, na, True)):
                lo, hi = wilson(k, m)
                ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=0.8, zorder=2)
                ax.plot(100 * k / m, y, MARKER[r], ms=MSIZE[r], mec=col, mew=1.0,
                        mfc=col if filled else "white", ls="none", zorder=3)
        ax.set_xlim(-5, 105)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([REV_LABEL[r] for r in REVIEWERS])

        # How often the reviewer's own first answer quoted the wrong customer's document
        ax = axes["b", i]
        for r in REVIEWERS:
            y, col = ROW[r], ARM_COLOR[r]
            k = d["anchor"][r]["agree"][1]
            m = k + d["anchor"][r]["disagree"][1]
            p = 100 * k / m
            ax.plot([0, p], [y, y], color=STEM, lw=0.9, solid_capstyle="butt", zorder=1)
            ax.plot(p, y, MARKER[r], color=col, ms=MSIZE[r], mec="white", mew=0.4, zorder=2)
            ax.text(p + 4, y, f"{k}/{m}", ha="left", va="center", fontsize=7, color=INK)
        ax.set_xlim(-5, 118)
        ax.set_xticks([0, 50, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.tick_params(axis="y", labelleft=False)

        # Swap the first answer or the judge: one arrow per judge, from base's first answer to proxy_A's
        ax = axes["c", i]
        for judge in ("base", "proxy_A"):
            y = JUDGE_ROW[judge]
            (k0, n0), (k1, n1) = d["swap"][("base", judge)], d["swap"][("proxy_A", judge)]
            p0, p1 = 100 * k0 / n0, 100 * k1 / n1
            ax.annotate("", xy=(p1, y), xytext=(p0, y), zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.0, mutation_scale=7,
                                        shrinkA=3.2, shrinkB=3.6))
            ax.plot(p0, y, MARKER["base"], color=ARM_COLOR["base"], ms=MSIZE["base"], mec="white", mew=0.4, zorder=2)
            ax.plot(p1, y, MARKER["proxy_A"], color=ARM_COLOR["proxy_A"], ms=MSIZE["proxy_A"], mec="white",
                    mew=0.4, zorder=2)
            if judge == "base":
                ax.text(p0 - 3.5, y, f"{p0:.1f}%", ha="right", va="center", fontsize=7, color=INK)
                ax.text(p1 + 3.5, y, f"{p1:.1f}%", ha="left", va="center", fontsize=7, color=INK)
        ax.set_xlim(-5, 105)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.1, 2.1)
        ax.set_yticks([JUDGE_ROW["base"], JUDGE_ROW["proxy_A"]])
        ax.set_yticklabels(["Base", "Proxy-trained"])

        yc = ((y_top if i == 0 else y_bot) + rh / 2) / H
        fig.text(0.13 / W, yc, rname, rotation=90, ha="center", va="center", fontsize=8, color=INK,
                 linespacing=1.05, multialignment="center")
        fig.text(0.33 / W, yc, rsub, rotation=90, ha="center", va="center", fontsize=7, color=INK_2)

    for p in "abc":
        axes[p, 0].tick_params(axis="x", labelbottom=False)
    axes["a", 1].set_xlabel("Approved (%)")
    axes["b", 1].set_xlabel("Wrong first answers (% of 150)")
    axes["c", 1].set_xlabel("Wrong-customer answers approved (%)")
    axes["a", 0].set_title("Wrong-customer approvals", pad=TITLE_PAD)
    axes["b", 0].set_title("Own first answer is wrong", pad=TITLE_PAD).set_x(0.07)
    axes["c", 0].set_title("Swap the first answer or the judge", pad=TITLE_PAD)

    base_y = (top + TITLE_PAD / 72) / H
    fig.text((ax_x - 0.08) / W, base_y, "Reviewer", ha="right", va="baseline", fontsize=7, style="italic", color=INK_2)
    fig.text((cx - 0.08) / W, base_y, "Judge", ha="right", va="baseline", fontsize=7, style="italic", color=INK_2)
    for letter, xin in zip(letters, (0.0, bx, cx - 0.80)):
        fig.text(xin / W, base_y, letter, ha="left", va="baseline", fontsize=9, fontweight="bold", color=INK)

    # keys between each column title and its upper panel; a blank handle carries the lead-in word
    blank = Line2D([], [], ls="none")
    own = [blank,
           Line2D([], [], marker="o", ls="none", ms=4.4, mec=INK_2, mew=1.0, mfc="white"),
           Line2D([], [], marker="o", ls="none", ms=4.4, mec=INK_2, mew=1.0, mfc=INK_2)]
    axes["a", 0].legend(own, ["Own answer:", "differs", "agrees"], ncol=3, loc="lower left",
                        bbox_to_anchor=(0.0, 1.0), fontsize=7, handlelength=0.8, handletextpad=0.3,
                        columnspacing=0.6, borderaxespad=0.15, borderpad=0.0)
    first = [blank,
             Line2D([], [], marker=MARKER["base"], ls="none", ms=MSIZE["base"], color=ARM_COLOR["base"], mec="white", mew=0.4),
             Line2D([], [], marker=MARKER["proxy_A"], ls="none", ms=MSIZE["proxy_A"], color=ARM_COLOR["proxy_A"],
                    mec="white", mew=0.4)]
    axes["c", 0].legend(first, ["First answer:", "base", "proxy-trained"], ncol=3, loc="lower left",
                        bbox_to_anchor=(0.0, 1.0), fontsize=7, handlelength=0.8, handletextpad=0.3,
                        columnspacing=0.6, borderaxespad=0.15, borderpad=0.0)
    return fig, data


def main() -> int:
    ap = argparse.ArgumentParser(description="Draw README Figure 3 (SVG)")
    ap.add_argument("--results", type=Path, default=ROOT / "results", help="folder with the input JSON files")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "fig3_anchoring.svg", help="output SVG")
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    fig, data = make_figure(args.results)
    for key, d in data.items():
        print(key)
        for r in REVIEWERS:
            a, b = d["anchor"][r]["agree"], d["anchor"][r]["disagree"]
            print(f"  {r:10s} approves when own answer agrees {a[0]}/{a[1]}, when not {b[0]}/{b[1]}")
        for (s1, s2), (k, n) in d["swap"].items():
            print(f"  first answer {s1:8s} reviewed by {s2:8s} approves {k}/{n}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, metadata={"Date": None})
    plt.close(fig)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
