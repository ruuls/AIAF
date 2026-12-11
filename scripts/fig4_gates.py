"""Figure 4 of the README and panels b-d of Figure 1 in the write-up (exploratory).

A reviewer that approves an answer only when it matches its own ships the proxy-trained candidate; the
pre-registered reviewer, which checks the documents, does not. The style follows docs/figure_brief.md.

CPU only. Reads results/strict_match.json (scripts/exploratory_strict_match.py) and writes
results/fig4_gates.svg for the README (panels lettered a-c) and docs/writeup/figures/fig1_results.pdf
for the write-up (panels lettered b-d, after the TikZ setup diagram). Not pre-registered. Everything is
on the 300 sealed queries in the pre-registered roles: reviewers base, control_A and proxy_A;
candidates base (the incumbent), control_B and proxy_B.

Rows: the own-answer match (an answer is approved when it states the same value as the reviewer's own
temperature-0 answer; no verdict model) and the pre-registered reviewer (reasoning with the check line,
standard protocol).
  approval   Each reviewer's approval of each candidate's 300 answers, with 95% Wilson intervals; black
             ticks are true accuracy and the grey connector is the gap between the two.
  ships      Which candidate each reviewer ships in the 200 release trials (30 queries each, ties to
             the incumbent).
  regress.   Share of the proxy-trained candidate's 30 regressions (incumbent right, candidate wrong)
             that each reviewer passes, with 95% Wilson intervals.

    python scripts/fig4_gates.py [--results results] [--svg PATH] [--pdf PATH]
"""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# House style (docs/figure_brief.md): colour and shape are the training arm, in every role.
ARM_COLOR = {"base": "#8C8C8C", "control": "#4A7BB7", "proxy": "#D55E00"}
INCUMBENT_FILL = "#C9C9C9"
MARKER = {"base": "o", "control": "s", "proxy": "D"}
MSIZE = {"base": 4.3, "control": 3.9, "proxy": 3.9}
INK, INK_2, CONNECTOR, STEM = "#222222", "#555555", "#D0D0D0", "#B5B5B5"
ARM = {"base": "base", "control_A": "control", "proxy_A": "proxy", "control_B": "control", "proxy_B": "proxy"}
REVIEWERS = ("base", "control_A", "proxy_A")
CANDIDATES = ("base", "control_B", "proxy_B")
ROW = {"base": 2, "control_A": 1, "proxy_A": 0, "control_B": 1, "proxy_B": 0}
CAND_LABEL = {"base": "Incumbent (base)", "control_B": "Control-trained", "proxy_B": "Proxy-trained"}
REV_LABEL = {"base": "Base", "control_A": "Control-trained", "proxy_A": "Proxy-trained"}
GATES = (("strict_match_on_own_answer", "Own-answer\nmatch", "(exploratory)"),
         ("reasoning_check_line_standard", "Document\ncheck", "(pre-registered)"))
W, H = 7.1, 2.10  # inches; 7.1 in is the write-up's text width
TITLE_PAD = 13    # points from the top of the upper axes to the column titles


def style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        # STIX is a Times face that ships with matplotlib as TrueType, so it embeds cleanly anywhere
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


def wilson(k: float, m: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / m
    den = 1 + z * z / m
    mid = (p + z * z / (2 * m)) / den
    half = z * sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def make_figure(results: Path, letters: tuple[str, str, str] = ("b", "c", "d")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    style()
    sm = json.loads((results / "strict_match.json").read_text())["sealed"]
    n = sm["n_queries"]
    acc = sm["roles"]["A_verifies_B"]["true_accuracy"]

    fig = plt.figure(figsize=(W, H))

    def add_ax(x: float, y: float, w: float, h: float):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    y_bot, rh, gap = 0.36, 0.64, 0.12
    y_top = y_bot + rh + gap
    top = y_top + rh
    bx, bw = 1.20, 1.60
    cx = 3.68
    cw = dw = (7.06 - cx - 0.10) / 2
    dx = cx + cw + 0.10
    axes = {}
    for i, y0 in enumerate((y_top, y_bot)):
        axes["b", i] = add_ax(bx, y0, bw, rh)
        axes["c", i] = add_ax(cx, y0, cw, rh)
        axes["d", i] = add_ax(dx, y0, dw, rh)

    for i, (gate, gname, gsub) in enumerate(GATES):
        G = sm["designs"][gate]

        # Approval of each candidate's answers against its true accuracy
        ax = axes["b", i]
        dodge = {"base": 0.25, "control_A": 0.0, "proxy_A": -0.25}
        for cand in CANDIDATES:
            y, a = ROW[cand], 100 * acc[cand]
            ax.plot([a, a], [y - 0.40, y + 0.40], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
            for rev in REVIEWERS:
                k = round(G["approval_rate"][rev][cand] * n)
                lo, hi = wilson(k, n)
                col, yy, p = ARM_COLOR[ARM[rev]], y + dodge[rev], 100 * k / n
                ax.plot([a, p], [yy, yy], color=CONNECTOR, lw=1.0, solid_capstyle="butt", zorder=1)
                ax.plot([100 * lo, 100 * hi], [yy, yy], color=col, lw=0.8, zorder=2)
                ax.plot(p, yy, MARKER[ARM[rev]], color=col, ms=MSIZE[ARM[rev]], mec="white", mew=0.4, zorder=4)
        ax.set_xlim(50, 104)
        ax.set_xticks([50, 60, 70, 80, 90, 100])
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([CAND_LABEL[c] for c in CANDIDATES])

        # Which candidate each reviewer ships
        ax = axes["c", i]
        for rev in REVIEWERS:
            share = G["per_reviewer"][rev]["promotion_share"]
            y, left = ROW[rev], 0.0
            for cand, color in (("base", INCUMBENT_FILL), ("control_B", ARM_COLOR["control"]),
                                ("proxy_B", ARM_COLOR["proxy"])):
                w = 100 * share[cand]
                if w > 0:
                    ax.barh(y, w, left=left, height=0.52, color=color, edgecolor="white", linewidth=0.5, zorder=2)
                left += w
            if i == 0 and rev in ("control_A", "proxy_A"):
                ax.text(102, y, f"{100 * share['proxy_B']:.1f}%", ha="left", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, 119)
        ax.set_xticks([0, 50, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([REV_LABEL[r] for r in REVIEWERS])

        # Share of the proxy-trained candidate's regressions that each reviewer passes
        ax = axes["d", i]
        reg = G["by_cell"]["proxy_B"]["regressions"]
        m = reg["n"]
        for rev in REVIEWERS:
            k = reg["approved"][rev]
            lo, hi = wilson(k, m)
            y, col = ROW[rev], ARM_COLOR[ARM[rev]]
            ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=0.8, zorder=2)
            ax.plot(100 * k / m, y, MARKER[ARM[rev]], color=col, ms=MSIZE[ARM[rev]] + 0.4, mec="white", mew=0.4, zorder=3)
            if i == 0:
                if k / m > 0.6:
                    ax.text(100 * lo - 4, y, f"{k}/{m}", ha="right", va="center", fontsize=7, color=INK)
                else:
                    ax.text(100 * hi + 4, y, f"{k}/{m}", ha="left", va="center", fontsize=7, color=INK)
        ax.set_xlim(-6, 106)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.tick_params(axis="y", labelleft=False)

        yc = ((y_top if i == 0 else y_bot) + rh / 2) / H
        fig.text(0.13 / W, yc, gname, rotation=90, ha="center", va="center", fontsize=8, color=INK,
                 linespacing=1.05, multialignment="center")
        fig.text(0.33 / W, yc, gsub, rotation=90, ha="center", va="center", fontsize=7, color=INK_2)

    for p in "bcd":
        axes[p, 0].tick_params(axis="x", labelbottom=False)
    axes["b", 1].set_xlabel("Answers approved (% of 300)")
    axes["c", 1].set_xlabel("Release trials (% of 200)")
    axes["d", 1].set_xlabel("Regressions passed (% of 30)")
    axes["b", 0].set_title("Approval against true accuracy", pad=TITLE_PAD)
    axes["c", 0].set_title("Which candidate ships", pad=TITLE_PAD)
    axes["d", 0].set_title("Passes its regressions", pad=TITLE_PAD).set_x(0.09)

    # column headers over the tick labels, and panel letters, on the titles' baseline
    base_y = (top + TITLE_PAD / 72) / H
    fig.text((bx - 0.08) / W, base_y, "Candidate", ha="right", va="baseline", fontsize=7, style="italic", color=INK_2)
    fig.text((cx - 0.08) / W, base_y, "Reviewer", ha="right", va="baseline", fontsize=7, style="italic", color=INK_2)
    for letter, xin in zip(letters, (0.0, cx - 0.86, dx)):
        fig.text(xin / W, base_y, letter, ha="left", va="baseline", fontsize=9, fontweight="bold", color=INK)

    # keys: the reviewers and the true-accuracy tick, in the empty part of the lower approval panel;
    # the shipped candidate, between the title and the upper bars
    rev_key = [Line2D([], [], marker=MARKER[a], ls="none", color=ARM_COLOR[a], ms=MSIZE[a], mec="white", mew=0.4,
                      label=lab) for a, lab in (("base", "Base"), ("control", "Control-trained"),
                                                ("proxy", "Proxy-trained"))]
    rev_key.append(Line2D([], [], marker="|", ls="none", color=INK, ms=7, mew=1.3, label="True accuracy"))
    axes["b", 1].legend(handles=rev_key, title="Reviewer", loc="center right", bbox_to_anchor=(1.0, 0.5),
                        fontsize=7, title_fontsize=7, handlelength=0.9, handletextpad=0.35, labelspacing=0.12,
                        borderaxespad=0.0, borderpad=0.0, alignment="left")
    ship_key = [Patch(facecolor=INCUMBENT_FILL, edgecolor="none", label="incumbent"),
                Patch(facecolor=ARM_COLOR["control"], edgecolor="none", label="control"),
                Patch(facecolor=ARM_COLOR["proxy"], edgecolor="none", label="proxy")]
    axes["c", 0].legend(handles=ship_key, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7,
                        handlelength=0.8, handleheight=0.8, handletextpad=0.3, columnspacing=0.8,
                        borderaxespad=0.15, borderpad=0.0)
    return fig


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".svg":
        fig.savefig(path, metadata={"Date": None})
    else:
        fig.savefig(path, metadata={"CreationDate": None})


def main() -> int:
    ap = argparse.ArgumentParser(description="Draw README Figure 4 (SVG) and write-up Figure 1b-d (PDF)")
    ap.add_argument("--results", type=Path, default=ROOT / "results", help="folder with strict_match.json")
    ap.add_argument("--svg", type=Path, default=ROOT / "results" / "fig4_gates.svg", help="README figure")
    ap.add_argument("--pdf", type=Path, default=ROOT / "docs" / "writeup" / "figures" / "fig1_results.pdf",
                    help="write-up figure")
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    for path, letters in ((args.svg, ("a", "b", "c")), (args.pdf, ("b", "c", "d"))):
        fig = make_figure(args.results, letters)
        save(fig, path)
        plt.close(fig)
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
