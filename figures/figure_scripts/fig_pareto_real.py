"""RQ4 money figure: LER-vs-latency Pareto frontier on real Willow, one panel
per distance. Ising-fast/accurate (red-ringed) are strictly dominated (worse LER
AND slower) at every distance -- no operating point justifies choosing Ising."""

from __future__ import annotations

import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

from scripts.build_selection import load_cells

from figures.figure_scripts._common import (
    DISTS, TEXTW, dcolor, dlabel, load_all_rungs, paper_style, plt, save_pdf)

# the panel this paper reports, in legend order.  The real-Willow CSVs also carry
# decoders the paper never discusses (harmony-lite, pathfinder, mwpm-corr-rl); they
# are excluded here, so every plotted point has an identity colour and a legend entry
# and the frontier is computed over the panel the surrounding text describes.
PANEL = ["tesseract", "beliefmatching", "harmony", "mwpm-corr", "mwpf", "mwpm",
         "mwpm-rl", "bposd", "bplsd", "uf", "ising-fast", "ising-accurate"]


def frontier(pts):
    nd = [p for p in pts if not any(
        (q[1] <= p[1] and q[2] <= p[2]) and (q[1] < p[1] or q[2] < p[2])
        for q in pts if q is not p)]
    return sorted(nd, key=lambda p: p[1])


def main():
    paper_style()
    real_ler = load_all_rungs()["real"]
    _, _, lat = load_cells("results/willow_real")
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.45))

    present = set()
    for ax, d in zip(axes, DISTS):
        pts = []
        for (dec, dd), la in lat.items():
            if dd != d or dec not in PANEL:
                continue
            ler = real_ler.get((dec, d))
            if ler and ler > 0 and la > 0:
                pts.append((dec, la, ler))
                present.add(dec)
        fr = frontier(pts)
        ax.plot([p[1] for p in fr], [p[2] for p in fr], "-", color="#999999",
                lw=0.8, zorder=1)
        for dec, la, ler in pts:
            ax.scatter(la, ler, s=24, color=dcolor(dec),
                       edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"d = {d}")
        ax.set_xlabel("median decode latency (ms/shot)")
        lo = min(p[1] for p in pts)
        hi = max(p[1] for p in pts)
        ax.set_xlim(lo / 4, hi * 4)
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=(2, 3, 5)))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.grid(True, which="major", color="#f2f2f2", lw=0.6)
    axes[0].set_ylabel("per-cycle LER")

    handles = [Line2D([0], [0], marker="o", ls="", color=dcolor(dec),
                      markeredgecolor="white", markeredgewidth=0.5,
                      markersize=5, label=dlabel(dec))
               for dec in PANEL]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               columnspacing=1.1, handletextpad=0.3,
               bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.13, 0.985, 1), pad=0.3, w_pad=1.0)
    save_pdf(fig, "fig_pareto_real.pdf")


if __name__ == "__main__":
    main()
