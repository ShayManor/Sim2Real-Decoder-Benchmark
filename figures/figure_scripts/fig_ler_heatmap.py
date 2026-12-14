"""Full LER matrix: mean per-cycle LER for every decoder (rows) across the four
synthetic rungs + real (columns), one panel per code distance. Cells and color
scale both in units of 1e-3. Shows the whole results matrix the ladder is
computed from at a glance. (mwpm-rl is real-only -- no synthetic rung ships an
RL-optimized DEM -- so it is not on the panel; its real LER is in
tab_ladder_ler.)"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm

from figures.figure_scripts._common import (
    COLW, DECODER_LABEL, DISTS, RUNG_LABEL, RUNGS, load_all_rungs, paper_style,
    plt, save_pdf)

DECS = ["tesseract", "beliefmatching", "harmony", "mwpm-corr", "mwpf", "mwpm",
        "bposd", "bplsd", "uf", "ising-fast", "ising-accurate"]


def main():
    paper_style()
    tables = load_all_rungs()
    srcs = [r for r, _ in RUNGS]
    norm = LogNorm(vmin=1e-2, vmax=150)

    fig, axes = plt.subplots(1, 3, figsize=(COLW, 2.9), sharey=True,
                             layout="constrained")

    for ax, dist in zip(axes, DISTS):
        M = 1000 * np.array([[tables[s].get((dec, dist), np.nan) for s in srcs]
                             for dec in DECS])
        im = ax.imshow(M, cmap="inferno", norm=norm, aspect="auto")
        ax.set_facecolor("0.93")
        ax.set_xticks(range(len(srcs)))
        ax.set_xticklabels([RUNG_LABEL[s] for s in srcs], rotation=90)
        ax.axvline(3.5, color="white", lw=1.2)
        ax.set_title(f"d = {dist}")
        ax.tick_params(length=2)

    axes[0].set_yticks(range(len(DECS)))
    axes[0].set_yticklabels([DECODER_LABEL[d] for d in DECS])
    cb = fig.colorbar(im, ax=axes, fraction=.05, pad=.02)
    cb.set_label(r"per-cycle LER ($\times 10^{-3}$)")
    save_pdf(fig, "fig_ler_heatmap.pdf")


if __name__ == "__main__":
    main()
