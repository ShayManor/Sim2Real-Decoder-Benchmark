"""Decoder-ranking bump chart: rank position (1 = best/lowest LER) of each
decoder across the ladder rungs ending at real Willow, one small panel per
distance. Lines that cross = rank flips (the mwpm<->bposd/bplsd story)."""

from __future__ import annotations

from figures.figure_scripts._common import (
    DISTS, RUNGS, RUNG_LABEL, TEXTW, dcolor, dlabel, load_all_rungs,
    paper_style, plt, save_pdf)

RUNG_ORDER = ["uniform", "si1000", "fit", "syndrome", "real"]
# every entry with both a synthetic and a real row (mwpm-rl has no synthetic
# counterpart, so it cannot enter a rank comparison)
PANEL = ["tesseract", "beliefmatching", "harmony", "mwpm-corr", "mwpf", "mwpm",
         "bposd", "bplsd", "uf", "ising-fast", "ising-accurate"]


def main():
    paper_style()
    tables = load_all_rungs()
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.75), sharey=True,
                             layout="constrained")

    for ax, d in zip(axes, DISTS):
        # decoders present at this distance across all rungs
        decs = [dec for dec in PANEL if (dec, d) in tables["real"]]
        ranks = {}
        for r in RUNG_ORDER:
            present = [(dec, tables[r][(dec, d)]) for dec in decs if (dec, d) in tables[r]]
            order = [dec for dec, _ in sorted(present, key=lambda t: t[1])]
            for pos, dec in enumerate(order):
                ranks.setdefault(dec, {})[r] = pos + 1
        x = list(range(len(RUNG_ORDER)))
        for dec in decs:
            y = [ranks.get(dec, {}).get(r, float("nan")) for r in RUNG_ORDER]
            ax.plot(x, y, "-o", color=dcolor(dec), lw=1.2, ms=3.5, clip_on=False, zorder=3)
            # label at the real end
            if ranks.get(dec, {}).get("real"):
                ax.text(len(RUNG_ORDER) - 0.9, ranks[dec]["real"], dlabel(dec),
                        va="center", ha="left", color=dcolor(dec))
        ax.set_title(f"d = {d}")
        ax.set_xticks(x)
        ax.set_xticklabels([RUNG_LABEL[r] for r in RUNG_ORDER], rotation=30,
                           ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.2, len(RUNG_ORDER) + 0.9)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)

    axes[0].set_yticks(range(1, len(PANEL) + 1))
    axes[0].set_ylabel("rank")
    axes[0].annotate("lowest", xy=(0, 1), xycoords=("axes fraction", "data"),
                     xytext=(-12, 0), textcoords="offset points", ha="right",
                     va="center", color="#888888")
    save_pdf(fig, "fig_rank_bump.pdf")


if __name__ == "__main__":
    main()
