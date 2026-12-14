"""The sim2real signature: per-cycle LER vs number of QEC rounds on real Willow,
MWPM vs the Ising pre-decoder. MWPM stays low and roughly flat; Ising sits on a
round-independent error floor it never had on synthetic Pauli noise -- the
fingerprint of leakage / crosstalk / soft readout the net was never trained on."""

from __future__ import annotations

from collections import defaultdict

from figures.figure_scripts._common import (
    COLW, DISTS, dcolor, dlabel, paper_style, plt, raw_rows, save_pdf)

DECS = ["mwpm", "ising-fast", "ising-accurate"]
MAX_R = 70  # below the per-cycle saturation artifact (r>150 on weak patches)


def main():
    paper_style()
    rows = raw_rows("willow_real")
    # (dec, distance) -> {rounds: [lpc over patches/bases]}
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["decoder"] in DECS and 1 <= r["rounds"] <= MAX_R and r["lpc"] == r["lpc"]:
            acc[(r["decoder"], r["distance"])][r["rounds"]].append(r["lpc"])

    fig, axes = plt.subplots(1, 3, figsize=(COLW, 2.0), sharey=True)
    ymax = 0.0
    for ax, d in zip(axes, DISTS):
        for dec in DECS:
            series = acc.get((dec, d), {})
            xs = sorted(series)
            if not xs:
                continue
            ys = [sum(series[x]) / len(series[x]) for x in xs]
            ymax = max(ymax, max(ys))
            ax.plot(xs, ys, "-o", color=dcolor(dec), lw=1.2, ms=2.5,
                    label=dlabel(dec) if d == "3" else None)
        ax.set_title(f"d = {d}")
        ax.set_xlabel("rounds")
        ax.set_xticks([10, 40, 70])
        ax.grid(axis="y", color="#f0f0f0", lw=0.8)
    for ax in axes:
        ax.set_ylim(0, ymax * 1.08)
    axes[0].set_ylabel("per-cycle LER")
    fig.legend(loc="upper center", ncol=3, handlelength=1.5,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.4)
    save_pdf(fig, "fig_ising_vs_mwpm_rounds.pdf")


if __name__ == "__main__":
    main()
