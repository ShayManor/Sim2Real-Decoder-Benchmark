"""BP+OSD / MWPM and BP+LSD / MWPM per-cycle LER ratio vs code distance, one
line per source, with 95% binomial bootstrap intervals (shots resampled at
fixed configurations). SI1000 pools the extra high-shot runs. The dashed line
is Willow decoded with the RL-tuned DEM on both decoders."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from figures.figure_scripts._common import (
    COLW, DISTS, MAX_ROUNDS, MIN_ROUNDS, load_rows, paper_style, plt, save_pdf)

# (label, dirs, bp suffix, mwpm name, colour, lw, ls, dodge)
SOURCES = [
    ("SI1000", ["willow_synth_si1000", "willow_synth_si1000_hishot"], "", "mwpm",
     "#CC79A7", 2.2, "-", -0.12),
    ("25-parameter fit", ["willow_synth_fit"], "", "mwpm", "#56B4E9", 2.2, "-", -0.04),
    ("syndrome DEM", ["willow_synth_syndrome"], "", "mwpm", "#009E73", 2.2, "-", 0.04),
    ("Willow, RL-tuned", ["willow_real", "willow_real_rlprior"], "-rl", "mwpm-rl",
     "#777777", 2.2, "--", 0.08),
    ("Willow", ["willow_real"], "", "mwpm", "#000000", 3.4, "-", 0.12),
]
NBOOT = 4000


def counts(dirs):
    """(decoder, distance) -> {config: [n_errors, shots]} pooled over dirs."""
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in dirs:
        for r in load_rows(d):
            try:
                rnd, ne, sh = int(r["rounds"]), int(r["n_errors"]), int(r["shots"])
            except (ValueError, KeyError):
                continue
            if rnd < MIN_ROUNDS or rnd > MAX_ROUNDS or sh <= 0:
                continue
            c = acc[(r["decoder"], r["distance"])][(r["basis"], r["orientation"], rnd)]
            c[0] += ne
            c[1] += sh
    return acc


def per_cycle(e, r):
    return np.where(e >= 0.5, 0.5, 0.5 * (1 - np.clip(1 - 2 * e, 0, None) ** (1.0 / r)))


def ratio(cn, bp, mw, dist, rng):
    """ratio of mean per-cycle LER over matched configs, with a 95% interval."""
    a, b = cn[(bp, dist)], cn[(mw, dist)]
    cfgs = sorted(set(a) & set(b))
    A = np.array([a[c] for c in cfgs], float)
    B = np.array([b[c] for c in cfgs], float)
    rn = np.array([c[2] for c in cfgs], float)
    obs = per_cycle(A[:, 0] / A[:, 1], rn).mean() / per_cycle(B[:, 0] / B[:, 1], rn).mean()
    ea = rng.binomial(A[:, 1].astype(int), A[:, 0] / A[:, 1], (NBOOT, len(cfgs))) / A[:, 1]
    eb = rng.binomial(B[:, 1].astype(int), B[:, 0] / B[:, 1], (NBOOT, len(cfgs))) / B[:, 1]
    rs = per_cycle(ea, rn).mean(1) / per_cycle(eb, rn).mean(1)
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return obs, lo, hi


def main():
    paper_style()
    rng = np.random.default_rng(0)
    x = np.arange(len(DISTS))
    fig, axes = plt.subplots(2, 1, figsize=(0.9 * COLW, 3.3), sharex=True)
    for ax, (bp, title) in zip(axes, [("bposd", "BP+OSD / MWPM"), ("bplsd", "BP+LSD / MWPM")]):
        ax.axhline(1.0, color="#999999", lw=0.8, ls="--", zorder=1)
        for lbl, dirs, suf, mw, col, lw, ls, dx in SOURCES:
            cn = counts(dirs)
            pts = [ratio(cn, bp + suf, mw, d, rng) for d in DISTS]
            y = np.array([p[0] for p in pts])
            err = [y - [p[1] for p in pts], [p[2] for p in pts] - y]
            ax.errorbar(x + dx, y, yerr=err, color=col, lw=0.65 * lw, ls=ls, marker="o",
                        ms=3, elinewidth=0.9, zorder=3, clip_on=False, label=lbl)
            print(f"{title:15s} {lbl:17s}",
                  "  ".join(f"{p[0]:.2f} [{p[1]:.2f}, {p[2]:.2f}]" for p in pts))
        ax.set_title(title)
        ax.set_xticks(x, DISTS)
        ax.set_xlim(-0.4, len(DISTS) - 0.35)
        ax.set_ylabel("per-cycle LER ratio")
    axes[1].set_xlabel("code distance")
    axes[1].text(2.24, 1.04, "MWPM\nbetter", color="#666666", va="bottom",
                 linespacing=0.95)
    axes[1].text(2.24, 0.96, "BP\nbetter", color="#666666", va="top",
                 linespacing=0.95)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False,
               handlelength=1.8, columnspacing=1.0)
    fig.subplots_adjust(hspace=0.28, top=0.83, left=0.17, right=0.97, bottom=0.11)
    save_pdf(fig, "fig_bp_vs_mwpm.pdf")


if __name__ == "__main__":
    main()
