"""Mapping control (d7, real Willow): the Ising pre-decoder run under all four
CSS orientations the Willow->CSS adapter can target. Per-cycle LER @ r70, fast
model. Both X-type orientations decode BOTH bases, XV the better of the two
(each Z-type rotation sends one basis to chance); every rotation still sits
~2-4x above MWPM -> the Ising gap is sim2real physics, not a wrong-orientation
artifact."""

from __future__ import annotations

import numpy as np

from figures.figure_scripts._common import apply_style, plt, savefig

ROT = ["XV", "XH", "ZV", "ZH"]
FAST = {  # basis -> per-rotation per-cycle LER (fast model, r70)
    "X": [0.0148, 0.0175, 0.039, 0.0097],
    "Z": [0.0119, 0.0132, 0.0178, 0.045],
}
MWPM_REF = 0.0044  # d7 MWPM per-cycle LER, ~0.0038-0.0049
ROT_COLOR = {"XV": "#0072B2", "XH": "#56B4E9", "ZV": "#CC79A7", "ZH": "#E69F00"}


def main():
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    x = np.arange(2)
    w = 0.19
    for i, rot in enumerate(ROT):
        vals = [FAST[b][i] for b in ("X", "Z")]
        off = (i - 1.5) * w
        ax.bar(x + off, vals, w, color=ROT_COLOR[rot], edgecolor="white",
               label=rot)
    ax.axhline(MWPM_REF, color="#333333", ls="--", lw=1.4)
    ax.text(1.44, MWPM_REF + 0.0007, "MWPM", fontsize=9, color="#444444", ha="right")
    ax.set_xticks(x, ["X basis", "Z basis"])
    ax.set_ylabel("per-cycle LER  (d7, r70)")
    ax.legend(ncol=4, loc="upper center", fontsize=8.5, columnspacing=1.0,
              handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0, 0.052)
    fig.tight_layout()
    savefig(fig, "fig_rotation_probe.png")


if __name__ == "__main__":
    main()
