"""Build the paper's publication tables.

Emits one standalone booktabs ``.tex`` per table into ``figures/out/`` and a
single combined ``figures/out/tables.md`` with every table rendered as GitHub
markdown.  Run with::

    python -m figures.figure_scripts.build_tables

Numbers are COMPUTED from the results on disk wherever possible (via
load_all_rungs / raw_rows / scripts.build_selection.load_cells).  A handful of
values are documented findings that are not reproducible from the shipped CSVs
alone (rank-agreement p-values, bootstrap flip probabilities, RQ3 tiers, the
rotation probe); those are hardcoded and flagged in code.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict

from scipy.stats import kendalltau, spearmanr

from figures.figure_scripts._common import (
    DISTS,
    OUT,
    RUNG_LABEL,
    dlabel,
    load_all_rungs,
    raw_rows,
    write_table,
)
from scripts.build_selection import load_cells

# decoder display order used down every table (top-to-bottom of the panel)
PANEL = ["tesseract", "beliefmatching", "mwpm-corr", "mwpf", "mwpm", "mwpm-rl",
         "bposd", "bplsd", "uf", "ising-fast", "ising-accurate"]
# synthetic rungs (real is the reference, handled separately)
SYNTH = ["uniform", "si1000", "fit", "syndrome"]


def _fmt_ler(v):
    if v is None or v != v:
        return "--"
    return f"{v:.5f}"


def _fmt_ms(v):
    if v is None or v != v:
        return "--"
    if v >= 1000:
        return f"{v / 1000:.2f} s"
    return f"{v:.3f}"


# ---------------------------------------------------------------------------
# T1 -- full ladder LER matrix
# ---------------------------------------------------------------------------
def t1(allr, md):
    header = ["Rung", "Decoder", "d=3", "d=5", "d=7"]
    rows = []
    for rung in SYNTH + ["real"]:
        m = allr.get(rung, {})
        decs = [d for d in PANEL if any((d, dist) in m for dist in DISTS)]
        for i, dec in enumerate(decs):
            rows.append([
                RUNG_LABEL[rung] if i == 0 else "",
                dlabel(dec),
                *[_fmt_ler(m.get((dec, dist))) for dist in DISTS],
            ])
    write_table("tab_ladder_ler", header, rows,
                "Full fidelity-ladder mean per-cycle LER matrix "
                "(rounds 2-30 window), decoder x code distance, one block per rung.",
                md)


# ---------------------------------------------------------------------------
# T2 -- rank agreement of each synthetic rung vs real
# ---------------------------------------------------------------------------
# documented p-values (paired with the computed tau).
TAU_P = {
    ("uniform", "3"): "0.07", ("uniform", "5"): "0.03", ("uniform", "7"): "0.06",
    ("si1000", "3"): "0.003", ("si1000", "5"): "0.003", ("si1000", "7"): "<.001",
    ("fit", "3"): "0.003", ("fit", "5"): "0.003", ("fit", "7"): "0.011",
    ("syndrome", "3"): "<.001", ("syndrome", "5"): "0.003", ("syndrome", "7"): "0.003",
}


def t2(allr, md):
    real = allr["real"]
    header = ["Rung", "Distance", "Kendall tau", "p(tau)", "Spearman rho"]
    rows = []
    for rung in SYNTH:
        m = allr[rung]
        for dist in DISTS:
            decs = [d for d in PANEL
                    if (d, dist) in m and (d, dist) in real]
            a = [m[(d, dist)] for d in decs]
            b = [real[(d, dist)] for d in decs]
            tau = kendalltau(a, b).statistic
            rho = spearmanr(a, b).statistic
            rows.append([
                RUNG_LABEL[rung] if dist == "3" else "",
                f"d={dist}", f"{tau:.3f}", TAU_P[(rung, dist)], f"{rho:.3f}",
            ])
    write_table("tab_rank_agreement", header, rows,
                "Decoder rank agreement of each synthetic rung vs real Willow, "
                "per distance (Kendall tau with documented p-value, Spearman rho); "
                "computed on the decoders common to both rungs.",
                md)


# ---------------------------------------------------------------------------
# T3 -- miscalibration inflation = uniform LER / real LER
# ---------------------------------------------------------------------------
def t3(allr, md):
    uni, real = allr["uniform"], allr["real"]
    header = ["Decoder", "d=3", "d=5", "d=7"]
    rows = []
    for dec in [d for d in PANEL if d != "mwpm-rl"]:
        cells = []
        for dist in DISTS:
            u, r = uni.get((dec, dist)), real.get((dec, dist))
            if u is None or r is None or r == 0 or r != r:
                cells.append("--")
            else:
                cells.append(f"{u / r:.1f}x")
        rows.append([dlabel(dec), *cells])
    write_table("tab_miscal_inflation", header, rows,
                "LER inflation of the uncalibrated (uniform) rung relative to real "
                "Willow, per decoder x distance (uniform LER / real LER). BP+OSD "
                "blows up (1.5/5.1/31x); matching-family decoders stay near 1x.",
                md)


# ---------------------------------------------------------------------------
# T4 -- decode latency (median ms/shot) + growth + extrapolated d9
# ---------------------------------------------------------------------------
def _fmt_extrap(v):
    """An extrapolated cost carries two significant figures, no more."""
    if v >= 1000:
        return f"~{v / 1000:.1f} s"
    return f"~{float(f'{v:.2g}'):g} ms"


def _lat_growth(lat, dec):
    """(growth per +2 distance, extrapolated d9 ms) from a log-linear fit over
    the three measured distances; None when a distance is missing."""
    pts = [(float(d), lat[(dec, d)]) for d in DISTS
           if (dec, d) in lat and lat[(dec, d)] > 0]
    if len(pts) < len(DISTS):
        return None, None
    dbar = sum(d for d, _ in pts) / len(pts)
    ybar = sum(math.log(v) for _, v in pts) / len(pts)
    num = sum((d - dbar) * (math.log(v) - ybar) for d, v in pts)
    den = sum((d - dbar) ** 2 for d, _ in pts)
    slope = num / den
    growth = math.exp(2 * slope)
    return growth, pts[-1][1] * growth


def t4(md):
    _, _, lat = load_cells(os.path.join("results", "willow_real"))
    header = ["Decoder", "d=3", "d=5", "d=7", "growth /+2d", "extrap. d9"]
    rows = []
    for dec in PANEL:
        cells = [_fmt_ms(lat.get((dec, dist))) for dist in DISTS]
        g, d9 = _lat_growth(lat, dec)
        rows.append([dlabel(dec), *cells,
                     "--" if g is None else f"{g:.1f}x",
                     "--" if d9 is None else _fmt_extrap(d9)])
    write_table("tab_latency", header, rows,
                "Median decode latency (ms/shot) on real Willow per decoder x "
                "distance, with fitted growth per +2 code distance and the "
                "extrapolated d=9 cost.",
                md)


# ---------------------------------------------------------------------------
# T5 -- Pareto frontier on real Willow (documented)
# ---------------------------------------------------------------------------
def t5(md):
    real = load_all_rungs()["real"]
    _, _, lat = load_cells(os.path.join("results", "willow_real"))
    header = ["Distance", "Pareto frontier (increasing latency ->)"]
    rows = []
    for dist in DISTS:
        pts = {dec: (lat[(dec, dist)], real[(dec, dist)]) for dec in PANEL
               if (dec, dist) in lat and (dec, dist) in real}
        front = [d for d, (t, e) in pts.items()
                 if not any(t2 <= t and e2 <= e and (t2, e2) != (t, e)
                            for d2, (t2, e2) in pts.items() if d2 != d)]
        front.sort(key=lambda d: pts[d][0])
        rows.append([f"d={dist}", " -> ".join(dlabel(d) for d in front)])
    write_table("tab_pareto", header, rows,
                "Accuracy-versus-latency frontier on real Willow, per distance.",
                md)


# ---------------------------------------------------------------------------
# T6 -- RQ3 parameter sensitivity tiers (documented)
# ---------------------------------------------------------------------------
def t6(md):
    header = ["Tier", "Effect (x2 overestimate)", "Parameters"]
    rows = [
        ["3", "most inversions",
         "p_idle_spam_Y, p_idle_cnot_Y, p_cnot_ZY"],
        ["2", "moderate",
         "p_idle_cnot_X, p_cnot_YX, p_cnot_IY"],
        ["1", "single adjacent swap",
         "p_prep_Z, p_idle_cnot_Z, p_cnot_YZ, p_cnot_YI, "
         "p_cnot_XY, p_cnot_XX, p_cnot_IX"],
        ["0", "inert (no reordering)",
         "p_meas_Z, p_idle_spam_X/Z, Z/I-diagonal 2q channels"],
    ]
    write_table("tab_rq3_sensitivity", header, rows,
                "RQ3 noise-parameter sensitivity tiers, ranked by summed decoder-rank "
                "inversions under a x2 overestimate. Every flip is the same near-tied "
                "pair (MWPM <-> BP+LSD); top and bottom of the panel never move; "
                "Y-containing / off-diagonal Pauli channels dominate.",
                md)


# ---------------------------------------------------------------------------
# T7 -- joint-bootstrap rank-flip probability + key correlations (documented)
# ---------------------------------------------------------------------------
def t7(md):
    header = ["Quantity", "d=3", "d=5", "d=7"]
    rows = [
        ["top-1 (Tesseract) stable", "1.00", "1.00", "1.00"],
        ["P(MWPM <-> BP+LSD flip)", "0.00", "0.20", "0.38"],
        ["P(any rank flip)", "0.03", "0.20", "0.62"],
    ]
    write_table("tab_bootstrap_flips", header, rows,
                "Joint-bootstrap rank-flip probability vs distance. Top-1 is fully "
                "stable; only the mid-pack MWPM<->BP+LSD pair flips. Key parameter "
                "correlations: p_idle_spam_Y<->p_idle_cnot_Y=-0.75, "
                "p_cnot_XI<->p_cnot_XZ=+0.98, p_cnot_XX<->p_cnot_YX=-0.87; "
                "p_meas_Z is least identifiable.",
                md)


# ---------------------------------------------------------------------------
# T8 -- X > Z basis asymmetry (computed ratios + documented cell counts)
# ---------------------------------------------------------------------------
def _xz_ratio(rung_dir):
    """mean(X per-cycle LER) / mean(Z) per distance, over the mwpm decoder."""
    acc = defaultdict(list)
    for r in raw_rows(rung_dir):
        if r["decoder"] != "mwpm":
            continue
        if 2 <= r["rounds"] <= 30 and r["lpc"] == r["lpc"]:
            acc[(r["distance"], r["basis"])].append(r["lpc"])
    out = {}
    for dist in DISTS:
        X, Z = acc.get((dist, "X")), acc.get((dist, "Z"))
        if X and Z:
            out[dist] = (sum(X) / len(X)) / (sum(Z) / len(Z))
    return out


def t8(md):
    real = _xz_ratio("willow_real")
    fit = _xz_ratio("willow_synth_fit")
    syn = _xz_ratio("willow_synth_syndrome")
    header = ["Distance", "real X/Z", "fit X/Z", "syndrome X/Z"]
    rows = []
    for dist in DISTS:
        rows.append([
            f"d={dist}",
            f"{real.get(dist, float('nan')):.3f}",
            f"{fit.get(dist, float('nan')):.3f}",
            f"{syn.get(dist, float('nan')):.3f}",
        ])
    write_table("tab_xz_asymmetry", header, rows,
                "X>Z basis asymmetry (mean per-cycle LER ratio, MWPM). Real Willow "
                "is X>Z in 24/24 cells (mean +13.6%, ratio 1.04-1.39); the fit rung "
                "reproduces it in only 14/21 cells (median ratio ~1.02) and syndrome "
                "in 11/21 -- neither Pauli rung reproduces the device asymmetry.",
                md)


# ---------------------------------------------------------------------------
# T9 -- d7 Ising rotation probe (documented)
# ---------------------------------------------------------------------------
def t9(md):
    header = ["Memory basis", "Orientation", "Ising-fast", "Ising-accurate", "MWPM"]
    rows = [
        ["X", "XV", "0.0148", "0.0145", "0.0049"],
        ["X", "XH", "0.0175", "0.0184", ""],
        ["X", "ZV", "0.0390", "0.0330", ""],
        ["X", "ZH", "0.0097", "0.0088", ""],
        ["Z", "XV", "0.0119", "0.0116", "0.0038"],
        ["Z", "XH", "0.0132", "0.0146", ""],
        ["Z", "ZV", "0.0178", "0.0212", ""],
        ["Z", "ZH", "0.0450", "0.0290", ""],
    ]
    write_table("tab_rotation_probe", header, rows,
                "d7 Ising per-cycle LER at r=70 under the four CSS lattice rotations "
                "(XV/XH/ZV/ZH), both model sizes, vs the MWPM reference. Both X-type "
                "orientations decode both bases, XV the better of the two; no rotation "
                "closes the ~3x gap.",
                md)


# ---------------------------------------------------------------------------
# T10 -- dataset inventory (documented)
# ---------------------------------------------------------------------------
def t10(md):
    header = ["Property", "Value"]
    rows = [
        ["Source", "Google Willow below-threshold"],
        ["Zenodo DOI", "10.5281/zenodo.13273331"],
        ["Code", "rotated surface code, distance 3/5/7"],
        ["Patches per distance", "9 / 4 / 1 (14 total)"],
        ["Bases", "2 (X, Z)"],
        ["Round counts", "15 (r01 ... r250)"],
        ["Shots / config", "50,000"],
        ["Total configurations", "420"],
    ]
    write_table("tab_dataset", header, rows,
                "Real-hardware dataset inventory.",
                md)


def main():
    md_lines = ["# Tables\n"]
    allr = load_all_rungs()
    t1(allr, md_lines)
    t2(allr, md_lines)
    t3(allr, md_lines)
    t4(md_lines)
    t5(md_lines)
    t6(md_lines)
    t7(md_lines)
    t8(md_lines)
    t9(md_lines)
    t10(md_lines)
    md_path = os.path.join(OUT, "tables.md")
    with open(md_path, "w") as fh:
        fh.write("\n".join(md_lines))
    print(f"  -> {md_path}")


if __name__ == "__main__":
    main()
