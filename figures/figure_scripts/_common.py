"""Shared style, colors, and data loaders for every figure script.

All figure scripts import from here so the whole set reads as one system:
one colorblind-safe hue per decoder (kept identical across every figure),
one hue per code distance, a clean minimal matplotlib style, and thin wrappers
over the existing project loaders in scripts/ (no re-implementation of the
aggregation logic that build_ladder / build_selection / build_sensitivity own).

Run any figure with:  python -m figures.figure_scripts.<name>
Outputs land in figures/out/.
"""

from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures", "out")
os.makedirs(OUT, exist_ok=True)

# rung -> results subdir, low to high fidelity.  Real is the reference, last.
RUNGS = [
    ("uniform", "willow_synth_uniform"),
    ("si1000", "willow_synth_si1000"),
    ("fit", "willow_synth_fit"),
    ("syndrome", "willow_synth_syndrome"),
    ("real", "willow_real"),
]
RUNG_LABEL = {"uniform": "uniform", "si1000": "SI1000",
              "fit": "25-parameter fit", "syndrome": "syndrome DEM", "real": "Willow"}

# ---- fixed, colorblind-safe identity colors (Okabe-Ito). One hue per entity,
# never cycled, never reassigned by rank.  Ising = muted grey (the dominated one).
DECODER_COLOR = {
    "tesseract": "#0072B2",       # blue   - the quiet winner
    "beliefmatching": "#009E73",  # green
    "mwpm": "#E69F00",            # orange - matching family (warm)
    "mwpm-corr": "#8C4A00",       # dark burnt orange - same family, correlated
    "mwpm-rl": "#D55E00",         # vermillion
    "mwpf": "#C51B7D",            # magenta - hypergraph parity factor
    "uf": "#67001F",              # dark maroon - the dominated classical
    "harmony": "#053061",         # navy - correlated-matching ensemble
    "bposd": "#CC79A7",           # reddish purple - ldpc family
    "bplsd": "#56B4E9",           # sky blue
    "ising-fast": "#9A9A9A",      # grey - dominated
    "ising-accurate": "#4D4D4D",  # dark grey
}
DECODER_ORDER = ["tesseract", "beliefmatching", "mwpm", "mwpm-rl",
                 "bposd", "bplsd", "ising-fast", "ising-accurate"]
# how a decoder reads on an axis label
DECODER_LABEL = {"mwpm-rl": "MWPM-RL", "mwpm": "MWPM", "mwpm-corr": "C-MWPM",
                 "mwpf": "MWPF", "uf": "UF", "harmony": "Harmony",
                 "bposd": "BP+OSD",
                 "bplsd": "BP+LSD", "beliefmatching": "BeliefMatching",
                 "tesseract": "Tesseract", "ising-fast": "Ising-fast",
                 "ising-accurate": "Ising-accurate"}

DIST_COLOR = {"3": "#0072B2", "5": "#E69F00", "7": "#009E73"}
DISTS = ["3", "5", "7"]

# diverging pair + neutral for correlation / signed heatmaps
CMAP_DIVERGING = "RdBu_r"
CMAP_SEQ = "viridis"

MIN_ROUNDS, MAX_ROUNDS = 2, 30  # matched comparison window (spec S5)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.constrained_layout.use": False,
    })


# printed column / page width of the journal class (inches) and its caption type
COLW, TEXTW, PT = 3.358, 6.989, 7


def paper_style() -> None:
    """apply_style at print size: every label in the caption's 7 pt sans."""
    apply_style()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "font.size": PT,
        "axes.titlesize": PT,
        "axes.labelsize": PT,
        "xtick.labelsize": PT,
        "ytick.labelsize": PT,
        "legend.fontsize": PT,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "pdf.fonttype": 42,
    })


def label(row: dict) -> str:
    d = row["decoder"]
    return f"ising-{row['model']}" if d == "ising" else d


def dlabel(dec: str) -> str:
    return DECODER_LABEL.get(dec, dec)


def dcolor(dec: str) -> str:
    return DECODER_COLOR.get(dec, "#333333")


def load_rows(rung_dir: str) -> list[dict]:
    """All eval rows for a rung dir (merged eval_all.csv or the shard CSVs)."""
    merged = os.path.join(RESULTS, rung_dir, "eval_all.csv")
    if os.path.exists(merged):
        with open(merged, newline="") as fh:
            return list(csv.DictReader(fh))
    rows: list[dict] = []
    for f in sorted(glob.glob(os.path.join(RESULTS, rung_dir, "*.csv"))):
        if os.path.basename(f) == "eval_all.csv":
            continue
        with open(f, newline="") as fh:
            rows.extend(list(csv.DictReader(fh)))
    return rows


def agg_lpc(rows: list[dict], min_r: int = MIN_ROUNDS, max_r: int = MAX_ROUNDS
            ) -> dict[tuple[str, str], float]:
    """(decoder-label, distance) -> mean per-cycle LER over the round window."""
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        try:
            rnd = int(r["rounds"])
            lpc = float(r["ler_per_cycle"])
        except (ValueError, KeyError):
            continue
        if rnd < min_r or rnd > max_r or lpc != lpc:
            continue
        acc[(label(r), r["distance"])].append(lpc)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def load_all_rungs() -> dict[str, dict[tuple[str, str], float]]:
    """rung -> {(decoder, distance) -> mean per-cycle LER}."""
    out = {}
    for rung, d in RUNGS:
        rows = load_rows(d)
        if rows:
            out[rung] = agg_lpc(rows)
    return out


def raw_rows(rung_dir: str) -> list[dict]:
    """Untrimmed rows (all rounds) with numeric fields parsed, for curve/latency
    figures.  Keys: distance, basis, patch, rounds, decoder(label), n_errors,
    shots, ler, lpc, decode_seconds."""
    out = []
    for r in load_rows(rung_dir):
        try:
            rec = {
                "distance": r["distance"], "basis": r["basis"],
                "patch": r["orientation"], "rounds": int(r["rounds"]),
                "decoder": label(r), "shots": int(r["shots"]),
                "ler": float(r["ler"]), "lpc": float(r["ler_per_cycle"]),
                "decode_seconds": float(r.get("decode_seconds") or "nan"),
            }
            rec["n_errors"] = int(r["n_errors"]) if r.get("n_errors") else None
        except (ValueError, KeyError):
            continue
        out.append(rec)
    return out


def savefig(fig, name: str) -> str:
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")
    return path


def save_pdf(fig, name: str) -> str:
    """Vector output at the figure's own size, so text prints at PT."""
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> {path}")
    return path


def _texesc(s: str) -> str:
    """Escape LaTeX-special characters so cells/captions compile as-is
    (param names carry underscores; several carry < > and -> / <-> arrows)."""
    s = str(s)
    s = s.replace("<->", "\0LR\0").replace("->", "\0R\0")  # protect arrows
    for a, b in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("_", r"\_"), ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(a, b)
    return s.replace("\0LR\0", r"$\leftrightarrow$").replace("\0R\0", r"$\to$")


def write_table(name: str, header: list[str], rows: list[list], caption: str,
                md_lines: list[str]) -> None:
    """Write one table as a standalone .tex (booktabs) into out/, and append a
    rendered markdown block to md_lines (collected into tables.md by the caller).
    Cells/header/caption are LaTeX-escaped in the .tex; markdown keeps raw text."""
    tex = os.path.join(OUT, name + ".tex")
    ncol = len(header)
    with open(tex, "w") as fh:
        fh.write("\\begin{table}[t]\n\\centering\n")
        fh.write("\\begin{tabular}{" + "l" + "r" * (ncol - 1) + "}\n\\toprule\n")
        fh.write(" & ".join(_texesc(h) for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            fh.write(" & ".join(_texesc(c) for c in r) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
        fh.write(f"\\caption{{{_texesc(caption)}}}\n\\label{{tab:{name}}}\n\\end{{table}}\n")
    print(f"  -> {tex}")
    md_lines.append(f"### {caption}\n")
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        md_lines.append("| " + " | ".join(str(c) for c in r) + " |")
    md_lines.append(f"\n_`{name}.tex`_\n")
