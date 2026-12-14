"""Willow leaderboard: rank every decoder by mean per-cycle LER on real Willow data.

Each distance is ranked on the same configurations: every patch, both bases, and the
round counts of the matched window (2 <= r <= 30, i.e. r in {10, 13, 30}). An entry
missing any of those configurations is listed as incomplete, not ranked.

Sources:
    results/willow_real/           the paper's panel (and Google's shipped decoders)
    results/willow_real_rlprior/   BP+OSD and BP+LSD with the RL-tuned DEM
    results/leaderboard/           new entries: CSVs in the ising-eval schema

    uv run python scripts/build_leaderboard.py           # rewrite the README table
    uv run python scripts/build_leaderboard.py --print   # print it instead
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np

from scripts.build_selection import MAX_ROUNDS, MIN_ROUNDS, load_cells

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
# Decoders run in results/willow_real but not part of the paper's panel.
EXCLUDE = {"pathfinder", "harmony-lite", "harmony-lite-rl"}
# (results dir, decoders to take from it; None = all)
SOURCES = [("willow_real", None), ("willow_real_rlprior", {"bposd-rl", "bplsd-rl"}),
           ("leaderboard", None)]
README = os.path.join(ROOT, "README.md")
START, END = "<!-- leaderboard:start -->", "<!-- leaderboard:end -->"
DISTS = ["3", "5", "7"]
NBOOT = 2000

LABEL = {
    "mwpm": "MWPM", "mwpm-rl": "MWPM (RL prior)",
    "mwpm-corr": "Correlated MWPM", "mwpm-corr-rl": "Correlated MWPM (RL prior)",
    "harmony": "Harmony", "harmony-rl": "Harmony (RL prior)",
    "beliefmatching": "BeliefMatching", "bposd": "BP+OSD", "bposd-rl": "BP+OSD (RL prior)",
    "bplsd": "BP+LSD", "bplsd-rl": "BP+LSD (RL prior)", "tesseract": "Tesseract",
    "mwpf": "MWPF", "uf": "Union-Find",
    "ising-fast": "Ising-fast + MWPM", "ising-accurate": "Ising-accurate + MWPM",
    "google-corr": "Google correlated matching (shipped)",
    "google-corr-rl": "Google correlated matching, RL prior (shipped)",
    "google-harmony": "Google Harmony (shipped)",
    "google-harmony-rl": "Google Harmony, RL prior (shipped)",
    "google-libra-rl": "Google Libra, RL prior (shipped)",
}


def per_cycle(ler: np.ndarray, rounds: np.ndarray) -> np.ndarray:
    """(1 - (1 - 2 ler)^(1/r)) / 2, with ler clamped at 0.5 (chance)."""
    return 0.5 * (1.0 - (1.0 - 2.0 * np.minimum(ler, 0.5)) ** (1.0 / rounds))


def load() -> tuple[dict, dict, dict]:
    """Merge every source into (ler, counts, latency) keyed by (decoder, distance)."""
    ler, counts, latency = {}, {}, {}
    for src, keep in SOURCES:
        path = os.path.join(RESULTS, src)
        if not os.path.isdir(path):
            continue
        src_ler, src_counts, src_lat = load_cells(path)
        src_ler = {k: v for k, v in src_ler.items()
                   if k[0] not in EXCLUDE and (keep is None or k[0] in keep)}
        for key in src_ler:
            if key in ler:
                raise SystemExit(f"{key[0]} at d={key[1]} appears in more than one source")
        ler.update(src_ler)
        counts.update({k: src_counts[k] for k in src_ler if k in src_counts})
        latency.update({k: src_lat[k] for k in src_ler if k in src_lat})
    return ler, counts, latency


def grid(ler: dict, dist: str) -> set:
    """The ranked configurations at one distance: every (basis, patch) MWPM ran, at
    every round count of the matched window."""
    cfgs = {c for c in ler[("mwpm", dist)] if MIN_ROUNDS <= c[2] <= MAX_ROUNDS}
    return {(b, p, r) for b, p, _ in cfgs for r in {c[2] for c in cfgs}}


def score(ler: dict, counts: dict, dec: str, dist: str, cfgs: list) -> tuple:
    """Mean per-cycle LER over cfgs and its 95% binomial bootstrap interval."""
    mean = sum(ler[(dec, dist)][c] for c in cfgs) / len(cfgs)
    n_err = np.array([counts[(dec, dist)][c][0] for c in cfgs])
    shots = np.array([counts[(dec, dist)][c][1] for c in cfgs])
    rounds = np.array([c[2] for c in cfgs], dtype=float)
    rng = np.random.default_rng(0)
    draws = rng.binomial(shots, n_err / shots, size=(NBOOT, len(cfgs))) / shots
    lo, hi = np.percentile(per_cycle(draws, rounds).mean(axis=1), [2.5, 97.5])
    return mean, lo, hi, sorted(set(shots.tolist()))


def table(ler: dict, counts: dict, latency: dict, dist: str) -> list[str]:
    cfgs = sorted(grid(ler, dist))
    decs = sorted({d for d, x in ler if x == dist})
    ranked, incomplete = [], []
    for dec in decs:
        have = ler[(dec, dist)]
        if all(c in have and c in counts[(dec, dist)] for c in cfgs):
            ranked.append((dec, *score(ler, counts, dec, dist, cfgs)))
        else:
            incomplete.append(dec)
    ranked.sort(key=lambda r: r[1])
    lines = [f"**d = {dist}** ({len(cfgs)} configurations)", "",
             "| Rank | Decoder | LER per cycle (10⁻³) | 95% CI | Shots / config | Latency (µs / shot) |",
             "|---:|---|---:|---:|---:|---:|"]
    for i, (dec, mean, lo, hi, shots) in enumerate(ranked, 1):
        lat = latency.get((dec, dist))
        lat_s = "n/a" if lat is None or not lat > 0 else f"{lat * 1000:,.0f}"
        shots_s = " / ".join(f"{s // 1000}k" for s in shots)
        lines.append(f"| {i} | {LABEL.get(dec, dec)} | {mean * 1e3:.3f} | "
                     f"{lo * 1e3:.3f}–{hi * 1e3:.3f} | {shots_s} | {lat_s} |")
    if incomplete:
        lines += ["", "Not ranked (missing configurations): "
                  + ", ".join(LABEL.get(d, d) for d in incomplete) + "."]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--print", action="store_true", help="print instead of editing README")
    args = ap.parse_args()
    ler, counts, latency = load()
    body = []
    for dist in DISTS:
        body += table(ler, counts, latency, dist) + [""]
    block = "\n".join([START, "", *body, END])
    if args.print:
        print(block)
        return
    text = open(README).read()
    pat = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if not pat.search(text):
        raise SystemExit(f"README has no {START} ... {END} block")
    open(README, "w").write(pat.sub(lambda _: block, text))
    print("README leaderboard updated")


if __name__ == "__main__":
    main()
