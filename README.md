# Sim2Real-Decoder-Benchmark

Code and per-shot results for *A Sim-to-Real Study of Surface-Code Decoder
Benchmarking* (S. J. Manor, L. S. Erhili, Y. Jebbouri, arXiv:2609.04557).

The pipeline decodes Google's public Willow below-threshold memory experiments
([Zenodo 10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331)) and
synthetic data from four noise models of increasing fidelity with the same panel of
decoders, then compares the decoder rankings. Every evaluation in the paper is in
`results/` with its per-shot outcomes, so a new decoder can be compared with the panel
on the same Willow shots without re-decoding the panel.

## Willow leaderboard

Decoders are ranked at each distance by mean per-cycle logical error rate (LER) on
Willow, over the same configurations for every entry: all patches, both bases, and 10,
13, and 30 rounds. The 95% interval resamples each configuration's error count
binomially, so entries with overlapping intervals are not resolved by these shots.
Entries marked RL prior decode with Google's RL-tuned DEM. The other panel entries use
the SI1000 DEM, except Ising, whose residual matcher uses NVIDIA's fixed depolarizing
DEM. Rows marked shipped score the predictions Google released with the dataset.
Latency is the median per-shot time of a batched decode on a 96-core CPU node, so it is
comparable only on the same hardware; Google's shipped predictions have no timing.

<!-- leaderboard:start -->

**d = 3** (54 configurations)

| Rank | Decoder | LER per cycle (10⁻³) | 95% CI | Shots / config | Latency (µs / shot) |
|---:|---|---:|---:|---:|---:|
| 1 | Google Harmony, RL prior (shipped) | 7.147 | 7.119–7.176 | 50k | n/a |
| 2 | Harmony (RL prior) | 7.196 | 7.130–7.264 | 10k | 5,043 |
| 3 | Tesseract | 7.384 | 7.320–7.455 | 10k | 1,253 |
| 4 | Google correlated matching, RL prior (shipped) | 7.393 | 7.364–7.424 | 50k | n/a |
| 5 | MWPF | 7.398 | 7.332–7.471 | 10k | 6,172 |
| 6 | Harmony | 7.509 | 7.443–7.580 | 10k | 5,168 |
| 7 | Google Harmony (shipped) | 7.586 | 7.557–7.617 | 50k | n/a |
| 8 | Correlated MWPM (RL prior) | 7.861 | 7.830–7.894 | 50k | 4 |
| 9 | BeliefMatching | 8.146 | 8.075–8.225 | 10k | 1,222 |
| 10 | Google correlated matching (shipped) | 8.176 | 8.144–8.210 | 50k | n/a |
| 11 | BP+OSD (RL prior) | 8.271 | 8.198–8.348 | 10k | 1,418 |
| 12 | Correlated MWPM | 8.663 | 8.630–8.697 | 50k | 4 |
| 13 | BP+OSD | 9.358 | 9.281–9.438 | 10k | 1,181 |
| 14 | MWPM (RL prior) | 9.517 | 9.481–9.554 | 50k | 1 |
| 15 | MWPM | 9.947 | 9.911–9.985 | 50k | 1 |
| 16 | BP+LSD (RL prior) | 11.263 | 11.224–11.307 | 50k | 366 |
| 17 | Union-Find | 12.121 | 12.025–12.222 | 10k | 208 |
| 18 | BP+LSD | 13.092 | 13.049–13.140 | 50k | 336 |
| 19 | Ising-fast + MWPM | 14.661 | 14.611–14.711 | 50k | 705 |
| 20 | Ising-accurate + MWPM | 14.963 | 14.914–15.014 | 50k | 1,311 |

Not ranked (missing configurations): Google Libra, RL prior (shipped).

**d = 5** (24 configurations)

| Rank | Decoder | LER per cycle (10⁻³) | 95% CI | Shots / config | Latency (µs / shot) |
|---:|---|---:|---:|---:|---:|
| 1 | Harmony (RL prior) | 3.414 | 3.352–3.479 | 10k | 34,799 |
| 2 | Google Harmony, RL prior (shipped) | 3.496 | 3.468–3.526 | 50k | n/a |
| 3 | Tesseract | 3.519 | 3.454–3.585 | 10k | 49,842 |
| 4 | Harmony | 3.647 | 3.582–3.714 | 10k | 35,008 |
| 5 | Google Harmony (shipped) | 3.699 | 3.670–3.729 | 50k | n/a |
| 6 | Google correlated matching, RL prior (shipped) | 3.868 | 3.838–3.899 | 50k | n/a |
| 7 | Correlated MWPM (RL prior) | 4.059 | 4.027–4.092 | 50k | 19 |
| 8 | Google correlated matching (shipped) | 4.201 | 4.169–4.234 | 50k | n/a |
| 9 | BeliefMatching | 4.209 | 4.139–4.282 | 10k | 9,748 |
| 10 | Correlated MWPM | 4.268 | 4.238–4.302 | 50k | 19 |
| 11 | MWPF | 4.461 | 4.387–4.537 | 10k | 63,226 |
| 12 | BP+OSD (RL prior) | 5.680 | 5.597–5.767 | 10k | 31,986 |
| 13 | MWPM (RL prior) | 6.013 | 5.974–6.053 | 50k | 7 |
| 14 | MWPM | 6.219 | 6.177–6.260 | 50k | 7 |
| 15 | BP+OSD | 6.594 | 6.504–6.691 | 10k | 31,478 |
| 16 | BP+LSD (RL prior) | 8.011 | 7.965–8.060 | 50k | 3,254 |
| 17 | BP+LSD | 9.592 | 9.541–9.646 | 50k | 3,335 |
| 18 | Union-Find | 13.282 | 13.130–13.438 | 10k | 1,217 |
| 19 | Ising-accurate + MWPM | 19.073 | 18.986–19.168 | 50k | 4,167 |
| 20 | Ising-fast + MWPM | 20.026 | 19.935–20.121 | 50k | 2,220 |

Not ranked (missing configurations): Google Libra, RL prior (shipped).

**d = 7** (6 configurations)

| Rank | Decoder | LER per cycle (10⁻³) | 95% CI | Shots / config | Latency (µs / shot) |
|---:|---|---:|---:|---:|---:|
| 1 | Google Harmony, RL prior (shipped) | 1.619 | 1.581–1.655 | 50k | n/a |
| 2 | Tesseract | 1.665 | 1.576–1.749 | 10k | 305,501 |
| 3 | Harmony (RL prior) | 1.697 | 1.608–1.785 | 10k | 118,468 |
| 4 | Google Harmony (shipped) | 1.715 | 1.678–1.753 | 50k | n/a |
| 5 | Harmony | 1.747 | 1.660–1.837 | 10k | 121,394 |
| 6 | Google correlated matching, RL prior (shipped) | 1.913 | 1.872–1.954 | 50k | n/a |
| 7 | Correlated MWPM (RL prior) | 1.971 | 1.929–2.012 | 50k | 46 |
| 8 | Google correlated matching (shipped) | 2.034 | 1.991–2.077 | 50k | n/a |
| 9 | Correlated MWPM | 2.069 | 2.027–2.113 | 50k | 44 |
| 10 | BeliefMatching | 2.169 | 2.070–2.269 | 10k | 26,052 |
| 11 | MWPF | 3.083 | 2.967–3.203 | 10k | 141,677 |
| 12 | MWPM (RL prior) | 3.547 | 3.488–3.604 | 50k | 17 |
| 13 | MWPM | 3.661 | 3.600–3.717 | 50k | 17 |
| 14 | BP+OSD (RL prior) | 3.801 | 3.666–3.932 | 10k | 181,940 |
| 15 | BP+OSD | 4.324 | 4.173–4.464 | 10k | 182,085 |
| 16 | BP+LSD (RL prior) | 4.922 | 4.852–4.989 | 50k | 11,293 |
| 17 | BP+LSD | 5.914 | 5.835–5.989 | 50k | 11,744 |
| 18 | Union-Find | 14.426 | 14.112–14.743 | 10k | 4,546 |
| 19 | Ising-accurate + MWPM | 25.986 | 25.750–26.224 | 50k | 9,609 |
| 20 | Ising-fast + MWPM | 26.910 | 26.670–27.148 | 50k | 5,086 |

Not ranked (missing configurations): Google Libra, RL prior (shipped).

<!-- leaderboard:end -->

### Adding a decoder

1. Decode Willow at every patch and both bases for 10, 13, and 30 rounds, at each
   distance to be ranked. A decoder wrapped in the `Decoder` interface
   (`src/ising_sim2real/decoders/base.py`) runs through `ising-eval`, which writes both
   files below.
2. Put the CSV, in the schema under [Results format](#results-format), in
   `results/leaderboard/`, and the per-shot outcomes in `results/leaderboard/outcomes/`.
3. Run `uv run python scripts/build_leaderboard.py`, which rewrites the tables above.
   An entry missing any configuration is listed as not ranked.

Two decoders with overlapping intervals can still be compared shot by shot. Their
per-shot outcomes for the same key give an exact McNemar test on the shots where they
disagree, which resolves much smaller LER differences than two independent intervals.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and `git` with `git-lfs`.

```bash
uv sync --extra dev --extra decoders      # pipeline, tests, and the full decoder panel
uv run python scripts/setup_ising.py      # NVIDIA Ising-Decoding code and weights
uv run python scripts/setup_pathfinder.py # Pathfinder weights (Pathfinder only)
uv run pytest -q
```

`setup_ising.py` clones `NVIDIA/Ising-Decoding` (Apache-2.0) into `third_party/` at a
pinned commit and fetches the two released models into `models/ising/`. The Ising
decoder and the 25-parameter noise model both need it. Tests that need the Willow data
or the NVIDIA code skip when either is absent.

## Data

Unpack the Zenodo release at the repository root as `google_105Q_surface_code_d3_d5_d7/`,
or point `WILLOW_RAW_DIR` at it. With `--source hf` the pipeline reads the same data from
the Hugging Face dataset `ShayManor/willow-surface-code-detection-events` instead.

The ingest recomputes detection events and observable flips from the raw
`measurements.b8` and `sweep_bits.b8` with Stim's measurement-to-detector conversion on
`circuit_ideal.stim`. The result matches the shipped `detection_events.b8` and
`obs_flips_actual.b8` byte for byte in all 420 configurations.

## Running an evaluation

```bash
# MWPM and correlated MWPM on Willow, d=3, Z basis, 10 and 30 rounds, first 5000 shots
uv run ising-eval --decoders mwpm,mwpm-corr --distances 3 --bases Z --rounds 10,30 \
    --shots 5000 --out outputs/eval.csv --outcomes-dir outputs/outcomes

# The same configurations on synthetic data from one noise model
uv run ising-eval --source synth --rung si1000 --decoders mwpm --distances 3 --bases Z \
    --rounds 10,30 --out outputs/synth.csv
```

Decoders: `mwpm`, `mwpm-corr` (correlated matching), `harmony`, `beliefmatching`,
`bposd`, `bplsd`, `tesseract`, `mwpf`, `uf`, `pathfinder`, and `ising` with
`--model fast|accurate`. The `-rl` variants (`mwpm-rl`, `mwpm-corr-rl`, `harmony-rl`,
`bposd-rl`, `bplsd-rl`) decode Willow with Google's RL-tuned DEM in place of the SI1000
DEM. Noise models (`--rung`): `uniform`, `si1000`, `fit` (25-parameter fit), and
`syndrome` (syndrome-estimated DEM). The `fit` model reads per-patch parameters from
`results/fitted_noise_models/`, which `scripts/fit_noise_models.py` fits on held-out
round counts.

The paper's full runs used the SLURM templates in `slurm/`: `eval_willow.sbatch` for
Willow, `eval_synth.sbatch` once per noise model (`RUNG=...`), and
`eval_sensitivity.sbatch`, `eval_2x2.sbatch`, and `fit_bootstrap.sbatch` for the
parameter perturbation, prior decomposition, and bootstrap refits. Set the partition
and `OUTDIR` for your cluster.

## Results format

`results/` has one directory per data source (`willow_real`, `willow_synth_uniform`,
`willow_synth_si1000`, `willow_synth_fit`, `willow_synth_syndrome`) and one per
additional run: the parameter perturbations (`sensitivity*`), bootstrap refits
(`bootstrap`), the RL-tuned prior on Willow (`willow_real_rlprior`), the prior
decomposition (`twobytwo`), GPU timing of Ising (`willow_real_gpu`), and the held-out
round counts (`*_evalset`).

Each CSV row is one configuration and decoder:

```
distance, basis, orientation, rounds, decoder, model, shots, n_errors, ler, ler_per_cycle, decode_seconds, note
```

`orientation` is the patch (for example `q6_7`), `model` is the Ising model or `-`,
`ler_per_cycle` is `(1 - (1 - 2*ler)^(1/rounds)) / 2`, and `decode_seconds` is the
wall-clock time of one batched decode over all `shots`.

`results/<source>/outcomes/*.npz` contains the per-shot results. Each array is the
bit-packed per-shot logical-error indicator (1 when the decoder's prediction differs
from the recorded observable flip) of one configuration and decoder, keyed
`d{D}|{basis}|{patch}|r{rounds}|{decoder}|n{shots}`:

```python
import numpy as np

z = np.load("results/willow_real/outcomes/mwpm_d3_Z_q4_5.outcomes.npz")
errors = np.unpackbits(z["d3|Z|q4_5|r10|mwpm|n50000"])[:50000].astype(bool)
errors.sum()   # 3635, the n_errors of that row in results/willow_real/eval_all.csv
```

On Willow, bit `i` is shot `i` of the configuration's records in file order, and a run
with `shots = n` decoded the first `n` shots. Ising keys use the decoder name `ising`,
and the file name gives the model. `willow_real/outcomes/google_shipped.outcomes.npz`
scores the predictions Google ships in each configuration's `decoding_results/` (keys
`google-*`).

## Figures and tables

```bash
uv run python -m figures.figure_scripts.fig_rank_bump
uv run python -m figures.figure_scripts.build_tables
```

The figure scripts (`fig_rank_bump`, `fig_ler_heatmap`, `fig_bp_vs_mwpm`,
`fig_pareto_real`, `fig_ising_vs_mwpm_rounds`, `fig_rotation_probe`) and
`build_tables` read `results/` and write to `figures/out/`. The analysis scripts
`scripts/build_*.py` (rank agreement, sensitivity, bootstrap, prior decomposition,
selection) run locally from the same files.

## Layout

```
src/ising_sim2real/
  ingest/         Willow loader, measurement-to-detector conversion, noise models, fits
  decoders/       the decoder panel behind one Decoder interface
  ising/          Ising loader, Willow-to-Ising input mapping, pre-decoder and matcher
  eval/runner.py  the ising-eval command
scripts/          setup, noise-model fitting, and analysis
slurm/            cluster job templates
tests/            ingest, validation, input-mapping, decoder, and fit tests
results/          every evaluation in the paper, with per-shot outcomes
figures/          figure and table scripts
```

## Citation

```bibtex
@article{manor2026sim2real,
  title   = {A Sim-to-Real Study of Surface-Code Decoder Benchmarking},
  author  = {Manor, Shay J. and Erhili, Leila S. and Jebbouri, Yassine},
  journal = {arXiv preprint arXiv:2609.04557},
  year    = {2026}
}
```

Released under CC0 1.0 (see `LICENSE`). The NVIDIA Ising-Decoding code that
`setup_ising.py` downloads keeps its Apache-2.0 license.
