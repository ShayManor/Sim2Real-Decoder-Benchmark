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
13, and 30 rounds.

<!-- leaderboard:start -->

**d = 3**

| Rank | Decoder | LER per cycle (10⁻³) | Shots / config | Latency (µs / shot) |
|---:|---|---:|---:|---:|
| 1 | Tesseract (5-zone unsupervised, online) | 7.108 | 50k | 2,123 |
| 2 | Google Harmony, RL prior (shipped) | 7.147 | 50k | n/a |
| 3 | Tesseract (5-zone unsupervised, cross-run) | 7.168 | 50k | 2,148 |
| 4 | Harmony (RL prior) | 7.196 | 10k | 5,043 |
| 5 | Tesseract | 7.384 | 10k | 1,253 |
| 6 | Google correlated matching, RL prior (shipped) | 7.393 | 50k | n/a |
| 7 | MWPF | 7.398 | 10k | 6,172 |
| 8 | Harmony | 7.509 | 10k | 5,168 |
| 9 | Google Harmony (shipped) | 7.586 | 50k | n/a |
| 10 | Correlated MWPM (RL prior) | 7.861 | 50k | 4 |
| 11 | BeliefMatching | 8.146 | 10k | 1,222 |
| 12 | Google correlated matching (shipped) | 8.176 | 50k | n/a |
| 13 | BP+OSD (RL prior) | 8.271 | 10k | 1,418 |
| 14 | Correlated MWPM | 8.663 | 50k | 4 |
| 15 | BP+OSD | 9.358 | 10k | 1,181 |
| 16 | MWPM (RL prior) | 9.517 | 50k | 1 |
| 17 | MWPM | 9.947 | 50k | 1 |
| 18 | BP+LSD (RL prior) | 11.263 | 50k | 366 |
| 19 | Union-Find | 12.121 | 10k | 208 |
| 20 | BP+LSD | 13.092 | 50k | 336 |
| 21 | Ising-fast + MWPM | 14.661 | 50k | 705 |
| 22 | Ising-accurate + MWPM | 14.963 | 50k | 1,311 |

**d = 5**

| Rank | Decoder | LER per cycle (10⁻³) | Shots / config | Latency (µs / shot) |
|---:|---|---:|---:|---:|
| 1 | Harmony (RL prior) | 3.414 | 10k | 34,799 |
| 2 | Tesseract (5-zone unsupervised, cross-run) | 3.422 | 50k | 80,892 |
| 3 | Google Harmony, RL prior (shipped) | 3.496 | 50k | n/a |
| 4 | Tesseract | 3.519 | 10k | 49,842 |
| 5 | Harmony | 3.647 | 10k | 35,008 |
| 6 | Google Harmony (shipped) | 3.699 | 50k | n/a |
| 7 | Google correlated matching, RL prior (shipped) | 3.868 | 50k | n/a |
| 8 | Correlated MWPM (RL prior) | 4.059 | 50k | 19 |
| 9 | Google correlated matching (shipped) | 4.201 | 50k | n/a |
| 10 | BeliefMatching | 4.209 | 10k | 9,748 |
| 11 | Correlated MWPM | 4.268 | 50k | 19 |
| 12 | MWPF | 4.461 | 10k | 63,226 |
| 13 | BP+OSD (RL prior) | 5.680 | 10k | 31,986 |
| 14 | MWPM (RL prior) | 6.013 | 50k | 7 |
| 15 | MWPM | 6.219 | 50k | 7 |
| 16 | BP+OSD | 6.594 | 10k | 31,478 |
| 17 | BP+LSD (RL prior) | 8.011 | 50k | 3,254 |
| 18 | BP+LSD | 9.592 | 50k | 3,335 |
| 19 | Union-Find | 13.282 | 10k | 1,217 |
| 20 | Ising-accurate + MWPM | 19.073 | 50k | 4,167 |
| 21 | Ising-fast + MWPM | 20.026 | 50k | 2,220 |

**d = 7**

| Rank | Decoder | LER per cycle (10⁻³) | Shots / config | Latency (µs / shot) |
|---:|---|---:|---:|---:|
| 1 | Tesseract (5-zone unsupervised, cross-run) | 1.533 | 50k | 450,346 |
| 2 | Google Harmony, RL prior (shipped) | 1.619 | 50k | n/a |
| 3 | Tesseract | 1.665 | 10k | 305,501 |
| 4 | Harmony (RL prior) | 1.697 | 10k | 118,468 |
| 5 | Google Harmony (shipped) | 1.715 | 50k | n/a |
| 6 | Harmony | 1.747 | 10k | 121,394 |
| 7 | Google correlated matching, RL prior (shipped) | 1.913 | 50k | n/a |
| 8 | Correlated MWPM (RL prior) | 1.971 | 50k | 46 |
| 9 | Google correlated matching (shipped) | 2.034 | 50k | n/a |
| 10 | Correlated MWPM | 2.069 | 50k | 44 |
| 11 | BeliefMatching | 2.169 | 10k | 26,052 |
| 12 | MWPF | 3.083 | 10k | 141,677 |
| 13 | MWPM (RL prior) | 3.547 | 50k | 17 |
| 14 | MWPM | 3.661 | 50k | 17 |
| 15 | BP+OSD (RL prior) | 3.801 | 10k | 181,940 |
| 16 | BP+OSD | 4.324 | 10k | 182,085 |
| 17 | BP+LSD (RL prior) | 4.922 | 50k | 11,293 |
| 18 | BP+LSD | 5.914 | 50k | 11,744 |
| 19 | Union-Find | 14.426 | 10k | 4,546 |
| 20 | Ising-accurate + MWPM | 25.986 | 50k | 9,609 |
| 21 | Ising-fast + MWPM | 26.910 | 50k | 5,086 |

<!-- leaderboard:end -->

### Adding a decoder

1. Decode Willow at every patch and both bases for 10, 13, and 30 rounds, at each
   distance to be ranked. A decoder wrapped in the `Decoder` interface
   (`src/ising_sim2real/decoders/base.py`) runs through `ising-eval`, which writes both
   files below.
2. Put the CSV, in the schema under [Results format](#results-format), in
   `results/leaderboard/`, and the per-shot outcomes in `results/leaderboard/outcomes/`.
3. Run `uv run python scripts/build_leaderboard.py`, which rewrites the tables above.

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
