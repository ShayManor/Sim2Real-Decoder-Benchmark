# Sim2Real-Decoder-Benchmark

Code and per-shot results for *A Sim-to-Real Study of Surface-Code Decoder
Benchmarking* (S. J. Manor, L. S. Erhili, Y. Jebbouri, arXiv:2609.04557).

The pipeline decodes Google's public Willow below-threshold memory experiments
([Zenodo 10.5281/zenodo.13273331](https://doi.org/10.5281/zenodo.13273331)) and
synthetic data from four noise models of increasing fidelity with the same panel of
decoders, then compares the decoder rankings. Every evaluation in the paper is in
`results/` with its per-shot outcomes, so a new decoder can be compared with the panel
on the same Willow shots without re-decoding the panel.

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

## Comparing a new decoder

Decode the same Willow shots, write the per-shot error indicator in the format above,
and compare it with a panel decoder's array for the same key. Shot-by-shot pairing
gives an exact McNemar test on the shots where the two decoders disagree, which
resolves much smaller LER differences than two independent binomial intervals. A
decoder wrapped in the `Decoder` interface (`src/ising_sim2real/decoders/base.py`) runs
through `ising-eval`, which writes both the CSV and the outcomes.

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
