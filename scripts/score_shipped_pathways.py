"""Score Google's shipped decoder pathways as reference rows of the real Willow row.

Every Willow leaf ships ``decoding_results/<pathway>/obs_flips_predicted.b8`` for
Google's own decoders (correlated matching, Harmony, Libra; SI1000 and RL priors).
Scoring them against ``obs_flips_actual.b8`` costs nothing and gives exact
reference LERs for decoders we cannot run ourselves. Rows use the eval schema so
they merge with the panel; ``decode_seconds`` is NaN because no decoding ran here.

    uv run python scripts/score_shipped_pathways.py            # -> results/willow_real/google_shipped.csv
                                                               #    + results/willow_real/outcomes/google_shipped.outcomes.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import stim

from ising_sim2real.eval.runner import EvalRow, _record, _score, _write_csv
from ising_sim2real.ingest.dataset import discover_configs
from ising_sim2real.ingest.willow import config_dir, load_shipped_detection_data
from ising_sim2real.paths import REPO_ROOT, WILLOW_RAW_DIR

PATHWAYS = {
    "google-corr": "correlated_matching_decoder_with_si1000_prior",
    "google-corr-rl": "correlated_matching_decoder_with_rl_optimized_prior",
    "google-harmony": "harmony_decoder_with_si1000_prior",
    "google-harmony-rl": "harmony_decoder_with_rl_optimized_prior",
    "google-libra-rl": "libra_decoder_with_rl_optimized_prior",
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=WILLOW_RAW_DIR)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "willow_real" / "google_shipped.csv")
    args = p.parse_args()

    rows: list[EvalRow] = []
    store: dict = {}
    for cfg in discover_configs(args.data_dir):
        leaf = config_dir(args.data_dir, cfg)
        shipped = load_shipped_detection_data(args.data_dir, cfg)
        obs = shipped.observables
        n = obs.shape[0]
        for decoder, pathway in PATHWAYS.items():
            pred_path = leaf / "decoding_results" / pathway / "obs_flips_predicted.b8"
            if not pred_path.exists():
                continue
            pred = stim.read_shot_data_file(
                path=str(pred_path), format="b8", num_observables=obs.shape[1], bit_pack=False
            ).astype(bool)
            outcomes, ler, perc = _score(pred, obs, cfg.rounds)
            rows.append(EvalRow(cfg.distance, cfg.basis, cfg.orientation, cfg.rounds, decoder, "-",
                                n, int(outcomes.sum()), ler, perc, math.nan, "shipped predictions"))
            _record(store, cfg, decoder, n, outcomes)
    if not rows:
        print("no shipped predictions found")
        return 1
    _write_csv(rows, args.out)
    npz = args.out.parent / "outcomes" / (args.out.stem + ".outcomes.npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **store)
    print(f"wrote {len(rows)} rows -> {args.out}\nwrote {len(store)} outcome vectors -> {npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
