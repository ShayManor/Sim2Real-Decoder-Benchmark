"""Validation gates for the two Harmony ensemble decoders.

Every Willow leaf ships the predictions of Google's Harmony pathway (51
correlated matchers over perturbed priors, SI1000 prior). ``HarmonyDecoder``
follows the published recipe and must reproduce that pathway closely;
``HarmonyLiteDecoder`` is the cheaper approximation and must land near it. Both
must improve on a single correlated matcher, or the ensemble is not doing its job.

Thresholds come from spot checks on 2026-09-08/09 (faithful: 97-99% shot
agreement, LER within 2% on the d3 and d5 cells; lite: 92-97% agreement, LER
within 6-9%), loosened one margin step so sampling noise does not trip the suite.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from ising_sim2real.decoders.harmony_decoder import HarmonyDecoder, HarmonyLiteDecoder
from ising_sim2real.decoders.pymatching_decoder import CorrelatedPyMatchingDecoder
from ising_sim2real.ingest.detectors import measurements_to_detectors
from ising_sim2real.ingest.willow import WillowConfig, config_dir, load_run

SHOTS = 5000
HARMONY_PATHWAY = "harmony_decoder_with_si1000_prior"

# (decoder, shots, min shot agreement, max relative LER difference)
VARIANTS = [
    (HarmonyDecoder, 2000, 0.95, 0.05),
    (HarmonyLiteDecoder, SHOTS, 0.90, 0.15),
]
CELLS = [
    (3, "X", 30, "q4_5"),
    (5, "Z", 30, "q4_7"),
]


def _shipped_predictions(willow_dir, cfg: WillowConfig, num_observables: int) -> np.ndarray:
    path = config_dir(willow_dir, cfg) / "decoding_results" / HARMONY_PATHWAY / "obs_flips_predicted.b8"
    if not path.exists():
        pytest.skip(f"shipped Harmony predictions not found at {path}")
    return stim.read_shot_data_file(
        path=str(path), format="b8", num_observables=num_observables, bit_pack=False
    ).astype(np.bool_)


@pytest.mark.parametrize(("decoder", "shots", "min_agreement", "max_rel_diff"), VARIANTS, ids=["harmony", "harmony-lite"])
@pytest.mark.parametrize(("distance", "basis", "rounds", "patch"), CELLS)
def test_tracks_shipped_harmony(willow_dir, decoder, shots, min_agreement, max_rel_diff,
                                distance, basis, rounds, patch) -> None:
    cfg = WillowConfig(distance=distance, basis=basis, rounds=rounds, orientation=patch)
    run = load_run(willow_dir, cfg)
    assert run.dem_si1000 is not None, "config ships no SI1000 DEM"

    det = measurements_to_detectors(run.circuit, run.measurements, sweep_bits=run.sweep_bits)
    shipped = _shipped_predictions(willow_dir, cfg, run.circuit.num_observables)
    n = min(shots, det.detectors.shape[0], shipped.shape[0])
    dets, truth = det.detectors[:n], det.observables[:n]

    ours = decoder.from_dem(run.dem_si1000).decode_batch(dets).predictions
    single = CorrelatedPyMatchingDecoder.from_dem(run.dem_si1000).decode_batch(dets).predictions

    agreement = float(np.mean(ours == shipped[:n]))
    assert agreement >= min_agreement, f"shot agreement {agreement:.4f} < {min_agreement}"

    ler_ours = float(np.mean(ours != truth))
    ler_single = float(np.mean(single != truth))
    ler_shipped = float(np.mean(shipped[:n] != truth))
    assert ler_ours < ler_single, f"ensemble {ler_ours:.4f} does not beat one matcher {ler_single:.4f}"
    rel = abs(ler_ours - ler_shipped) / ler_shipped
    assert rel <= max_rel_diff, f"LER {ler_ours:.4f} vs shipped {ler_shipped:.4f} ({rel:.1%})"
