"""Validation gate for the correlated-matching decoder adapter.

Every Willow leaf ships the predictions of Google's own correlated matching
decoder next to the DEM it used. This gate checks that our adapter reproduces
that pathway: the same prior, the same algorithm family, so the same answers up
to implementation detail. It is stronger than the ingest gate
(``test_e2e_validation_gate.py``), which only checks that derived detection
events match the shipped ones.

Thresholds come from spot checks on 2026-09-08 (94-96% shot agreement; LER within
2% at d5/d7 and 9% at d3), loosened one margin step so sampling noise does not
trip the suite.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from ising_sim2real.decoders.pymatching_decoder import CorrelatedPyMatchingDecoder
from ising_sim2real.ingest.detectors import measurements_to_detectors
from ising_sim2real.ingest.willow import _SI1000_PATHWAY, WillowConfig, config_dir, load_run

SHOTS = 5000
MIN_AGREEMENT = 0.93
MAX_REL_LER_DIFF = 0.10

# (distance, basis, rounds, patch). d3 X q4_5 r30 is the worst cell observed.
CELLS = [
    (3, "X", 30, "q4_5"),
    (5, "Z", 30, "q4_7"),
    (7, "Z", 70, "q6_7"),
]


def _shipped_predictions(willow_dir, cfg: WillowConfig, num_observables: int) -> np.ndarray:
    path = config_dir(willow_dir, cfg) / "decoding_results" / _SI1000_PATHWAY / "obs_flips_predicted.b8"
    if not path.exists():
        pytest.skip(f"shipped correlated-matching predictions not found at {path}")
    return stim.read_shot_data_file(
        path=str(path), format="b8", num_observables=num_observables, bit_pack=False
    ).astype(np.bool_)


@pytest.mark.parametrize(("distance", "basis", "rounds", "patch"), CELLS)
def test_reproduces_shipped_correlated_matching(willow_dir, distance, basis, rounds, patch) -> None:
    cfg = WillowConfig(distance=distance, basis=basis, rounds=rounds, orientation=patch)
    run = load_run(willow_dir, cfg)
    assert run.dem_si1000 is not None, "config ships no SI1000 DEM"

    det = measurements_to_detectors(run.circuit, run.measurements, sweep_bits=run.sweep_bits)
    shipped = _shipped_predictions(willow_dir, cfg, run.circuit.num_observables)

    n = min(SHOTS, det.detectors.shape[0], shipped.shape[0])
    ours = CorrelatedPyMatchingDecoder.from_dem(run.dem_si1000).decode_batch(det.detectors[:n])

    agreement = float(np.mean(ours.predictions[:n] == shipped[:n]))
    assert agreement >= MIN_AGREEMENT, f"shot agreement {agreement:.4f} < {MIN_AGREEMENT}"

    truth = det.observables[:n]
    ler_ours = float(np.mean(ours.predictions[:n] != truth))
    ler_shipped = float(np.mean(shipped[:n] != truth))
    rel = abs(ler_ours - ler_shipped) / ler_shipped
    assert rel <= MAX_REL_LER_DIFF, f"LER {ler_ours:.4f} vs shipped {ler_shipped:.4f} ({rel:.1%})"
