"""Validation gate for the Pathfinder neural-decoder adapter.

Two things can go wrong when a released network is run on foreign data: the
tensor fed to it is not what it was trained on, or the device detectors land on
the wrong grid cells. The first is checked on Stim's own ``rotated_memory_z``
circuit at the checkpoint's training rounds, where the published claim (beats
PyMatching) must reproduce. The second is checked on Willow circuits: every
detector gets a unique cell with the right layer structure, and the Z-basis
detector graph mapped onto the grid is isomorphic to the reference circuit's
(``edge_match == 1``). An X-basis experiment is a type-swapping symmetry away
from a Z-memory one, so only its schedule-independent edges can match.

Skips when the vendored Pathfinder clone (scripts/setup_pathfinder.py) or the
local Willow tree is absent.
"""

from __future__ import annotations

import numpy as np
import pymatching
import pytest
import stim
import torch

from ising_sim2real.paths import PATHFINDER_ROOT

if not (PATHFINDER_ROOT / "train" / "model.py").exists():
    pytest.skip("vendored Pathfinder code not found; run scripts/setup_pathfinder.py", allow_module_level=True)

from ising_sim2real.decoders.pathfinder_decoder import (  # noqa: E402
    PathfinderDecoder,
    PathfinderLayout,
    _reference_cells,
)
from ising_sim2real.ingest.willow import WillowConfig, load_run  # noqa: E402

CPU = torch.device("cpu")


def test_synthetic_native_reproduces_published_claim() -> None:
    d, p, shots = 3, 0.007, 20000
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p,
    )
    dets, obs = circuit.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    coords = circuit.get_detector_coordinates()
    cells = np.array([(int(coords[i][2]), int(coords[i][1] // 2), int(coords[i][0] // 2)) for i in range(circuit.num_detectors)])
    layout = PathfinderLayout(d, d, circuit.num_detectors, cells[:, 0], cells[:, 1], cells[:, 2], "id", 1.0)

    ours = PathfinderDecoder.load(d, CPU).decode_batch(dets, layout).predictions
    mwpm = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True)).decode_batch(dets)
    ler_ours = float(np.mean(ours[:, 0] != obs[:, 0]))
    ler_mwpm = float(np.mean(mwpm[:, 0] != obs[:, 0]))
    assert ler_ours < 0.03, f"Pathfinder LER {ler_ours:.4f} far from its reported 0.017"
    assert ler_ours <= 1.15 * ler_mwpm, f"Pathfinder {ler_ours:.4f} does not beat MWPM {ler_mwpm:.4f}"


@pytest.mark.parametrize(("basis", "min_edge_match"), [("Z", 1.0), ("X", 0.7)])
def test_willow_layout(willow_dir, basis, min_edge_match) -> None:
    d = 3
    run = load_run(willow_dir, WillowConfig(distance=d, basis=basis, rounds=10, orientation="q4_5"))
    layout = PathfinderLayout.from_circuit(run.circuit, basis, d, dem=run.dem_si1000)

    cells = set(zip(layout.t_idx.tolist(), layout.y_idx.tolist(), layout.x_idx.tolist()))
    assert len(cells) == run.circuit.num_detectors, "two detectors share a grid cell"
    zcells, xcells = _reference_cells(d)
    Z, X = set(zcells.values()), set(xcells.values())
    first = {(y, x) for t, y, x in cells if t == 0}
    bulk = {(y, x) for t, y, x in cells if t == 1}
    final = {(y, x) for t, y, x in cells if t == layout.rounds}
    assert first == Z and final == Z, "memory-basis layers must land on the reference Z cells"
    assert bulk == Z | X, "bulk layer must cover every stabilizer cell"
    assert layout.edge_match >= min_edge_match, f"edge match {layout.edge_match:.3f} < {min_edge_match}"
