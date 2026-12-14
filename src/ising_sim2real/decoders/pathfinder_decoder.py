"""Pathfinder end-to-end neural decoder adapter (github.com/bledden/pathfinder, 2026).

Pathfinder is a direction-aware 3D CNN that maps the whole detector volume of a
memory experiment to one logit per logical observable: no prior, no matching
step. Its released checkpoints were trained on Stim's
``surface_code:rotated_memory_z`` at ``rounds == distance``; here they are run on
Willow at every round count, so every Willow evaluation is outside the training
regime in rounds, the same caveat the Ising entry carries in receptive field.

Input convention, verified against the released ``train/data.py``: one channel,
shape ``(B, 1, rounds + 1, D + 1, D + 1)``, cell ``(t, y // 2, x // 2)`` from Stim's
rotated-code detector coordinates ``(x, y, t)``; X- and Z-type detectors share the
channel and the final data-basis layer keeps its own time slice.

Willow's XZZX detectors are placed on that grid by matching each ancilla's
data-qubit support to the reference circuit's under the square symmetry that
carries the memory-basis stabilizers onto the reference Z cells. For an X-basis
experiment that symmetry is the 90-degree rotation that swaps the stabilizer
types, so both bases are decoded in the Z-memory frame the model was trained in.
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import stim
import torch

from ising_sim2real.decoders.base import DecodeResult
from ising_sim2real.ising.adapter import _DIHEDRAL, _infer_distance, _willow_geometry
from ising_sim2real.paths import PATHFINDER_ROOT

# Released checkpoints, per training noise rate tag then distance (paths under train/checkpoints/).
CHECKPOINTS = {
    "p007": {3: "best_model.pt", 5: "d5_muon/best_model.pt", 7: "d7_final/best_model.pt"},
    "p015": {7: "d7_p015/best_model.pt"},
}
DEFAULT_TAG = "p007"


@lru_cache(maxsize=None)
def _pathfinder_model_module():
    """Load ``train/model.py`` under a private name (the vendored NVIDIA code owns ``model``)."""
    path = PATHFINDER_ROOT / "train" / "model.py"
    if not path.exists():
        raise FileNotFoundError(
            f"Vendored Pathfinder code not found at {path}; run scripts/setup_pathfinder.py."
        )
    spec = importlib.util.spec_from_file_location("pathfinder_train_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Checkpoints pickle their config as ``model.DecoderConfig``; give the class that
    # identity so torch's weights-only unpickler can match it against the allowlist.
    module.DecoderConfig.__module__ = "model"
    return module


@lru_cache(maxsize=None)
def _reference_cells(distance: int):
    """Reference ``rotated_memory_z`` stabilizers: ``(zcells, xcells)``.

    Each maps a stabilizer's data-grid support (``frozenset`` of ``(row, col)``,
    data qubit ``(x, y)`` at ``((y - 1) // 2, (x - 1) // 2)``) to its model grid
    cell ``(y // 2, x // 2)``. Z-type stabilizers are the ones that carry the
    round-0 detectors of a Z-memory experiment.
    """
    D = distance
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=D, rounds=2)
    coords = circuit.get_detector_coordinates()
    zc, allc = set(), set()
    for i in range(circuit.num_detectors):
        x, y, t = coords[i]
        allc.add((int(x), int(y)))
        if int(round(t)) == 0:
            zc.add((int(x), int(y)))

    def support(ax: int, ay: int) -> frozenset:
        cells = set()
        for dx in (-1, 1):
            for dy in (-1, 1):
                row, col = (ay + dy - 1) // 2, (ax + dx - 1) // 2
                if 0 <= row < D and 0 <= col < D:
                    cells.add((row, col))
        return frozenset(cells)

    zcells = {support(ax, ay): (ay // 2, ax // 2) for ax, ay in zc}
    xcells = {support(ax, ay): (ay // 2, ax // 2) for ax, ay in allc - zc}
    return zcells, xcells


def _ancilla_of(coord, coord2anc: dict):
    """Ancilla behind a Willow detector coordinate list.

    Bulk detectors carry one ``(x, y, t)`` triple at the ancilla. Final-layer
    detectors concatenate the triples of every measurement they compare (the
    data qubits at ``t = rounds`` first, the ancilla's last measurement at
    ``t = rounds - 1`` last), so the ancilla is the one triple at an ancilla site.
    """
    for k in range(0, len(coord) - 2, 3):
        anc = coord2anc.get((coord[k], coord[k + 1]))
        if anc is not None:
            return anc
    raise KeyError(f"no ancilla site in detector coordinates {list(coord)}")


def _two_detector_edges(dem: stim.DetectorErrorModel, cell_of) -> set:
    """Cell pairs of every two-detector error mechanism in ``dem`` (``cell_of[i]`` = cell of detector i)."""
    edges = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        if len(dets) == 2:
            edges.add(frozenset((cell_of[dets[0]], cell_of[dets[1]])))
    return edges


@lru_cache(maxsize=None)
def _reference_edges(distance: int, rounds: int) -> frozenset:
    """Edges of Stim's ``rotated_memory_z`` DEM at these rounds, as model-grid cell pairs."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=distance, rounds=rounds,
        after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3,
        after_reset_flip_probability=1e-3,
    )
    coords = circuit.get_detector_coordinates()
    cell_of = [(int(round(coords[i][2])), int(coords[i][1] // 2), int(coords[i][0] // 2))
               for i in range(circuit.num_detectors)]
    return frozenset(_two_detector_edges(circuit.detector_error_model(decompose_errors=True), cell_of))


@dataclass(frozen=True)
class PathfinderLayout:
    """Places every Willow detector of one configuration on the model grid."""

    distance: int
    rounds: int                  # final data-basis layer index; grid depth is rounds + 1
    num_detectors: int
    t_idx: np.ndarray
    y_idx: np.ndarray
    x_idx: np.ndarray
    symmetry: str                # the square symmetry that aligned the two layouts
    edge_match: float            # fraction of reference DEM edges reproduced (1.0 = isomorphic)

    @classmethod
    def from_circuit(
        cls,
        circuit: stim.Circuit,
        basis: str,
        distance: int | None = None,
        dem: stim.DetectorErrorModel | None = None,
    ) -> "PathfinderLayout":
        """Align the device layout to the model grid.

        Several square symmetries carry the stabilizer supports onto the reference
        cells (the code's own automorphisms), and they differ in where the
        schedule-dependent diagonal "hook" edges land. With ``dem`` given, the
        symmetry whose two-detector edges best reproduce the reference circuit's
        DEM is chosen; a Z-basis Willow circuit matches it exactly, an X-basis one
        (a type-swapping symmetry away from a Z-memory experiment) only partly.
        """
        basis = basis.strip().upper()
        if basis not in ("X", "Z"):
            raise ValueError(f"basis must be 'X' or 'Z', got {basis!r}")
        n = circuit.num_detectors
        coords = circuit.get_detector_coordinates()
        layers = [int(round(coords[i][2])) for i in range(n)]
        rounds = max(layers)
        D = distance if distance is not None else _infer_distance(n, rounds)
        coord2anc, asupp, basis_anc = _willow_geometry(circuit, D)
        zcells, xcells = _reference_cells(D)
        others = set(asupp) - basis_anc

        ancilla = [_ancilla_of(coords[i], coord2anc) for i in range(n)]
        candidates = []
        for name, g in _DIHEDRAL:
            def gs(s):
                return frozenset(g(r, c, D) for r, c in s)

            try:
                cell = {q: zcells[gs(asupp[q])] for q in basis_anc}
                cell.update({q: xcells[gs(asupp[q])] for q in others})
            except KeyError:
                continue
            if len(set(cell.values())) != len(asupp):
                continue
            cell_of = [(layers[i],) + cell[ancilla[i]] for i in range(n)]
            match = float("nan")
            if dem is not None:
                ref = _reference_edges(D, rounds)
                match = len(_two_detector_edges(dem, cell_of) & ref) / max(len(ref), 1)
            candidates.append((match, name, cell_of))
            if dem is None:
                break
        if not candidates:
            raise ValueError(
                f"no square symmetry aligns Willow stabilizers to the rotated_memory_z layout "
                f"(distance={D}, basis={basis})"
            )
        match, name, cell_of = max(candidates, key=lambda c: (c[0] if c[0] == c[0] else -1.0))
        idx = np.asarray(cell_of, dtype=np.intp)
        return cls(D, rounds, n, idx[:, 0], idx[:, 1], idx[:, 2], name, match)

    def to_tensor(self, detectors: np.ndarray) -> torch.Tensor:
        """Scatter ``(shots, num_detectors)`` events into ``(shots, 1, rounds+1, D+1, D+1)``."""
        detectors = np.ascontiguousarray(detectors, dtype=np.float32)
        if detectors.ndim != 2 or detectors.shape[1] != self.num_detectors:
            raise ValueError(f"detectors must be (shots, {self.num_detectors}); got {detectors.shape}")
        D = self.distance
        out = np.zeros((detectors.shape[0], 1, self.rounds + 1, D + 1, D + 1), dtype=np.float32)
        out[:, 0, self.t_idx, self.y_idx, self.x_idx] = detectors
        return torch.from_numpy(out)


class PathfinderDecoder:
    """One released checkpoint (fixed distance), applied through a :class:`PathfinderLayout`."""

    name = "pathfinder"
    # Shots per forward pass, sized so one hidden activation (chunk x hidden x cells,
    # hidden = 256) stays near FLOAT_BUDGET floats: several shards share one GPU and a
    # d7 r250 volume has 16k cells, where 1024 shots would need 17 GB per activation.
    FLOAT_BUDGET = 40_000_000
    MAX_CHUNK = 1024

    def __init__(self, model, tag: str, distance: int, train_rounds: int, device: torch.device) -> None:
        self._model = model
        self.tag = tag
        self.distance = distance
        self.train_rounds = train_rounds
        self._device = device

    @classmethod
    def load(cls, distance: int, device: torch.device, tag: str = DEFAULT_TAG) -> "PathfinderDecoder":
        rel = CHECKPOINTS.get(tag, {}).get(distance)
        if rel is None:
            raise ValueError(f"no Pathfinder checkpoint tagged {tag!r} for distance {distance}")
        path = PATHFINDER_ROOT / "train" / "checkpoints" / rel
        if not path.exists():
            raise FileNotFoundError(f"Pathfinder checkpoint not found at {path}; run scripts/setup_pathfinder.py.")
        module = _pathfinder_model_module()
        # weights_only unpickling: tensors, containers and the one allowlisted dataclass.
        with torch.serialization.safe_globals([module.DecoderConfig]):
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = module.NeuralDecoder(ckpt["config"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        return cls(model, tag, distance, int(ckpt["config"].rounds), device)

    def decode_batch(self, detectors: np.ndarray, layout: PathfinderLayout) -> DecodeResult:
        if layout.distance != self.distance:
            raise ValueError(f"layout is distance {layout.distance}, checkpoint is distance {self.distance}")
        detectors = np.ascontiguousarray(detectors, dtype=np.uint8)
        start = time.perf_counter()
        cells = (layout.rounds + 1) * (layout.distance + 1) ** 2
        chunk = int(np.clip(self.FLOAT_BUDGET // (256 * cells), 8, self.MAX_CHUNK))
        preds = []
        with torch.no_grad():
            for i in range(0, detectors.shape[0], chunk):
                x = layout.to_tensor(detectors[i:i + chunk]).to(self._device)
                preds.append((self._model(x) > 0).cpu().numpy())
        predictions = np.concatenate(preds).astype(bool)
        seconds = time.perf_counter() - start
        return DecodeResult(predictions=predictions, seconds=seconds)
