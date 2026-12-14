"""MWPF decoder adapter (``mwpf`` / Hyperion, arXiv:2508.04969).

A minimum-weight parity factor decoder: the blossom primal-dual method generalized
to hypergraphs, so it consumes the DEM's weight-3 and weight-4 error mechanisms
directly instead of through Stim's ``^`` decomposition. Uses the library's
sinter-compat wrapper, which compiles a DEM into a decoder consuming bit-packed
detection events and emitting bit-packed observable predictions.
``cluster_node_limit`` bounds each cluster before falling back to union-find,
which keeps a d7 shard inside the wall clock.
"""

from __future__ import annotations

import time

import numpy as np
import stim

from ising_sim2real.decoders.base import DecodeResult


def _without_impossible_errors(dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """Drop ``error(0)`` instructions, which mwpf cannot weight.

    mwpf turns each probability into ``log((1 - p) / p)`` and divides by zero on
    ``p == 0``. The syndrome-estimated DEMs carry such entries wherever a detector
    pair never co-fired. An error that cannot occur carries no information, so
    removing it leaves the decoding problem unchanged (Tesseract strips these on
    load for the same reason).
    """
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type == "error" and inst.args_copy()[0] <= 0.0:
            continue
        out.append(inst)
    return out


class MwpfDecoder:
    """Hypergraph minimum-weight parity factor decoder, built from a DEM."""

    name = "mwpf"

    def __init__(self, compiled, num_observables: int) -> None:
        self._compiled = compiled
        self._num_observables = num_observables

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> "MwpfDecoder":
        from mwpf import SinterMWPFDecoder

        smd = SinterMWPFDecoder(cluster_node_limit=50)
        compiled = smd.compile_decoder_for_dem(dem=_without_impossible_errors(dem))
        return cls(compiled, dem.num_observables)

    def decode_batch(self, detectors: np.ndarray) -> DecodeResult:
        packed = np.packbits(
            np.ascontiguousarray(detectors, dtype=np.uint8), axis=1, bitorder="little"
        )
        start = time.perf_counter()
        out = self._compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        seconds = time.perf_counter() - start
        preds = np.unpackbits(np.asarray(out, dtype=np.uint8), axis=1, bitorder="little")
        preds = preds[:, : self._num_observables].astype(bool)
        return DecodeResult(predictions=preds, seconds=seconds)
