"""PyMatching (MWPM) decoder adapter for the panel.

The first concrete member of the decoder panel and the classical baseline the
ingest pipeline is validated against (the validation gate). Wraps
``pymatching.Matching`` behind the shared :class:`Decoder` contract so the
harness can swap it for any other decoder.
"""

from __future__ import annotations

import time

import numpy as np
import pymatching
import stim

from ising_sim2real.decoders.base import DecodeResult


class PyMatchingDecoder:
    """Minimum-weight perfect matching decoder built from a DEM."""

    name = "pymatching"

    def __init__(self, matching: pymatching.Matching) -> None:
        self._matching = matching

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> "PyMatchingDecoder":
        return cls(pymatching.Matching.from_detector_error_model(dem))

    def decode_batch(self, detectors: np.ndarray) -> DecodeResult:
        detectors = np.ascontiguousarray(detectors, dtype=np.uint8)
        start = time.perf_counter()
        predictions = self._matching.decode_batch(detectors)
        seconds = time.perf_counter() - start
        return DecodeResult(predictions=predictions.astype(bool), seconds=seconds)


class CorrelatedPyMatchingDecoder(PyMatchingDecoder):
    """Two-pass correlated matching (Fowler arXiv:1310.0863) off the same DEM.

    The second pass reweights each matching graph using the other basis's
    first-pass solution, so a Y error stops being paid for twice. This is the
    decoder family Google's shipped ``correlated_matching_decoder_*`` pathways
    belong to, and the RL-optimized DEM was tuned for it.
    """

    name = "pymatching-correlated"

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> "CorrelatedPyMatchingDecoder":
        return cls(pymatching.Matching.from_detector_error_model(dem, enable_correlations=True))

    def decode_batch(self, detectors: np.ndarray) -> DecodeResult:
        detectors = np.ascontiguousarray(detectors, dtype=np.uint8)
        start = time.perf_counter()
        predictions = self._matching.decode_batch(detectors, enable_correlations=True)
        seconds = time.perf_counter() - start
        return DecodeResult(predictions=predictions.astype(bool), seconds=seconds)
