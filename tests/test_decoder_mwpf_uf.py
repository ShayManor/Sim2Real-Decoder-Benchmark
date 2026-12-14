"""Tests for the MWPF and union-find decoder adapters.

Both come from the optional ``decoders`` extra, so each test skips when its
backend is absent. The toy model carries a weight-3 hyperedge: neither decoder
decomposes it, which is the property that separates them from the matching
adapters.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from ising_sim2real.decoders.base import Decoder, DecodeResult


def _hyper_dem() -> stim.DetectorErrorModel:
    # Three detectors, one observable. The last mechanism fires three detectors
    # and carries the ``^`` decomposition hint the Willow DEMs ship, so matching
    # decoders can split it while these two read it as one hyperedge column.
    return stim.DetectorErrorModel("""
        error(0.05) D0 D1 L0
        error(0.05) D1 D2
        error(0.01) D0 D1 ^ D2 L0
        detector D0
        detector D1
        detector D2
    """)


def _decoders():
    out = []
    try:
        from ising_sim2real.decoders.mwpf_decoder import MwpfDecoder

        out.append(pytest.param(MwpfDecoder, id="mwpf"))
    except ImportError:  # pragma: no cover - depends on the optional extra
        out.append(pytest.param(None, id="mwpf", marks=pytest.mark.skip(reason="mwpf absent")))
    try:
        from ising_sim2real.decoders.ldpc_decoder import UnionFindDecoder

        out.append(pytest.param(UnionFindDecoder, id="uf"))
    except ImportError:  # pragma: no cover - depends on the optional extra
        out.append(pytest.param(None, id="uf", marks=pytest.mark.skip(reason="ldpc absent")))
    return out


@pytest.fixture(params=_decoders())
def decoder_cls(request):
    pytest.importorskip("beliefmatching")
    if request.param is None:  # pragma: no cover - skipped above
        pytest.skip("backend absent")
    return request.param


def test_conforms_to_decoder_protocol(decoder_cls) -> None:
    dec = decoder_cls.from_dem(_hyper_dem())
    assert isinstance(dec, Decoder)
    assert isinstance(dec.name, str) and dec.name


def test_decode_batch_returns_decode_result_shapes(decoder_cls) -> None:
    dec = decoder_cls.from_dem(_hyper_dem())
    result = dec.decode_batch(np.array([[1, 1, 0], [0, 0, 0]], dtype=bool))

    assert isinstance(result, DecodeResult)
    assert result.predictions.shape == (2, 1)
    assert result.predictions.dtype == bool
    assert result.seconds >= 0.0


def test_zero_syndrome_predicts_no_flip(decoder_cls) -> None:
    dec = decoder_cls.from_dem(_hyper_dem())
    result = dec.decode_batch(np.zeros((5, 3), dtype=bool))
    assert not result.predictions.any()


def test_cheapest_explanation_flips_its_observable(decoder_cls) -> None:
    # D0+D1 is explained by the weight-2 mechanism at p=0.05, which flips L0.
    dec = decoder_cls.from_dem(_hyper_dem())
    result = dec.decode_batch(np.array([[1, 1, 0]], dtype=bool))
    assert bool(result.predictions[0, 0]) is True


def test_zero_probability_errors_do_not_break_construction(decoder_cls) -> None:
    # Syndrome-estimated DEMs carry error(0) entries wherever a detector pair never
    # co-fired. mwpf weights probabilities as log((1-p)/p) and divides by zero on them.
    dem = stim.DetectorErrorModel("""
        error(0.05) D0 D1 L0
        error(0) D1 D2
        error(0.01) D0 D1 ^ D2 L0
        detector D0
        detector D1
        detector D2
    """)
    dec = decoder_cls.from_dem(dem)
    result = dec.decode_batch(np.array([[1, 1, 0]], dtype=bool))
    assert result.predictions.shape == (1, 1)
