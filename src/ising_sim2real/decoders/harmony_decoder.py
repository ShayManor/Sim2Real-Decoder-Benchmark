"""Harmony: ensembled two-pass correlated matching over perturbed priors.

Harmony (Shutty, Newman, Villalonga, arXiv:2401.12434) decodes with an ensemble
of correlated matching decoders, each configured with a randomly perturbed copy
of the error-model prior, and pools their predictions. Google's shipped
``harmony_decoder_*`` pathways on the Willow dataset ensemble 51 such decoders.

:class:`HarmonyDecoder` follows the published recipe. Each member is an explicit
two-pass correlated matcher (Fowler, arXiv:1310.0863): a first matching on
edge probabilities, a reweighting of the edges that share a hyperedge with a
used edge to their conditional probabilities, and a second matching. The three
quantities are perturbed independently per member with Google's constants
(uniform factors ``1 +- alpha`` with ``alpha = 1, 0.8, 0.5``), and the ensemble
answer is the member whose error set, recovered by decomposing its matched edges
into hyperedges and pure edges, is most likely under the unperturbed prior
("most-likely-error pooling"). The inner matcher is fusion-blossom, which takes
per-shot weight overrides for the second pass.

:class:`HarmonyLiteDecoder` is the cheaper approximation collected first: PyMatching's
built-in correlated mode on a DEM whose error probabilities carry one log-normal
factor per member, pooled by majority vote. It recovers roughly half of the
ensemble gain at about a fiftieth of the cost.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pymatching
import stim

from ising_sim2real.decoders.base import DecodeResult
from ising_sim2real.decoders.pymatching_decoder import CorrelatedPyMatchingDecoder

WEIGHT_SCALE = 400  # log-odds -> even integer weights for fusion-blossom
_P_MIN, _P_MAX = 1e-9, 0.499999


def _weight(p: float) -> int:
    p = min(max(p, _P_MIN), _P_MAX)
    return int(round(math.log((1 - p) / p) * WEIGHT_SCALE)) * 2


def _xor(p: float, q: float) -> float:
    return p * (1 - q) + q * (1 - p)


@dataclass(frozen=True)
class _MatchingGraph:
    """Graphlike view of a decomposed DEM plus the hyperedge structure correlated matching needs."""

    num_detectors: int
    edges: list                 # (u, v, frame_mask); v == num_detectors is the boundary
    p_edge: np.ndarray          # total probability of each edge (all mechanisms it appears in)
    p_pure: np.ndarray          # probability of the mechanisms that are exactly this edge
    pairs: dict                 # (a, b) -> probability of the hyperedges decomposed as a ^ b (both orders)
    conditional: dict           # a -> [(b, q_{b|a})]: probability of b given a was used

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> "_MatchingGraph":
        nd = dem.num_detectors
        index, edges, p_edge, p_pure, pairs = {}, [], [], [], {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            comps = [[]]
            for t in inst.targets_copy():
                if t.is_separator():
                    comps.append([])
                else:
                    comps[-1].append(t)
            ids = []
            for comp in comps:
                dets = sorted(t.val for t in comp if t.is_relative_detector_id())
                frame = sum(1 << t.val for t in comp if t.is_logical_observable_id())
                if not dets:
                    continue
                if len(dets) > 2:
                    raise ValueError("DEM component with more than two detectors; decompose_errors is required")
                key = (dets[0], dets[1] if len(dets) == 2 else nd, frame)
                if key not in index:
                    index[key] = len(edges)
                    edges.append(key)
                    p_edge.append(0.0)
                    p_pure.append(0.0)
                i = index[key]
                ids.append(i)
                p_edge[i] = _xor(p_edge[i], p)
            if len(ids) == 1:
                p_pure[ids[0]] = _xor(p_pure[ids[0]], p)
            elif len(ids) == 2:
                a, b = ids
                for x, y in ((a, b), (b, a)):
                    pairs[(x, y)] = _xor(pairs.get((x, y), 0.0), p)
        conditional = {}
        for (a, b), pab in pairs.items():
            conditional.setdefault(a, []).append((b, min(pab / max(p_edge[a], 1e-12), _P_MAX)))
        return cls(nd, edges, np.asarray(p_edge), np.asarray(p_pure), pairs, conditional)


class _Member:
    """One two-pass correlated matcher with its own perturbed pass-1, pass-2 and conditional probabilities."""

    def __init__(self, graph: _MatchingGraph, rng: np.random.Generator, alphas) -> None:
        import fusion_blossom as fb

        a1, a2, a3 = alphas
        n = len(graph.edges)
        p1 = graph.p_edge * rng.uniform(1 - a1, 1 + a1, n)
        self._p2 = graph.p_edge * rng.uniform(1 - a2, 1 + a2, n)
        self._cond = {
            a: [(b, q * rng.uniform(1 - a3, 1 + a3)) for b, q in lst]
            for a, lst in graph.conditional.items()
        }
        vb = graph.num_detectors
        self._pass1 = fb.SolverSerial(fb.SolverInitializer(
            vb + 1, [(u, v, _weight(p)) for (u, v, _), p in zip(graph.edges, p1)], [vb]))
        self._pass2 = fb.SolverSerial(fb.SolverInitializer(
            vb + 1, [(u, v, _weight(p)) for (u, v, _), p in zip(graph.edges, self._p2)], [vb]))
        self._fb = fb

    def decode(self, defects: list) -> list:
        """Return the matched edge indices of the second pass."""
        fb = self._fb
        self._pass1.solve(fb.SyndromePattern(defect_vertices=defects))
        used = self._pass1.subgraph()
        self._pass1.clear()
        reweight = {}
        for e in used:
            for e2, q in self._cond.get(e, ()):
                if q > reweight.get(e2, 0.0):
                    reweight[e2] = q
        overrides = [(e2, _weight(max(q, self._p2[e2]))) for e2, q in reweight.items()]
        self._pass2.solve(fb.SyndromePattern(defect_vertices=defects, dynamic_weights=overrides))
        matched = self._pass2.subgraph()
        self._pass2.clear()
        return matched


class HarmonyDecoder:
    """Google's Harmony recipe: 51 perturbed two-pass correlated matchers, most-likely-error pooling."""

    name = "harmony"
    ENSEMBLE_SIZE = 51
    ALPHAS = (1.0, 0.8, 0.5)   # pass-1 edges, pass-2 edges, conditional reweights (arXiv:2401.12434)
    SEED = 20260908
    UNEXPLAINED = 60.0         # log-odds cost of an edge that only exists inside hyperedges yet went unpaired

    def __init__(self, graph: _MatchingGraph, members: list, decomposition, decomposition_weights: np.ndarray,
                 num_observables: int) -> None:
        self._graph = graph
        self._members = members
        self._decomp = decomposition
        self._decomp_w = decomposition_weights
        self._frames = np.asarray([e[2] for e in graph.edges], dtype=np.int64)
        self._num_observables = num_observables

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> "HarmonyDecoder":
        import fusion_blossom as fb

        graph = _MatchingGraph.from_dem(dem)
        rng = np.random.default_rng(cls.SEED)
        members = [_Member(graph, rng, cls.ALPHAS) for _ in range(cls.ENSEMBLE_SIZE)]
        # Edge-decomposition graph (unperturbed): vertices are matching-graph edges, an edge joins
        # two of them that combine into a hyperedge, and a boundary edge explains one as a pure edge.
        n = len(graph.edges)
        dec_edges, dec_w = [], []
        for (a, b), pab in graph.pairs.items():
            if a < b:
                dec_edges.append((a, b, _weight(pab)))
                dec_w.append(math.log((1 - min(max(pab, _P_MIN), _P_MAX)) / min(max(pab, _P_MIN), _P_MAX)))
        for a in range(n):
            pp = graph.p_pure[a]
            w = math.log((1 - min(pp, _P_MAX)) / min(pp, _P_MAX)) if pp > 0 else cls.UNEXPLAINED
            dec_edges.append((a, n, int(round(w * WEIGHT_SCALE)) * 2))
            dec_w.append(w)
        decomposition = fb.SolverSerial(fb.SolverInitializer(n + 1, dec_edges, [n]))
        return cls(graph, members, decomposition, np.asarray(dec_w), dem.num_observables)

    def _neg_log_likelihood(self, matched: list) -> float:
        if not matched:
            return 0.0
        self._decomp.solve(self._fb_pattern(matched))
        chosen = self._decomp.subgraph()
        self._decomp.clear()
        return float(self._decomp_w[chosen].sum())

    def _fb_pattern(self, defects):
        import fusion_blossom as fb

        return fb.SyndromePattern(defect_vertices=list(defects))

    def decode_batch(self, detectors: np.ndarray) -> DecodeResult:
        detectors = np.ascontiguousarray(detectors, dtype=np.uint8)
        shots = detectors.shape[0]
        masks = np.zeros(shots, dtype=np.int64)
        start = time.perf_counter()
        for i in range(shots):
            defects = np.flatnonzero(detectors[i]).tolist()
            if not defects:
                continue
            best, best_mask = math.inf, 0
            for member in self._members:
                matched = member.decode(defects)
                nll = self._neg_log_likelihood(matched)
                if nll < best:
                    best = nll
                    best_mask = int(np.bitwise_xor.reduce(self._frames[matched])) if matched else 0
            masks[i] = best_mask
        seconds = time.perf_counter() - start
        predictions = ((masks[:, None] >> np.arange(self._num_observables)) & 1).astype(bool)
        return DecodeResult(predictions=predictions, seconds=seconds)


class HarmonyLiteDecoder:
    """Majority vote over ``ENSEMBLE_SIZE`` PyMatching correlated matchers with log-normally perturbed DEMs."""

    name = "harmony-lite"
    ENSEMBLE_SIZE = 51
    LOG_SIGMA = 1.0         # std of log(factor) applied to every DEM error probability
    SEED = 20260908         # perturbations are deterministic per DEM

    def __init__(self, members: list[CorrelatedPyMatchingDecoder]) -> None:
        self._members = members

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> "HarmonyLiteDecoder":
        flat = dem.flattened()
        errors = [(inst.args_copy()[0], inst.targets_copy()) for inst in flat if inst.type == "error"]
        others = [inst for inst in flat if inst.type != "error"]
        rng = np.random.default_rng(cls.SEED)
        members = [CorrelatedPyMatchingDecoder.from_dem(dem)]
        for _ in range(cls.ENSEMBLE_SIZE - 1):
            factors = np.exp(rng.normal(0.0, cls.LOG_SIGMA, size=len(errors)))
            perturbed = stim.DetectorErrorModel()
            for (p, targets), f in zip(errors, factors):
                perturbed.append("error", [float(min(max(p * f, 1e-12), 0.5))], targets)
            for inst in others:
                perturbed.append(inst)
            members.append(CorrelatedPyMatchingDecoder.from_dem(perturbed))
        return cls(members)

    def decode_batch(self, detectors: np.ndarray) -> DecodeResult:
        detectors = np.ascontiguousarray(detectors, dtype=np.uint8)
        start = time.perf_counter()
        votes = None
        for member in self._members:
            preds = member._matching.decode_batch(detectors, enable_correlations=True)
            votes = preds.astype(np.uint16) if votes is None else votes + preds
        predictions = votes * 2 > len(self._members)
        seconds = time.perf_counter() - start
        return DecodeResult(predictions=predictions, seconds=seconds)
