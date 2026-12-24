"""
Phase 4/5 Runtime ONNX Neural Seam Matcher (`core_engine.ml.neural_matcher`).

Wraps `models/seam_gnn.onnx` via `OnnxSeamScorer` (`onnxruntime`) to score
candidate boundary intervals across panels in <50 ms, decode AutoSew Eq. 6
symmetrized multi-edge candidates, calibrate seam confidences, and drive
neuro-symbolic `SeamMatcher` fusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

from core_engine.geometry.curves import ContourParam, build_panel_contour
from core_engine.geometry.segmentation import BoundaryInterval
from core_engine.ir import (
    AssemblyContext,
    FoldSpec,
    GarmentAssembly,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
)

from .features_24d import EdgeFeatureVector, extract_interval_features_24d
from .scorer import OnnxSeamScorer, SeamScorer, SinkhornGeometricScorer

DEFAULT_SEAM_GNN_ONNX_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "seam_gnn.onnx"
)

DEFAULT_MULTI_EDGE_THRESHOLD: float = 0.40
DEFAULT_PRIMARY_THRESHOLD: float = 0.35
DEFAULT_DUSTBIN_ALPHA: float = 0.65


@dataclass
class NeuralSeamCandidate:
    """Single scored seam candidate between two boundary intervals."""

    panel_a: str
    interval_index_a: int
    start_param_a: float
    end_param_a: float
    panel_b: str
    interval_index_b: int
    start_param_b: float
    end_param_b: float
    probability: float
    is_multi_edge: bool = False
    group_key: Optional[str] = None
    dustbin_slack: float = 0.0


@dataclass
class Eq6DecodedEdge:
    """Per-edge Eq. 6 symmetrized decoding output."""

    edge_index: int
    panel_id: str
    interval_index: int
    primary_partner: Optional[int]
    partner_indices: List[int] = field(default_factory=list)
    partner_probs: Dict[int, float] = field(default_factory=dict)
    dustbin_slack: float = 0.0
    is_multi_edge: bool = False
    is_composite_unsplit: bool = False


def symmetrize_probability_matrix(probs: np.ndarray) -> np.ndarray:
    """
    Apply AutoSew Eq. 6 symmetrization `P' = 0.5 * (P + P^T)` on a square
    `(M, M)` compatibility matrix with zero diagonal and `[0, 1]` clipping.
    """
    mat = np.asarray(probs, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(
            f"symmetrize_probability_matrix requires a square 2D matrix, got {mat.shape}"
        )
    if mat.shape[0] == 0:
        return mat.copy()
    sym = 0.5 * (mat + mat.T)
    np.fill_diagonal(sym, 0.0)
    return np.clip(sym, 0.0, 1.0)


def calibrate_seam_confidence(
    raw_prob: float,
    *,
    dustbin_slack: float = 0.0,
    rescore_prob: Optional[float] = None,
    length_ratio_diff: float = 0.0,
    semantic_match: Optional[bool] = None,
    is_multi_edge: bool = False,
) -> float:
    """
    Calibrate Sinkhorn / EdgeSeamGNN raw probabilities into `[0.0, 0.99]`
    aligned with `compute_confidence_triage` thresholds (`high >= 0.80`,
    `medium >= 0.60`, `low < 0.60`).

    Monotonic in `effective_prob = max(raw_prob, rescore_prob)`.
    """
    raw_p = max(0.0, min(1.0, float(raw_prob)))
    if rescore_prob is not None:
        res_p = max(0.0, min(1.0, float(rescore_prob)))
        effective = max(raw_p, res_p)
    else:
        effective = raw_p

    if effective <= 0.0 or not math.isfinite(effective):
        return 0.0

    slack = max(0.0, min(1.0, float(dustbin_slack)))
    odds = effective / max(effective + max(slack, 0.05), 1e-6)
    sig = 1.0 / (1.0 + math.exp(-7.5 * (effective - 0.36)))
    base = 0.55 * sig + 0.45 * odds
    if effective < 0.25:
        base *= effective / 0.25

    len_diff = max(0.0, float(length_ratio_diff))
    if semantic_match is True:
        base += 0.06 if len_diff <= 0.15 else 0.03
    elif semantic_match is False:
        base -= 0.08

    if is_multi_edge and effective >= DEFAULT_MULTI_EDGE_THRESHOLD:
        base += 0.03

    if len_diff > 0.35:
        base -= min(0.18, 0.12 + 0.15 * (len_diff - 0.35))

    return round(max(0.0, min(0.99, base)), 4)


def load_default_seam_scorer(
    model_path: Optional[Union[str, Path]] = None,
    *,
    fallback_to_sinkhorn: bool = True,
    providers: Optional[Sequence[str]] = None,
) -> SeamScorer:
    """
    Load the default trained `EdgeSeamGNN` ONNX model via `OnnxSeamScorer`.

    Falls back to `SinkhornGeometricScorer` if the ONNX artifact is not present
    and `fallback_to_sinkhorn=True`.
    """
    resolved = Path(model_path) if model_path is not None else DEFAULT_SEAM_GNN_ONNX_PATH
    if resolved.is_file():
        return OnnxSeamScorer(
            resolved,
            providers=providers,
            input_mode="auto",
        )
    if fallback_to_sinkhorn:
        return SinkhornGeometricScorer()
    raise FileNotFoundError(f"Default ONNX seam scorer not found: {resolved}")


def _resolve_segment_for_interval(contour: ContourParam, start_p: float, end_p: float) -> int:
    lo, hi = min(start_p, end_p), max(start_p, end_p)
    best_seg = 0
    best_overlap = -1.0
    for seg_idx, (s0, s1) in contour.segment_param_ranges.items():
        ov = min(hi, s1) - max(lo, s0)
        if ov > best_overlap:
            best_overlap = ov
            best_seg = seg_idx
    return best_seg


def _split_edge_feature_proportionally(
    edge: EdgeFeatureVector,
    target_lengths: Sequence[float],
    contour: Optional[ContourParam] = None,
    panel: Optional[PanelIR] = None,
    context: Optional[AssemblyContext] = None,
) -> List[EdgeFeatureVector]:
    """
    Split an unsplit `EdgeFeatureVector` into `K` proportional sub-vectors
    (using exact contour geometry when `contour` and `panel` are available, or
    analytic 24-D scaling when operating on feature vectors alone).
    """
    k = len(target_lengths)
    if k <= 1:
        return [edge]

    tot_w = sum(max(1e-3, float(w)) for w in target_lengths)
    s_p = edge.start_param
    e_p = edge.end_param
    wraps = s_p > e_p
    span = (1.0 - s_p) + e_p if wraps else (e_p - s_p)

    if contour is not None and panel is not None and span > 1e-9:
        sub_ivs: List[BoundaryInterval] = []
        acc = 0.0
        prev_off = 0.0
        for idx_k, w in enumerate(target_lengths):
            acc += max(1e-3, float(w))
            next_off = span if idx_k == k - 1 else span * (acc / tot_w)
            ps = (s_p + prev_off) % 1.0 if wraps else (s_p + prev_off)
            pe = (s_p + next_off) % 1.0 if wraps else (s_p + next_off)
            if wraps and abs(pe) <= 1e-8 and next_off > prev_off:
                pe = 1.0
            crosses = ps > pe + 1e-6
            sub_ivs.append(
                BoundaryInterval(
                    panel_id=edge.panel_id,
                    start_param=ps,
                    end_param=pe,
                    length_mm=contour.interval_length_mm(ps, pe, wrap=crosses),
                    mean_curvature=contour.mean_signed_curvature(ps, pe, wrap=crosses),
                    is_closed_loop=False,
                )
            )
            prev_off = next_off
        return extract_interval_features_24d(panel, context, sub_ivs)

    # Analytic fallback on 24-D feature vector directly
    orig_len = max(float(edge.vector[0]), 1e-3)
    orig_perim = orig_len / max(float(edge.vector[2]), 1e-4)
    out: List[EdgeFeatureVector] = []
    acc = 0.0
    prev_off = 0.0
    for idx_k, w in enumerate(target_lengths):
        frac = max(1e-3, float(w)) / tot_w
        acc += max(1e-3, float(w))
        next_off = span if idx_k == k - 1 else span * (acc / tot_w)
        ps = (s_p + prev_off) % 1.0 if wraps else (s_p + prev_off)
        pe = (s_p + next_off) % 1.0 if wraps else (s_p + next_off)
        if pe < ps:
            pe = 1.0
        vec = edge.vector.copy()
        sub_len = orig_len * frac
        vec[0] = sub_len
        vec[1] = math.log1p(sub_len)
        vec[2] = float(np.clip(sub_len / max(orig_perim, 1.0), 0.0, 1.0))
        vec[3] = min(sub_len, float(edge.vector[3]) * frac)
        out.append(
            EdgeFeatureVector(
                panel_id=edge.panel_id,
                interval_index=edge.interval_index * 100 + idx_k,
                start_param=max(0.0, min(1.0, ps)),
                end_param=max(0.0, min(1.0, pe)),
                vector=vec,
                feature_names=edge.feature_names,
            )
        )
        prev_off = next_off
    return out


class NeuralSeamMatcher:
    """
    Runtime ONNX seam compatibility scorer & assembly seam matcher backed by
    `EdgeSeamGNN` (`models/seam_gnn.onnx`) via `OnnxSeamScorer`.
    """

    def __init__(
        self,
        scorer: Optional[SeamScorer] = None,
        *,
        model_path: Optional[Union[str, Path]] = None,
        fallback_to_sinkhorn: bool = True,
        providers: Optional[Sequence[str]] = None,
        default_threshold: float = 0.50,
    ) -> None:
        if scorer is not None:
            self.scorer: SeamScorer = scorer
        else:
            self.scorer = load_default_seam_scorer(
                model_path=model_path,
                fallback_to_sinkhorn=fallback_to_sinkhorn,
                providers=providers,
            )
        self.default_threshold = float(default_threshold)
        self.last_latency_ms: float = 0.0

    @property
    def using_onnx(self) -> bool:
        return isinstance(self.scorer, OnnxSeamScorer)

    def score_feature_pair(
        self,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
    ) -> np.ndarray:
        """Score pre-extracted 24-D edge features, masking exact self-interval pairs."""
        t0 = time.perf_counter()
        probs = self.scorer.score_pair_matrix(edges_a, edges_b)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        out = np.asarray(probs, dtype=np.float64).copy()
        for i, ea in enumerate(edges_a):
            for j, eb in enumerate(edges_b):
                if ea.panel_id == eb.panel_id and ea.interval_index == eb.interval_index:
                    out[i, j] = 0.0
        return np.clip(out, 0.0, 1.0)

    def score_panels(
        self,
        panel_a: PanelIR,
        panel_b: PanelIR,
        context: Optional[AssemblyContext] = None,
        *,
        intervals_a: Optional[Sequence[BoundaryInterval]] = None,
        intervals_b: Optional[Sequence[BoundaryInterval]] = None,
    ) -> Tuple[np.ndarray, List[EdgeFeatureVector], List[EdgeFeatureVector]]:
        """Extract 24-D features for both panels and return `(probs, edges_a, edges_b)`."""
        edges_a = extract_interval_features_24d(panel_a, context, intervals_a)
        edges_b = (
            edges_a
            if (panel_a.panel_id == panel_b.panel_id and intervals_a is None and intervals_b is None)
            else extract_interval_features_24d(panel_b, context, intervals_b)
        )
        probs = self.score_feature_pair(edges_a, edges_b)
        return (probs, edges_a, edges_b)

    def match_panel_pair(
        self,
        panel_a: PanelIR,
        panel_b: PanelIR,
        context: Optional[AssemblyContext] = None,
        *,
        intervals_a: Optional[Sequence[BoundaryInterval]] = None,
        intervals_b: Optional[Sequence[BoundaryInterval]] = None,
        threshold: Optional[float] = None,
    ) -> List[NeuralSeamCandidate]:
        """Extract high-confidence 1:1 bipartite seam matches between two panels."""
        probs, edges_a, edges_b = self.score_panels(
            panel_a,
            panel_b,
            context,
            intervals_a=intervals_a,
            intervals_b=intervals_b,
        )
        thresh = self.default_threshold if threshold is None else float(threshold)
        return self._extract_bipartite_candidates(
            probs,
            edges_a,
            edges_b,
            same_panel=(panel_a.panel_id == panel_b.panel_id),
            threshold=thresh,
        )

    @staticmethod
    def _extract_bipartite_candidates(
        probs: np.ndarray,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
        *,
        same_panel: bool,
        threshold: float,
    ) -> List[NeuralSeamCandidate]:
        na, nb = probs.shape
        if na == 0 or nb == 0:
            return []

        candidates: List[NeuralSeamCandidate] = []
        if same_panel:
            # Upper-triangular greedy 1:1 matching for self-seams (e.g. sleeve underarm)
            pairs: List[Tuple[float, int, int]] = []
            for i in range(na):
                for j in range(i + 1, nb):
                    p = 0.5 * (float(probs[i, j]) + float(probs[j, i]))
                    if p >= threshold:
                        pairs.append((p, i, j))
            pairs.sort(key=lambda item: item[0], reverse=True)
            used: Set[int] = set()
            for p, i, j in pairs:
                if i in used or j in used:
                    continue
                used.add(i)
                used.add(j)
                ea, eb = edges_a[i], edges_b[j]
                candidates.append(
                    NeuralSeamCandidate(
                        panel_a=ea.panel_id,
                        interval_index_a=ea.interval_index,
                        start_param_a=ea.start_param,
                        end_param_a=ea.end_param,
                        panel_b=eb.panel_id,
                        interval_index_b=eb.interval_index,
                        start_param_b=eb.start_param,
                        end_param_b=eb.end_param,
                        probability=p,
                    )
                )
            return candidates

        cost = 1.0 - probs
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            p = float(probs[r, c])
            if p >= threshold:
                ea, eb = edges_a[r], edges_b[c]
                candidates.append(
                    NeuralSeamCandidate(
                        panel_a=ea.panel_id,
                        interval_index_a=ea.interval_index,
                        start_param_a=ea.start_param,
                        end_param_a=ea.end_param,
                        panel_b=eb.panel_id,
                        interval_index_b=eb.interval_index,
                        start_param_b=eb.start_param,
                        end_param_b=eb.end_param,
                        probability=p,
                    )
                )
        candidates.sort(key=lambda item: item.probability, reverse=True)
        return candidates

    def score_assembly(
        self,
        assembly: GarmentAssembly,
        context: Optional[AssemblyContext] = None,
        *,
        threshold: Optional[float] = None,
        include_self_seams: bool = True,
    ) -> List[NeuralSeamCandidate]:
        """
        Score all unordered panel pairs across `assembly` and return globally
        non-overlapping 1:1 seam candidates above `threshold`.
        """
        thresh = self.default_threshold if threshold is None else float(threshold)
        panels = assembly.panels
        if not panels:
            return []

        t0 = time.perf_counter()
        feats_by_pid: Dict[str, List[EdgeFeatureVector]] = {
            p.panel_id: extract_interval_features_24d(p, context) for p in panels
        }

        all_cands: List[NeuralSeamCandidate] = []
        n = len(panels)
        for i in range(n):
            pa = panels[i]
            fa = feats_by_pid[pa.panel_id]
            if not fa:
                continue
            start_j = i if include_self_seams else i + 1
            for j in range(start_j, n):
                pb = panels[j]
                fb = feats_by_pid[pb.panel_id]
                if not fb:
                    continue
                probs = self.scorer.score_pair_matrix(fa, fb)
                if i == j:
                    np.fill_diagonal(probs, 0.0)
                cands = self._extract_bipartite_candidates(
                    probs,
                    fa,
                    fb,
                    same_panel=(i == j),
                    threshold=thresh,
                )
                all_cands.extend(cands)

        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        # Global greedy 1:1 conflict resolution (each boundary interval matched at most once)
        all_cands.sort(key=lambda c: c.probability, reverse=True)
        used_edges: Set[Tuple[str, int]] = set()
        selected: List[NeuralSeamCandidate] = []
        for cand in all_cands:
            ka = (cand.panel_a, cand.interval_index_a)
            kb = (cand.panel_b, cand.interval_index_b)
            if ka in used_edges or kb in used_edges:
                continue
            used_edges.add(ka)
            used_edges.add(kb)
            selected.append(cand)
        return selected

    def score_assembly_matrix(
        self,
        assembly: GarmentAssembly,
        context: Optional[AssemblyContext] = None,
        *,
        include_self_seams: bool = True,
        excluded_edge_keys: Optional[Set[Tuple[str, int]]] = None,
    ) -> Tuple[np.ndarray, List[EdgeFeatureVector], Dict[str, ContourParam], Dict[str, PanelIR]]:
        """
        Score all edges across `assembly` into a global `(M, M)` symmetrized
        probability matrix `P_sym = 0.5 * (P + P^T)` (AutoSew Eq. 6).
        """
        panels = assembly.panels
        if not panels:
            return (np.zeros((0, 0), dtype=np.float64), [], {}, {})

        t0 = time.perf_counter()
        contours: Dict[str, ContourParam] = {}
        panel_map: Dict[str, PanelIR] = {}
        feats_by_pid: Dict[str, List[EdgeFeatureVector]] = {}
        all_edges: List[EdgeFeatureVector] = []
        slices_by_pid: Dict[str, slice] = {}

        for p in panels:
            panel_map[p.panel_id] = p
            contours[p.panel_id] = build_panel_contour(
                p, context.panel_curves.get(p.panel_id) if context else None
            )
            raw_feats = extract_interval_features_24d(p, context)
            if excluded_edge_keys:
                raw_feats = [
                    ef for ef in raw_feats if (ef.panel_id, ef.interval_index) not in excluded_edge_keys
                ]
            feats_by_pid[p.panel_id] = raw_feats
            start_idx = len(all_edges)
            all_edges.extend(raw_feats)
            slices_by_pid[p.panel_id] = slice(start_idx, len(all_edges))

        m_tot = len(all_edges)
        p_raw = np.zeros((m_tot, m_tot), dtype=np.float64)
        n = len(panels)

        for i in range(n):
            pa = panels[i]
            fa = feats_by_pid[pa.panel_id]
            if not fa:
                continue
            sa = slices_by_pid[pa.panel_id]
            start_j = i if include_self_seams else i + 1
            for j in range(start_j, n):
                pb = panels[j]
                fb = feats_by_pid[pb.panel_id]
                if not fb:
                    continue
                sb = slices_by_pid[pb.panel_id]
                mat_ab = np.asarray(self.scorer.score_pair_matrix(fa, fb), dtype=np.float64)
                if i == j:
                    np.fill_diagonal(mat_ab, 0.0)
                    p_raw[sa, sb] = mat_ab
                else:
                    mat_ba = np.asarray(self.scorer.score_pair_matrix(fb, fa), dtype=np.float64)
                    p_raw[sa, sb] = mat_ab
                    p_raw[sb, sa] = mat_ba

        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        p_sym = symmetrize_probability_matrix(p_raw)
        return (p_sym, all_edges, contours, panel_map)

    def decode_eq6_candidates(
        self,
        assembly: Optional[GarmentAssembly] = None,
        context: Optional[AssemblyContext] = None,
        *,
        probs_matrix: Optional[np.ndarray] = None,
        edges: Optional[Sequence[EdgeFeatureVector]] = None,
        multi_edge_threshold: float = DEFAULT_MULTI_EDGE_THRESHOLD,
        primary_threshold: float = DEFAULT_PRIMARY_THRESHOLD,
        dustbin_alpha: float = DEFAULT_DUSTBIN_ALPHA,
        recover_composites: bool = True,
        include_self_seams: bool = True,
        excluded_edge_keys: Optional[Set[Tuple[str, int]]] = None,
    ) -> Dict[str, Any]:
        """
        Decode AutoSew Eq. 6 symmetrized multi-edge candidates (`P' = 0.5*(P + P^T)`):
          - Retains argmax partner `i*` if `P'[i*, j] >= max(primary_threshold, dustbin_alpha * d_j)`
          - Retains all additional multi-edge partners `i != i*` with `P'[i, j] >= multi_edge_threshold`
          - Recovers composite unsplit 1:N / M:N candidates where an unsplit edge's length
            matches the sum of `K >= 2` partner edges and split re-scoring succeeds.
        """
        contours: Dict[str, ContourParam] = {}
        panel_map: Dict[str, PanelIR] = {}

        if probs_matrix is not None and edges is not None:
            p_sym = symmetrize_probability_matrix(probs_matrix)
            edge_list = list(edges)
            if not include_self_seams:
                for u in range(len(edge_list)):
                    for v in range(u + 1, len(edge_list)):
                        if edge_list[u].panel_id == edge_list[v].panel_id:
                            p_sym[u, v] = 0.0
                            p_sym[v, u] = 0.0
        elif assembly is not None:
            p_sym, edge_list, contours, panel_map = self.score_assembly_matrix(
                assembly,
                context,
                include_self_seams=include_self_seams,
                excluded_edge_keys=excluded_edge_keys,
            )
        else:
            raise ValueError("Provide either (assembly) or both (probs_matrix, edges)")

        m = len(edge_list)
        if m == 0:
            return {
                "sym_matrix": p_sym,
                "dustbin_slack": np.zeros((0,), dtype=np.float64),
                "edges": [],
                "decoded_edges": [],
                "candidates": [],
                "composite_groups": [],
            }

        row_sums = np.sum(p_sym, axis=1)
        dustbin_slack = np.maximum(0.0, 1.0 - row_sums)

        decoded_edges: List[Eq6DecodedEdge] = []
        retained_pairs: Dict[Tuple[int, int], float] = {}
        multi_edge_nodes: Set[int] = set()

        for j in range(m):
            row = p_sym[j]
            d_j = float(dustbin_slack[j])
            gate = max(float(primary_threshold), float(dustbin_alpha) * d_j)
            i_star = int(np.argmax(row)) if m > 1 else None
            p_star = float(row[i_star]) if i_star is not None else 0.0

            partners: List[int] = []
            partner_probs: Dict[int, float] = {}
            primary_idx: Optional[int] = None

            if i_star is not None and i_star != j and p_star >= gate:
                primary_idx = i_star
                partners.append(i_star)
                partner_probs[i_star] = p_star

            for i in range(m):
                if i == j or i == primary_idx:
                    continue
                p_ij = float(row[i])
                if p_ij >= float(multi_edge_threshold):
                    partners.append(i)
                    partner_probs[i] = p_ij

            is_multi = len(partners) >= 2
            if is_multi:
                multi_edge_nodes.add(j)

            for p_idx in partners:
                u_key = (min(j, p_idx), max(j, p_idx))
                retained_pairs[u_key] = max(retained_pairs.get(u_key, 0.0), float(row[p_idx]))

            ej = edge_list[j]
            decoded_edges.append(
                Eq6DecodedEdge(
                    edge_index=j,
                    panel_id=ej.panel_id,
                    interval_index=ej.interval_index,
                    primary_partner=primary_idx,
                    partner_indices=partners,
                    partner_probs=partner_probs,
                    dustbin_slack=d_j,
                    is_multi_edge=is_multi,
                )
            )

        # Composite unsplit 1:N / M:N recovery
        composite_groups: List[Dict[str, Any]] = []
        if recover_composites and m >= 3:
            for a_idx, ea in enumerate(edge_list):
                len_a = float(ea.vector[0])
                if len_a <= 1e-3:
                    continue

                # Candidate partner edges on other panels
                dec_a = decoded_edges[a_idx]
                other_partners = [
                    b_idx
                    for b_idx in dec_a.partner_indices
                    if edge_list[b_idx].panel_id != ea.panel_id
                ]
                # Also consider shorter high-affinity edges if Eq. 6 alone yielded < 2 partners
                if len(other_partners) < 2:
                    extra = [
                        b_idx
                        for b_idx in range(m)
                        if edge_list[b_idx].panel_id != ea.panel_id
                        and float(edge_list[b_idx].vector[0]) < 0.85 * len_a
                        and float(p_sym[a_idx, b_idx]) >= 0.12
                        and b_idx not in other_partners
                    ]
                    extra.sort(key=lambda idx: float(p_sym[a_idx, idx]), reverse=True)
                    pool = other_partners + extra[:6]
                else:
                    pool = list(other_partners)

                if len(pool) < 2:
                    continue

                # Find best subset of size 2..min(4, len(pool)) whose lengths sum to len_a
                pool = sorted(pool, key=lambda idx: float(p_sym[a_idx, idx]), reverse=True)[:6]
                best_subset: Optional[Tuple[int, ...]] = None
                best_obj = -float("inf")
                best_diff = 1.0

                import itertools

                for k_size in range(2, min(4, len(pool)) + 1):
                    for comb in itertools.combinations(pool, k_size):
                        sum_b = sum(float(edge_list[b].vector[0]) for b in comb)
                        diff = abs(sum_b - len_a) / max(len_a, sum_b, 1.0)
                        if diff > 0.32:
                            continue
                        # Prefer distinct panels and high average neural score
                        distinct_panels = len({edge_list[b].panel_id for b in comb})
                        mean_p = sum(float(p_sym[a_idx, b]) for b in comb) / float(k_size)
                        obj = mean_p + 0.15 * (distinct_panels / float(k_size)) - 0.8 * diff
                        if obj > best_obj:
                            best_obj = obj
                            best_subset = comb
                            best_diff = diff

                if best_subset is None:
                    continue

                target_edges = [edge_list[b] for b in best_subset]
                target_lens = [float(te.vector[0]) for te in target_edges]
                sub_feats = _split_edge_feature_proportionally(
                    ea,
                    target_lens,
                    contour=contours.get(ea.panel_id),
                    panel=panel_map.get(ea.panel_id),
                    context=context,
                )
                # Score with full-panel cyclic GNN context when panel has other edges
                panel_a_edges = [e for e in edge_list if e.panel_id == ea.panel_id]
                a_pos = next((idx_e for idx_e, e in enumerate(panel_a_edges) if e.interval_index == ea.interval_index), None)
                if a_pos is not None and len(panel_a_edges) > 1:
                    full_fa = panel_a_edges[:a_pos] + list(sub_feats) + panel_a_edges[a_pos + 1 :]
                    sub_slice = slice(a_pos, a_pos + len(sub_feats))
                else:
                    full_fa = list(sub_feats)
                    sub_slice = slice(0, len(sub_feats))

                rescore_probs: List[float] = []
                for k_t, b_idx in enumerate(best_subset):
                    tb = edge_list[b_idx]
                    panel_b_edges = [e for e in edge_list if e.panel_id == tb.panel_id]
                    b_pos = next((idx_e for idx_e, e in enumerate(panel_b_edges) if e.interval_index == tb.interval_index), 0)
                    mat_full = np.asarray(
                        self.scorer.score_pair_matrix(full_fa, panel_b_edges),
                        dtype=np.float64,
                    )
                    sub_col = mat_full[sub_slice, b_pos]
                    rescore_probs.append(float(np.max(sub_col)) if sub_col.size else 0.0)
                mean_rescore = sum(rescore_probs) / float(len(rescore_probs))

                # Accept composite if either already Eq. 6-retained or rescore confirms match
                all_eq6_retained = all(b in dec_a.partner_indices for b in best_subset)
                if not all_eq6_retained and mean_rescore < float(primary_threshold):
                    continue

                dec_a.is_composite_unsplit = True
                dec_a.is_multi_edge = True
                multi_edge_nodes.add(a_idx)
                gk = f"eq6_comp_{ea.panel_id}_{ea.interval_index}"
                composite_groups.append(
                    {
                        "anchor_edge_idx": a_idx,
                        "anchor_panel_id": ea.panel_id,
                        "anchor_interval_index": ea.interval_index,
                        "target_edge_indices": list(best_subset),
                        "length_ratio_diff": round(best_diff, 4),
                        "rescore_probs": [round(rp, 4) for rp in rescore_probs],
                        "mean_rescore_prob": round(mean_rescore, 4),
                        "group_key": gk,
                    }
                )
                for k, b_idx in enumerate(best_subset):
                    if b_idx not in dec_a.partner_indices:
                        dec_a.partner_indices.append(b_idx)
                    eff_p = max(float(p_sym[a_idx, b_idx]), rescore_probs[k])
                    dec_a.partner_probs[b_idx] = eff_p
                    u_key = (min(a_idx, b_idx), max(a_idx, b_idx))
                    retained_pairs[u_key] = max(retained_pairs.get(u_key, 0.0), eff_p)
                    multi_edge_nodes.add(b_idx)

        # Build deduplicated NeuralSeamCandidate list
        comp_group_by_pair: Dict[Tuple[int, int], str] = {}
        for cg in composite_groups:
            a_i = int(cg["anchor_edge_idx"])
            for b_i in cg["target_edge_indices"]:
                comp_group_by_pair[(min(a_i, b_i), max(a_i, b_i))] = str(cg["group_key"])

        candidates: List[NeuralSeamCandidate] = []
        for (u, v), raw_p in retained_pairs.items():
            ea, eb = edge_list[u], edge_list[v]
            is_multi = (u in multi_edge_nodes) or (v in multi_edge_nodes)
            slack_uv = max(float(dustbin_slack[u]), float(dustbin_slack[v]))
            candidates.append(
                NeuralSeamCandidate(
                    panel_a=ea.panel_id,
                    interval_index_a=ea.interval_index,
                    start_param_a=ea.start_param,
                    end_param_a=ea.end_param,
                    panel_b=eb.panel_id,
                    interval_index_b=eb.interval_index,
                    start_param_b=eb.start_param,
                    end_param_b=eb.end_param,
                    probability=float(raw_p),
                    is_multi_edge=is_multi,
                    group_key=comp_group_by_pair.get((u, v)),
                    dustbin_slack=slack_uv,
                )
            )
        candidates.sort(key=lambda c: c.probability, reverse=True)

        return {
            "sym_matrix": p_sym,
            "dustbin_slack": dustbin_slack,
            "edges": edge_list,
            "decoded_edges": decoded_edges,
            "candidates": candidates,
            "composite_groups": composite_groups,
        }

    def match_assembly_neuro_symbolic(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        *,
        clear_existing: bool = True,
        seam_scorer_mode: Optional[str] = None,
    ) -> List[SeamIntervalPair]:
        """
        Execute full neuro-symbolic M:N seam matching (symbolic darts + shell/lining
        isolation + Eq. 6 neural scoring + neural split prediction + DP alignment +
        confidence calibration).
        """
        from core_engine.semantics.seam_matcher import SeamMatcher

        mode = seam_scorer_mode or ("onnx" if self.using_onnx else "sinkhorn")
        return SeamMatcher().match_assembly(
            assembly,
            context,
            clear_existing=clear_existing,
            neural_matcher=self,
            seam_scorer_mode=mode,
        )

    def match_assembly(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        *,
        threshold: Optional[float] = None,
        include_self_seams: bool = True,
        clear_existing: bool = True,
    ) -> List[SeamIntervalPair]:
        """Populate `assembly.seams` and `context.seam_intervals` from 1:1 neural seam matches."""
        if clear_existing:
            assembly.seams.clear()
            context.seam_intervals.clear()

        contours: Dict[str, ContourParam] = {
            p.panel_id: build_panel_contour(p, context.panel_curves.get(p.panel_id))
            for p in assembly.panels
        }
        selected = self.score_assembly(
            assembly,
            context,
            threshold=threshold,
            include_self_seams=include_self_seams,
        )
        flat_fold = FoldSpec(angle=180, strength=5, is_turned=False)
        emitted: List[SeamIntervalPair] = []

        for idx, cand in enumerate(selected, start=1):
            sid = f"neural_seam_{idx:03d}"
            ca = contours[cand.panel_a]
            cb = contours[cand.panel_b]
            dir_a = True
            dir_b = False if (cand.panel_a == cand.panel_b or ca.winding_sign == cb.winding_sign) else True

            seg_a = _resolve_segment_for_interval(ca, cand.start_param_a, cand.end_param_a)
            seg_b = _resolve_segment_for_interval(cb, cand.start_param_b, cand.end_param_b)

            iv_a = NormalizedInterval(
                panel_id=cand.panel_a,
                start_param=cand.start_param_a,
                end_param=cand.end_param_a,
                direction=dir_a,
            )
            iv_b = NormalizedInterval(
                panel_id=cand.panel_b,
                start_param=cand.end_param_b if not dir_b else cand.start_param_b,
                end_param=cand.start_param_b if not dir_b else cand.end_param_b,
                direction=dir_b,
            )

            ev = [f"neural_seam_prob:{cand.probability:.4f}"]
            assembly.seams.append(
                SeamPair(
                    seam_id=sid,
                    panel_a=cand.panel_a,
                    segment_a=seg_a,
                    panel_b=cand.panel_b,
                    segment_b=seg_b,
                    direction_a=dir_a,
                    direction_b=dir_b,
                    seam_type="outline_outline",
                    confidence=cand.probability,
                    evidence=ev,
                )
            )
            sip = SeamIntervalPair(
                seam_id=sid,
                first=iv_a,
                second=iv_b,
                fold=flat_fold,
                name=f"neural_{cand.panel_a}_{cand.panel_b}_{idx}",
                confidence=cand.probability,
                evidence=ev,
            )
            context.seam_intervals.append(sip)
            emitted.append(sip)

        return emitted


__all__ = [
    "DEFAULT_DUSTBIN_ALPHA",
    "DEFAULT_MULTI_EDGE_THRESHOLD",
    "DEFAULT_PRIMARY_THRESHOLD",
    "DEFAULT_SEAM_GNN_ONNX_PATH",
    "Eq6DecodedEdge",
    "NeuralSeamCandidate",
    "NeuralSeamMatcher",
    "calibrate_seam_confidence",
    "load_default_seam_scorer",
    "symmetrize_probability_matrix",
]
