"""
Phase 4 Runtime ONNX Neural Seam Matcher (`core_engine.ml.neural_matcher`).

Wraps `models/seam_gnn.onnx` via `OnnxSeamScorer` (`onnxruntime`) to score
candidate boundary intervals across panels in <50 ms and extract calibrated
seam pairs compatible with `GarmentAssembly` / `AssemblyContext`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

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

    def match_assembly(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        *,
        threshold: Optional[float] = None,
        include_self_seams: bool = True,
        clear_existing: bool = True,
    ) -> List[SeamIntervalPair]:
        """Populate `assembly.seams` and `context.seam_intervals` from neural seam matches."""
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
    "DEFAULT_SEAM_GNN_ONNX_PATH",
    "NeuralSeamCandidate",
    "NeuralSeamMatcher",
    "load_default_seam_scorer",
]
