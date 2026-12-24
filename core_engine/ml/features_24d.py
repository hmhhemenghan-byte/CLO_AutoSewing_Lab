"""
AutoSew-inspired 24-D geometric boundary interval feature extraction and
pairwise seam compatibility tensor construction (Phase 3 Tier-2 ML).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core_engine.geometry.curves import ContourParam, build_panel_contour, signed_area_np
from core_engine.geometry.features import extract_dart_features, extract_panel_anchors
from core_engine.geometry.segmentation import BoundaryInterval, segment_panel_boundaries
from core_engine.ir import AssemblyContext, PanelIR

FEATURE_NAMES_24D: Tuple[str, ...] = (
    "arc_length_mm",
    "log_arc_length",
    "length_ratio_to_perimeter",
    "chord_length_mm",
    "chord_arc_tortuosity",
    "start_tangent_cos",
    "start_tangent_sin",
    "mid_tangent_cos",
    "mid_tangent_sin",
    "end_tangent_cos",
    "end_tangent_sin",
    "mean_signed_curvature",
    "std_signed_curvature",
    "min_signed_curvature",
    "max_signed_curvature",
    "curvature_sign_balance",
    "notch_count",
    "first_notch_ratio",
    "last_notch_ratio",
    "panel_area_log",
    "panel_aspect_ratio",
    "panel_dart_count",
    "interval_centroid_y_ratio",
    "interval_centroid_x_ratio",
)

FEATURE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES_24D)}

PAIR_FEATURE_NAMES: Tuple[str, ...] = (
    "length_diff_ratio",
    "curvature_complementarity",
    "tortuosity_diff",
    "notch_count_match",
    "mirrored_notch_alignment",
    "cosine_tangent_similarity",
    "centroid_y_diff",
    "curvature_abs_diff",
)

PAIR_FEATURE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(PAIR_FEATURE_NAMES)}


@dataclass
class EdgeFeatureVector:
    """24-D geometric feature descriptor for a single boundary interval."""

    panel_id: str
    interval_index: int
    start_param: float
    end_param: float
    vector: np.ndarray
    feature_names: Tuple[str, ...] = FEATURE_NAMES_24D

    def __post_init__(self) -> None:
        if not self.panel_id:
            raise ValueError("EdgeFeatureVector.panel_id must be non-empty")
        if self.interval_index < 0:
            raise ValueError(
                f"EdgeFeatureVector.interval_index must be >= 0, got {self.interval_index}"
            )
        self.start_param = float(self.start_param)
        self.end_param = float(self.end_param)
        if not (math.isfinite(self.start_param) and 0.0 <= self.start_param <= 1.0):
            raise ValueError(
                f"EdgeFeatureVector.start_param must be in [0.0, 1.0], got {self.start_param}"
            )
        if not (math.isfinite(self.end_param) and 0.0 <= self.end_param <= 1.0):
            raise ValueError(
                f"EdgeFeatureVector.end_param must be in [0.0, 1.0], got {self.end_param}"
            )
        arr = np.asarray(self.vector, dtype=np.float64)
        if arr.shape != (len(FEATURE_NAMES_24D),):
            raise ValueError(
                f"EdgeFeatureVector.vector must have shape {(len(FEATURE_NAMES_24D),)}, got {arr.shape}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("EdgeFeatureVector.vector must contain only finite values")
        self.vector = arr
        self.feature_names = tuple(self.feature_names)
        if len(self.feature_names) != len(FEATURE_NAMES_24D):
            raise ValueError(
                f"EdgeFeatureVector.feature_names must have length {len(FEATURE_NAMES_24D)}, "
                f"got {len(self.feature_names)}"
            )

    def feature_map(self) -> Dict[str, float]:
        return {name: float(self.vector[idx]) for idx, name in enumerate(self.feature_names)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "interval_index": int(self.interval_index),
            "start_param": float(self.start_param),
            "end_param": float(self.end_param),
            "vector": [float(v) for v in self.vector.tolist()],
            "feature_names": list(self.feature_names),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EdgeFeatureVector":
        if not isinstance(raw, Mapping):
            raise ValueError(f"EdgeFeatureVector expects a mapping, got {type(raw).__name__}")
        names_raw = raw.get("feature_names", FEATURE_NAMES_24D)
        return cls(
            panel_id=str(raw["panel_id"]),
            interval_index=int(raw["interval_index"]),
            start_param=float(raw["start_param"]),
            end_param=float(raw["end_param"]),
            vector=np.asarray(raw["vector"], dtype=np.float64),
            feature_names=tuple(str(n) for n in names_raw),
        )


def _unit_tangent(dx: float, dy: float) -> Tuple[float, float]:
    norm = math.hypot(dx, dy)
    if norm <= 1e-12:
        return (1.0, 0.0)
    return (dx / norm, dy / norm)


def _interval_tangents(pts: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    if len(pts) < 2:
        return ((1.0, 0.0), (1.0, 0.0), (1.0, 0.0))

    n = len(pts)
    step = min(2, n - 1)
    start_t = _unit_tangent(float(pts[step, 0] - pts[0, 0]), float(pts[step, 1] - pts[0, 1]))
    end_t = _unit_tangent(float(pts[-1, 0] - pts[-1 - step, 0]), float(pts[-1, 1] - pts[-1 - step, 1]))

    mid_idx = n // 2
    lo = max(0, mid_idx - 1)
    hi = min(n - 1, mid_idx + 1)
    if hi == lo:
        mid_t = start_t
    else:
        mid_t = _unit_tangent(float(pts[hi, 0] - pts[lo, 0]), float(pts[hi, 1] - pts[lo, 1]))
    return (start_t, mid_t, end_t)


def _interval_curvature_stats(
    pts: np.ndarray,
    winding_sign: int,
) -> Tuple[float, float, float, float, float]:
    """Return `(mean_k, std_k, min_k, max_k, sign_balance)` from sampled interval points."""
    if len(pts) < 3:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    valid_mask = seg_lens > 1e-8
    if int(np.sum(valid_mask)) < 2:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    vecs = diffs[valid_mask]
    lens = seg_lens[valid_mask]
    v1 = vecs[:-1]
    v2 = vecs[1:]
    l1 = lens[:-1]
    l2 = lens[1:]

    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    angles = np.arctan2(cross, dot)
    ds = np.maximum(0.5 * (l1 + l2), 1e-8)
    kappas = (angles / ds) * float(winding_sign)

    mean_k = float(np.mean(kappas))
    std_k = float(np.std(kappas))
    min_k = float(np.min(kappas))
    max_k = float(np.max(kappas))

    eps = 1e-5
    pos = int(np.sum(kappas > eps))
    neg = int(np.sum(kappas < -eps))
    balance = float(pos - neg) / float(len(kappas))
    return (mean_k, std_k, min_k, max_k, balance)


def _interval_notch_ratios(
    interval: BoundaryInterval,
    projected_panel_notches: Sequence[float],
    tol: float = 1e-4,
) -> List[float]:
    if interval.notch_params:
        raw_params = list(interval.notch_params)
    else:
        raw_params = []
        for p in projected_panel_notches:
            if interval.wraps_origin:
                in_iv = p >= interval.start_param - tol or p <= interval.end_param + tol
            else:
                in_iv = interval.start_param - tol <= p <= interval.end_param + tol
            if in_iv:
                raw_params.append(p)

    if not raw_params:
        return []

    ratios: List[float] = []
    if interval.wraps_origin:
        span = (1.0 - interval.start_param) + interval.end_param
        for p in raw_params:
            d = (p - interval.start_param) if p >= interval.start_param else ((1.0 - interval.start_param) + p)
            r = max(0.0, min(1.0, d / max(span, 1e-9)))
            ratios.append(r)
    else:
        span = interval.end_param - interval.start_param
        for p in raw_params:
            r = max(0.0, min(1.0, (p - interval.start_param) / max(span, 1e-9)))
            ratios.append(r)

    ratios.sort()
    return ratios


def _default_intervals_for_panel(
    panel: PanelIR,
    context: AssemblyContext,
    contour: ContourParam,
) -> List[BoundaryInterval]:
    anchors = extract_panel_anchors(panel, context)
    intervals = segment_panel_boundaries(panel, anchors, contour)
    if len(intervals) < 3 and contour.total_length_mm > 20.0:
        intervals = segment_panel_boundaries(
            panel,
            anchors,
            contour,
            include_notches=True,
            include_curvature_extrema=True,
        )
    if intervals:
        return intervals

    # Fallback: emit one interval per outer segment if contour had no corners
    outer_segs = [seg for seg in panel.segments if not seg.is_internal]
    fallback: List[BoundaryInterval] = []
    for seg in outer_segs:
        if seg.segment_index not in contour.segment_param_ranges:
            continue
        s_p, e_p = contour.segment_param_range(seg.segment_index)
        length_mm = contour.interval_length_mm(s_p, e_p)
        fallback.append(
            BoundaryInterval(
                panel_id=panel.panel_id,
                start_param=s_p,
                end_param=e_p,
                length_mm=length_mm,
                mean_curvature=contour.mean_signed_curvature(s_p, e_p),
            )
        )
    return fallback


def extract_interval_features_24d(
    panel: PanelIR,
    context: Optional[AssemblyContext],
    intervals: Optional[Sequence[BoundaryInterval]] = None,
    *,
    num_samples: int = 33,
) -> List[EdgeFeatureVector]:
    """
    Extract deterministic, finite, normalized 24-D AutoSew-inspired geometric
    feature vectors for each boundary interval on `panel`.
    """
    ctx = context if context is not None else AssemblyContext()
    spans = ctx.panel_curves.get(panel.panel_id)
    contour = build_panel_contour(panel, spans)

    iv_list = (
        list(intervals)
        if intervals is not None
        else _default_intervals_for_panel(panel, ctx, contour)
    )
    if not iv_list:
        return []

    # Panel-level statistics
    total_perim = max(float(contour.total_length_mm), 0.0)
    if len(contour.points) >= 3:
        poly = contour.points[:-1] if (contour.is_closed and len(contour.points) > 3) else contour.points
        panel_area = abs(signed_area_np(poly))
        xs = contour.points[:, 0]
        ys = contour.points[:, 1]
        min_x, max_x = float(np.min(xs)), float(np.max(xs))
        min_y, max_y = float(np.min(ys)), float(np.max(ys))
        bbox_w = max(max_x - min_x, 1e-6)
        bbox_h = max(max_y - min_y, 1e-6)
    elif len(contour.points) > 0:
        panel_area = 0.0
        xs = contour.points[:, 0]
        ys = contour.points[:, 1]
        min_x, max_x = float(np.min(xs)), float(np.max(xs))
        min_y, max_y = float(np.min(ys)), float(np.max(ys))
        bbox_w = max(max_x - min_x, 1e-6)
        bbox_h = max(max_y - min_y, 1e-6)
    else:
        panel_area = 0.0
        min_x = 0.0
        min_y = 0.0
        bbox_w = 1.0
        bbox_h = 1.0

    panel_area_log = math.log1p(max(panel_area, 0.0))
    panel_aspect_ratio = float(np.clip(bbox_w / bbox_h, 1e-3, 1e3))

    internal_shapes = ctx.panel_internal_shapes.get(panel.panel_id, [])
    darts = extract_dart_features(panel, internal_shapes, contour)
    panel_dart_count = float(len(darts))

    projected_panel_notches: List[float] = []
    if panel.notches and contour.total_length_mm > 1e-6:
        for notch in panel.notches:
            n_param, _, _ = contour.project_point(notch.x, notch.y)
            projected_panel_notches.append(n_param)
        projected_panel_notches.sort()

    n_samp = max(5, int(num_samples))
    out: List[EdgeFeatureVector] = []

    for idx, iv in enumerate(iv_list):
        wraps = iv.wraps_origin
        if total_perim > 1e-9:
            arc_len = contour.interval_length_mm(iv.start_param, iv.end_param, wrap=wraps)
            if arc_len <= 1e-9 and iv.length_mm > 0.0:
                arc_len = float(iv.length_mm)
            pts = contour.sample_interval(iv.start_param, iv.end_param, num_samples=n_samp, wrap=wraps)
        else:
            arc_len = max(0.0, float(iv.length_mm))
            pts = np.zeros((0, 2), dtype=np.float64)

        log_arc_len = math.log1p(max(arc_len, 0.0))
        length_ratio = float(np.clip(arc_len / total_perim, 0.0, 1.0)) if total_perim > 1e-9 else 0.0

        if len(pts) >= 2:
            chord_len = float(math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            centroid_x_ratio = float(np.clip((cx - min_x) / bbox_w, 0.0, 1.0))
            centroid_y_ratio = float(np.clip((cy - min_y) / bbox_h, 0.0, 1.0))
        else:
            chord_len = 0.0
            centroid_x_ratio = 0.5
            centroid_y_ratio = 0.5

        tortuosity = float(np.clip(chord_len / arc_len, 0.0, 1.0)) if arc_len > 1e-9 else 1.0

        (st_c, st_s), (md_c, md_s), (en_c, en_s) = _interval_tangents(pts)
        mean_k, std_k, min_k, max_k, sign_bal = _interval_curvature_stats(pts, contour.winding_sign)

        notch_ratios = _interval_notch_ratios(iv, projected_panel_notches)
        notch_count = float(len(notch_ratios))
        first_notch_ratio = notch_ratios[0] if notch_ratios else 0.0
        last_notch_ratio = notch_ratios[-1] if notch_ratios else 0.0

        vec = np.array(
            [
                arc_len,
                log_arc_len,
                length_ratio,
                chord_len,
                tortuosity,
                st_c,
                st_s,
                md_c,
                md_s,
                en_c,
                en_s,
                mean_k,
                std_k,
                min_k,
                max_k,
                sign_bal,
                notch_count,
                first_notch_ratio,
                last_notch_ratio,
                panel_area_log,
                panel_aspect_ratio,
                panel_dart_count,
                centroid_y_ratio,
                centroid_x_ratio,
            ],
            dtype=np.float64,
        )

        out.append(
            EdgeFeatureVector(
                panel_id=panel.panel_id,
                interval_index=idx,
                start_param=max(0.0, min(1.0, float(iv.start_param))),
                end_param=max(0.0, min(1.0, float(iv.end_param))),
                vector=vec,
                feature_names=FEATURE_NAMES_24D,
            )
        )

    return out


def build_pair_feature_matrix(
    edges_a: Sequence[EdgeFeatureVector],
    edges_b: Sequence[EdgeFeatureVector],
) -> np.ndarray:
    """
    Compute pairwise compatibility feature tensor of shape `(Na, Nb, D_pair)`
    between two sequences of 24-D `EdgeFeatureVector`s.

    Channels (`PAIR_FEATURE_NAMES`):
    0. `length_diff_ratio`: `|L_a - L_b| / max(L_a, L_b, 1.0)` in `[0, 1]`
    1. `curvature_complementarity`: `|kappa_a + kappa_b|` (`>= 0`, `0` = exact concave/convex match)
    2. `tortuosity_diff`: `|tort_a - tort_b|` in `[0, 1]`
    3. `notch_count_match`: `1.0 / (1.0 + |n_a - n_b|)` in `(0, 1]` (`1.0` when counts equal)
    4. `mirrored_notch_alignment`: `1.0` for perfect mirrored notch match (`n_a, n_b > 0`),
       `0.5` when both edges have 0 notches, `0.0` when only one edge has notches
    5. `cosine_tangent_similarity`: mid-interval tangent dot product in `[-1, 1]`
    6. `centroid_y_diff`: `|cy_ratio_a - cy_ratio_b|` in `[0, 1]`
    7. `curvature_abs_diff`: `||kappa_a| - |kappa_b||` (`>= 0`)
    """
    na = len(edges_a)
    nb = len(edges_b)
    d_pair = len(PAIR_FEATURE_NAMES)
    if na == 0 or nb == 0:
        return np.zeros((na, nb, d_pair), dtype=np.float64)

    va = np.stack([e.vector for e in edges_a], axis=0)  # (Na, 24)
    vb = np.stack([e.vector for e in edges_b], axis=0)  # (Nb, 24)

    i_len = FEATURE_INDEX["arc_length_mm"]
    i_tort = FEATURE_INDEX["chord_arc_tortuosity"]
    i_mc = FEATURE_INDEX["mid_tangent_cos"]
    i_ms = FEATURE_INDEX["mid_tangent_sin"]
    i_curv = FEATURE_INDEX["mean_signed_curvature"]
    i_nc = FEATURE_INDEX["notch_count"]
    i_fn = FEATURE_INDEX["first_notch_ratio"]
    i_ln = FEATURE_INDEX["last_notch_ratio"]
    i_cy = FEATURE_INDEX["interval_centroid_y_ratio"]

    len_a = va[:, i_len][:, None]
    len_b = vb[:, i_len][None, :]
    length_diff_ratio = np.abs(len_a - len_b) / np.maximum(np.maximum(len_a, len_b), 1.0)

    kappa_a = va[:, i_curv][:, None]
    kappa_b = vb[:, i_curv][None, :]
    curvature_complementarity = np.abs(kappa_a + kappa_b)
    curvature_abs_diff = np.abs(np.abs(kappa_a) - np.abs(kappa_b))

    tort_diff = np.abs(va[:, i_tort][:, None] - vb[:, i_tort][None, :])

    nc_a = va[:, i_nc][:, None]
    nc_b = vb[:, i_nc][None, :]
    notch_count_match = 1.0 / (1.0 + np.abs(nc_a - nc_b))

    fn_a = va[:, i_fn][:, None]
    ln_a = va[:, i_ln][:, None]
    fn_b = vb[:, i_fn][None, :]
    ln_b = vb[:, i_ln][None, :]

    # Opposite-sense traversal aligns first_a <-> (1 - last_b) and last_a <-> (1 - first_b)
    mirror_err = 0.5 * (np.abs(fn_a - (1.0 - ln_b)) + np.abs(ln_a - (1.0 - fn_b)))
    both_have_notches = (nc_a > 0.5) & (nc_b > 0.5)
    neither_has_notches = (nc_a <= 0.5) & (nc_b <= 0.5)
    mirrored_notch_alignment = np.where(
        both_have_notches,
        np.clip(1.0 - mirror_err, 0.0, 1.0),
        np.where(neither_has_notches, 0.5, 0.0),
    )

    cos_sim = (
        va[:, i_mc][:, None] * vb[:, i_mc][None, :]
        + va[:, i_ms][:, None] * vb[:, i_ms][None, :]
    )
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    centroid_y_diff = np.abs(va[:, i_cy][:, None] - vb[:, i_cy][None, :])

    out = np.stack(
        [
            length_diff_ratio,
            curvature_complementarity,
            tort_diff,
            notch_count_match,
            mirrored_notch_alignment,
            cos_sim,
            centroid_y_diff,
            curvature_abs_diff,
        ],
        axis=-1,
    )
    return out.astype(np.float64, copy=False)
