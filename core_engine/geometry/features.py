"""
Geometric anchor extraction along panel contours:
- Sharp corners (`detect_corners`)
- Winding-normalized signed curvature extrema (`detect_curvature_extrema`)
- Notch projection (`project_notches`)
- Internal and boundary-cut V-dart detection (`extract_dart_features`)
- Unified prioritized deduplication (`extract_panel_anchors`)
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import find_peaks

from core_engine.ir import (
    AssemblyContext,
    InternalShape2D,
    NormalizedInterval,
    PanelIR,
)

from .curves import ContourParam, build_internal_shape_param, build_panel_contour

VALID_ANCHOR_KINDS = ("corner", "curvature_extremum", "notch", "dart_mouth", "vertex")
ANCHOR_PRIORITY: Dict[str, int] = {
    "notch": 4,
    "corner": 3,
    "dart_mouth": 2,
    "curvature_extremum": 1,
    "vertex": 0,
}


@dataclass
class ContourAnchor:
    """Typed landmark along `[0.0, 1.0)` contour parameterization."""

    param: float
    x: float
    y: float
    kind: str  # "corner" | "curvature_extremum" | "notch" | "dart_mouth" | "vertex"
    score: float
    tangent_angle_rad: float

    def __post_init__(self) -> None:
        if self.kind not in VALID_ANCHOR_KINDS:
            raise ValueError(
                f"ContourAnchor.kind must be one of {VALID_ANCHOR_KINDS}, got {self.kind!r}"
            )
        p = float(self.param)
        if p >= 1.0:
            p = p % 1.0
        self.param = max(0.0, min(1.0 - 1e-12, p))
        self.x = float(self.x)
        self.y = float(self.y)
        self.score = float(self.score)
        self.tangent_angle_rad = float(self.tangent_angle_rad)


@dataclass
class DartFeature:
    """Detected internal or boundary-cut V-dart with sewable leg intervals."""

    kind: str  # "internal" | "boundary"
    leg_a: Tuple[float, float]
    leg_b: Tuple[float, float]
    leg_a_interval: Optional[NormalizedInterval] = None
    leg_b_interval: Optional[NormalizedInterval] = None
    inner_shape_index: Optional[int] = None
    shape_id: Optional[str] = None
    apex_point: Tuple[float, float] = (0.0, 0.0)
    apex_param: Optional[float] = None
    mouth_start_param: Optional[float] = None
    mouth_end_param: Optional[float] = None
    mouth_center_param: Optional[float] = None
    depth_mm: float = 0.0
    angle_deg: float = 0.0
    leg_pairs: List[Tuple[NormalizedInterval, NormalizedInterval]] = field(default_factory=list)


def _circular_arc_distance_mm(p1: float, p2: float, total_len_mm: float, is_closed: bool) -> float:
    dp = abs(float(p1) - float(p2))
    if is_closed:
        dp = min(dp, 1.0 - dp)
    return dp * total_len_mm


def _turning_angle_deg_at_param(
    contour: ContourParam,
    param: float,
    probe_mm: float = 6.0,
) -> float:
    if contour.total_length_mm <= 1e-6:
        return 0.0
    dp = min(0.08, probe_mm / contour.total_length_mm)
    p = float(param) % 1.0
    if contour.is_closed:
        p_prev = (p - dp) % 1.0
        p_next = (p + dp) % 1.0
    else:
        p_prev = max(0.0, p - dp)
        p_next = min(1.0, p + dp)
    ax, ay = contour.param_to_point(p_prev)
    mx, my = contour.param_to_point(p)
    bx, by = contour.param_to_point(p_next)
    v1x, v1y = mx - ax, my - ay
    v2x, v2y = bx - mx, by - my
    l1 = math.hypot(v1x, v1y)
    l2 = math.hypot(v2x, v2y)
    if l1 <= 1e-9 or l2 <= 1e-9:
        return 0.0
    cross = v1x * v2y - v1y * v2x
    dot = v1x * v2x + v1y * v2y
    return abs(math.degrees(math.atan2(cross, dot)))


def _dedupe_anchors_by_distance(
    anchors: Sequence[ContourAnchor],
    contour: ContourParam,
    epsilon_mm: float,
) -> List[ContourAnchor]:
    if not anchors:
        return []
    # Process highest priority first, then highest score
    ordered = sorted(
        anchors,
        key=lambda a: (ANCHOR_PRIORITY.get(a.kind, 0), a.score),
        reverse=True,
    )
    kept: List[ContourAnchor] = []
    for cand in ordered:
        too_close = False
        for existing in kept:
            d_mm = _circular_arc_distance_mm(
                cand.param, existing.param, contour.total_length_mm, contour.is_closed
            )
            if d_mm <= epsilon_mm:
                too_close = True
                break
        if not too_close:
            kept.append(cand)
    kept.sort(key=lambda a: a.param)
    return kept


def detect_corners(
    contour: ContourParam,
    angle_threshold_deg: float = 28.0,
) -> List[ContourAnchor]:
    """
    Detect sharp structural corners along `contour` from both segment junctions
    and discrete sampled turning angles.
    """
    if contour.total_length_mm <= 1e-6 or len(contour.points) < 3:
        return []

    candidates: List[ContourAnchor] = []

    # 1. Check segment junction parameters (exact corners between PatternJSON LineList / DXF segments)
    junction_params: List[float] = []
    for seg_idx in contour.segment_indices:
        s_p, e_p = contour.segment_param_range(seg_idx)
        junction_params.append(s_p % 1.0)
        if not contour.is_closed:
            junction_params.append(e_p if e_p < 1.0 else 1.0 - 1e-9)

    for p in junction_params:
        if not contour.is_closed and (p <= 1e-6 or p >= 1.0 - 1e-6):
            continue
        ang_deg = _turning_angle_deg_at_param(contour, p, probe_mm=5.0)
        if ang_deg >= angle_threshold_deg:
            x, y = contour.param_to_point(p)
            tang = contour.tangent_angle_at_param(p)
            candidates.append(
                ContourAnchor(
                    param=p,
                    x=x,
                    y=y,
                    kind="corner",
                    score=ang_deg / 180.0,
                    tangent_angle_rad=tang,
                )
            )

    # 2. Check interior corners within multi-point polyline/spline spans
    step_mm = 3.0
    n_grid = max(32, min(1500, int(math.ceil(contour.total_length_mm / step_mm))))
    params = np.linspace(0.0, 1.0, n_grid, endpoint=False)
    turn_angles = np.array(
        [_turning_angle_deg_at_param(contour, float(p), probe_mm=5.0) for p in params],
        dtype=np.float64,
    )

    if contour.is_closed:
        tiled = np.concatenate([turn_angles, turn_angles, turn_angles])
        min_dist_pts = max(1, int(round(6.0 / (contour.total_length_mm / n_grid))))
        peaks, _ = find_peaks(tiled, height=angle_threshold_deg, distance=min_dist_pts)
        valid_peaks = [int(pk - n_grid) for pk in peaks if n_grid <= pk < 2 * n_grid]
    else:
        min_dist_pts = max(1, int(round(6.0 / (contour.total_length_mm / n_grid))))
        peaks, _ = find_peaks(turn_angles, height=angle_threshold_deg, distance=min_dist_pts)
        valid_peaks = [int(pk) for pk in peaks]

    for pk in valid_peaks:
        p = float(params[pk])
        ang_deg = float(turn_angles[pk])
        x, y = contour.param_to_point(p)
        tang = contour.tangent_angle_at_param(p)
        candidates.append(
            ContourAnchor(
                param=p,
                x=x,
                y=y,
                kind="corner",
                score=ang_deg / 180.0,
                tangent_angle_rad=tang,
            )
        )

    return _dedupe_anchors_by_distance(candidates, contour, epsilon_mm=4.0)


def detect_curvature_extrema(
    contour: ContourParam,
    min_prominence: float = 0.002,
    min_separation_mm: float = 15.0,
) -> List[ContourAnchor]:
    """
    Detect smooth curvature extrema (armhole apex, neckline inflection, crotch hook,
    sleeve cap peak) using winding-normalized signed curvature `kappa(s) * winding_sign`.
    """
    if contour.total_length_mm <= 1e-6 or len(contour.points) < 4:
        return []

    params, signed_kappa = contour.signed_curvature_samples(smooth_window_mm=10.0)
    if len(params) < 8:
        return []

    # Mask out neighborhoods near sharp corners so straight-polygon corners do not appear as smooth extrema
    corners = detect_corners(contour, angle_threshold_deg=28.0)
    mask = np.ones(len(params), dtype=bool)
    corner_exclusion_mm = 10.0
    for c in corners:
        for idx, p in enumerate(params):
            if _circular_arc_distance_mm(float(p), c.param, contour.total_length_mm, contour.is_closed) <= corner_exclusion_mm:
                mask[idx] = False

    abs_k = np.abs(signed_kappa) * mask.astype(np.float64)
    ds_mm = contour.total_length_mm / float(len(params))
    min_dist_pts = max(1, int(round(min_separation_mm / max(ds_mm, 1e-6))))

    n = len(abs_k)
    if contour.is_closed:
        tiled = np.concatenate([abs_k, abs_k, abs_k])
        peaks, props = find_peaks(
            tiled,
            prominence=min_prominence,
            distance=min_dist_pts,
        )
        selected: List[Tuple[int, float]] = []
        for pk, prom in zip(peaks, props.get("prominences", [])):
            if n <= pk < 2 * n:
                selected.append((int(pk - n), float(prom)))
    else:
        peaks, props = find_peaks(
            abs_k,
            prominence=min_prominence,
            distance=min_dist_pts,
        )
        selected = [(int(pk), float(prom)) for pk, prom in zip(peaks, props.get("prominences", []))]

    out: List[ContourAnchor] = []
    for idx, _prom in selected:
        if not mask[idx]:
            continue
        p = float(params[idx])
        k_abs = float(abs_k[idx])
        if k_abs < min_prominence:
            continue
        x, y = contour.param_to_point(p)
        tang = contour.tangent_angle_at_param(p)
        out.append(
            ContourAnchor(
                param=p,
                x=x,
                y=y,
                kind="curvature_extremum",
                score=k_abs,
                tangent_angle_rad=tang,
            )
        )

    out.sort(key=lambda a: a.param)
    return out


def project_notches(panel: PanelIR, contour: ContourParam) -> List[ContourAnchor]:
    """
    Project `panel.notches` onto `contour`, updating `Notch2D.segment_index` &
    `Notch2D.arc_ratio`, and returning `ContourAnchor(kind="notch")` items.
    """
    if contour.total_length_mm <= 1e-6:
        return []

    anchors: List[ContourAnchor] = []
    for notch in panel.notches:
        param, _dist_mm, seg_idx = contour.project_point(notch.x, notch.y)
        notch.segment_index = seg_idx
        s_p, e_p = contour.segment_param_range(seg_idx)
        span = e_p - s_p
        if span > 1e-9:
            ratio = (param - s_p) / span
            notch.arc_ratio = max(0.0, min(1.0, ratio))
        else:
            notch.arc_ratio = 0.0

        px, py = contour.param_to_point(param)
        tang = contour.tangent_angle_at_param(param)
        anchors.append(
            ContourAnchor(
                param=param,
                x=px,
                y=py,
                kind="notch",
                score=1.0,
                tangent_angle_rad=tang,
            )
        )

    anchors.sort(key=lambda a: a.param)
    return anchors


def _angle_between_segments_deg(p_start: Tuple[float, float], p_apex: Tuple[float, float], p_end: Tuple[float, float]) -> float:
    ax, ay = p_start[0] - p_apex[0], p_start[1] - p_apex[1]
    bx, by = p_end[0] - p_apex[0], p_end[1] - p_apex[1]
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la <= 1e-9 or lb <= 1e-9:
        return 180.0
    cos_val = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
    return math.degrees(math.acos(cos_val))


def _extract_internal_dart(
    panel_id: str,
    shape: InternalShape2D,
) -> Optional[DartFeature]:
    pts = list(shape.points)
    # Dedupe closing duplicate if present
    clean: List[Tuple[float, float]] = []
    for p in pts:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4:
            clean.append(p)
    if len(clean) > 1 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-4:
        clean.pop()

    if len(clean) < 3:
        return None

    shape_param = build_internal_shape_param(shape)
    if shape_param.total_length_mm <= 1e-6:
        return None

    # Open V-dart (typically 3 vertices: mouth_a -> apex -> mouth_b)
    if not shape.is_closed:
        best_idx = 1
        best_angle = 180.0
        for i in range(1, len(clean) - 1):
            ang = _angle_between_segments_deg(clean[i - 1], clean[i], clean[i + 1])
            if ang < best_angle:
                best_angle = ang
                best_idx = i
        if shape.kind != "dart" and not (5.0 <= best_angle <= 75.0):
            return None

        apex_pt = clean[best_idx]
        apex_param, _, _ = shape_param.project_point(apex_pt[0], apex_pt[1])
        apex_param = max(0.01, min(0.99, apex_param))
        mouth_mid = (0.5 * (clean[0][0] + clean[-1][0]), 0.5 * (clean[0][1] + clean[-1][1]))
        depth = math.hypot(apex_pt[0] - mouth_mid[0], apex_pt[1] - mouth_mid[1])

        leg_a_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=0.0,
            end_param=apex_param,
            direction=True,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_b_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=1.0,
            end_param=apex_param,
            direction=False,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        return DartFeature(
            kind="internal",
            leg_a=(0.0, apex_param),
            leg_b=(1.0, apex_param),
            leg_a_interval=leg_a_iv,
            leg_b_interval=leg_b_iv,
            inner_shape_index=shape.shape_index,
            shape_id=shape.shape_id,
            apex_point=apex_pt,
            apex_param=apex_param,
            depth_mm=depth,
            angle_deg=best_angle,
            leg_pairs=[(leg_a_iv, leg_b_iv)],
        )

    # Closed 3-vertex triangle dart
    if len(clean) == 3:
        angles = [
            _angle_between_segments_deg(clean[(i - 1) % 3], clean[i], clean[(i + 1) % 3])
            for i in range(3)
        ]
        apex_idx = int(min(range(3), key=lambda i: angles[i]))
        best_angle = angles[apex_idx]
        if shape.kind != "dart" and not (5.0 <= best_angle <= 75.0):
            return None
        m1_idx = (apex_idx - 1) % 3
        m2_idx = (apex_idx + 1) % 3
        apex_pt = clean[apex_idx]
        m1_pt = clean[m1_idx]
        m2_pt = clean[m2_idx]
        mouth_mid = (0.5 * (m1_pt[0] + m2_pt[0]), 0.5 * (m1_pt[1] + m2_pt[1]))
        depth = math.hypot(apex_pt[0] - mouth_mid[0], apex_pt[1] - mouth_mid[1])

        p_apex, _, _ = shape_param.project_point(*apex_pt)
        p_m1, _, _ = shape_param.project_point(*m1_pt)
        p_m2, _, _ = shape_param.project_point(*m2_pt)

        # Handle closed parameterization starting at vertex 0 (p=0.0 == 1.0)
        if apex_idx == 0:
            # Edge 2 -> 0 is [p_m1, 1.0] (forward to apex at 1.0);
            # Edge 0 -> 1 is [0.0, p_m2] (reverse from m2 to apex at 0.0).
            p_apex = 0.0
            s_a, e_a, d_a = p_m1, 1.0, True
            s_b, e_b, d_b = p_m2, 0.0, False
        elif m1_idx == 0:
            s_a, e_a, d_a = 0.0, p_apex, True
            s_b, e_b, d_b = p_m2, p_apex, p_m2 <= p_apex
        elif m2_idx == 0:
            s_a, e_a, d_a = p_m1, p_apex, p_m1 <= p_apex
            s_b, e_b, d_b = 1.0, p_apex, False
        else:
            s_a, e_a, d_a = p_m1, p_apex, p_m1 <= p_apex
            s_b, e_b, d_b = p_m2, p_apex, p_m2 <= p_apex

        leg_a_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=s_a,
            end_param=e_a,
            direction=d_a,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_b_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=s_b,
            end_param=e_b,
            direction=d_b,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        return DartFeature(
            kind="internal",
            leg_a=(s_a, e_a),
            leg_b=(s_b, e_b),
            leg_a_interval=leg_a_iv,
            leg_b_interval=leg_b_iv,
            inner_shape_index=shape.shape_index,
            shape_id=shape.shape_id,
            apex_point=apex_pt,
            apex_param=p_apex,
            depth_mm=depth,
            angle_deg=best_angle,
            leg_pairs=[(leg_a_iv, leg_b_iv)],
        )

    # Closed 4-vertex diamond dart: sew Side A (apex -> opp) to Side B (apex -> opp)
    angles4 = [
        _angle_between_segments_deg(clean[(i - 1) % 4], clean[i], clean[(i + 1) % 4])
        for i in range(4)
    ]
    apex_idx = int(min(range(4), key=lambda i: angles4[i]))
    opp_idx = (apex_idx + 2) % 4
    apex_pt = clean[apex_idx]
    opp_pt = clean[opp_idx]
    depth = math.hypot(apex_pt[0] - opp_pt[0], apex_pt[1] - opp_pt[1])
    p_apex, _, _ = shape_param.project_point(*apex_pt)
    p_opp, _, _ = shape_param.project_point(*opp_pt)

    leg_pairs: List[Tuple[NormalizedInterval, NormalizedInterval]] = []
    # Partition perimeter between apex_idx and opp_idx
    if apex_idx == 0:
        s_a, e_a, d_a = 0.0, p_opp, True
        s_b, e_b, d_b = 1.0, p_opp, False
        leg_a_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=s_a,
            end_param=e_a,
            direction=d_a,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_b_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=s_b,
            end_param=e_b,
            direction=d_b,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_pairs.append((leg_a_iv, leg_b_iv))
    elif opp_idx == 0:
        s_a, e_a, d_a = 0.0, p_apex, True
        s_b, e_b, d_b = 1.0, p_apex, False
        leg_a_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=s_a,
            end_param=e_a,
            direction=d_a,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_b_iv = NormalizedInterval(
            panel_id=panel_id,
            start_param=s_b,
            end_param=e_b,
            direction=d_b,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_pairs.append((leg_a_iv, leg_b_iv))
    else:
        lo = min(p_apex, p_opp)
        hi = max(p_apex, p_opp)
        # Side A is [lo, hi] (forward); Side B wraps 1.0/0.0 as [lo, 0.0] + [1.0, hi] (reverse).
        s_a, e_a = lo, hi
        s_b, e_b = hi, lo
        len_b1 = lo
        len_b2 = 1.0 - hi
        tot_b = len_b1 + len_b2
        frac_b1 = (len_b1 / tot_b) if tot_b > 1e-9 else 0.5
        mid = lo + (hi - lo) * frac_b1
        a1 = NormalizedInterval(
            panel_id=panel_id,
            start_param=lo,
            end_param=mid,
            direction=True,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        b1 = NormalizedInterval(
            panel_id=panel_id,
            start_param=lo,
            end_param=0.0,
            direction=False,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        a2 = NormalizedInterval(
            panel_id=panel_id,
            start_param=mid,
            end_param=hi,
            direction=True,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        b2 = NormalizedInterval(
            panel_id=panel_id,
            start_param=1.0,
            end_param=hi,
            direction=False,
            shape_id=shape.shape_id,
            is_internal=True,
            inner_shape_index=shape.shape_index,
        )
        leg_pairs.extend([(a1, b1), (a2, b2)])
        leg_a_iv, leg_b_iv = a1, b1

    return DartFeature(
        kind="internal",
        leg_a=(s_a, e_a),
        leg_b=(s_b, e_b),
        leg_a_interval=leg_a_iv,
        leg_b_interval=leg_b_iv,
        inner_shape_index=shape.shape_index,
        shape_id=shape.shape_id,
        apex_point=apex_pt,
        apex_param=p_apex,
        depth_mm=depth,
        angle_deg=angles4[apex_idx],
        leg_pairs=leg_pairs,
    )


def extract_dart_features(
    panel: PanelIR,
    internal_shapes: Sequence[InternalShape2D],
    contour: ContourParam,
) -> List[DartFeature]:
    """
    Detect both:
    1. Internal V-darts / diamond darts in `internal_shapes` (`kind="internal"`), and
    2. Boundary-cut V-darts along `contour` (`kind="boundary"`).
    """
    darts: List[DartFeature] = []

    # 1. Internal darts
    for shape in internal_shapes:
        if shape.kind in ("dart", "internal_line", "unknown"):
            df = _extract_internal_dart(panel.panel_id, shape)
            if df is not None:
                darts.append(df)

    # 2. Boundary-cut V-darts along outer segments
    outer_segs = [s for s in panel.segments if not s.is_internal]
    if len(outer_segs) >= 5 and contour.total_length_mm > 1e-6:
        xs = [panel.vertices[s.start_vertex].x for s in outer_segs]
        ys = [panel.vertices[s.start_vertex].y for s in outer_segs]
        min_dim = max(1.0, min(max(xs) - min(xs), max(ys) - min(ys)))

        n = len(outer_segs)
        for i in range(n):
            seg_a = outer_segs[i]
            seg_b = outer_segs[(i + 1) % n]
            if seg_a.end_vertex != seg_b.start_vertex:
                continue

            p_start = (panel.vertices[seg_a.start_vertex].x, panel.vertices[seg_a.start_vertex].y)
            p_apex = (panel.vertices[seg_a.end_vertex].x, panel.vertices[seg_a.end_vertex].y)
            p_end = (panel.vertices[seg_b.end_vertex].x, panel.vertices[seg_b.end_vertex].y)

            sa_s, sa_e = contour.segment_param_range(seg_a.segment_index)
            sb_s, sb_e = contour.segment_param_range(seg_b.segment_index)
            len_a = contour.interval_length_mm(sa_s, sa_e)
            len_b = contour.interval_length_mm(sb_s, sb_e)

            if len_a < 15.0 or len_b < 15.0:
                continue

            # Ensure segments are predominantly straight legs (chord / arc >= 0.94)
            chord_a = math.hypot(p_apex[0] - p_start[0], p_apex[1] - p_start[1])
            chord_b = math.hypot(p_end[0] - p_apex[0], p_end[1] - p_apex[1])
            if chord_a / len_a < 0.94 or chord_b / len_b < 0.94:
                continue

            # Symmetric leg lengths
            if abs(len_a - len_b) / max(len_a, len_b) > 0.25:
                continue

            # Must bend INWARD (concave apex relative to panel winding)
            vax, vay = p_apex[0] - p_start[0], p_apex[1] - p_start[1]
            vbx, vby = p_end[0] - p_apex[0], p_end[1] - p_apex[1]
            cross = vax * vby - vay * vbx
            if cross * float(contour.winding_sign) >= 0.0:
                continue

            # Acute V-dart angle at apex
            angle_deg = _angle_between_segments_deg(p_start, p_apex, p_end)
            if not (5.0 <= angle_deg <= 75.0):
                continue

            mouth_mid = (0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1]))
            depth = math.hypot(p_apex[0] - mouth_mid[0], p_apex[1] - mouth_mid[1])
            if depth < 15.0 or depth > 0.55 * min_dim:
                continue

            leg_a_iv = NormalizedInterval(
                panel_id=panel.panel_id,
                start_param=sa_s,
                end_param=sa_e,
                direction=True,
                is_internal=False,
            )
            leg_b_iv = NormalizedInterval(
                panel_id=panel.panel_id,
                start_param=sb_e,
                end_param=sb_s,
                direction=False,
                is_internal=False,
            )
            darts.append(
                DartFeature(
                    kind="boundary",
                    leg_a=(sa_s, sa_e),
                    leg_b=(sb_e, sb_s),
                    leg_a_interval=leg_a_iv,
                    leg_b_interval=leg_b_iv,
                    apex_point=p_apex,
                    apex_param=sa_e,
                    mouth_start_param=sa_s,
                    mouth_end_param=sb_e,
                    mouth_center_param=sa_e,
                    depth_mm=depth,
                    angle_deg=angle_deg,
                    leg_pairs=[(leg_a_iv, leg_b_iv)],
                )
            )

    return darts


def extract_panel_anchors(
    panel: PanelIR,
    context: AssemblyContext,
    *,
    epsilon_mm: float = 5.0,
) -> List[ContourAnchor]:
    """
    Extract, merge, and deduplicate all geometric anchors along `panel`'s outer
    contour within `epsilon_mm` using priority:
    `notch > corner > dart_mouth > curvature_extremum`.
    """
    spans = context.panel_curves.get(panel.panel_id)
    contour = build_panel_contour(panel, spans)
    if contour.total_length_mm <= 1e-6:
        return []

    raw_anchors: List[ContourAnchor] = []
    raw_anchors.extend(project_notches(panel, contour))
    raw_anchors.extend(detect_corners(contour))
    raw_anchors.extend(detect_curvature_extrema(contour))

    internal_shapes = context.panel_internal_shapes.get(panel.panel_id, [])
    for dart in extract_dart_features(panel, internal_shapes, contour):
        if dart.kind == "boundary":
            for p in (dart.mouth_start_param, dart.mouth_end_param):
                if p is not None:
                    px, py = contour.param_to_point(p)
                    tang = contour.tangent_angle_at_param(p)
                    raw_anchors.append(
                        ContourAnchor(
                            param=p % 1.0,
                            x=px,
                            y=py,
                            kind="dart_mouth",
                            score=1.0,
                            tangent_angle_rad=tang,
                        )
                    )

    return _dedupe_anchors_by_distance(raw_anchors, contour, epsilon_mm=epsilon_mm)
