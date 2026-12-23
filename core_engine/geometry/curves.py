"""
2D curve sampling and arc-length contour parameterization in millimeters.

Critical invariants:
- `build_panel_contour` filters ONLY outer boundary segments (`not seg.is_internal`).
- Parameterization `[0.0, 1.0]` strictly preserves the panel's stored outer
  boundary traversal order (`0.0` at outer segment 0 start -> `1.0` at last
  outer segment end). CW `PatternJSON` `LineList` order is NEVER reversed.
- `winding_sign` (`+1` CCW, `-1` CW) is recorded so curvature and turning-angle
  signs remain orientation-invariant without corrupting `LengthParam`.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core_engine.ir import CurveSpan, InternalShape2D, PanelIR

Point2D = Tuple[float, float]


def _extract_handle_xy(val: Any) -> Optional[Point2D]:
    if isinstance(val, Mapping):
        if "x" in val and "y" in val:
            return (float(val["x"]), float(val["y"]))
        pos = val.get("Position")
        if isinstance(pos, Mapping) and "x" in pos and "y" in pos:
            return (float(pos["x"]), float(pos["y"]))
    elif isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            return (float(val[0]), float(val[1]))
        except (TypeError, ValueError):
            return None
    return None


def _sample_quadratic_bezier(
    p0: Point2D, p1: Point2D, p2: Point2D, samples: int
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, samples + 1)[:, None]
    mt = 1.0 - t
    pts = (
        (mt * mt) * np.asarray(p0, dtype=np.float64)
        + (2.0 * mt * t) * np.asarray(p1, dtype=np.float64)
        + (t * t) * np.asarray(p2, dtype=np.float64)
    )
    return pts


def _sample_cubic_bezier(
    p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, samples: int
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, samples + 1)[:, None]
    mt = 1.0 - t
    mt2 = mt * mt
    t2 = t * t
    pts = (
        (mt2 * mt) * np.asarray(p0, dtype=np.float64)
        + (3.0 * mt2 * t) * np.asarray(p1, dtype=np.float64)
        + (3.0 * mt * t2) * np.asarray(p2, dtype=np.float64)
        + (t2 * t) * np.asarray(p3, dtype=np.float64)
    )
    return pts


def _sample_centripetal_catmull_rom(
    points: Sequence[Point2D], samples_per_span: int
) -> np.ndarray:
    """Sample a smooth spline passing through `points` using centripetal Catmull-Rom (alpha=0.5)."""
    arr = np.asarray(points, dtype=np.float64)
    # Remove duplicate consecutive points to prevent zero-length knot intervals
    dedup = [arr[0]]
    for pt in arr[1:]:
        if float(np.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1])) > 1e-6:
            dedup.append(pt)
    arr = np.asarray(dedup, dtype=np.float64)

    n = len(arr)
    if n == 1:
        return np.repeat(arr, max(2, samples_per_span + 1), axis=0)
    if n == 2:
        t = np.linspace(0.0, 1.0, max(2, samples_per_span + 1))[:, None]
        return (1.0 - t) * arr[0] + t * arr[1]

    # Extrapolate phantom start/end knots by reflection
    p_start = 2.0 * arr[0] - arr[1]
    p_end = 2.0 * arr[-1] - arr[-2]
    ext = np.vstack([p_start[None, :], arr, p_end[None, :]])

    n_segs = n - 1
    seg_samples = max(4, int(math.ceil(samples_per_span / max(1, n_segs))))
    out_chunks: List[np.ndarray] = []

    alpha = 0.5
    for i in range(n_segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]

        def _tj(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
            d = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            return ti + max(d, 1e-6) ** alpha

        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)

        endpoint = i == n_segs - 1
        ts = np.linspace(t1, t2, seg_samples + (1 if endpoint else 0), endpoint=endpoint)
        for tv in ts:
            a1 = ((t1 - tv) / (t1 - t0)) * p0 + ((tv - t0) / (t1 - t0)) * p1
            a2 = ((t2 - tv) / (t2 - t1)) * p1 + ((tv - t1) / (t2 - t1)) * p2
            a3 = ((t3 - tv) / (t3 - t2)) * p2 + ((tv - t2) / (t3 - t2)) * p3
            b1 = ((t2 - tv) / (t2 - t0)) * a1 + ((tv - t0) / (t2 - t0)) * a2
            b2 = ((t3 - tv) / (t3 - t1)) * a2 + ((tv - t1) / (t3 - t1)) * a3
            c = ((t2 - tv) / (t2 - t1)) * b1 + ((tv - t1) / (t2 - t1)) * b2
            out_chunks.append(c[None, :])

    return np.vstack(out_chunks)


def _sample_polyline(points: Sequence[Point2D], samples_per_span: int) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if len(arr) < 2:
        return arr.copy()
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(np.sum(seg_lens))
    if total <= 1e-9:
        return np.repeat(arr[:1], max(2, samples_per_span + 1), axis=0)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    target = np.linspace(0.0, total, max(2, samples_per_span + 1))
    xs = np.interp(target, cum, arr[:, 0])
    ys = np.interp(target, cum, arr[:, 1])
    return np.column_stack([xs, ys])


def _extract_bezier_handles_from_raw(span: CurveSpan) -> Optional[Tuple[Point2D, Point2D]]:
    """Extract cubic Bezier control handles (h1, h2) from `CurveSpan.raw_handles` if present."""
    raw = span.raw_handles or {}
    line_extras = raw.get("line_extras") if isinstance(raw.get("line_extras"), Mapping) else raw

    h1: Optional[Point2D] = None
    h2: Optional[Point2D] = None

    if isinstance(line_extras, Mapping):
        if "FirstHandle" in line_extras:
            h1 = _extract_handle_xy(line_extras["FirstHandle"])
        if "SecondHandle" in line_extras:
            h2 = _extract_handle_xy(line_extras["SecondHandle"])
        if h1 is None and "BezierPoint" in line_extras and isinstance(line_extras["BezierPoint"], list):
            bp = line_extras["BezierPoint"]
            if len(bp) >= 2:
                h1 = _extract_handle_xy(bp[0])
                h2 = _extract_handle_xy(bp[1])

    point_handles = raw.get("point_handles")
    if isinstance(point_handles, list):
        for ph in point_handles:
            if not isinstance(ph, Mapping):
                continue
            p_idx = ph.get("point_index")
            if h1 is None and p_idx == 0 and "HandleOut" in ph:
                h1 = _extract_handle_xy(ph["HandleOut"])
            if h2 is None and p_idx in (1, len(span.points) - 1) and "HandleIn" in ph:
                h2 = _extract_handle_xy(ph["HandleIn"])
            if h1 is None and "FirstHandle" in ph:
                h1 = _extract_handle_xy(ph["FirstHandle"])
            if h2 is None and "SecondHandle" in ph:
                h2 = _extract_handle_xy(ph["SecondHandle"])

    if h1 is not None and h2 is not None:
        return (h1, h2)
    return None


def sample_curve_span(span: CurveSpan, samples_per_span: int = 32) -> np.ndarray:
    """
    Sample a `CurveSpan` into an `(N, 2)` float64 array of `(x, y)` coordinates in mm.

    Supports `"straight"`, `"bezier"` (cubic `len==4`, quadratic `len==3`, or 2-point spans
    with `HandleIn`/`HandleOut`/`FirstHandle`/`SecondHandle` in `raw_handles`), and
    arbitrary `N >= 2` `"spline"` / `"polyline"` spans.
    """
    n_samples = max(2, int(samples_per_span))
    pts = span.points
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 1:
        return np.asarray([pts[0], pts[0]], dtype=np.float64)

    if span.kind == "straight":
        return _sample_polyline(pts, n_samples)

    if span.kind == "bezier":
        if len(pts) == 4:
            return _sample_cubic_bezier(pts[0], pts[1], pts[2], pts[3], n_samples)
        if len(pts) == 3:
            return _sample_quadratic_bezier(pts[0], pts[1], pts[2], n_samples)
        if len(pts) == 2:
            handles = _extract_bezier_handles_from_raw(span)
            if handles is not None:
                return _sample_cubic_bezier(pts[0], handles[0], handles[1], pts[1], n_samples)
            return _sample_polyline(pts, n_samples)
        return _sample_centripetal_catmull_rom(pts, n_samples)

    if span.kind == "polyline":
        return _sample_polyline(pts, n_samples)

    # "spline"
    return _sample_centripetal_catmull_rom(pts, n_samples)


def signed_area_np(points: np.ndarray) -> float:
    """Shoelace signed area (>0 CCW, <0 CW)."""
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    return 0.5 * float(np.sum(x * y_next - x_next * y))


@dataclass
class ContourParam:
    """Arc-length `[0.0, 1.0]` parameterization of a panel outer boundary or internal shape."""

    panel_id: str
    points: np.ndarray  # shape (M, 2), dense polyline in stored traversal order
    cum_arc_mm: np.ndarray  # shape (M,), non-decreasing from 0.0 to total_length_mm
    total_length_mm: float
    winding_sign: int  # +1 for CCW, -1 for CW
    segment_indices: List[int] = field(default_factory=list)
    segment_param_ranges: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    point_segment_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    is_closed: bool = True

    def arc_to_param(self, arc_mm: float) -> float:
        if self.total_length_mm <= 1e-9:
            return 0.0
        val = float(arc_mm) / self.total_length_mm
        return max(0.0, min(1.0, val))

    def param_to_arc(self, param: float) -> float:
        p = max(0.0, min(1.0, float(param)))
        return p * self.total_length_mm

    def param_to_point(self, param: float) -> Point2D:
        if len(self.points) == 0:
            return (0.0, 0.0)
        if len(self.points) == 1 or self.total_length_mm <= 1e-9:
            return (float(self.points[0, 0]), float(self.points[0, 1]))
        arc = self.param_to_arc(param)
        x = float(np.interp(arc, self.cum_arc_mm, self.points[:, 0]))
        y = float(np.interp(arc, self.cum_arc_mm, self.points[:, 1]))
        return (x, y)

    def segment_param_range(self, segment_index: int) -> Tuple[float, float]:
        if segment_index not in self.segment_param_ranges:
            raise KeyError(f"Unknown segment_index {segment_index} in contour {self.panel_id!r}")
        return self.segment_param_ranges[segment_index]

    def project_point(self, x: float, y: float) -> Tuple[float, float, int]:
        """Project `(x, y)` onto contour; return `(param in [0.0, 1.0], dist_mm, segment_index)`."""
        if len(self.points) == 0:
            return (0.0, float("inf"), 0)
        if len(self.points) == 1:
            d = math.hypot(x - float(self.points[0, 0]), y - float(self.points[0, 1]))
            seg0 = int(self.segment_indices[0]) if self.segment_indices else 0
            return (0.0, d, seg0)

        p0 = self.points[:-1]
        p1 = self.points[1:]
        dvec = p1 - p0
        seg_len2 = dvec[:, 0] ** 2 + dvec[:, 1] ** 2
        px_ax = x - p0[:, 0]
        py_ay = y - p0[:, 1]

        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(seg_len2 > 1e-12, (px_ax * dvec[:, 0] + py_ay * dvec[:, 1]) / seg_len2, 0.0)
        t = np.clip(t, 0.0, 1.0)

        proj_x = p0[:, 0] + t * dvec[:, 0]
        proj_y = p0[:, 1] + t * dvec[:, 1]
        dists = np.hypot(x - proj_x, y - proj_y)

        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        best_t = float(t[best_idx])
        seg_len = math.sqrt(float(seg_len2[best_idx]))
        arc = float(self.cum_arc_mm[best_idx]) + best_t * seg_len
        param = self.arc_to_param(arc)
        seg_id = (
            int(self.point_segment_ids[best_idx])
            if best_idx < len(self.point_segment_ids)
            else (int(self.segment_indices[0]) if self.segment_indices else 0)
        )
        return (param, best_dist, seg_id)

    def interval_length_mm(self, start_param: float, end_param: float, *, wrap: bool = False) -> float:
        s = max(0.0, min(1.0, float(start_param)))
        e = max(0.0, min(1.0, float(end_param)))
        if s <= e:
            return (e - s) * self.total_length_mm
        if wrap:
            return ((1.0 - s) + e) * self.total_length_mm
        return (s - e) * self.total_length_mm

    def sample_interval(
        self,
        start_param: float,
        end_param: float,
        num_samples: int = 32,
        *,
        wrap: bool = False,
    ) -> np.ndarray:
        s = max(0.0, min(1.0, float(start_param)))
        e = max(0.0, min(1.0, float(end_param)))
        n = max(2, int(num_samples))
        if wrap and s > e:
            len1 = 1.0 - s
            len2 = e
            tot = len1 + len2
            if tot <= 1e-12:
                return np.asarray([self.param_to_point(s)], dtype=np.float64)
            n1 = max(2, int(round(n * len1 / tot)))
            n2 = max(2, n - n1 + 1)
            p1 = np.linspace(s, 1.0, n1, endpoint=False)
            p2 = np.linspace(0.0, e, n2, endpoint=True)
            params = np.concatenate([p1, p2])
        else:
            params = np.linspace(s, e, n, endpoint=True)
        pts = [self.param_to_point(float(p)) for p in params]
        return np.asarray(pts, dtype=np.float64)

    def tangent_at_param(self, param: float, delta_mm: float = 2.0) -> Tuple[float, float]:
        if self.total_length_mm <= 1e-9:
            return (1.0, 0.0)
        dp = min(0.05, delta_mm / self.total_length_mm)
        p = max(0.0, min(1.0, float(param)))
        if self.is_closed:
            p_prev = (p - dp) % 1.0
            p_next = (p + dp) % 1.0
        else:
            p_prev = max(0.0, p - dp)
            p_next = min(1.0, p + dp)
        ax, ay = self.param_to_point(p_prev)
        bx, by = self.param_to_point(p_next)
        dx, dy = bx - ax, by - ay
        norm = math.hypot(dx, dy)
        if norm <= 1e-9:
            return (1.0, 0.0)
        return (dx / norm, dy / norm)

    def tangent_angle_at_param(self, param: float, delta_mm: float = 2.0) -> float:
        tx, ty = self.tangent_at_param(param, delta_mm=delta_mm)
        return math.atan2(ty, tx)

    def signed_curvature_samples(
        self,
        num_samples: Optional[int] = None,
        smooth_window_mm: float = 8.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute uniform arc-length samples `(params, signed_curvature)` where
        `signed_curvature = kappa(s) * winding_sign` (orientation-invariant).

        Positive curvature corresponds to outward-convex bending (e.g. sleeve cap);
        negative curvature corresponds to inward-concave bending (e.g. armhole/crotch).
        """
        if self.total_length_mm <= 1e-6 or len(self.points) < 3:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

        if num_samples is None:
            step_mm = 2.0
            n = max(32, min(2048, int(math.ceil(self.total_length_mm / step_mm))))
        else:
            n = max(16, int(num_samples))

        ds = self.total_length_mm / n
        arc_grid = np.linspace(0.0, self.total_length_mm, n, endpoint=False)
        params = arc_grid / self.total_length_mm
        xs = np.interp(arc_grid, self.cum_arc_mm, self.points[:, 0])
        ys = np.interp(arc_grid, self.cum_arc_mm, self.points[:, 1])

        if self.is_closed:
            dx = (np.roll(xs, -1) - np.roll(xs, 1)) / (2.0 * ds)
            dy = (np.roll(ys, -1) - np.roll(ys, 1)) / (2.0 * ds)
            ddx = (np.roll(xs, -1) - 2.0 * xs + np.roll(xs, 1)) / (ds * ds)
            ddy = (np.roll(ys, -1) - 2.0 * ys + np.roll(ys, 1)) / (ds * ds)
        else:
            dx = np.gradient(xs, ds)
            dy = np.gradient(ys, ds)
            ddx = np.gradient(dx, ds)
            ddy = np.gradient(dy, ds)

        denom = np.power(dx * dx + dy * dy, 1.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            kappa = np.where(denom > 1e-9, (dx * ddy - dy * ddx) / denom, 0.0)
        kappa = kappa * float(self.winding_sign)

        win = max(1, int(round(smooth_window_mm / ds)))
        if win > 1 and len(kappa) >= win:
            kernel = np.ones(win, dtype=np.float64) / float(win)
            if self.is_closed:
                pad = win // 2
                padded = np.concatenate([kappa[-pad:], kappa, kappa[:pad]])
                kappa = np.convolve(padded, kernel, mode="valid")[:n]
            else:
                kappa = np.convolve(kappa, kernel, mode="same")

        return params, kappa

    def mean_signed_curvature(
        self,
        start_param: float,
        end_param: float,
        *,
        wrap: bool = False,
        num_samples: int = 32,
    ) -> float:
        """
        Compute mean winding-normalized signed curvature over `[start_param, end_param]`.
        """
        if self.total_length_mm <= 1e-6:
            return 0.0
        s = max(0.0, min(1.0, float(start_param)))
        e = max(0.0, min(1.0, float(end_param)))
        if not wrap and s > e:
            s, e = e, s

        pts = self.sample_interval(s, e, num_samples=max(8, num_samples), wrap=wrap)
        if len(pts) < 3:
            return 0.0
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        total = float(np.sum(seg_lens))
        if total <= 1e-6:
            return 0.0

        # Discrete signed turning angle sum divided by arc length
        valid_mask = seg_lens > 1e-8
        if int(np.sum(valid_mask)) < 2:
            return 0.0
        vecs = diffs[valid_mask]
        v1 = vecs[:-1]
        v2 = vecs[1:]
        cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
        angles = np.arctan2(cross, dot)
        total_turn = float(np.sum(angles)) * float(self.winding_sign)
        return total_turn / total


def build_panel_contour(
    panel: PanelIR,
    spans: Optional[List[CurveSpan]] = None,
    *,
    samples_per_span: int = 32,
) -> ContourParam:
    """
    Build a `[0.0, 1.0]` `ContourParam` strictly over `panel`'s outer boundary
    segments (`not seg.is_internal`) in their stored traversal order.
    """
    outer_segs = [seg for seg in panel.segments if not seg.is_internal]
    if not outer_segs:
        return ContourParam(
            panel_id=panel.panel_id,
            points=np.zeros((0, 2), dtype=np.float64),
            cum_arc_mm=np.zeros(0, dtype=np.float64),
            total_length_mm=0.0,
            winding_sign=1,
            segment_indices=[],
            segment_param_ranges={},
            point_segment_ids=np.zeros(0, dtype=np.int64),
            is_closed=False,
        )

    spans_by_seg: Dict[int, CurveSpan] = (
        {sp.segment_index: sp for sp in spans} if spans is not None else {}
    )

    all_points: List[np.ndarray] = []
    point_seg_ids: List[int] = []
    seg_arc_ranges: Dict[int, Tuple[float, float]] = {}
    cum_arc_parts: List[np.ndarray] = []
    running_arc = 0.0
    segment_indices: List[int] = []

    for idx, seg in enumerate(outer_segs):
        segment_indices.append(seg.segment_index)
        span = spans_by_seg.get(seg.segment_index)
        if span is None:
            p_start = (panel.vertices[seg.start_vertex].x, panel.vertices[seg.start_vertex].y)
            p_end = (panel.vertices[seg.end_vertex].x, panel.vertices[seg.end_vertex].y)
            span = CurveSpan(
                segment_index=seg.segment_index,
                kind="straight",
                points=[p_start, p_end],
            )
        sampled = sample_curve_span(span, samples_per_span=samples_per_span)
        if len(sampled) < 2:
            continue
        diffs = np.diff(sampled, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        local_cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        seg_len = float(local_cum[-1])
        start_arc = running_arc
        end_arc = running_arc + seg_len
        seg_arc_ranges[seg.segment_index] = (start_arc, end_arc)

        if idx == 0:
            all_points.append(sampled)
            cum_arc_parts.append(running_arc + local_cum)
            point_seg_ids.extend([seg.segment_index] * (len(sampled) - 1))
        else:
            # Skip duplicate junction point so cum_arc_mm matches point count
            all_points.append(sampled[1:])
            cum_arc_parts.append(running_arc + local_cum[1:])
            point_seg_ids.extend([seg.segment_index] * (len(sampled) - 1))

        running_arc = end_arc

    if not all_points:
        return ContourParam(
            panel_id=panel.panel_id,
            points=np.zeros((0, 2), dtype=np.float64),
            cum_arc_mm=np.zeros(0, dtype=np.float64),
            total_length_mm=0.0,
            winding_sign=1,
            segment_indices=segment_indices,
            segment_param_ranges={s: (0.0, 0.0) for s in segment_indices},
            point_segment_ids=np.zeros(0, dtype=np.int64),
            is_closed=False,
        )

    pts = np.vstack(all_points)
    cum_arc = np.concatenate(cum_arc_parts)
    total_len = float(cum_arc[-1])

    is_closed = False
    if outer_segs[0].start_vertex == outer_segs[-1].end_vertex:
        is_closed = True
    elif len(pts) >= 3 and float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1])) <= 1.0:
        is_closed = True

    poly_for_area = pts[:-1] if (is_closed and len(pts) > 3) else pts
    area = signed_area_np(poly_for_area)
    winding_sign = 1 if area >= 0.0 else -1

    seg_param_ranges: Dict[int, Tuple[float, float]] = {}
    for seg_idx, (a0, a1) in seg_arc_ranges.items():
        if total_len > 1e-9:
            seg_param_ranges[seg_idx] = (
                max(0.0, min(1.0, a0 / total_len)),
                max(0.0, min(1.0, a1 / total_len)),
            )
        else:
            seg_param_ranges[seg_idx] = (0.0, 0.0)

    return ContourParam(
        panel_id=panel.panel_id,
        points=pts,
        cum_arc_mm=cum_arc,
        total_length_mm=total_len,
        winding_sign=winding_sign,
        segment_indices=segment_indices,
        segment_param_ranges=seg_param_ranges,
        point_segment_ids=np.asarray(point_seg_ids, dtype=np.int64),
        is_closed=is_closed,
    )


def build_internal_shape_param(
    shape: InternalShape2D,
    *,
    samples_per_span: int = 32,
) -> ContourParam:
    """Build `[0.0, 1.0]` arc-length parameterization along an `InternalShape2D`."""
    pts_in = list(shape.points)
    if len(pts_in) < 2:
        arr = np.asarray(pts_in, dtype=np.float64) if pts_in else np.zeros((0, 2), dtype=np.float64)
        return ContourParam(
            panel_id=shape.shape_id,
            points=arr,
            cum_arc_mm=np.zeros(len(arr), dtype=np.float64),
            total_length_mm=0.0,
            winding_sign=1,
            segment_indices=[0] if len(arr) >= 2 else [],
            segment_param_ranges={0: (0.0, 1.0)} if len(arr) >= 2 else {},
            point_segment_ids=np.zeros(max(0, len(arr) - 1), dtype=np.int64),
            is_closed=shape.is_closed,
        )

    if shape.is_closed:
        d_close = math.hypot(pts_in[0][0] - pts_in[-1][0], pts_in[0][1] - pts_in[-1][1])
        if d_close > 1e-4:
            pts_in.append(pts_in[0])

    vtypes = shape.vertex_types or [0] * len(pts_in)
    if 3 in vtypes and len(pts_in) in (3, 4):
        kind = "bezier"
    elif 2 in vtypes:
        kind = "spline"
    else:
        kind = "polyline"

    span = CurveSpan(segment_index=0, kind=kind, points=pts_in)
    sampled = sample_curve_span(span, samples_per_span=max(samples_per_span, len(pts_in) * 8))
    diffs = np.diff(sampled, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_arc[-1])

    poly_area = signed_area_np(sampled[:-1] if (shape.is_closed and len(sampled) > 3) else sampled)
    winding_sign = 1 if poly_area >= 0.0 else -1

    return ContourParam(
        panel_id=shape.shape_id,
        points=sampled,
        cum_arc_mm=cum_arc,
        total_length_mm=total_len,
        winding_sign=winding_sign,
        segment_indices=[0],
        segment_param_ranges={0: (0.0, 1.0)},
        point_segment_ids=np.zeros(max(0, len(sampled) - 1), dtype=np.int64),
        is_closed=shape.is_closed,
    )
