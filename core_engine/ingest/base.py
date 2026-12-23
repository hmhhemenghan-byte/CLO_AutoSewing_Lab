"""
Base ingestion interfaces and self-contained 2D arc-length / projection helpers.

`core_engine.ingest` depends ONLY on `core_engine.ir`, Python stdlib, and
format-specific libraries (e.g. `ezdxf`), never on `core_engine.geometry`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from core_engine.ir import AssemblyContext, CurveSpan, EdgeSegment, GarmentAssembly

Point2D = Tuple[float, float]


@dataclass
class IngestResult:
    """Normalized IR assembly and lossless/geometry companion context."""

    assembly: GarmentAssembly
    context: AssemblyContext


class PatternIngestor(ABC):
    """Abstract base class for multi-format 2D pattern ingestors."""

    format_name: str = "unknown"

    @abstractmethod
    def can_handle(self, source: Union[str, Path, Mapping[str, Any]]) -> bool:
        """Return True if this ingestor recognizes the input path or payload."""

    @abstractmethod
    def ingest(
        self,
        source: Union[str, Path, Mapping[str, Any]],
        *,
        garment_category: str = "other",
    ) -> IngestResult:
        """Parse `source` into `(GarmentAssembly, AssemblyContext)`."""


# ---------------------------------------------------------------------------
# Local geometry helpers (stdlib only; keeps ingest -> ir acyclic DAG intact)
# ---------------------------------------------------------------------------


def dist_2d(a: Point2D, b: Point2D) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def polyline_length(points: Sequence[Point2D]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(len(points) - 1):
        total += dist_2d(points[i], points[i + 1])
    return total


def sample_cubic_bezier(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    steps: int = 24,
) -> List[Point2D]:
    pts: List[Point2D] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        x = (
            mt2 * mt * p0[0]
            + 3.0 * mt2 * t * p1[0]
            + 3.0 * mt * t2 * p2[0]
            + t2 * t * p3[0]
        )
        y = (
            mt2 * mt * p0[1]
            + 3.0 * mt2 * t * p1[1]
            + 3.0 * mt * t2 * p2[1]
            + t2 * t * p3[1]
        )
        pts.append((x, y))
    return pts


def sample_quadratic_bezier(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    steps: int = 24,
) -> List[Point2D]:
    pts: List[Point2D] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def cubic_bezier_length(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    steps: int = 24,
) -> float:
    return polyline_length(sample_cubic_bezier(p0, p1, p2, p3, steps=steps))


def quadratic_bezier_length(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    steps: int = 24,
) -> float:
    return polyline_length(sample_quadratic_bezier(p0, p1, p2, steps=steps))


def span_arc_length(kind: str, points: Sequence[Point2D]) -> float:
    """Compute local arc length in mm for a CurveSpan without importing geometry/."""
    if len(points) < 2:
        return 0.0
    if kind == "bezier":
        if len(points) == 4:
            return cubic_bezier_length(points[0], points[1], points[2], points[3], steps=24)
        if len(points) == 3:
            return quadratic_bezier_length(points[0], points[1], points[2], steps=24)
    return polyline_length(points)


def signed_polygon_area(points: Sequence[Point2D]) -> float:
    """Shoelace signed area (>0 for CCW, <0 for CW in standard +Y-up coordinates)."""
    n = len(points)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * area2


def dedupe_consecutive_points(
    points: Sequence[Point2D],
    tol: float = 1e-4,
    close_loop: bool = False,
) -> List[Point2D]:
    out: List[Point2D] = []
    for pt in points:
        if not out or dist_2d(out[-1], pt) > tol:
            out.append((float(pt[0]), float(pt[1])))
    if close_loop and len(out) > 1 and dist_2d(out[-1], out[0]) <= tol:
        out.pop()
    return out


def project_point_to_polyline(
    px: float,
    py: float,
    poly: Sequence[Point2D],
) -> Tuple[float, float]:
    """Return `(ratio_in_0_1, distance_mm)` of `(px, py)` projected onto `poly`."""
    if len(poly) == 0:
        return 0.0, float("inf")
    if len(poly) == 1:
        return 0.0, dist_2d((px, py), poly[0])

    total_len = polyline_length(poly)
    if total_len <= 1e-9:
        return 0.0, dist_2d((px, py), poly[0])

    best_dist = float("inf")
    best_arc = 0.0
    cum = 0.0
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        dx = bx - ax
        dy = by - ay
        seg_len2 = dx * dx + dy * dy
        seg_len = math.sqrt(seg_len2)
        if seg_len2 <= 1e-12:
            t = 0.0
            proj_x, proj_y = ax, ay
        else:
            t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
            t = max(0.0, min(1.0, t))
            proj_x = ax + t * dx
            proj_y = ay + t * dy
        d = math.hypot(px - proj_x, py - proj_y)
        if d < best_dist:
            best_dist = d
            best_arc = cum + t * seg_len
        cum += seg_len

    ratio = max(0.0, min(1.0, best_arc / total_len))
    return ratio, best_dist


def project_point_to_outer_segments(
    px: float,
    py: float,
    outer_segments: Sequence[EdgeSegment],
    spans_by_seg: Mapping[int, CurveSpan],
    vertices_xy: Sequence[Point2D],
) -> Tuple[Optional[int], Optional[float], float]:
    """Project `(px, py)` onto the nearest outer `EdgeSegment`, returning `(seg_idx, arc_ratio, dist)`."""
    best_seg: Optional[int] = None
    best_ratio: Optional[float] = None
    best_dist = float("inf")

    for seg in outer_segments:
        if seg.is_internal:
            continue
        span = spans_by_seg.get(seg.segment_index)
        if span is not None and len(span.points) >= 2:
            if span.kind == "bezier" and len(span.points) == 4:
                poly = sample_cubic_bezier(
                    span.points[0], span.points[1], span.points[2], span.points[3], steps=16
                )
            elif span.kind == "bezier" and len(span.points) == 3:
                poly = sample_quadratic_bezier(
                    span.points[0], span.points[1], span.points[2], steps=16
                )
            else:
                poly = list(span.points)
        elif 0 <= seg.start_vertex < len(vertices_xy) and 0 <= seg.end_vertex < len(vertices_xy):
            poly = [vertices_xy[seg.start_vertex], vertices_xy[seg.end_vertex]]
        else:
            continue

        ratio, d = project_point_to_polyline(px, py, poly)
        if d < best_dist:
            best_dist = d
            best_seg = seg.segment_index
            best_ratio = ratio

    return best_seg, best_ratio, best_dist


def classify_internal_shape_kind(
    points: Sequence[Point2D],
    is_closed: bool,
    hint: str = "",
) -> str:
    """Classify an internal shape into `dart`, `drill_hole`, `pocket_placement`, or `internal_line`."""
    h = hint.lower()
    if "drill" in h or "hole" in h or "punch" in h:
        return "drill_hole"
    if "pocket" in h:
        return "pocket_placement"
    if "dart" in h or "pleat" in h:
        return "dart"

    clean = dedupe_consecutive_points(points, tol=1e-3, close_loop=is_closed)
    # Closed triangle or diamond (3 or 4 vertices) often represents a full dart
    if is_closed and len(clean) in (3, 4):
        return "dart"
    # Open V-shape (3 points with an acute/moderate bend angle)
    if not is_closed and len(clean) == 3:
        ax, ay = clean[0][0] - clean[1][0], clean[0][1] - clean[1][1]
        bx, by = clean[2][0] - clean[1][0], clean[2][1] - clean[1][1]
        la = math.hypot(ax, ay)
        lb = math.hypot(bx, by)
        if la > 1.0 and lb > 1.0:
            cos_theta = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
            angle_deg = math.degrees(math.acos(cos_theta))
            if 5.0 <= angle_deg <= 75.0:
                return "dart"
    return "internal_line"


def sanitize_panel_id(raw_id: str, fallback: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (raw_id or ""))
    cleaned = cleaned.strip("_")
    return cleaned or fallback
