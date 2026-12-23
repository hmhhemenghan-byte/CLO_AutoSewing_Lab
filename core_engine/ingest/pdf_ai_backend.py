"""
Real PDF / PDF-compatible Adobe Illustrator (.ai) vector pattern extractor using PyMuPDF.

Converts PDF point coordinates (top-left origin) into CAD millimeters (bottom-left +Y up),
extracts straight lines, cubic Bezier curves, rectangles, and quads, separates outer
panel contours from internal shapes/darts/grainlines, identifies short boundary notch
ticks, and attaches nearby text labels as panel names.
"""

import math
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from .base import dist_2d, signed_polygon_area
from .vector_pdf_ai import (
    VectorPathPrimitive,
    VectorPatternBackend,
    VectorShapeGroup,
)

PT_TO_MM = 25.4 / 72.0


def _bbox_of_points(pts: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _bbox_area(bbox: Tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _point_in_bbox(
    pt: Tuple[float, float], bbox: Tuple[float, float, float, float], pad: float = 0.0
) -> bool:
    return (
        bbox[0] - pad <= pt[0] <= bbox[2] + pad
        and bbox[1] - pad <= pt[1] <= bbox[3] + pad
    )


def _point_to_segment_dist(
    p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return dist_2d(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return dist_2d(p, (a[0] + t * dx, a[1] + t * dy))


def _primitive_length(prim: VectorPathPrimitive) -> float:
    if prim.kind == "line" and len(prim.points) >= 2:
        return dist_2d(prim.points[0], prim.points[-1])
    total = 0.0
    for i in range(len(prim.points) - 1):
        total += dist_2d(prim.points[i], prim.points[i + 1])
    return total


def _drawing_to_primitives(
    drawing: dict, page_height_pt: float
) -> Tuple[List[VectorPathPrimitive], bool]:
    """Convert one PyMuPDF drawing dict into millimeter `VectorPathPrimitive`s (+Y up)."""

    def _pt(p: Any) -> Tuple[float, float]:
        return (float(p.x) * PT_TO_MM, (page_height_pt - float(p.y)) * PT_TO_MM)

    items = drawing.get("items") or []
    is_closed = bool(drawing.get("closePath", False))
    prims: List[VectorPathPrimitive] = []

    for item in items:
        if not item:
            continue
        op = item[0]
        if op == "l" and len(item) >= 3:
            p0, p1 = _pt(item[1]), _pt(item[2])
            if dist_2d(p0, p1) > 1e-4:
                prims.append(VectorPathPrimitive("line", [p0, p1], "outline", closed=is_closed))
        elif op == "c" and len(item) >= 5:
            p0, p1, p2, p3 = _pt(item[1]), _pt(item[2]), _pt(item[3]), _pt(item[4])
            prims.append(
                VectorPathPrimitive("cubic_bezier", [p0, p1, p2, p3], "outline", closed=is_closed)
            )
        elif op == "re" and len(item) >= 2:
            rect = item[1]
            x0 = float(rect.x0) * PT_TO_MM
            x1 = float(rect.x1) * PT_TO_MM
            y0 = (page_height_pt - float(rect.y1)) * PT_TO_MM
            y1 = (page_height_pt - float(rect.y0)) * PT_TO_MM
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            for i in range(4):
                prims.append(
                    VectorPathPrimitive(
                        "line", [corners[i], corners[(i + 1) % 4]], "outline", closed=True
                    )
                )
            is_closed = True
        elif op == "qu" and len(item) >= 2:
            quad = item[1]
            corners = [_pt(quad.ul), _pt(quad.ur), _pt(quad.lr), _pt(quad.ll)]
            for i in range(4):
                prims.append(
                    VectorPathPrimitive(
                        "line", [corners[i], corners[(i + 1) % 4]], "outline", closed=True
                    )
                )
            is_closed = True

    return prims, is_closed


def _loop_polygon_points(prims: Sequence[VectorPathPrimitive]) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for prim in prims:
        if not prim.points:
            continue
        if not pts:
            pts.append(prim.points[0])
        pts.append(prim.points[-1])
    return pts


def _is_visually_closed(prims: Sequence[VectorPathPrimitive], tol_mm: float = 1.0) -> bool:
    if not prims:
        return False
    if all(p.closed for p in prims):
        return True
    return dist_2d(prims[0].points[0], prims[-1].points[-1]) <= tol_mm


def _chain_open_drawings(
    open_drawings: List[List[VectorPathPrimitive]], tol_mm: float = 1.0
) -> Tuple[List[List[VectorPathPrimitive]], List[List[VectorPathPrimitive]]]:
    """Chain contiguous open line/curve paths into closed loops when endpoints meet."""
    remaining = [list(d) for d in open_drawings if d]
    closed_loops: List[List[VectorPathPrimitive]] = []
    leftovers: List[List[VectorPathPrimitive]] = []

    while remaining:
        current = remaining.pop(0)
        changed = True
        while changed:
            changed = False
            start_pt = current[0].points[0]
            end_pt = current[-1].points[-1]
            if len(current) >= 2 and dist_2d(start_pt, end_pt) <= tol_mm:
                break
            best_idx = -1
            best_reverse = False
            best_dist = tol_mm
            for i, cand in enumerate(remaining):
                cs = cand[0].points[0]
                ce = cand[-1].points[-1]
                d_fwd = dist_2d(end_pt, cs)
                d_rev = dist_2d(end_pt, ce)
                if d_fwd <= best_dist:
                    best_dist = d_fwd
                    best_idx = i
                    best_reverse = False
                elif d_rev <= best_dist:
                    best_dist = d_rev
                    best_idx = i
                    best_reverse = True
            if best_idx != -1:
                nxt = remaining.pop(best_idx)
                if best_reverse:
                    nxt = [
                        VectorPathPrimitive(p.kind, list(reversed(p.points)), p.layer_hint, p.closed)
                        for p in reversed(nxt)
                    ]
                current.extend(nxt)
                changed = True

        if len(current) >= 2 and dist_2d(current[0].points[0], current[-1].points[-1]) <= tol_mm:
            for p in current:
                p.closed = True
            closed_loops.append(current)
        else:
            leftovers.append(current)

    return closed_loops, leftovers


def _infer_internal_layer_hint(
    prims: Sequence[VectorPathPrimitive], is_closed: bool
) -> str:
    pts = _loop_polygon_points(prims)
    if is_closed and len(pts) >= 3:
        bbox = _bbox_of_points(pts)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if max(w, h) <= 15.0:
            return "drill_hole"
        return "internal_line"
    if len(prims) == 2 and prims[0].kind == "line" and prims[1].kind == "line":
        return "dart"
    if len(prims) == 1 and prims[0].kind == "line":
        p0, p1 = prims[0].points[0], prims[0].points[-1]
        dx = abs(p1[0] - p0[0])
        dy = abs(p1[1] - p0[1])
        length = math.hypot(dx, dy)
        if length >= 40.0 and dx <= 0.15 * max(dy, 1e-6):
            return "grainline"
    return "internal_line"


class PdfAiVectorBackend(VectorPatternBackend):
    """Extract 2D garment pattern panels from PDF or PDF-compatible `.ai` files via PyMuPDF."""

    def __init__(
        self,
        *,
        min_panel_area_mm2: float = 2500.0,
        max_notch_len_mm: float = 15.0,
        notch_snap_tol_mm: float = 5.0,
    ) -> None:
        self.min_panel_area_mm2 = float(min_panel_area_mm2)
        self.max_notch_len_mm = float(max_notch_len_mm)
        self.notch_snap_tol_mm = float(notch_snap_tol_mm)

    def extract_shapes(self, source_path: Path) -> List[VectorShapeGroup]:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"Vector pattern file not found: {path}")

        import pymupdf

        try:
            doc = pymupdf.open(str(path))
        except Exception as exc:
            if path.suffix.lower() == ".ai":
                raise ValueError(
                    "Adobe Illustrator file is not PDF-compatible; re-save with "
                    "'Create PDF Compatible File' enabled."
                ) from exc
            raise ValueError(f"Failed to open PDF vector file {path.name}: {exc}") from exc

        try:
            if doc.page_count == 0:
                raise ValueError(f"PDF vector file contains no pages: {path.name}")
            groups: List[VectorShapeGroup] = []
            for page_idx in range(doc.page_count):
                page = doc[page_idx]
                page_groups = self._extract_page(page, page_idx=page_idx)
                groups.extend(page_groups)
            return groups
        finally:
            doc.close()

    def _extract_page(self, page: Any, *, page_idx: int) -> List[VectorShapeGroup]:
        page_w_mm = float(page.rect.width) * PT_TO_MM
        page_h_pt = float(page.rect.height)
        page_h_mm = page_h_pt * PT_TO_MM
        page_area_mm2 = max(1.0, page_w_mm * page_h_mm)

        closed_candidates: List[List[VectorPathPrimitive]] = []
        open_candidates: List[List[VectorPathPrimitive]] = []

        for drawing in page.get_drawings() or []:
            prims, flag_closed = _drawing_to_primitives(drawing, page_h_pt)
            if not prims:
                continue
            if flag_closed or _is_visually_closed(prims):
                for p in prims:
                    p.closed = True
                closed_candidates.append(prims)
            else:
                open_candidates.append(prims)

        chained_closed, open_leftovers = _chain_open_drawings(open_candidates, tol_mm=1.5)
        closed_candidates.extend(chained_closed)

        # Filter outer panel loops vs small inner loops / full-page borders
        panel_loops: List[Tuple[List[VectorPathPrimitive], Tuple[float, float, float, float], float]] = []
        small_closed: List[Tuple[List[VectorPathPrimitive], Tuple[float, float, float, float]]] = []

        for loop in closed_candidates:
            pts = _loop_polygon_points(loop)
            if len(pts) < 2:
                continue
            bbox = _bbox_of_points(pts)
            area = abs(signed_polygon_area(pts)) if len(pts) >= 3 else _bbox_area(bbox)
            if area <= 0.0:
                area = _bbox_area(bbox)

            # Skip full-page decorative border frames (> 96% of page area)
            if area >= 0.96 * page_area_mm2 and len(closed_candidates) > 1:
                continue

            if area >= self.min_panel_area_mm2:
                panel_loops.append((loop, bbox, area))
            else:
                small_closed.append((loop, bbox))

        # Sort largest first to detect nested loops (inner cutouts vs separate panels)
        panel_loops.sort(key=lambda item: item[2], reverse=True)
        outer_panels: List[Tuple[List[VectorPathPrimitive], Tuple[float, float, float, float]]] = []
        nested_closed: List[Tuple[List[VectorPathPrimitive], Tuple[float, float, float, float]]] = list(
            small_closed
        )

        for loop, bbox, _area in panel_loops:
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])
            contained = False
            for _ob_loop, ob_bbox in outer_panels:
                if (
                    _point_in_bbox((cx, cy), ob_bbox, pad=-0.5)
                    and bbox[0] > ob_bbox[0]
                    and bbox[2] < ob_bbox[2]
                    and bbox[1] > ob_bbox[1]
                    and bbox[3] < ob_bbox[3]
                ):
                    contained = True
                    break
            if contained:
                nested_closed.append((loop, bbox))
            else:
                outer_panels.append((loop, bbox))

        # If no large closed loops found, keep empty list
        if not outer_panels:
            return []

        # Build panel groups
        groups: List[VectorShapeGroup] = []
        panel_bboxes: List[Tuple[float, float, float, float]] = []
        panel_outline_segs: List[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = []

        for idx, (loop, bbox) in enumerate(outer_panels):
            for p in loop:
                p.layer_hint = "outline"
                p.closed = True
            name = f"PDF_P{page_idx + 1}_Panel_{idx + 1}" if page_idx > 0 else f"Panel_{idx + 1}"
            groups.append(VectorShapeGroup(name=name, primitives=list(loop)))
            panel_bboxes.append(bbox)
            segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            for p in loop:
                if len(p.points) >= 2:
                    segs.append((p.points[0], p.points[-1]))
            panel_outline_segs.append(segs)

        def _assign_to_panel(pt: Tuple[float, float], pad: float = 2.0) -> Optional[int]:
            candidates = [
                i for i, bb in enumerate(panel_bboxes) if _point_in_bbox(pt, bb, pad=pad)
            ]
            if not candidates:
                return None
            if len(candidates) == 1:
                return candidates[0]
            return min(
                candidates,
                key=lambda i: dist_2d(
                    pt,
                    (
                        0.5 * (panel_bboxes[i][0] + panel_bboxes[i][2]),
                        0.5 * (panel_bboxes[i][1] + panel_bboxes[i][3]),
                    ),
                ),
            )

        # Assign nested closed shapes as internal lines / drill holes
        for loop, bbox in nested_closed:
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])
            p_idx = _assign_to_panel((cx, cy), pad=1.0)
            if p_idx is None:
                continue
            hint = _infer_internal_layer_hint(loop, is_closed=True)
            for p in loop:
                groups[p_idx].primitives.append(
                    VectorPathPrimitive(p.kind, list(p.points), hint, closed=True)
                )

        # Assign open leftovers as notches, darts, grainlines, or internal lines
        for open_path in open_leftovers:
            if not open_path:
                continue
            total_len = sum(_primitive_length(p) for p in open_path)
            p_start = open_path[0].points[0]
            p_end = open_path[-1].points[-1]
            mid = (0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1]))

            # Check if short notch tick near any panel outer edge
            if total_len <= self.max_notch_len_mm:
                best_notch: Optional[Tuple[int, float, Tuple[float, float]]] = None
                for p_idx, segs in enumerate(panel_outline_segs):
                    for sa, sb in segs:
                        d0 = _point_to_segment_dist(p_start, sa, sb)
                        d1 = _point_to_segment_dist(p_end, sa, sb)
                        d_min, pt_on_edge = (d0, p_start) if d0 <= d1 else (d1, p_end)
                        if d_min <= self.notch_snap_tol_mm:
                            if best_notch is None or d_min < best_notch[1]:
                                best_notch = (p_idx, d_min, pt_on_edge)
                if best_notch is not None:
                    groups[best_notch[0]].notches.append(best_notch[2])
                    continue

            p_idx = _assign_to_panel(mid, pad=3.0)
            if p_idx is None:
                continue
            hint = _infer_internal_layer_hint(open_path, is_closed=False)
            for p in open_path:
                groups[p_idx].primitives.append(
                    VectorPathPrimitive(p.kind, list(p.points), hint, closed=False)
                )

        # Attach text labels from PDF words inside/near each panel bbox
        words = page.get_text("words") or []
        per_panel_words: List[List[str]] = [[] for _ in groups]
        for w in words:
            if len(w) < 5:
                continue
            wx = 0.5 * (float(w[0]) + float(w[2])) * PT_TO_MM
            wy = (page_h_pt - 0.5 * (float(w[1]) + float(w[3]))) * PT_TO_MM
            text = str(w[4]).strip()
            if not text:
                continue
            p_idx = _assign_to_panel((wx, wy), pad=10.0)
            if p_idx is not None:
                per_panel_words[p_idx].append(text)

        for idx, tokens in enumerate(per_panel_words):
            if tokens:
                label = " ".join(tokens)
                groups[idx].text_labels.extend(tokens)
                groups[idx].name = label

        return groups
