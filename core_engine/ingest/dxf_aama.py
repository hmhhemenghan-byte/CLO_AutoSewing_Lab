"""
AAMA / ASTM DXF pattern ingestor (`ezdxf`).

Supports:
- `BLOCKS` + `INSERT` transforms (`virtual_entities()` handling translation,
  rotation, and negative-scale mirroring, plus `BoundingBox_*` filtering)
- Flat modelspace fallback when no piece blocks exist
- Layers: 1 (cut), 2 (turn/grade), 4 (notches), 7 (grainline),
  8 (internal lines / darts), 13 (drill holes), 14 (sew line), 15 (annotations)
- Ignores CLO Layer 84 (seamline duplicate)
- Chains disconnected LINE/ARC/SPLINE entities (<= 0.5 mm)
- Converts ARC / bulge / SPLINE to CurveSpan and Vertex2D(vertex_type=2|3)
- Normalizes outer contour winding to CCW
- Converts DXF units ($INSUNITS / UNITS text) to mm
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import ezdxf
from ezdxf.path import Command, make_path

from core_engine.ir import (
    AssemblyContext,
    AssemblyMetadata,
    CurveSpan,
    EdgeSegment,
    GarmentAssembly,
    Grainline2D,
    InternalShape2D,
    Notch2D,
    PanelIR,
    Vertex2D,
)

from .base import (
    IngestResult,
    PatternIngestor,
    Point2D,
    classify_internal_shape_kind,
    dedupe_consecutive_points,
    dist_2d,
    polyline_length,
    project_point_to_outer_segments,
    project_point_to_polyline,
    sample_cubic_bezier,
    sample_quadratic_bezier,
    sanitize_panel_id,
    signed_polygon_area,
    span_arc_length,
)

_INSUNITS_TO_MM = {
    1: 25.4,    # inches
    2: 304.8,   # feet
    4: 1.0,     # millimeters
    5: 10.0,    # centimeters
    6: 1000.0,  # meters
}


@dataclass
class _PrimEdge:
    kind: str  # "straight" | "bezier" | "spline"
    points: List[Point2D]
    start_vtype: int
    end_vtype: int


@dataclass
class _PrimChain:
    edges: List[_PrimEdge]
    is_closed: bool

    @property
    def start(self) -> Point2D:
        return self.edges[0].points[0]

    @property
    def end(self) -> Point2D:
        return self.edges[-1].points[-1]

    def reversed_copy(self) -> "_PrimChain":
        rev_edges: List[_PrimEdge] = []
        for edge in reversed(self.edges):
            rev_edges.append(
                _PrimEdge(
                    kind=edge.kind,
                    points=list(reversed(edge.points)),
                    start_vtype=edge.end_vtype,
                    end_vtype=edge.start_vtype,
                )
            )
        return _PrimChain(edges=rev_edges, is_closed=self.is_closed)


def _norm_layer(entity: Any) -> str:
    raw = str(getattr(entity.dxf, "layer", "0") or "0").strip()
    if raw.isdigit():
        return str(int(raw))
    return raw


def _extract_text_str(entity: Any) -> str:
    dxftype = entity.dxftype()
    if dxftype == "TEXT":
        return str(getattr(entity.dxf, "text", "") or "").strip()
    if dxftype == "MTEXT":
        try:
            return str(entity.plain_text() or "").strip()
        except Exception:
            return str(getattr(entity, "text", "") or "").strip()
    return ""


def _detect_unit_scale(doc: ezdxf.document.Drawing, warnings: List[str]) -> Tuple[float, str]:
    insunits = doc.header.get("$INSUNITS", None)
    if isinstance(insunits, int) and insunits in _INSUNITS_TO_MM:
        scale = _INSUNITS_TO_MM[insunits]
        label = {1: "inch", 2: "ft", 4: "mm", 5: "cm", 6: "m"}[insunits]
        return scale, label

    # Inspect TEXT / MTEXT for UNITS: METRIC / IMPERIAL / CM / INCH
    for ent in doc.modelspace():
        if ent.dxftype() in ("TEXT", "MTEXT"):
            txt = _extract_text_str(ent).upper()
            if "UNITS:" in txt or "UNITS " in txt:
                if "IMPERIAL" in txt or "INCH" in txt:
                    return 25.4, "inch"
                if "CENTIMETER" in txt or "CM" in txt:
                    return 10.0, "cm"
                if "METRIC" in txt or "MM" in txt or "MILLIMETER" in txt:
                    return 1.0, "mm"

    if insunits not in (None, 0):
        warnings.append(f"Unsupported $INSUNITS={insunits!r}; assuming mm")
    return 1.0, "mm"


def _scale_pt(pt: Point2D, scale: float) -> Point2D:
    return (pt[0] * scale, pt[1] * scale)


def _entity_to_chains(entity: Any, scale: float) -> List[_PrimChain]:
    """Convert a DXF curve/polyline entity into `_PrimChain` objects in mm WCS."""
    dxftype = entity.dxftype()
    if dxftype == "LINE":
        p0 = _scale_pt((float(entity.dxf.start.x), float(entity.dxf.start.y)), scale)
        p1 = _scale_pt((float(entity.dxf.end.x), float(entity.dxf.end.y)), scale)
        if dist_2d(p0, p1) <= 1e-7:
            return []
        return [_PrimChain(edges=[_PrimEdge("straight", [p0, p1], 0, 0)], is_closed=False)]

    if dxftype == "SPLINE":
        path = make_path(entity)
        flatten_tol = min(0.5, 0.5 / max(scale, 1e-6))
        pts = [_scale_pt((float(v.x), float(v.y)), scale) for v in path.flattening(flatten_tol)]
        pts = dedupe_consecutive_points(pts, tol=1e-5, close_loop=False)
        if len(pts) < 2:
            return []
        closed = bool(getattr(entity, "closed", False)) or dist_2d(pts[0], pts[-1]) <= 0.5
        if closed and dist_2d(pts[0], pts[-1]) <= 0.5 and len(pts) >= 3:
            pts[-1] = pts[0]
        return [_PrimChain(edges=[_PrimEdge("spline", pts, 2, 2)], is_closed=closed)]

    if dxftype in ("ARC", "CIRCLE", "ELLIPSE", "LWPOLYLINE", "POLYLINE"):
        path = make_path(entity)
        edges: List[_PrimEdge] = []
        cur = _scale_pt((float(path.start.x), float(path.start.y)), scale)
        for cmd in path:
            if cmd.type == Command.LINE_TO:
                end = _scale_pt((float(cmd.end.x), float(cmd.end.y)), scale)
                if dist_2d(cur, end) > 1e-6:
                    edges.append(_PrimEdge("straight", [cur, end], 0, 0))
                    cur = end
            elif cmd.type == Command.CURVE3_TO:
                ctrl = _scale_pt((float(cmd.ctrl.x), float(cmd.ctrl.y)), scale)
                end = _scale_pt((float(cmd.end.x), float(cmd.end.y)), scale)
                edges.append(_PrimEdge("bezier", [cur, ctrl, end], 3, 3))
                cur = end
            elif cmd.type == Command.CURVE4_TO:
                c1 = _scale_pt((float(cmd.ctrl1.x), float(cmd.ctrl1.y)), scale)
                c2 = _scale_pt((float(cmd.ctrl2.x), float(cmd.ctrl2.y)), scale)
                end = _scale_pt((float(cmd.end.x), float(cmd.end.y)), scale)
                edges.append(_PrimEdge("bezier", [cur, c1, c2, end], 3, 3))
                cur = end
            elif cmd.type == Command.MOVE_TO:
                cur = _scale_pt((float(cmd.end.x), float(cmd.end.y)), scale)

        if not edges:
            return []
        is_closed_flag = bool(getattr(entity, "is_closed", False) or getattr(entity, "closed", False))
        if dxftype == "CIRCLE":
            is_closed_flag = True
        if not is_closed_flag and len(edges) >= 2 and dist_2d(edges[0].points[0], edges[-1].points[-1]) <= 0.5:
            is_closed_flag = True
        if is_closed_flag and dist_2d(edges[0].points[0], edges[-1].points[-1]) > 1e-5:
            # Close gap if entity marked closed
            if dist_2d(edges[-1].points[-1], edges[0].points[0]) <= 0.5:
                edges[-1].points[-1] = edges[0].points[0]
            else:
                edges.append(_PrimEdge("straight", [edges[-1].points[-1], edges[0].points[0]], 0, 0))
        return [_PrimChain(edges=edges, is_closed=is_closed_flag)]

    return []


def _chain_open_primitives(chains: List[_PrimChain], tol: float = 0.5) -> List[_PrimChain]:
    """Merge disconnected open primitives into connected/closed `_PrimChain`s within `tol` mm."""
    closed_out: List[_PrimChain] = [c for c in chains if c.is_closed]
    pool: List[_PrimChain] = [
        _PrimChain(edges=list(c.edges), is_closed=False) for c in chains if not c.is_closed and c.edges
    ]

    while pool:
        current = pool.pop(0)
        progressed = True
        while progressed and pool:
            progressed = False
            best_idx = -1
            best_dist = tol
            best_reverse = False
            best_prepend = False

            for idx, cand in enumerate(pool):
                d_end_start = dist_2d(current.end, cand.start)
                if d_end_start <= best_dist:
                    best_dist = d_end_start
                    best_idx = idx
                    best_reverse = False
                    best_prepend = False

                d_end_end = dist_2d(current.end, cand.end)
                if d_end_end <= best_dist:
                    best_dist = d_end_end
                    best_idx = idx
                    best_reverse = True
                    best_prepend = False

                d_start_end = dist_2d(current.start, cand.end)
                if d_start_end <= best_dist:
                    best_dist = d_start_end
                    best_idx = idx
                    best_reverse = False
                    best_prepend = True

                d_start_start = dist_2d(current.start, cand.start)
                if d_start_start <= best_dist:
                    best_dist = d_start_start
                    best_idx = idx
                    best_reverse = True
                    best_prepend = True

            if best_idx >= 0:
                chosen = pool.pop(best_idx)
                if best_reverse:
                    chosen = chosen.reversed_copy()
                if best_prepend:
                    # Snap chosen.end to current.start
                    chosen.edges[-1].points[-1] = current.start
                    current = _PrimChain(edges=chosen.edges + current.edges, is_closed=False)
                else:
                    # Snap chosen.start to current.end
                    chosen.edges[0].points[0] = current.end
                    current = _PrimChain(edges=current.edges + chosen.edges, is_closed=False)
                progressed = True

        if len(current.edges) >= 1 and dist_2d(current.start, current.end) <= tol:
            # Close loop cleanly
            if len(current.edges) >= 2 or len(current.edges[0].points) >= 3:
                current.edges[-1].points[-1] = current.start
                current.is_closed = True
        closed_out.append(current)

    return closed_out


def _chain_polygon_points(chain: _PrimChain) -> List[Point2D]:
    pts: List[Point2D] = []
    for edge in chain.edges:
        if edge.kind == "bezier" and len(edge.points) == 4:
            sampled = sample_cubic_bezier(
                edge.points[0], edge.points[1], edge.points[2], edge.points[3], steps=12
            )
            pts.extend(sampled[:-1])
        elif edge.kind == "bezier" and len(edge.points) == 3:
            sampled = sample_quadratic_bezier(
                edge.points[0], edge.points[1], edge.points[2], steps=12
            )
            pts.extend(sampled[:-1])
        else:
            pts.extend(edge.points[:-1])
    if not chain.is_closed and chain.edges:
        pts.append(chain.end)
    return pts


def _point_in_polygon(px: float, py: float, poly: Sequence[Point2D]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def _chain_bbox(chain: _PrimChain) -> Tuple[float, float, float, float]:
    xs = [p[0] for e in chain.edges for p in e.points]
    ys = [p[1] for e in chain.edges for p in e.points]
    return (min(xs), min(ys), max(xs), max(ys))


def _normalize_chain_ccw(chain: _PrimChain) -> _PrimChain:
    pts = _chain_polygon_points(chain)
    if len(pts) >= 3 and signed_polygon_area(pts) < 0.0:
        return chain.reversed_copy()
    return chain


class AamaDxfIngestor(PatternIngestor):
    """Ingestor for AAMA / ASTM DXF pattern files."""

    format_name = "dxf"

    def can_handle(self, source: Union[str, Path, Mapping[str, Any]]) -> bool:
        if isinstance(source, Mapping):
            return False
        return Path(source).suffix.lower() == ".dxf"

    def ingest(
        self,
        source: Union[str, Path, Mapping[str, Any]],
        *,
        garment_category: str = "other",
    ) -> IngestResult:
        if isinstance(source, Mapping):
            raise ValueError("AamaDxfIngestor requires a DXF file path, not a dict")
        path = Path(source)
        doc = ezdxf.readfile(str(path))

        warnings: List[str] = []
        scale, detected_unit = _detect_unit_scale(doc, warnings)

        msp = doc.modelspace()
        inserts = [
            e
            for e in msp.query("INSERT")
            if not str(getattr(e.dxf, "name", "")).lower().startswith("boundingbox")
        ]

        piece_groups: List[Tuple[str, List[Any]]] = []
        if inserts:
            for ins in inserts:
                block_name = str(ins.dxf.name)
                try:
                    v_ents = list(ins.virtual_entities())
                except Exception as exc:
                    warnings.append(f"INSERT {block_name!r} failed virtual_entities(): {exc}")
                    continue
                if not any(_norm_layer(e) in ("1", "14", "8") for e in v_ents):
                    continue
                piece_groups.append((block_name, v_ents))

        if not piece_groups:
            # Flat modelspace fallback
            piece_groups = self._partition_flat_modelspace(list(msp), scale)

        panels: List[PanelIR] = []
        context = AssemblyContext(
            source_metadata={
                "warnings": warnings,
                "detected_dxf_units": detected_unit,
                "unit_scale_to_mm": scale,
            }
        )
        used_ids = set()

        for idx, (default_name, entities) in enumerate(piece_groups):
            panel_ir, spans, internal_shapes, meta = self._build_panel_from_entities(
                idx=idx,
                default_name=default_name,
                entities=entities,
                scale=scale,
                used_ids=used_ids,
                warnings=warnings,
            )
            if panel_ir is None:
                continue
            panels.append(panel_ir)
            context.panel_curves[panel_ir.panel_id] = spans
            if internal_shapes:
                context.panel_internal_shapes[panel_ir.panel_id] = internal_shapes
            if meta:
                context.source_metadata.setdefault("panel_dxf_meta", {})[panel_ir.panel_id] = meta

        assembly = GarmentAssembly(
            metadata=AssemblyMetadata(
                source_format="dxf",
                source_path=str(path),
                garment_category=garment_category,
                units="mm",
                notes=f"Ingested {len(panels)} panels from AAMA/ASTM DXF (source unit={detected_unit})",
            ),
            panels=panels,
            seams=[],
        )
        assembly.validate()
        context.validate()
        return IngestResult(assembly=assembly, context=context)

    def _partition_flat_modelspace(
        self,
        entities: List[Any],
        scale: float,
    ) -> List[Tuple[str, List[Any]]]:
        """Group flat modelspace entities by outer boundary loops on Layer 14 / Layer 1."""
        non_insert = [e for e in entities if e.dxftype() != "INSERT" and _norm_layer(e) != "84"]
        sew_raw: List[_PrimChain] = []
        cut_raw: List[_PrimChain] = []
        for ent in non_insert:
            layer = _norm_layer(ent)
            if layer == "14":
                sew_raw.extend(_entity_to_chains(ent, scale))
            elif layer == "1":
                cut_raw.extend(_entity_to_chains(ent, scale))

        boundary_loops = [c for c in _chain_open_primitives(sew_raw) if c.is_closed]
        if not boundary_loops:
            boundary_loops = [c for c in _chain_open_primitives(cut_raw) if c.is_closed]

        if len(boundary_loops) <= 1:
            return [("Panel_1", non_insert)] if non_insert else []

        # Multiple flat panels in modelspace: bucket entities by full boundary containment first,
        # then minimum distance to boundary polygon, then centroid distance.
        polys = [_chain_polygon_points(loop) for loop in boundary_loops]
        closed_polys = [p + [p[0]] if p else [] for p in polys]
        areas = [abs(signed_polygon_area(p)) for p in polys]
        bboxes = [_chain_bbox(loop) for loop in boundary_loops]
        centroids = [
            (0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])) for bb in bboxes
        ]
        buckets: List[List[Any]] = [[] for _ in boundary_loops]

        for ent in non_insert:
            pt = self._representative_point(ent, scale)
            if pt is None:
                continue
            containing = [i for i, poly in enumerate(polys) if _point_in_polygon(pt[0], pt[1], poly)]
            if containing:
                assigned = min(containing, key=lambda i: areas[i])
            else:
                # Fallback to minimum distance to boundary polygon, breaking ties with centroid distance
                assigned = min(
                    range(len(boundary_loops)),
                    key=lambda i: (
                        round(project_point_to_polyline(pt[0], pt[1], closed_polys[i])[1], 6),
                        dist_2d(pt, centroids[i]),
                    ),
                )
            buckets[assigned].append(ent)

        return [(f"Panel_{i + 1}", grp) for i, grp in enumerate(buckets) if grp]

    @staticmethod
    def _representative_point(ent: Any, scale: float) -> Optional[Point2D]:
        dxftype = ent.dxftype()
        if dxftype == "POINT":
            return _scale_pt((float(ent.dxf.location.x), float(ent.dxf.location.y)), scale)
        if dxftype in ("TEXT", "MTEXT"):
            loc = getattr(ent.dxf, "insert", None)
            if loc is not None:
                return _scale_pt((float(loc.x), float(loc.y)), scale)
        if dxftype == "LINE":
            p0 = _scale_pt((float(ent.dxf.start.x), float(ent.dxf.start.y)), scale)
            p1 = _scale_pt((float(ent.dxf.end.x), float(ent.dxf.end.y)), scale)
            return (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
        chains = _entity_to_chains(ent, scale)
        if chains and chains[0].edges:
            all_pts = [p for e in chains[0].edges for p in e.points]
            return all_pts[len(all_pts) // 2]
        return None

    def _build_panel_from_entities(
        self,
        *,
        idx: int,
        default_name: str,
        entities: List[Any],
        scale: float,
        used_ids: set,
        warnings: List[str],
    ) -> Tuple[Optional[PanelIR], List[CurveSpan], List[InternalShape2D], Dict[str, Any]]:
        layer_1_chains: List[_PrimChain] = []
        layer_14_chains: List[_PrimChain] = []
        layer_8_chains: List[_PrimChain] = []
        layer_2_points: List[Point2D] = []
        layer_4_entities: List[Any] = []
        layer_7_entities: List[Any] = []
        layer_13_entities: List[Any] = []
        annotations: List[str] = []
        piece_name_text: Optional[str] = None
        dxf_meta: Dict[str, Any] = {}

        for ent in entities:
            layer = _norm_layer(ent)
            if layer == "84":
                continue

            dxftype = ent.dxftype()
            if dxftype in ("TEXT", "MTEXT"):
                txt = _extract_text_str(ent)
                if not txt:
                    continue
                m_name = re.match(r"PIECE\s*NAME\s*:\s*(.+)$", txt, flags=re.IGNORECASE)
                if m_name:
                    candidate = m_name.group(1).strip()
                    if candidate:
                        piece_name_text = candidate
                elif txt.upper().startswith("SIZE:"):
                    dxf_meta["size"] = txt.split(":", 1)[1].strip()
                elif txt.upper().startswith("QUANTITY:"):
                    dxf_meta["quantity"] = txt.split(":", 1)[1].strip()
                elif layer == "15":
                    annotations.append(txt)
                    if piece_name_text is None and not txt.startswith("#"):
                        piece_name_text = txt
                continue

            if layer == "1":
                layer_1_chains.extend(_entity_to_chains(ent, scale))
            elif layer == "14":
                layer_14_chains.extend(_entity_to_chains(ent, scale))
            elif layer == "8":
                layer_8_chains.extend(_entity_to_chains(ent, scale))
            elif layer == "2" and dxftype == "POINT":
                layer_2_points.append(
                    _scale_pt((float(ent.dxf.location.x), float(ent.dxf.location.y)), scale)
                )
            elif layer == "4":
                layer_4_entities.append(ent)
            elif layer == "7":
                layer_7_entities.append(ent)
            elif layer == "13":
                layer_13_entities.append(ent)

        sew_chained = _chain_open_primitives(layer_14_chains, tol=0.5)
        cut_chained = _chain_open_primitives(layer_1_chains, tol=0.5)

        sew_closed = [c for c in sew_chained if c.is_closed and len(_chain_polygon_points(c)) >= 3]
        cut_closed = [c for c in cut_chained if c.is_closed and len(_chain_polygon_points(c)) >= 3]

        boundary_source_layer = "14" if sew_closed else "1"
        candidates = sew_closed or cut_closed or sew_chained or cut_chained
        if not candidates:
            warnings.append(f"DXF piece {default_name!r} has no boundary geometry; skipped")
            return None, [], [], {}

        # Select primary boundary loop by largest polygon area
        boundary = max(
            candidates,
            key=lambda ch: abs(signed_polygon_area(_chain_polygon_points(ch))),
        )
        if boundary.is_closed:
            boundary = _normalize_chain_ccw(boundary)

        # Build outer vertices, EdgeSegments, and CurveSpans
        vertices: List[Vertex2D] = []
        segments: List[EdgeSegment] = []
        spans: List[CurveSpan] = []

        edges = boundary.edges
        n_edges = len(edges)
        for e_i, edge in enumerate(edges):
            if e_i == 0:
                start_v_idx = 0
                vertices.append(
                    Vertex2D(
                        x=edge.points[0][0],
                        y=edge.points[0][1],
                        vertex_type=edge.start_vtype,
                        is_sewing_split_point=False,
                    )
                )
            else:
                start_v_idx = len(vertices) - 1
                # Upgrade shared vertex type if curved
                if edge.start_vtype > vertices[start_v_idx].vertex_type:
                    vertices[start_v_idx].vertex_type = edge.start_vtype

            if boundary.is_closed and e_i == n_edges - 1:
                end_v_idx = 0
                if edge.end_vtype > vertices[0].vertex_type:
                    vertices[0].vertex_type = edge.end_vtype
            else:
                end_v_idx = len(vertices)
                vertices.append(
                    Vertex2D(
                        x=edge.points[-1][0],
                        y=edge.points[-1][1],
                        vertex_type=edge.end_vtype,
                        is_sewing_split_point=False,
                    )
                )

            arc_len = span_arc_length(edge.kind, edge.points)
            segments.append(
                EdgeSegment(
                    segment_index=e_i,
                    start_vertex=start_v_idx,
                    end_vertex=end_v_idx,
                    arc_length_mm=arc_len,
                    is_internal=False,
                    inner_shape_index=None,
                )
            )
            spans.append(
                CurveSpan(
                    segment_index=e_i,
                    kind=edge.kind,
                    points=list(edge.points),
                )
            )

        panel_name = piece_name_text or default_name
        base_id = sanitize_panel_id(panel_name, f"panel_{idx}")
        panel_id = base_id
        suffix = 1
        while panel_id in used_ids:
            panel_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(panel_id)

        # Layer 2 turn/grade points metadata
        if layer_2_points:
            dxf_meta["grade_points_count"] = len(layer_2_points)
        if annotations:
            dxf_meta["annotations"] = annotations
        dxf_meta["boundary_layer"] = boundary_source_layer

        # Layer 8 internal lines / darts
        internal_shapes: List[InternalShape2D] = []
        chained_internal = _chain_open_primitives(layer_8_chains, tol=0.5)
        for ch in chained_internal:
            shape_idx = len(internal_shapes)
            shape_id = f"{panel_id}_int_{shape_idx}"
            pts: List[Point2D] = []
            vtypes: List[int] = []
            base_v_idx = len(vertices)
            total_len = 0.0

            for e_i, edge in enumerate(ch.edges):
                if e_i == 0:
                    start_v_idx = len(vertices)
                    vertices.append(
                        Vertex2D(x=edge.points[0][0], y=edge.points[0][1], vertex_type=edge.start_vtype)
                    )
                    pts.append(edge.points[0])
                    vtypes.append(edge.start_vtype)
                else:
                    start_v_idx = len(vertices) - 1

                if ch.is_closed and e_i == len(ch.edges) - 1:
                    end_v_idx = base_v_idx
                else:
                    end_v_idx = len(vertices)
                    vertices.append(
                        Vertex2D(x=edge.points[-1][0], y=edge.points[-1][1], vertex_type=edge.end_vtype)
                    )
                    pts.append(edge.points[-1])
                    vtypes.append(edge.end_vtype)

                seg_len = span_arc_length(edge.kind, edge.points)
                total_len += seg_len
                seg_idx = len(segments)
                segments.append(
                    EdgeSegment(
                        segment_index=seg_idx,
                        start_vertex=start_v_idx,
                        end_vertex=end_v_idx,
                        arc_length_mm=seg_len,
                        is_internal=True,
                        inner_shape_index=shape_idx,
                    )
                )
                spans.append(
                    CurveSpan(
                        segment_index=seg_idx,
                        kind=edge.kind,
                        points=list(edge.points),
                    )
                )

            shape_kind = classify_internal_shape_kind(pts, is_closed=ch.is_closed)
            internal_shapes.append(
                InternalShape2D(
                    shape_index=shape_idx,
                    shape_id=shape_id,
                    kind=shape_kind,
                    points=pts,
                    is_closed=ch.is_closed,
                    vertex_types=vtypes,
                    arc_length_mm=total_len,
                )
            )

        # Layer 13 drill holes (POINT / CIRCLE)
        for ent in layer_13_entities:
            dxftype = ent.dxftype()
            shape_idx = len(internal_shapes)
            shape_id = f"{panel_id}_drill_{shape_idx}"
            if dxftype == "POINT":
                pt = _scale_pt((float(ent.dxf.location.x), float(ent.dxf.location.y)), scale)
                v_idx = len(vertices)
                vertices.append(Vertex2D(x=pt[0], y=pt[1], vertex_type=0))
                seg_idx = len(segments)
                segments.append(
                    EdgeSegment(
                        segment_index=seg_idx,
                        start_vertex=v_idx,
                        end_vertex=v_idx,
                        arc_length_mm=0.0,
                        is_internal=True,
                        inner_shape_index=shape_idx,
                    )
                )
                spans.append(CurveSpan(segment_index=seg_idx, kind="straight", points=[pt, pt]))
                internal_shapes.append(
                    InternalShape2D(
                        shape_index=shape_idx,
                        shape_id=shape_id,
                        kind="drill_hole",
                        points=[pt],
                        is_closed=False,
                        vertex_types=[0],
                        arc_length_mm=0.0,
                    )
                )
            else:
                chains = _entity_to_chains(ent, scale)
                for ch in chains:
                    shape_idx = len(internal_shapes)
                    shape_id = f"{panel_id}_drill_{shape_idx}"
                    base_v_idx = len(vertices)
                    pts: List[Point2D] = []
                    vtypes: List[int] = []
                    total_len = 0.0
                    for e_i, edge in enumerate(ch.edges):
                        if e_i == 0:
                            start_v_idx = len(vertices)
                            vertices.append(
                                Vertex2D(
                                    x=edge.points[0][0],
                                    y=edge.points[0][1],
                                    vertex_type=edge.start_vtype,
                                )
                            )
                            pts.append(edge.points[0])
                            vtypes.append(edge.start_vtype)
                        else:
                            start_v_idx = len(vertices) - 1
                        if ch.is_closed and e_i == len(ch.edges) - 1:
                            end_v_idx = base_v_idx
                        else:
                            end_v_idx = len(vertices)
                            vertices.append(
                                Vertex2D(
                                    x=edge.points[-1][0],
                                    y=edge.points[-1][1],
                                    vertex_type=edge.end_vtype,
                                )
                            )
                            pts.append(edge.points[-1])
                            vtypes.append(edge.end_vtype)
                        seg_len = span_arc_length(edge.kind, edge.points)
                        total_len += seg_len
                        seg_idx = len(segments)
                        segments.append(
                            EdgeSegment(
                                segment_index=seg_idx,
                                start_vertex=start_v_idx,
                                end_vertex=end_v_idx,
                                arc_length_mm=seg_len,
                                is_internal=True,
                                inner_shape_index=shape_idx,
                            )
                        )
                        spans.append(
                            CurveSpan(segment_index=seg_idx, kind=edge.kind, points=list(edge.points))
                        )
                    internal_shapes.append(
                        InternalShape2D(
                            shape_index=shape_idx,
                            shape_id=shape_id,
                            kind="drill_hole",
                            points=pts,
                            is_closed=ch.is_closed,
                            vertex_types=vtypes,
                            arc_length_mm=total_len,
                        )
                    )

        # Layer 4 notches -> project onto outer segments
        outer_segments = [s for s in segments if not s.is_internal]
        spans_by_seg = {sp.segment_index: sp for sp in spans}
        vertices_xy = [(v.x, v.y) for v in vertices]
        notches: List[Notch2D] = []

        for ent in layer_4_entities:
            cand_pts: List[Point2D] = []
            notch_type = "slit"
            dxftype = ent.dxftype()
            if dxftype == "POINT":
                cand_pts = [_scale_pt((float(ent.dxf.location.x), float(ent.dxf.location.y)), scale)]
                notch_type = "point"
            elif dxftype == "LINE":
                p0 = _scale_pt((float(ent.dxf.start.x), float(ent.dxf.start.y)), scale)
                p1 = _scale_pt((float(ent.dxf.end.x), float(ent.dxf.end.y)), scale)
                cand_pts = [p0, p1, (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))]
                notch_type = "slit"
            else:
                chains = _entity_to_chains(ent, scale)
                for ch in chains:
                    for edge in ch.edges:
                        cand_pts.extend(edge.points)
                notch_type = "v_notch" if len(cand_pts) >= 3 else "slit"

            if not cand_pts:
                continue

            best_pt = cand_pts[0]
            best_seg: Optional[int] = None
            best_ratio: Optional[float] = None
            best_dist = float("inf")
            for cpt in cand_pts:
                seg_i, ratio, d = project_point_to_outer_segments(
                    cpt[0], cpt[1], outer_segments, spans_by_seg, vertices_xy
                )
                if d < best_dist:
                    best_dist = d
                    best_pt = cpt
                    best_seg = seg_i
                    best_ratio = ratio

            notches.append(
                Notch2D(
                    x=best_pt[0],
                    y=best_pt[1],
                    segment_index=best_seg,
                    arc_ratio=best_ratio,
                    notch_type=notch_type,
                )
            )

        # Layer 7 grainline
        grainline: Optional[Grainline2D] = None
        for ent in layer_7_entities:
            dxftype = ent.dxftype()
            if dxftype == "LINE":
                p0 = _scale_pt((float(ent.dxf.start.x), float(ent.dxf.start.y)), scale)
                p1 = _scale_pt((float(ent.dxf.end.x), float(ent.dxf.end.y)), scale)
                if dist_2d(p0, p1) > 1e-4:
                    grainline = Grainline2D(start_x=p0[0], start_y=p0[1], end_x=p1[0], end_y=p1[1])
                    break
            else:
                chains = _entity_to_chains(ent, scale)
                if chains and chains[0].edges:
                    p0 = chains[0].start
                    p1 = chains[0].end
                    if dist_2d(p0, p1) > 1e-4:
                        grainline = Grainline2D(start_x=p0[0], start_y=p0[1], end_x=p1[0], end_y=p1[1])
                        break

        panel_ir = PanelIR(
            panel_id=panel_id,
            name=panel_name,
            semantic_role="unknown",
            side="unknown",
            vertices=vertices,
            segments=segments,
            notches=notches,
            grainline=grainline,
            arrangement=None,
        )
        return panel_ir, spans, internal_shapes, dxf_meta
