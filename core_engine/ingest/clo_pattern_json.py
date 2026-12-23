"""
CLO 3D PatternJSON ingestor (`ExportPatternJSON` schema).

Preserves `ShapeInfo.LineList` traversal order (never reversing CW/CCW),
maintains a 1:1 `LineList[k] <-> outer EdgeSegment <-> CurveSpan` mapping,
defensively preserves curve types and unseen curve handle fields, and stores
a deep copy of the raw JSON in `AssemblyContext.raw_clo_pattern_json`.
"""

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from core_engine.ir import (
    ArrangementSpec,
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
    cubic_bezier_length,
    dist_2d,
    project_point_to_outer_segments,
    quadratic_bezier_length,
    sanitize_panel_id,
    span_arc_length,
)

_KNOWN_POINT_KEYS = frozenset({"ID", "PointType", "GradingRuleID", "Position", "x", "y"})
_KNOWN_LINE_KEYS = frozenset({"ID", "PointList"})
_CURVE_HANDLE_KEYS = frozenset(
    {
        "HandleIn",
        "HandleOut",
        "FirstHandle",
        "SecondHandle",
        "ControlPoint",
        "ControlPoints",
        "CurvePoints",
        "Tangent",
        "BezierPoint",
        "Weight",
    }
)


def _is_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _extract_xy(obj: Mapping[str, Any]) -> Optional[Point2D]:
    pos = obj.get("Position")
    if isinstance(pos, Mapping) and _is_number(pos.get("x")) and _is_number(pos.get("y")):
        return (float(pos["x"]), float(pos["y"]))
    if _is_number(obj.get("x")) and _is_number(obj.get("y")):
        return (float(obj["x"]), float(obj["y"]))
    return None


def _extract_point_pair(item: Any) -> Optional[Point2D]:
    if isinstance(item, Mapping):
        if _is_number(item.get("x")) and _is_number(item.get("y")):
            return (float(item["x"]), float(item["y"]))
        pos = item.get("Position")
        if isinstance(pos, Mapping) and _is_number(pos.get("x")) and _is_number(pos.get("y")):
            return (float(pos["x"]), float(pos["y"]))
    elif isinstance(item, (list, tuple)) and len(item) >= 2 and _is_number(item[0]) and _is_number(item[1]):
        return (float(item[0]), float(item[1]))
    return None


def _map_point_type(
    raw_type: Any,
    has_handles: bool,
    warnings: List[str],
    context_label: str,
) -> int:
    if isinstance(raw_type, int) and not isinstance(raw_type, bool):
        if raw_type in (0, 2, 3):
            return raw_type
        warnings.append(f"{context_label}: unknown integer PointType {raw_type!r}, falling back")
        return 2 if has_handles else 0
    if isinstance(raw_type, str):
        norm = raw_type.strip().lower()
        if norm in ("straight", "line", "corner", "0"):
            return 0
        if norm in ("spline", "curve", "catmull", "catmull_rom", "2"):
            return 2
        if norm in ("bezier", "cubic_bezier", "cubic", "3"):
            return 3
        warnings.append(f"{context_label}: unknown PointType {raw_type!r}, falling back")
        return 2 if has_handles else 0
    if raw_type is not None:
        warnings.append(f"{context_label}: unexpected PointType {raw_type!r}, falling back")
    return 2 if has_handles else 0


def _collect_unknown_keys(obj: Mapping[str, Any], known_keys: frozenset) -> Dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in obj.items() if k not in known_keys}


def _merge_vertex_type(existing: int, incoming: int) -> int:
    if incoming == 3 or existing == 3:
        return 3
    if incoming == 2 or existing == 2:
        return 2
    return 0


def _compute_clo_span_arc_length(
    *,
    span_kind: str,
    span_points: Sequence[Point2D],
    line_extras: Mapping[str, Any],
    point_handles: Sequence[Mapping[str, Any]],
    end_point_index: int,
) -> float:
    """Compute Bezier arc length from `raw_handles` for 2-point Bezier spans when handles exist."""
    if span_kind == "bezier" and len(span_points) == 2:
        p0, p1 = span_points[0], span_points[1]
        h1: Optional[Point2D] = _extract_point_pair(line_extras.get("FirstHandle"))
        h2: Optional[Point2D] = _extract_point_pair(line_extras.get("SecondHandle"))

        if h1 is None or h2 is None:
            for ph in point_handles:
                p_idx = ph.get("point_index")
                if p_idx == 0:
                    if h1 is None:
                        h1 = _extract_point_pair(ph.get("HandleOut") or ph.get("FirstHandle"))
                    if h2 is None and ph.get("SecondHandle") is not None:
                        h2 = _extract_point_pair(ph.get("SecondHandle"))
                elif p_idx == end_point_index:
                    if h2 is None:
                        h2 = _extract_point_pair(ph.get("HandleIn") or ph.get("SecondHandle"))
                    if h1 is None and ph.get("FirstHandle") is not None:
                        h1 = _extract_point_pair(ph.get("FirstHandle"))

        if h1 is not None and h2 is not None:
            return cubic_bezier_length(p0, h1, h2, p1, steps=24)

        single_ctrl = (
            h1
            or h2
            or _extract_point_pair(line_extras.get("ControlPoint"))
            or _extract_point_pair(line_extras.get("BezierPoint"))
        )
        if single_ctrl is not None:
            return quadratic_bezier_length(p0, single_ctrl, p1, steps=24)

    return span_arc_length(span_kind, span_points)


class CLOPatternJSONIngestor(PatternIngestor):
    """Ingestor for CLO 3D `ExportPatternJSON` files and payloads."""

    format_name = "clo_scene"

    def can_handle(self, source: Union[str, Path, Mapping[str, Any]]) -> bool:
        if isinstance(source, Mapping):
            return isinstance(source.get("PatternList"), list)
        path = Path(source)
        if path.suffix.lower() != ".json":
            return False
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return isinstance(data, Mapping) and isinstance(data.get("PatternList"), list)
            except Exception:
                return False
        return True

    def ingest(
        self,
        source: Union[str, Path, Mapping[str, Any]],
        *,
        garment_category: str = "other",
    ) -> IngestResult:
        source_path_str: Optional[str] = None
        if isinstance(source, Mapping):
            raw_json = copy.deepcopy(dict(source))
        else:
            path = Path(source)
            source_path_str = str(path)
            raw_text = path.read_text(encoding="utf-8")
            loaded = json.loads(raw_text)
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected JSON object at root of {path}, got {type(loaded).__name__}")
            raw_json = copy.deepcopy(dict(loaded))

        pattern_list = raw_json.get("PatternList")
        if not isinstance(pattern_list, list):
            raise ValueError("CLO PatternJSON must contain a list 'PatternList'")

        warnings: List[str] = []
        context = AssemblyContext(
            raw_clo_pattern_json=copy.deepcopy(raw_json),
            source_metadata={
                "warnings": warnings,
                "existing_seam_groups_count": len(raw_json.get("SeamLinePairGroupList") or []),
            },
        )

        panels: List[PanelIR] = []
        used_panel_ids = set()

        for idx, pat in enumerate(pattern_list):
            if not isinstance(pat, Mapping):
                warnings.append(f"PatternList[{idx}] is not an object; skipped")
                continue

            raw_id_obj = pat.get("ID")
            raw_id = raw_id_obj if isinstance(raw_id_obj, str) and raw_id_obj else ""
            base_id = sanitize_panel_id(raw_id or f"panel_{idx}", f"panel_{idx}")
            panel_id = base_id
            suffix = 1
            while panel_id in used_panel_ids:
                panel_id = f"{base_id}_{suffix}"
                suffix += 1
            used_panel_ids.add(panel_id)

            name = str(pat.get("Name") or panel_id)
            context.source_metadata.setdefault("panel_raw_indices", {})[panel_id] = idx
            if raw_id:
                context.panel_clo_ids[panel_id] = raw_id
            context.panel_superimpose[panel_id] = str(pat.get("strSuperImposeSide") or "None")

            panel_ir, spans, internal_shapes = self._parse_pattern(
                pat=pat,
                panel_id=panel_id,
                name=name,
                warnings=warnings,
            )
            panels.append(panel_ir)
            context.panel_curves[panel_id] = spans
            if internal_shapes:
                context.panel_internal_shapes[panel_id] = internal_shapes

        assembly = GarmentAssembly(
            metadata=AssemblyMetadata(
                source_format="clo_scene",
                source_path=source_path_str,
                garment_category=garment_category,
                units="mm",
                notes=f"Ingested {len(panels)} panels from CLO PatternJSON",
            ),
            panels=panels,
            seams=[],
        )
        assembly.validate()
        context.validate()
        return IngestResult(assembly=assembly, context=context)

    def _parse_pattern(
        self,
        *,
        pat: Mapping[str, Any],
        panel_id: str,
        name: str,
        warnings: List[str],
    ) -> Tuple[PanelIR, List[CurveSpan], List[InternalShape2D]]:
        shape_info = pat.get("ShapeInfo")
        line_list: List[Any] = []
        if isinstance(shape_info, Mapping) and isinstance(shape_info.get("LineList"), list):
            line_list = shape_info["LineList"]
        else:
            warnings.append(f"Panel {panel_id}: missing ShapeInfo.LineList")

        vertices: List[Vertex2D] = []
        vertex_ids: List[Optional[str]] = []
        segments: List[EdgeSegment] = []
        spans: List[CurveSpan] = []
        line_id_to_seg_idx: Dict[str, int] = {}

        is_closed = bool(pat.get("IsClosed", True))
        valid_lines: List[Tuple[int, Mapping[str, Any], List[Mapping[str, Any]]]] = []
        for raw_line_idx, line_obj in enumerate(line_list):
            if not isinstance(line_obj, Mapping):
                warnings.append(f"Panel {panel_id}: LineList[{raw_line_idx}] is not an object; skipped")
                continue
            pt_list = line_obj.get("PointList")
            if not isinstance(pt_list, list) or len(pt_list) < 2:
                warnings.append(
                    f"Panel {panel_id}: LineList[{raw_line_idx}] has <2 points; skipped"
                )
                continue
            valid_pts: List[Mapping[str, Any]] = []
            bad_pt = False
            for pt_idx, pt_obj in enumerate(pt_list):
                if not isinstance(pt_obj, Mapping) or _extract_xy(pt_obj) is None:
                    warnings.append(
                        f"Panel {panel_id}: LineList[{raw_line_idx}].PointList[{pt_idx}] invalid; line skipped"
                    )
                    bad_pt = True
                    break
                valid_pts.append(pt_obj)
            if bad_pt or len(valid_pts) < 2:
                continue
            valid_lines.append((raw_line_idx, line_obj, valid_pts))

        def _same_endpoint(
            v_idx: int,
            pt_id: Optional[str],
            xy: Point2D,
            eps: float = 1e-4,
        ) -> bool:
            existing_id = vertex_ids[v_idx]
            if pt_id and existing_id and pt_id == existing_id:
                return True
            return dist_2d((vertices[v_idx].x, vertices[v_idx].y), xy) <= eps

        for seg_idx, (_raw_idx, line_obj, pt_objs) in enumerate(valid_lines):
            line_id = line_obj.get("ID")
            if isinstance(line_id, str) and line_id:
                line_id_to_seg_idx[line_id] = seg_idx

            parsed_points: List[Point2D] = []
            parsed_vtypes: List[int] = []
            point_handles: List[Dict[str, Any]] = []
            line_extras = _collect_unknown_keys(line_obj, _KNOWN_LINE_KEYS)

            for p_i, pt_obj in enumerate(pt_objs):
                xy = _extract_xy(pt_obj)
                assert xy is not None
                pt_extras = _collect_unknown_keys(pt_obj, _KNOWN_POINT_KEYS)
                has_pt_handles = any(k in pt_extras for k in _CURVE_HANDLE_KEYS) or bool(pt_extras)
                vtype = _map_point_type(
                    pt_obj.get("PointType"),
                    has_handles=has_pt_handles or any(k in line_extras for k in _CURVE_HANDLE_KEYS),
                    warnings=warnings,
                    context_label=f"{panel_id}.Line[{seg_idx}].Point[{p_i}]",
                )
                parsed_points.append(xy)
                parsed_vtypes.append(vtype)
                if pt_extras:
                    entry: Dict[str, Any] = {"point_index": p_i}
                    if pt_obj.get("ID") is not None:
                        entry["point_id"] = pt_obj.get("ID")
                    entry.update(pt_extras)
                    point_handles.append(entry)

            start_xy = parsed_points[0]
            end_xy = parsed_points[-1]
            start_id = str(pt_objs[0].get("ID")) if pt_objs[0].get("ID") else None
            end_id = str(pt_objs[-1].get("ID")) if pt_objs[-1].get("ID") else None
            start_vtype = parsed_vtypes[0]
            end_vtype = parsed_vtypes[-1]

            # Deduplicate consecutive shared corner vertices (start against previous end)
            if vertices and _same_endpoint(len(vertices) - 1, start_id, start_xy):
                start_v_idx = len(vertices) - 1
                vertices[start_v_idx].vertex_type = _merge_vertex_type(
                    vertices[start_v_idx].vertex_type, start_vtype
                )
            else:
                start_v_idx = len(vertices)
                vertices.append(
                    Vertex2D(
                        x=start_xy[0],
                        y=start_xy[1],
                        vertex_type=start_vtype,
                        is_sewing_split_point=False,
                    )
                )
                vertex_ids.append(start_id)

            # Deduplicate closing vertex on last line against vertex 0
            is_last_line = seg_idx == len(valid_lines) - 1
            if (
                is_closed
                and is_last_line
                and _same_endpoint(0, end_id, end_xy)
            ):
                end_v_idx = 0
                vertices[0].vertex_type = _merge_vertex_type(vertices[0].vertex_type, end_vtype)
            else:
                end_v_idx = len(vertices)
                vertices.append(
                    Vertex2D(
                        x=end_xy[0],
                        y=end_xy[1],
                        vertex_type=end_vtype,
                        is_sewing_split_point=False,
                    )
                )
                vertex_ids.append(end_id)

            # Build CurveSpan preserving all points and unseen curve handles
            span_points = list(parsed_points)
            if len(span_points) == 2:
                extra_pts_raw = line_extras.get("CurvePoints") or line_extras.get("ControlPoints")
                if isinstance(extra_pts_raw, list):
                    extracted = [p for p in (_extract_point_pair(item) for item in extra_pts_raw) if p is not None]
                    if extracted:
                        merged = [span_points[0]]
                        for ep in extracted:
                            if dist_2d(merged[-1], ep) > 1e-6:
                                merged.append(ep)
                        if dist_2d(merged[-1], span_points[-1]) > 1e-6:
                            merged.append(span_points[-1])
                        if len(merged) >= 2:
                            span_points = merged

            raw_handles: Dict[str, Any] = {}
            if isinstance(line_id, str) and line_id:
                raw_handles["line_id"] = line_id
            if line_extras:
                raw_handles["line_extras"] = line_extras
            if point_handles:
                raw_handles["point_handles"] = point_handles
            if len(parsed_vtypes) > 2:
                raw_handles["point_types"] = parsed_vtypes

            has_bezier_vtype = 3 in parsed_vtypes
            has_spline_vtype = 2 in parsed_vtypes
            has_bezier_keys = any(
                k in line_extras for k in ("FirstHandle", "SecondHandle", "BezierPoint")
            ) or any(
                k in ph for ph in point_handles for k in ("HandleIn", "HandleOut", "FirstHandle", "SecondHandle")
            )
            if has_bezier_vtype or has_bezier_keys:
                span_kind = "bezier"
            elif has_spline_vtype or len(span_points) > 2 or bool(line_extras) or bool(point_handles):
                span_kind = "spline"
            else:
                span_kind = "straight"

            arc_len = _compute_clo_span_arc_length(
                span_kind=span_kind,
                span_points=span_points,
                line_extras=line_extras,
                point_handles=point_handles,
                end_point_index=len(pt_objs) - 1,
            )
            segments.append(
                EdgeSegment(
                    segment_index=seg_idx,
                    start_vertex=start_v_idx,
                    end_vertex=end_v_idx,
                    arc_length_mm=arc_len,
                    is_internal=False,
                    inner_shape_index=None,
                )
            )
            spans.append(
                CurveSpan(
                    segment_index=seg_idx,
                    kind=span_kind,
                    points=span_points,
                    raw_handles=raw_handles,
                )
            )

        # Extract InternalLineList -> InternalShape2D + internal EdgeSegments
        internal_shapes: List[InternalShape2D] = []
        internal_raw = pat.get("InternalLineList")
        if isinstance(internal_raw, list):
            for s_idx, item in enumerate(internal_raw):
                if not isinstance(item, Mapping):
                    warnings.append(f"Panel {panel_id}: InternalLineList[{s_idx}] invalid; skipped")
                    continue
                shape, added_spans = self._parse_internal_shape(
                    item=item,
                    shape_index=len(internal_shapes),
                    panel_id=panel_id,
                    vertices=vertices,
                    segments=segments,
                    warnings=warnings,
                )
                if shape is not None:
                    internal_shapes.append(shape)
                    spans.extend(added_spans)

        # Extract NotchList
        outer_segments = [s for s in segments if not s.is_internal]
        spans_by_seg = {sp.segment_index: sp for sp in spans}
        vertices_xy = [(v.x, v.y) for v in vertices]
        notches: List[Notch2D] = []
        notch_raw = pat.get("NotchList")
        if isinstance(notch_raw, list):
            for n_idx, n_obj in enumerate(notch_raw):
                if not isinstance(n_obj, Mapping):
                    continue
                n_xy = _extract_xy(n_obj)
                if n_xy is None:
                    warnings.append(f"Panel {panel_id}: NotchList[{n_idx}] missing coordinates; skipped")
                    continue
                seg_idx_val: Optional[int] = None
                line_ref = n_obj.get("LineID")
                if isinstance(line_ref, str) and line_ref in line_id_to_seg_idx:
                    seg_idx_val = line_id_to_seg_idx[line_ref]
                ratio_val: Optional[float] = None
                for r_key in ("fRatio", "ArcRatio", "arc_ratio", "ratio"):
                    if _is_number(n_obj.get(r_key)):
                        r = float(n_obj[r_key])
                        if 0.0 <= r <= 1.0:
                            ratio_val = r
                            break
                if ratio_val is None and isinstance(n_obj.get("LengthParam"), Mapping):
                    lp_start = n_obj["LengthParam"].get("fStart")
                    if _is_number(lp_start) and 0.0 <= float(lp_start) <= 1.0:
                        ratio_val = float(lp_start)
                if (seg_idx_val is None or ratio_val is None) and outer_segments:
                    proj_seg, proj_ratio, _ = project_point_to_outer_segments(
                        n_xy[0], n_xy[1], outer_segments, spans_by_seg, vertices_xy
                    )
                    if seg_idx_val is None:
                        seg_idx_val = proj_seg
                    if ratio_val is None:
                        ratio_val = proj_ratio

                notch_type = n_obj.get("NotchType") or n_obj.get("Type") or n_obj.get("strType")
                notches.append(
                    Notch2D(
                        x=n_xy[0],
                        y=n_xy[1],
                        segment_index=seg_idx_val,
                        arc_ratio=ratio_val,
                        notch_type=str(notch_type) if notch_type is not None else None,
                    )
                )

        # Extract Grainline2D from fGrainlineAngle
        grainline: Optional[Grainline2D] = None
        if _is_number(pat.get("fGrainlineAngle")) and vertices:
            xs = [v.x for v in vertices]
            ys = [v.y for v in vertices]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            span_h = max(max(ys) - min(ys), max(xs) - min(xs), 40.0)
            half_len = min(100.0, 0.25 * span_h)
            rad = math.radians(float(pat["fGrainlineAngle"]))
            dx = -math.sin(rad) * half_len
            dy = math.cos(rad) * half_len
            grainline = Grainline2D(
                start_x=cx - dx,
                start_y=cy - dy,
                end_x=cx + dx,
                end_y=cy + dy,
            )

        # Extract ArrangementPointDataMap
        arrangement: Optional[ArrangementSpec] = None
        arr_map = pat.get("ArrangementPointDataMap")
        if isinstance(arr_map, Mapping):
            pt_name = arr_map.get("PointName")
            if isinstance(pt_name, str) and pt_name not in ("", "None"):
                fx = float(arr_map["fOffSetX"]) if _is_number(arr_map.get("fOffSetX")) else 0.0
                fy = float(arr_map["fOffSetY"]) if _is_number(arr_map.get("fOffSetY")) else 0.0
                f_angle = float(arr_map["fAngle"]) if _is_number(arr_map.get("fAngle")) else 0.0
                arrangement = ArrangementSpec(
                    target_point_name=pt_name,
                    shape_style="Curved",
                    position_x=int(round(fx * 100.0 + 50.0)),
                    position_y=int(round(fy * 100.0 + 50.0)),
                    offset=0,
                    orientation_deg=int(round(f_angle)),
                    confidence=1.0,
                )

        panel_ir = PanelIR(
            panel_id=panel_id,
            name=name,
            semantic_role="unknown",
            side="unknown",
            vertices=vertices,
            segments=segments,
            notches=notches,
            grainline=grainline,
            arrangement=arrangement,
        )
        return panel_ir, spans, internal_shapes

    def _parse_internal_shape(
        self,
        *,
        item: Mapping[str, Any],
        shape_index: int,
        panel_id: str,
        vertices: List[Vertex2D],
        segments: List[EdgeSegment],
        warnings: List[str],
    ) -> Tuple[Optional[InternalShape2D], List[CurveSpan]]:
        shape_id = str(item.get("ID") or f"{panel_id}_internal_{shape_index}")
        is_closed = bool(item.get("IsClosed", False))
        hint = " ".join(
            str(item.get(k) or "")
            for k in ("Name", "Type", "Kind", "strType", "ShapeType", "ID")
        )

        # Case 1: InternalLineList item has nested LineList
        sub_lines_raw = item.get("LineList")
        all_points: List[Point2D] = []
        all_vtypes: List[int] = []
        added_spans: List[CurveSpan] = []

        if isinstance(sub_lines_raw, list) and sub_lines_raw:
            sub_valid: List[Tuple[Mapping[str, Any], List[Mapping[str, Any]]]] = []
            for l_obj in sub_lines_raw:
                if not isinstance(l_obj, Mapping):
                    continue
                pts = l_obj.get("PointList")
                if isinstance(pts, list) and len(pts) >= 2:
                    if all(isinstance(p, Mapping) and _extract_xy(p) is not None for p in pts):
                        sub_valid.append((l_obj, pts))
            if not sub_valid:
                warnings.append(f"Panel {panel_id}: internal shape {shape_id} has no valid lines")
                return None, []

            first_v_idx: Optional[int] = None
            last_v_idx: Optional[int] = None
            total_len = 0.0

            for l_i, (l_obj, pts) in enumerate(sub_valid):
                seg_pts: List[Point2D] = []
                seg_vtypes: List[int] = []
                line_extras = _collect_unknown_keys(l_obj, _KNOWN_LINE_KEYS)
                for p_i, p_obj in enumerate(pts):
                    xy = _extract_xy(p_obj)
                    assert xy is not None
                    vt = _map_point_type(
                        p_obj.get("PointType"),
                        has_handles=bool(line_extras),
                        warnings=warnings,
                        context_label=f"{panel_id}.Internal[{shape_index}].Line[{l_i}].Point[{p_i}]",
                    )
                    seg_pts.append(xy)
                    seg_vtypes.append(vt)

                if l_i == 0:
                    start_v_idx = len(vertices)
                    vertices.append(Vertex2D(x=seg_pts[0][0], y=seg_pts[0][1], vertex_type=seg_vtypes[0]))
                    first_v_idx = start_v_idx
                    all_points.append(seg_pts[0])
                    all_vtypes.append(seg_vtypes[0])
                elif last_v_idx is not None and dist_2d(
                    (vertices[last_v_idx].x, vertices[last_v_idx].y), seg_pts[0]
                ) <= 1e-4:
                    start_v_idx = last_v_idx
                else:
                    start_v_idx = len(vertices)
                    vertices.append(Vertex2D(x=seg_pts[0][0], y=seg_pts[0][1], vertex_type=seg_vtypes[0]))
                    all_points.append(seg_pts[0])
                    all_vtypes.append(seg_vtypes[0])

                is_last = l_i == len(sub_valid) - 1
                if (
                    is_closed
                    and is_last
                    and first_v_idx is not None
                    and dist_2d((vertices[first_v_idx].x, vertices[first_v_idx].y), seg_pts[-1]) <= 1e-4
                ):
                    end_v_idx = first_v_idx
                else:
                    end_v_idx = len(vertices)
                    vertices.append(Vertex2D(x=seg_pts[-1][0], y=seg_pts[-1][1], vertex_type=seg_vtypes[-1]))
                    all_points.append(seg_pts[-1])
                    all_vtypes.append(seg_vtypes[-1])

                last_v_idx = end_v_idx
                kind = "bezier" if 3 in seg_vtypes else ("spline" if (2 in seg_vtypes or len(seg_pts) > 2) else "straight")
                seg_len = span_arc_length(kind, seg_pts)
                total_len += seg_len
                seg_idx = len(segments)
                segments.append(
                    EdgeSegment(
                        segment_index=seg_idx,
                        start_vertex=start_v_idx,
                        end_vertex=end_v_idx,
                        arc_length_mm=seg_len,
                        is_internal=True,
                        inner_shape_index=shape_index,
                    )
                )
                added_spans.append(
                    CurveSpan(
                        segment_index=seg_idx,
                        kind=kind,
                        points=seg_pts,
                        raw_handles={"line_extras": line_extras} if line_extras else {},
                    )
                )

            if not is_closed and len(all_points) >= 3 and dist_2d(all_points[0], all_points[-1]) <= 1e-4:
                is_closed = True
            shape_kind = classify_internal_shape_kind(all_points, is_closed=is_closed, hint=hint)
            return (
                InternalShape2D(
                    shape_index=shape_index,
                    shape_id=shape_id,
                    kind=shape_kind,
                    points=all_points,
                    is_closed=is_closed,
                    vertex_types=all_vtypes,
                    arc_length_mm=total_len,
                ),
                added_spans,
            )

        # Case 2: InternalLineList item has flat PointList
        pt_list_raw = item.get("PointList")
        if isinstance(pt_list_raw, list) and len(pt_list_raw) >= 2:
            for p_i, p_obj in enumerate(pt_list_raw):
                if not isinstance(p_obj, Mapping):
                    continue
                xy = _extract_xy(p_obj)
                if xy is None:
                    continue
                vt = _map_point_type(
                    p_obj.get("PointType"),
                    has_handles=False,
                    warnings=warnings,
                    context_label=f"{panel_id}.Internal[{shape_index}].Point[{p_i}]",
                )
                all_points.append(xy)
                all_vtypes.append(vt)

            if len(all_points) < 2:
                return None, []

            if not is_closed and len(all_points) >= 3 and dist_2d(all_points[0], all_points[-1]) <= 1e-4:
                is_closed = True

            shape_kind = classify_internal_shape_kind(all_points, is_closed=is_closed, hint=hint)
            # Emit individual leg segments when dart or polygonal, or 1 span for smooth internal curve
            base_v_idx = len(vertices)
            for xy, vt in zip(all_points, all_vtypes):
                vertices.append(Vertex2D(x=xy[0], y=xy[1], vertex_type=vt))

            total_len = 0.0
            if shape_kind == "dart" or all(vt == 0 for vt in all_vtypes):
                n_pts = len(all_points)
                n_segs = n_pts if (is_closed and dist_2d(all_points[0], all_points[-1]) > 1e-4) else n_pts - 1
                for i in range(n_segs):
                    nxt_i = (i + 1) % n_pts
                    seg_pts = [all_points[i], all_points[nxt_i]]
                    seg_len = span_arc_length("straight", seg_pts)
                    total_len += seg_len
                    seg_idx = len(segments)
                    segments.append(
                        EdgeSegment(
                            segment_index=seg_idx,
                            start_vertex=base_v_idx + i,
                            end_vertex=base_v_idx + nxt_i,
                            arc_length_mm=seg_len,
                            is_internal=True,
                            inner_shape_index=shape_index,
                        )
                    )
                    added_spans.append(
                        CurveSpan(segment_index=seg_idx, kind="straight", points=seg_pts)
                    )
            else:
                kind = "bezier" if 3 in all_vtypes else "spline"
                total_len = span_arc_length(kind, all_points)
                seg_idx = len(segments)
                segments.append(
                    EdgeSegment(
                        segment_index=seg_idx,
                        start_vertex=base_v_idx,
                        end_vertex=base_v_idx + len(all_points) - 1,
                        arc_length_mm=total_len,
                        is_internal=True,
                        inner_shape_index=shape_index,
                    )
                )
                added_spans.append(
                    CurveSpan(segment_index=seg_idx, kind=kind, points=all_points)
                )

            return (
                InternalShape2D(
                    shape_index=shape_index,
                    shape_id=shape_id,
                    kind=shape_kind,
                    points=all_points,
                    is_closed=is_closed,
                    vertex_types=all_vtypes,
                    arc_length_mm=total_len,
                ),
                added_spans,
            )

        warnings.append(f"Panel {panel_id}: internal shape {shape_id} has neither LineList nor PointList")
        return None, []
