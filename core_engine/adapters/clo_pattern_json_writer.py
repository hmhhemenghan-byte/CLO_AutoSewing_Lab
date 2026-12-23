"""
CLO 3D PatternJSON writer supporting both:
  1. Lossless Path (when `context.raw_clo_pattern_json` is present):
     Deep-copies the original PatternJSON and injects only
     `SeamLinePairGroupList`, `ArrangementPointDataMap`, and `strSuperImposeSide`,
     never altering `ShapeInfo.LineList`, `PointList`, `PointType`, unseen curve
     fields, `NotchList`, `InternalLineList`, `ButtonHeadList`, `ButtonHoleList`,
     `AnnotationList`, `FabricList`, `GradingRuleTableList`, `SymmetricDataList`,
     or `InstanceDataList`.
  2. Synthesis Path (when originating from DXF or AI/PDF):
     Generates valid CLO PatternJSON matching `test_freesew_input.json` /
     `test_freesew_roundtrip.json`, including `InternalLineList` and `NotchList`.
"""

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from core_engine.ir import (
    ArrangementSpec,
    AssemblyContext,
    CurveSpan,
    EdgeSegment,
    FoldSpec,
    GarmentAssembly,
    InternalShape2D,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
)

_VERTEX_TYPE_TO_CLO = {
    0: "Straight",
    2: "Spline",
    3: "Bezier",
}

_CURVE_KIND_TO_CLO = {
    "straight": "Straight",
    "polyline": "Straight",
    "spline": "Spline",
    "bezier": "Bezier",
}


def _arrangement_to_clo_map(arr: ArrangementSpec) -> Dict[str, Any]:
    return {
        "PointName": arr.target_point_name,
        "fOffSetX": round((float(arr.position_x) - 50.0) / 100.0, 6),
        "fOffSetY": round((float(arr.position_y) - 50.0) / 100.0, 6),
        "fAngle": float(arr.orientation_deg),
    }


def _resolve_panel_clo_id(panel_id: str, context: AssemblyContext) -> str:
    return context.panel_clo_ids.get(panel_id) or panel_id


def _resolve_interval_shape_id(
    interval: NormalizedInterval,
    context: AssemblyContext,
) -> str:
    if interval.is_internal:
        if interval.shape_id:
            return interval.shape_id
        shapes = context.panel_internal_shapes.get(interval.panel_id, [])
        if interval.inner_shape_index is not None:
            for sh in shapes:
                if sh.shape_index == interval.inner_shape_index:
                    return sh.shape_id
            if 0 <= interval.inner_shape_index < len(shapes):
                return shapes[interval.inner_shape_index].shape_id
        return f"{_resolve_panel_clo_id(interval.panel_id, context)}_internal_{interval.inner_shape_index or 0}"
    if interval.shape_id:
        return interval.shape_id
    return _resolve_panel_clo_id(interval.panel_id, context)


def _segment_fallback_interval(
    panel: PanelIR,
    segment_index: int,
    direction: bool,
    inner_shape_index: Optional[int],
    context: AssemblyContext,
) -> NormalizedInterval:
    if inner_shape_index is not None:
        inner_segs = sorted(
            (
                s
                for s in panel.segments
                if s.is_internal and s.inner_shape_index == inner_shape_index
            ),
            key=lambda s: s.segment_index,
        )
        total = sum(max(0.0, float(s.arc_length_mm)) for s in inner_segs)
        if total <= 1e-9 or not inner_segs:
            s0, s1 = (0.0, 1.0)
        else:
            acc = 0.0
            s0, s1 = 0.0, 1.0
            for seg in inner_segs:
                seg_len = max(0.0, float(seg.arc_length_mm))
                if seg.segment_index == segment_index:
                    s0 = acc / total
                    s1 = (acc + seg_len) / total
                    break
                acc += seg_len
        s0 = max(0.0, min(1.0, s0))
        s1 = max(0.0, min(1.0, s1))
        shapes = context.panel_internal_shapes.get(panel.panel_id, [])
        shape_id: Optional[str] = None
        for sh in shapes:
            if sh.shape_index == inner_shape_index:
                shape_id = sh.shape_id
                break
        return NormalizedInterval(
            panel_id=panel.panel_id,
            start_param=s0 if direction else s1,
            end_param=s1 if direction else s0,
            direction=direction,
            shape_id=shape_id,
            is_internal=True,
            inner_shape_index=inner_shape_index,
        )

    outer_segs = sorted(
        (s for s in panel.segments if not s.is_internal),
        key=lambda s: s.segment_index,
    )
    total = sum(max(0.0, float(s.arc_length_mm)) for s in outer_segs)
    if total <= 1e-9 or not outer_segs:
        s0, s1 = 0.0, 1.0
    else:
        acc = 0.0
        s0, s1 = 0.0, 1.0
        for seg in outer_segs:
            seg_len = max(0.0, float(seg.arc_length_mm))
            if seg.segment_index == segment_index:
                s0 = acc / total
                s1 = (acc + seg_len) / total
                break
            acc += seg_len
    s0 = max(0.0, min(1.0, s0))
    s1 = max(0.0, min(1.0, s1))
    return NormalizedInterval(
        panel_id=panel.panel_id,
        start_param=s0 if direction else s1,
        end_param=s1 if direction else s0,
        direction=direction,
        shape_id=_resolve_panel_clo_id(panel.panel_id, context),
        is_internal=False,
        inner_shape_index=None,
    )


def _build_seam_line_pair_groups(
    assembly: GarmentAssembly,
    context: AssemblyContext,
) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []

    if context.seam_intervals:
        buckets: Dict[Tuple[str, Any], List[SeamIntervalPair]] = {}
        for idx, pair in enumerate(context.seam_intervals):
            key: Tuple[str, Any] = (
                ("group", pair.group_key)
                if pair.group_key is not None
                else ("single", idx)
            )
            buckets.setdefault(key, []).append(pair)

        for _, items in buckets.items():
            head = items[0]
            group_name = head.name or head.group_key or head.seam_id
            pair_list: List[Dict[str, Any]] = []
            for item in items:
                pair_list.append(
                    {
                        "First": {
                            "ShapeID": _resolve_interval_shape_id(item.first, context),
                            "LengthParam": {
                                "fStart": round(float(item.first.start_param), 6),
                                "fEnd": round(float(item.first.end_param), 6),
                            },
                            "Direction": bool(item.first.direction),
                        },
                        "Second": {
                            "ShapeID": _resolve_interval_shape_id(item.second, context),
                            "LengthParam": {
                                "fStart": round(float(item.second.start_param), 6),
                                "fEnd": round(float(item.second.end_param), 6),
                            },
                            "Direction": bool(item.second.direction),
                        },
                    }
                )
            groups.append(
                {
                    "Name": str(group_name),
                    "bIsTurned": bool(head.fold.is_turned),
                    "FoldData": {
                        "iAngle": int(head.fold.angle),
                        "iStrength": int(head.fold.strength),
                    },
                    "PairList": pair_list,
                }
            )
        return groups

    # Fallback: derive LengthParam from segment-index arc lengths
    if assembly.seams:
        panels_by_id = {p.panel_id: p for p in assembly.panels}
        for seam in assembly.seams:
            pa = panels_by_id.get(seam.panel_a)
            pb = panels_by_id.get(seam.panel_b)
            if pa is None or pb is None:
                continue
            iv_a = _segment_fallback_interval(
                pa, seam.segment_a, seam.direction_a, seam.inner_shape_a, context
            )
            iv_b = _segment_fallback_interval(
                pb, seam.segment_b, seam.direction_b, seam.inner_shape_b, context
            )
            groups.append(
                {
                    "Name": str(seam.seam_id),
                    "bIsTurned": False,
                    "FoldData": {"iAngle": 180, "iStrength": 5},
                    "PairList": [
                        {
                            "First": {
                                "ShapeID": _resolve_interval_shape_id(iv_a, context),
                                "LengthParam": {
                                    "fStart": round(float(iv_a.start_param), 6),
                                    "fEnd": round(float(iv_a.end_param), 6),
                                },
                                "Direction": bool(iv_a.direction),
                            },
                            "Second": {
                                "ShapeID": _resolve_interval_shape_id(iv_b, context),
                                "LengthParam": {
                                    "fStart": round(float(iv_b.start_param), 6),
                                    "fEnd": round(float(iv_b.end_param), 6),
                                },
                                "Direction": bool(iv_b.direction),
                            },
                        }
                    ],
                }
            )
    return groups


def _make_clo_point(
    pt_id: str,
    x: float,
    y: float,
    point_type: str = "Straight",
    extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    obj: Dict[str, Any] = {
        "ID": pt_id,
        "PointType": point_type,
        "GradingRuleID": -1,
        "Position": {"x": round(float(x), 6), "y": round(float(y), 6)},
    }
    if extras:
        for k, v in extras.items():
            if k not in ("point_index", "point_id") and k not in obj:
                obj[k] = copy.deepcopy(v)
    return obj


def _build_synthesized_line_list(
    panel: PanelIR,
    pat_id: str,
    spans_by_seg: Mapping[int, CurveSpan],
) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    outer_segs = sorted(
        (s for s in panel.segments if not s.is_internal),
        key=lambda s: s.segment_index,
    )
    vertex_pt_ids: Dict[int, str] = {}
    for v_idx in range(len(panel.vertices)):
        vertex_pt_ids[v_idx] = f"{pat_id}_P{v_idx}"

    line_list: List[Dict[str, Any]] = []
    seg_to_line_id: Dict[int, str] = {}

    for seg in outer_segs:
        line_id = f"{pat_id}_L{seg.segment_index}"
        seg_to_line_id[seg.segment_index] = line_id
        span = spans_by_seg.get(seg.segment_index)

        start_id = vertex_pt_ids.get(seg.start_vertex, f"{pat_id}_S{seg.segment_index}")
        end_id = vertex_pt_ids.get(seg.end_vertex, f"{pat_id}_E{seg.segment_index}")

        point_list: List[Dict[str, Any]] = []
        line_extras: Dict[str, Any] = {}

        if span is not None and len(span.points) >= 2:
            span_pt_type = _CURVE_KIND_TO_CLO.get(span.kind, "Straight")
            raw_pt_types = span.raw_handles.get("point_types") if isinstance(span.raw_handles, Mapping) else None
            raw_pt_handles = span.raw_handles.get("point_handles") if isinstance(span.raw_handles, Mapping) else None
            raw_line_extras = span.raw_handles.get("line_extras") if isinstance(span.raw_handles, Mapping) else None
            if isinstance(raw_line_extras, Mapping):
                line_extras = dict(raw_line_extras)

            handles_by_idx: Dict[int, Mapping[str, Any]] = {}
            if isinstance(raw_pt_handles, list):
                for h_item in raw_pt_handles:
                    if isinstance(h_item, Mapping) and isinstance(h_item.get("point_index"), int):
                        handles_by_idx[int(h_item["point_index"])] = h_item

            n_pts = len(span.points)
            for p_i, (px, py) in enumerate(span.points):
                if p_i == 0:
                    pid = start_id
                elif p_i == n_pts - 1:
                    pid = end_id
                else:
                    pid = f"{line_id}_M{p_i}"

                pt_type = span_pt_type
                if isinstance(raw_pt_types, list) and p_i < len(raw_pt_types):
                    pt_type = _VERTEX_TYPE_TO_CLO.get(raw_pt_types[p_i], span_pt_type)
                elif p_i == 0 and 0 <= seg.start_vertex < len(panel.vertices) and span.kind == "straight":
                    pt_type = _VERTEX_TYPE_TO_CLO.get(panel.vertices[seg.start_vertex].vertex_type, span_pt_type)
                elif p_i == n_pts - 1 and 0 <= seg.end_vertex < len(panel.vertices) and span.kind == "straight":
                    pt_type = _VERTEX_TYPE_TO_CLO.get(panel.vertices[seg.end_vertex].vertex_type, span_pt_type)

                point_list.append(
                    _make_clo_point(pid, px, py, point_type=pt_type, extras=handles_by_idx.get(p_i))
                )
        elif 0 <= seg.start_vertex < len(panel.vertices) and 0 <= seg.end_vertex < len(panel.vertices):
            v0 = panel.vertices[seg.start_vertex]
            v1 = panel.vertices[seg.end_vertex]
            point_list.append(
                _make_clo_point(start_id, v0.x, v0.y, _VERTEX_TYPE_TO_CLO.get(v0.vertex_type, "Straight"))
            )
            point_list.append(
                _make_clo_point(end_id, v1.x, v1.y, _VERTEX_TYPE_TO_CLO.get(v1.vertex_type, "Straight"))
            )

        if len(point_list) >= 2:
            line_obj: Dict[str, Any] = {"ID": line_id, "PointList": point_list}
            for k, v in line_extras.items():
                if k not in line_obj:
                    line_obj[k] = copy.deepcopy(v)
            line_list.append(line_obj)

    return line_list, seg_to_line_id


def _build_synthesized_internal_lines(
    pat_id: str,
    shapes: Sequence[InternalShape2D],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for sh_idx, shape in enumerate(shapes):
        shape_id = shape.shape_id or f"{pat_id}_INT_{sh_idx}"
        pts = list(shape.points)
        if not pts:
            continue
        if len(pts) == 1:
            # Drill hole / single-point marker represented as degenerate 2-point line
            pts = [pts[0], pts[0]]

        vtypes = list(shape.vertex_types) if len(shape.vertex_types) == len(shape.points) else [0] * len(pts)
        if len(vtypes) < len(pts):
            vtypes.extend([0] * (len(pts) - len(vtypes)))

        sub_lines: List[Dict[str, Any]] = []
        all_straight = all(vt == 0 for vt in vtypes)
        if shape.kind == "dart" or all_straight:
            n = len(pts)
            closing_needed = (
                shape.is_closed
                and n >= 3
                and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 1e-4
            )
            n_segs = n if closing_needed else (n - 1)
            pt_ids = [f"{shape_id}_P{i}" for i in range(n)]
            for i in range(n_segs):
                nxt = (i + 1) % n
                p0, p1 = pts[i], pts[nxt]
                sub_lines.append(
                    {
                        "ID": f"{shape_id}_L{i}",
                        "PointList": [
                            _make_clo_point(pt_ids[i], p0[0], p0[1], _VERTEX_TYPE_TO_CLO.get(vtypes[i], "Straight")),
                            _make_clo_point(pt_ids[nxt], p1[0], p1[1], _VERTEX_TYPE_TO_CLO.get(vtypes[nxt], "Straight")),
                        ],
                    }
                )
        else:
            pt_objs = [
                _make_clo_point(
                    f"{shape_id}_P{i}",
                    pt[0],
                    pt[1],
                    _VERTEX_TYPE_TO_CLO.get(vtypes[i], "Spline"),
                )
                for i, pt in enumerate(pts)
            ]
            sub_lines.append({"ID": f"{shape_id}_L0", "PointList": pt_objs})

        out.append(
            {
                "ID": shape_id,
                "IsClosed": bool(shape.is_closed),
                "LineList": sub_lines,
            }
        )
    return out


def _build_synthesized_notches(
    pat_id: str,
    panel: PanelIR,
    seg_to_line_id: Mapping[int, str],
) -> List[Dict[str, Any]]:
    notches: List[Dict[str, Any]] = []
    for idx, n in enumerate(panel.notches):
        entry: Dict[str, Any] = {
            "ID": f"{pat_id}_N{idx}",
            "Position": {"x": round(float(n.x), 6), "y": round(float(n.y), 6)},
            "NotchType": str(n.notch_type or "Slit"),
        }
        if n.segment_index is not None and n.segment_index in seg_to_line_id:
            entry["LineID"] = seg_to_line_id[n.segment_index]
        if n.arc_ratio is not None:
            entry["fRatio"] = round(float(n.arc_ratio), 6)
        notches.append(entry)
    return notches


def _grainline_angle_deg(panel: PanelIR) -> float:
    if panel.grainline is None:
        return 0.0
    dx = float(panel.grainline.end_x) - float(panel.grainline.start_x)
    dy = float(panel.grainline.end_y) - float(panel.grainline.start_y)
    if math.hypot(dx, dy) <= 1e-6:
        return 0.0
    return round(math.degrees(math.atan2(-dx, dy)), 4)


def write_clo_pattern_json(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Emit a valid CLO 3D PatternJSON dictionary from `(assembly, context)`.

    - Lossless path (`context.raw_clo_pattern_json` present):
      Preserves all raw geometry (`ShapeInfo.LineList`, `PointList`, `PointType`,
      unseen curve fields, `NotchList`, `InternalLineList`, `ButtonHeadList`,
      `ButtonHoleList`, `AnnotationList`, `FabricList`, `GradingRuleTableList`,
      `SymmetricDataList`, `InstanceDataList`) verbatim and updates only
      `SeamLinePairGroupList`, `ArrangementPointDataMap`, and `strSuperImposeSide`.
    - Synthesis path (`context.raw_clo_pattern_json` None):
      Synthesizes a complete CLO PatternJSON conforming to the verified Phase 0 schema.
    """
    assembly.validate()
    context.validate()

    if context.raw_clo_pattern_json is not None:
        payload: Dict[str, Any] = copy.deepcopy(context.raw_clo_pattern_json)
        pattern_list = payload.get("PatternList")
        if not isinstance(pattern_list, list):
            raise ValueError("context.raw_clo_pattern_json must contain a list 'PatternList'")

        by_raw_id: Dict[str, Dict[str, Any]] = {}
        for pat in pattern_list:
            if isinstance(pat, dict):
                pat_id = str(pat.get("ID") or "").strip()
                if pat_id and pat_id not in by_raw_id:
                    by_raw_id[pat_id] = pat

        raw_indices_obj = context.source_metadata.get("panel_raw_indices")
        raw_indices: Mapping[str, Any] = (
            raw_indices_obj if isinstance(raw_indices_obj, Mapping) else {}
        )

        for idx, panel in enumerate(assembly.panels):
            target_pat: Optional[Dict[str, Any]] = None
            raw_idx = raw_indices.get(panel.panel_id)
            if (
                isinstance(raw_idx, int)
                and not isinstance(raw_idx, bool)
                and 0 <= raw_idx < len(pattern_list)
                and isinstance(pattern_list[raw_idx], dict)
            ):
                target_pat = pattern_list[raw_idx]
            else:
                clo_id = str(context.panel_clo_ids.get(panel.panel_id) or "").strip()
                if clo_id and clo_id in by_raw_id:
                    target_pat = by_raw_id[clo_id]
                elif panel.panel_id in by_raw_id:
                    target_pat = by_raw_id[panel.panel_id]
                elif (
                    not raw_indices
                    and idx < len(pattern_list)
                    and isinstance(pattern_list[idx], dict)
                ):
                    target_pat = pattern_list[idx]

            if target_pat is None:
                continue

            if panel.arrangement is not None:
                target_pat["ArrangementPointDataMap"] = _arrangement_to_clo_map(panel.arrangement)

            sup = context.panel_superimpose.get(panel.panel_id)
            if sup:
                target_pat["strSuperImposeSide"] = str(sup)

        payload["SeamLinePairGroupList"] = _build_seam_line_pair_groups(assembly, context)
    else:
        fabric_uuid = "AUTOSEW_FAB_001"
        pattern_list_out: List[Dict[str, Any]] = []
        for panel in assembly.panels:
            pat_id = _resolve_panel_clo_id(panel.panel_id, context)
            spans_by_seg = {
                sp.segment_index: sp
                for sp in context.panel_curves.get(panel.panel_id, [])
            }
            line_list, seg_to_line_id = _build_synthesized_line_list(panel, pat_id, spans_by_seg)
            internal_lines = _build_synthesized_internal_lines(
                pat_id, context.panel_internal_shapes.get(panel.panel_id, [])
            )
            notches = _build_synthesized_notches(pat_id, panel, seg_to_line_id)

            pat_dict: Dict[str, Any] = {
                "ID": pat_id,
                "CurrentFabricUUID": fabric_uuid,
                "Name": panel.name or panel.panel_id,
                "fGrainlineAngle": _grainline_angle_deg(panel),
                "strGrainlineOrientation": "One Way",
                "IsClosed": True,
                "strSuperImposeSide": str(context.panel_superimpose.get(panel.panel_id, "None")),
                "IsHalfSymmetric": False,
                "ShapeInfo": {
                    "IsSlashed": False,
                    "LineList": line_list,
                },
                "InternalLineList": internal_lines,
                "ButtonHeadList": [],
                "ButtonHoleList": [],
                "NotchList": notches,
                "AnnotationList": [],
            }
            if panel.arrangement is not None:
                pat_dict["ArrangementPointDataMap"] = _arrangement_to_clo_map(panel.arrangement)
            pattern_list_out.append(pat_dict)

        payload = {
            "FabricList": [
                {
                    "FabricName": "AUTOSEW_FABRIC_1",
                    "FabricUUID": fabric_uuid,
                    "FabricType": "None",
                    "strBaseColorHexCode": "#DCE6F2",
                    "FabricContent": "None",
                }
            ],
            "SeamLinePairGroupList": _build_seam_line_pair_groups(assembly, context),
            "GradingRuleTableList": [],
            "PatternList": pattern_list_out,
            "SymmetricDataList": [
                {"SymmetricPatternID": "None", "OriginPatternID": p["ID"]}
                for p in pattern_list_out
            ],
            "InstanceDataList": [
                {"OriginPatternID": p["ID"], "InstancePatternIDArray": []}
                for p in pattern_list_out
            ],
        }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return payload
