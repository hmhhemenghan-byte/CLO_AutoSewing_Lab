"""Unit tests for M2: Geometry, feature extraction, and M:N DP segmentation."""

import copy
import math
from typing import List, Tuple

import numpy as np
import pytest

from core_engine.geometry import (
    BoundaryInterval,
    ContourAnchor,
    ContourParam,
    DartFeature,
    build_internal_shape_param,
    build_panel_contour,
    build_presplit_ir,
    detect_corners,
    detect_curvature_extrema,
    dp_match_intervals,
    extract_dart_features,
    extract_panel_anchors,
    project_notches,
    sample_curve_span,
    segment_panel_boundaries,
    split_wraparound_pair,
)
from core_engine.ingest import CLOPatternJSONIngestor
from core_engine.ir import (
    AssemblyContext,
    CurveSpan,
    EdgeSegment,
    FoldSpec,
    InternalShape2D,
    Notch2D,
    NormalizedInterval,
    PanelIR,
    Vertex2D,
)


def _make_rect_panel(panel_id: str, w: float, h: float, cw: bool = False) -> Tuple[PanelIR, List[CurveSpan]]:
    if cw:
        pts = [(0.0, 0.0), (0.0, h), (w, h), (w, 0.0)]
    else:
        pts = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    verts = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in pts]
    segs: List[EdgeSegment] = []
    spans: List[CurveSpan] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        arc = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        segs.append(EdgeSegment(segment_index=i, start_vertex=i, end_vertex=(i + 1) % 4, arc_length_mm=arc))
        spans.append(CurveSpan(segment_index=i, kind="straight", points=[p0, p1]))
    return PanelIR(panel_id=panel_id, name=panel_id, vertices=verts, segments=segs), spans


def _make_armhole_panel(panel_id: str, cw: bool = False) -> Tuple[PanelIR, List[CurveSpan]]:
    """
    Create a bodice panel with a smooth concave Bezier armhole on the right-upper edge
    and a curved neckline, in either CCW or CW stored order.
    """
    # CCW vertices: bottom-left (0,0) -> bottom-right (220,0) -> underarm (220,250)
    #   -> concave armhole Bezier to shoulder-outer (160,420)
    #   -> shoulder straight to neck-side (80,440)
    #   -> concave neckline Bezier to center-front-neck (0,370) -> back to (0,0)
    ccw_edges = [
        ("straight", [(0.0, 0.0), (220.0, 0.0)]),
        ("straight", [(220.0, 0.0), (220.0, 250.0)]),
        ("bezier", [(220.0, 250.0), (155.0, 275.0), (150.0, 355.0), (160.0, 420.0)]),
        ("straight", [(160.0, 420.0), (80.0, 440.0)]),
        ("bezier", [(80.0, 440.0), (65.0, 385.0), (35.0, 370.0), (0.0, 370.0)]),
        ("straight", [(0.0, 370.0), (0.0, 0.0)]),
    ]
    edges = (
        [(k, list(reversed(pts))) for k, pts in reversed(ccw_edges)]
        if cw
        else ccw_edges
    )

    verts: List[Vertex2D] = []
    segs: List[EdgeSegment] = []
    spans: List[CurveSpan] = []
    n = len(edges)
    for i, (kind, pts) in enumerate(edges):
        vt = 3 if kind == "bezier" else 0
        verts.append(Vertex2D(x=pts[0][0], y=pts[0][1], vertex_type=vt))
        sp = CurveSpan(segment_index=i, kind=kind, points=pts)
        sampled = sample_curve_span(sp, samples_per_span=24)
        arc = float(np.sum(np.hypot(np.diff(sampled[:, 0]), np.diff(sampled[:, 1]))))
        segs.append(EdgeSegment(segment_index=i, start_vertex=i, end_vertex=(i + 1) % n, arc_length_mm=arc))
        spans.append(sp)
    return PanelIR(panel_id=panel_id, name=panel_id, vertices=verts, segments=segs), spans


# ---------------------------------------------------------------------------
# Curve Sampling & Contour Parameterization
# ---------------------------------------------------------------------------


def test_sample_curve_span_handles_straight_bezier_handles_and_spline():
    # Straight
    s_pts = sample_curve_span(CurveSpan(0, "straight", [(0, 0), (100, 0)]), samples_per_span=10)
    assert s_pts.shape == (11, 2)
    assert np.allclose(s_pts[0], [0.0, 0.0])
    assert np.allclose(s_pts[-1], [100.0, 0.0])
    assert np.allclose(s_pts[5], [50.0, 0.0])

    # Cubic Bezier (4 points)
    b4 = sample_curve_span(
        CurveSpan(1, "bezier", [(0, 0), (30, 80), (70, 80), (100, 0)]), samples_per_span=20
    )
    assert b4.shape == (21, 2)
    assert np.allclose(b4[0], [0.0, 0.0])
    assert np.allclose(b4[-1], [100.0, 0.0])
    assert float(b4[10, 1]) == pytest.approx(60.0, abs=1e-6)  # midpoint y = 0.75 * 80

    # Quadratic Bezier (3 points)
    b3 = sample_curve_span(CurveSpan(2, "bezier", [(0, 0), (50, 100), (100, 0)]), samples_per_span=20)
    assert float(b3[10, 1]) == pytest.approx(50.0, abs=1e-6)

    # 2-point Bezier with HandleOut / HandleIn in raw_handles (CLO PatternJSON style)
    b_raw = sample_curve_span(
        CurveSpan(
            3,
            "bezier",
            [(0, 0), (100, 0)],
            raw_handles={
                "point_handles": [
                    {"point_index": 0, "HandleOut": {"x": 30.0, "y": 80.0}},
                    {"point_index": 1, "HandleIn": {"x": 70.0, "y": 80.0}},
                ]
            },
        ),
        samples_per_span=20,
    )
    assert np.allclose(b_raw, b4)

    # Arbitrary N >= 3 spline (Catmull-Rom) passes smoothly through all knots
    knots = [(0.0, 0.0), (40.0, 50.0), (90.0, 35.0), (130.0, 80.0), (180.0, 0.0)]
    sp_pts = sample_curve_span(CurveSpan(4, "spline", knots), samples_per_span=40)
    assert sp_pts.shape[1] == 2
    assert np.allclose(sp_pts[0], knots[0])
    assert np.allclose(sp_pts[-1], knots[-1])
    for kx, ky in knots:
        dists = np.hypot(sp_pts[:, 0] - kx, sp_pts[:, 1] - ky)
        assert float(np.min(dists)) < 1e-6


def test_cw_patternjson_contour_order_never_reversed_and_ignores_internal():
    # CW PatternJSON payload with an internal dart line
    payload = {
        "PatternList": [
            {
                "ID": "PAT_CW",
                "Name": "CW_Bodice",
                "IsClosed": True,
                "ShapeInfo": {
                    "LineList": [
                        {"ID": "L0", "PointList": [{"Position": {"x": 0, "y": 0}}, {"Position": {"x": 0, "y": 300}}]},
                        {"ID": "L1", "PointList": [{"Position": {"x": 0, "y": 300}}, {"Position": {"x": 200, "y": 300}}]},
                        {"ID": "L2", "PointList": [{"Position": {"x": 200, "y": 300}}, {"Position": {"x": 200, "y": 0}}]},
                        {"ID": "L3", "PointList": [{"Position": {"x": 200, "y": 0}}, {"Position": {"x": 0, "y": 0}}]},
                    ]
                },
                "InternalLineList": [
                    {
                        "ID": "INT_DART",
                        "IsClosed": False,
                        "PointList": [
                            {"Position": {"x": 80, "y": 0}},
                            {"Position": {"x": 100, "y": 110}},
                            {"Position": {"x": 120, "y": 0}},
                        ],
                    }
                ],
            }
        ]
    }
    res = CLOPatternJSONIngestor().ingest(payload)
    panel = res.assembly.panels[0]
    spans = res.context.panel_curves[panel.panel_id]
    contour = build_panel_contour(panel, spans)

    # Perimeter = 300 + 200 + 300 + 200 = 1000 mm (internal dart excluded!)
    assert contour.total_length_mm == pytest.approx(1000.0, abs=1e-4)
    assert contour.winding_sign == -1  # CW recorded, NOT reversed!
    assert contour.segment_indices == [0, 1, 2, 3]

    # Segment 0 is (0,0) -> (0,300), i.e., param [0.0, 0.3], NOT reversed!
    assert contour.segment_param_range(0) == pytest.approx((0.0, 0.3), abs=1e-6)
    assert contour.param_to_point(0.15) == pytest.approx((0.0, 150.0), abs=1e-4)
    assert contour.param_to_point(0.4) == pytest.approx((100.0, 300.0), abs=1e-4)

    p, d, seg_idx = contour.project_point(200.0, 150.0)
    assert seg_idx == 2
    assert d == pytest.approx(0.0, abs=1e-4)
    assert p == pytest.approx(0.65, abs=1e-4)
    assert contour.arc_to_param(300.0) == pytest.approx(0.3, abs=1e-6)
    assert contour.interval_length_mm(0.3, 0.5) == pytest.approx(200.0, abs=1e-4)

    # Internal shape param
    ishape = res.context.panel_internal_shapes[panel.panel_id][0]
    iparam = build_internal_shape_param(ishape)
    assert iparam.total_length_mm == pytest.approx(2.0 * math.hypot(20.0, 110.0), abs=1e-3)
    assert iparam.param_to_point(0.5) == pytest.approx((100.0, 110.0), abs=1e-3)


# ---------------------------------------------------------------------------
# Corners, Curvature Extrema, Notches & Priority Deduplication
# ---------------------------------------------------------------------------


def test_detect_corners_and_curvature_extrema_winding_invariant():
    rect, rect_spans = _make_rect_panel("rect", 200.0, 300.0, cw=False)
    rect_c = build_panel_contour(rect, rect_spans)
    corners = detect_corners(rect_c, angle_threshold_deg=28.0)
    assert len(corners) == 4
    assert all(c.kind == "corner" for c in corners)
    # Straight polygon has no smooth curvature extrema away from corners
    assert detect_curvature_extrema(rect_c) == []

    # Curved bodice armhole + neckline in CCW vs CW
    ccw_panel, ccw_spans = _make_armhole_panel("bodice_ccw", cw=False)
    cw_panel, cw_spans = _make_armhole_panel("bodice_cw", cw=True)
    ccw_c = build_panel_contour(ccw_panel, ccw_spans)
    cw_c = build_panel_contour(cw_panel, cw_spans)
    assert ccw_c.winding_sign == 1
    assert cw_c.winding_sign == -1

    # Segment 2 in CCW is the concave armhole; segment 3 in CW is the same armhole
    ccw_arm_s, ccw_arm_e = ccw_c.segment_param_range(2)
    cw_arm_s, cw_arm_e = cw_c.segment_param_range(3)
    k_ccw = ccw_c.mean_signed_curvature(ccw_arm_s, ccw_arm_e)
    k_cw = cw_c.mean_signed_curvature(cw_arm_s, cw_arm_e)
    assert k_ccw < -0.005  # concave cutout
    assert k_cw < -0.005   # orientation-invariant negative curvature!
    assert k_ccw == pytest.approx(k_cw, rel=0.05)

    ext_ccw = detect_curvature_extrema(ccw_c, min_prominence=0.002, min_separation_mm=15.0)
    ext_cw = detect_curvature_extrema(cw_c, min_prominence=0.002, min_separation_mm=15.0)
    assert len(ext_ccw) >= 2  # armhole apex + neckline apex
    assert len(ext_cw) >= 2

    # Convex sleeve cap has positive curvature
    cap_pts = [(0.0, 0.0), (160.0, 0.0), (160.0, 200.0), (0.0, 200.0)]
    cap_verts = [
        Vertex2D(0.0, 0.0, 0),
        Vertex2D(160.0, 0.0, 0),
        Vertex2D(160.0, 200.0, 3),
        Vertex2D(0.0, 200.0, 3),
    ]
    cap_segs = [
        EdgeSegment(0, 0, 1, 160.0),
        EdgeSegment(1, 1, 2, 200.0),
        EdgeSegment(2, 2, 3, 240.0),
        EdgeSegment(3, 3, 0, 200.0),
    ]
    cap_spans = [
        CurveSpan(0, "straight", [cap_pts[0], cap_pts[1]]),
        CurveSpan(1, "straight", [cap_pts[1], cap_pts[2]]),
        CurveSpan(2, "bezier", [(160.0, 200.0), (130.0, 320.0), (30.0, 320.0), (0.0, 200.0)]),
        CurveSpan(3, "straight", [cap_pts[3], cap_pts[0]]),
    ]
    sleeve = PanelIR("sleeve", "sleeve", vertices=cap_verts, segments=cap_segs)
    sleeve_c = build_panel_contour(sleeve, cap_spans)
    cs, ce = sleeve_c.segment_param_range(2)
    assert sleeve_c.mean_signed_curvature(cs, ce) > 0.005


def test_project_notches_and_anchor_priority_deduplication():
    panel, spans = _make_armhole_panel("bodice", cw=False)
    contour = build_panel_contour(panel, spans)

    # Put one notch right on the armhole midpoint, and another within 2mm of corner (220, 0)
    arm_mid = contour.param_to_point(0.5 * sum(contour.segment_param_range(2)))
    panel.notches = [
        Notch2D(x=arm_mid[0], y=arm_mid[1], notch_type="slit"),
        Notch2D(x=219.0, y=0.0, notch_type="V"),
    ]
    ctx = AssemblyContext(panel_curves={panel.panel_id: spans})

    n_anchors = project_notches(panel, contour)
    assert len(n_anchors) == 2
    assert panel.notches[0].segment_index == 2
    assert 0.3 <= (panel.notches[0].arc_ratio or 0.0) <= 0.7
    assert panel.notches[1].segment_index == 0
    assert (panel.notches[1].arc_ratio or 0.0) == pytest.approx(219.0 / 220.0, abs=1e-3)

    # Priority: notch > corner > dart_mouth > curvature_extremum within epsilon_mm=5.0
    merged = extract_panel_anchors(panel, ctx, epsilon_mm=5.0)
    near_corner = [a for a in merged if math.hypot(a.x - 220.0, a.y - 0.0) <= 5.0]
    assert len(near_corner) == 1
    assert near_corner[0].kind == "notch"


# ---------------------------------------------------------------------------
# Internal & Boundary V-Dart Detection
# ---------------------------------------------------------------------------


def test_extract_internal_and_boundary_v_darts_cw_and_ccw():
    # 1. Internal open V-dart
    panel_int, spans_int = _make_rect_panel("p_int", 250.0, 350.0, cw=False)
    dart_shape = InternalShape2D(
        shape_index=0,
        shape_id="DART_WAIST",
        kind="dart",
        points=[(105.0, 0.0), (125.0, 110.0), (145.0, 0.0)],
        is_closed=False,
        vertex_types=[0, 0, 0],
        arc_length_mm=2.0 * math.hypot(20.0, 110.0),
    )
    c_int = build_panel_contour(panel_int, spans_int)
    int_darts = extract_dart_features(panel_int, [dart_shape], c_int)
    assert len(int_darts) == 1
    d0 = int_darts[0]
    assert d0.kind == "internal"
    assert d0.inner_shape_index == 0
    assert d0.shape_id == "DART_WAIST"
    assert d0.apex_point == pytest.approx((125.0, 110.0), abs=1e-3)
    assert d0.leg_a_interval is not None and d0.leg_b_interval is not None
    assert d0.leg_a_interval.is_internal is True
    assert d0.leg_a_interval.direction is True
    assert d0.leg_b_interval.direction is False

    # 2. Boundary-cut V-dart on top waist edge, tested in both CCW and CW
    ccw_pts = [(0.0, 0.0), (200.0, 0.0), (200.0, 300.0), (120.0, 300.0), (100.0, 200.0), (80.0, 300.0), (0.0, 300.0)]
    for is_cw, pts in [(False, ccw_pts), (True, list(reversed(ccw_pts)))]:
        n = len(pts)
        verts = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in pts]
        segs = [
            EdgeSegment(
                segment_index=i,
                start_vertex=i,
                end_vertex=(i + 1) % n,
                arc_length_mm=math.hypot(pts[(i + 1) % n][0] - pts[i][0], pts[(i + 1) % n][1] - pts[i][1]),
            )
            for i in range(n)
        ]
        spans = [CurveSpan(i, "straight", [pts[i], pts[(i + 1) % n]]) for i in range(n)]
        p = PanelIR(f"skirt_{'cw' if is_cw else 'ccw'}", "skirt", vertices=verts, segments=segs)
        c = build_panel_contour(p, spans)
        assert c.winding_sign == (-1 if is_cw else 1)

        bdarts = extract_dart_features(p, [], c)
        assert len(bdarts) == 1
        bd = bdarts[0]
        assert bd.kind == "boundary"
        assert bd.apex_point == pytest.approx((100.0, 200.0), abs=1e-4)
        assert bd.depth_mm == pytest.approx(100.0, abs=1e-3)
        assert bd.leg_a_interval is not None and bd.leg_b_interval is not None
        assert bd.leg_a_interval.is_internal is False
        assert bd.leg_a_interval.direction is True
        assert bd.leg_b_interval.direction is False

        # Anchors include dart_mouth landmarks
        ctx = AssemblyContext(panel_curves={p.panel_id: spans})
        anchors = extract_panel_anchors(p, ctx)
        assert any(a.param == pytest.approx(bd.mouth_start_param, abs=1e-4) for a in anchors)
        assert any(a.param == pytest.approx(bd.mouth_end_param, abs=1e-4) for a in anchors)


# ---------------------------------------------------------------------------
# Segmentation, Wrap-Around Splitting & M:N DP Alignment
# ---------------------------------------------------------------------------


def test_segment_panel_boundaries_and_wraparound_splitting():
    # Panel whose LineList[0] starts mid-edge at (100, 0) instead of corner (0, 0)
    pts = [(100.0, 0.0), (200.0, 0.0), (200.0, 300.0), (0.0, 300.0), (0.0, 0.0)]
    verts = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in pts]
    segs = [
        EdgeSegment(
            i,
            i,
            (i + 1) % 5,
            math.hypot(pts[(i + 1) % 5][0] - pts[i][0], pts[(i + 1) % 5][1] - pts[i][1]),
        )
        for i in range(5)
    ]
    spans = [CurveSpan(i, "straight", [pts[i], pts[(i + 1) % 5]]) for i in range(5)]
    panel = PanelIR("mid_origin", "mid_origin", vertices=verts, segments=segs)
    ctx = AssemblyContext(panel_curves={panel.panel_id: spans})

    contour = build_panel_contour(panel, spans)
    anchors = extract_panel_anchors(panel, ctx)

    # Default allow_wraparound=False -> clean non-wrapping intervals covering [0, 1]
    ivs_nonwrap = segment_panel_boundaries(panel, anchors, contour, allow_wraparound=False)
    assert all(iv.start_param <= iv.end_param for iv in ivs_nonwrap)
    assert ivs_nonwrap[0].start_param == pytest.approx(0.0)
    assert ivs_nonwrap[-1].end_param == pytest.approx(1.0)
    assert sum(iv.length_mm for iv in ivs_nonwrap) == pytest.approx(1000.0, abs=1e-3)

    # allow_wraparound=True -> 4 macro-edges, last one wraps [0.9, 0.1] (200mm bottom edge)
    ivs_wrap = segment_panel_boundaries(panel, anchors, contour, allow_wraparound=True)
    assert len(ivs_wrap) == 4
    wrap_iv = ivs_wrap[-1]
    assert wrap_iv.wraps_origin is True
    assert wrap_iv.start_param == pytest.approx(0.9, abs=1e-4)
    assert wrap_iv.end_param == pytest.approx(0.1, abs=1e-4)
    assert wrap_iv.length_mm == pytest.approx(200.0, abs=1e-3)

    # split_wraparound_pair splits opposing [0.8, 0.2] (direction=False) proportionally
    pairs = split_wraparound_pair(
        seam_id="hem_seam",
        wrap_panel_id="mid_origin",
        wrap_start_param=0.85,
        wrap_end_param=0.15,
        len1_mm=150.0,
        len2_mm=150.0,
        other_panel_id="back_panel",
        other_start_param=0.8,
        other_end_param=0.2,
        wrap_direction=True,
        other_direction=False,
        fold=FoldSpec(angle=0, strength=5, is_turned=False),
    )
    assert len(pairs) == 2
    assert pairs[0].group_key == pairs[1].group_key == "hem_seam_wrap"
    assert pairs[0].first.start_param == pytest.approx(0.85)
    assert pairs[0].first.end_param == pytest.approx(1.0)
    assert pairs[0].second.start_param == pytest.approx(0.8)
    assert pairs[0].second.end_param == pytest.approx(0.5)
    assert pairs[0].second.direction is False

    assert pairs[1].first.start_param == pytest.approx(0.0)
    assert pairs[1].first.end_param == pytest.approx(0.15)
    assert pairs[1].second.start_param == pytest.approx(0.5)
    assert pairs[1].second.end_param == pytest.approx(0.2)
    assert pairs[1].second.direction is False
    for p in pairs:
        p.validate()


def test_dp_match_intervals_2_to_1_and_2_to_3_and_wraparound():
    # 2:1 split: front side seam split at waist notch (140 + 160 = 300mm) vs 1 back side seam (300mm)
    front_ivs = [
        BoundaryInterval("front", 0.20, 0.34, length_mm=140.0, mean_curvature=-0.002, notch_params=[0.34]),
        BoundaryInterval("front", 0.34, 0.50, length_mm=160.0, mean_curvature=0.001, notch_params=[0.34]),
    ]
    back_ivs = [
        BoundaryInterval("back", 0.60, 0.90, length_mm=300.0, mean_curvature=0.0005, notch_params=[0.74]),
    ]
    aligned_2_1 = dp_match_intervals(front_ivs, back_ivs, direction_a=True, direction_b=False)
    assert len(aligned_2_1) == 1
    iv_a, iv_b, cost = aligned_2_1[0]
    assert iv_a.start_param == pytest.approx(0.20)
    assert iv_a.end_param == pytest.approx(0.50)
    assert iv_a.direction is True
    assert iv_b.start_param == pytest.approx(0.90)
    assert iv_b.end_param == pytest.approx(0.60)
    assert iv_b.direction is False
    assert cost < 0.25

    # 2:3 split: A has [80mm, 120mm], B has [80mm, 60mm, 60mm] -> DP chooses 1:1 + 1:2!
    a_seq = [
        BoundaryInterval("A", 0.0, 0.4, length_mm=80.0, mean_curvature=0.01, notch_params=[0.2]),
        BoundaryInterval("A", 0.4, 1.0, length_mm=120.0, mean_curvature=-0.01, notch_params=[0.7]),
    ]
    b_seq = [
        BoundaryInterval("B", 0.0, 0.4, length_mm=80.0, mean_curvature=-0.01, notch_params=[0.2]),
        BoundaryInterval("B", 0.4, 0.7, length_mm=60.0, mean_curvature=0.01, notch_params=[]),
        BoundaryInterval("B", 0.7, 1.0, length_mm=60.0, mean_curvature=0.01, notch_params=[0.7]),
    ]
    aligned_2_3 = dp_match_intervals(a_seq, b_seq, direction_a=True, direction_b=False)
    assert len(aligned_2_3) == 2
    assert aligned_2_3[0][0].start_param == pytest.approx(0.0)
    assert aligned_2_3[0][0].end_param == pytest.approx(0.4)
    assert aligned_2_3[0][1].start_param == pytest.approx(0.4)
    assert aligned_2_3[0][1].end_param == pytest.approx(0.0)

    assert aligned_2_3[1][0].start_param == pytest.approx(0.4)
    assert aligned_2_3[1][0].end_param == pytest.approx(1.0)
    assert aligned_2_3[1][1].start_param == pytest.approx(1.0)
    assert aligned_2_3[1][1].end_param == pytest.approx(0.4)

    # Wrap-around BoundaryInterval in DP emits non-wrapping NormalizedIntervals
    wrap_a = [BoundaryInterval("WA", 0.85, 0.15, length_mm=300.0, mean_curvature=0.0)]
    plain_b = [BoundaryInterval("PB", 0.20, 0.50, length_mm=300.0, mean_curvature=0.0)]
    aligned_wrap = dp_match_intervals(wrap_a, plain_b, direction_a=True, direction_b=False)
    assert len(aligned_wrap) == 2
    for na, nb, _ in aligned_wrap:
        na.validate()
        nb.validate()


def test_build_presplit_ir_injects_split_points_without_mutating_raw():
    panel, spans = _make_rect_panel("front", 200.0, 300.0, cw=False)
    panel.notches = [Notch2D(x=200.0, y=225.0)]
    # Add an internal segment to ensure internal geometry is preserved
    panel.vertices.extend([Vertex2D(80.0, 50.0), Vertex2D(120.0, 50.0)])
    panel.segments.append(
        EdgeSegment(segment_index=4, start_vertex=4, end_vertex=5, arc_length_mm=40.0, is_internal=True, inner_shape_index=0)
    )
    orig_snapshot = copy.deepcopy(panel.to_dict())

    contour = build_panel_contour(panel, spans)
    # Split mid-bottom (param=0.1) and mid-right (param=0.35), plus near-corner (0.0001 -> snapped/ignored)
    rebuilt = build_presplit_ir(panel, [0.0001, 0.1, 0.35], contour)

    # Input panel was NOT mutated
    assert panel.to_dict() == orig_snapshot

    outer_segs = [s for s in rebuilt.segments if not s.is_internal]
    internal_segs = [s for s in rebuilt.segments if s.is_internal]
    assert len(outer_segs) == 6  # 4 original + 2 new split points
    assert len(internal_segs) == 1
    assert internal_segs[0].inner_shape_index == 0

    split_verts = [v for v in rebuilt.vertices if v.is_sewing_split_point]
    assert len(split_verts) == 2
    assert (split_verts[0].x, split_verts[0].y) == pytest.approx((100.0, 0.0), abs=1e-4)
    assert (split_verts[1].x, split_verts[1].y) == pytest.approx((200.0, 150.0), abs=1e-4)

    # Total outer arc length preserved
    assert sum(s.arc_length_mm for s in outer_segs) == pytest.approx(1000.0, abs=1e-3)
    # Notch re-projected onto the newly split right-upper outer segment (segment 3)
    assert rebuilt.notches[0].segment_index == 3
    assert rebuilt.notches[0].arc_ratio == pytest.approx(0.5, abs=1e-3)


def test_crotch_hook_closed_loop_subsplit_notches_and_reverse_b_dp():
    # Pant front with concave J/L crotch hook curve
    crotch_edges = [
        ("straight", [(0.0, 0.0), (200.0, 0.0)]),
        ("straight", [(200.0, 0.0), (260.0, 620.0)]),
        ("bezier", [(260.0, 620.0), (195.0, 645.0), (185.0, 720.0), (190.0, 900.0)]),
        ("straight", [(190.0, 900.0), (0.0, 900.0)]),
        ("straight", [(0.0, 900.0), (0.0, 0.0)]),
    ]
    verts = [Vertex2D(pts[0][0], pts[0][1], 3 if k == "bezier" else 0) for k, pts in crotch_edges]
    segs = []
    spans = []
    for i, (k, pts) in enumerate(crotch_edges):
        sp = CurveSpan(i, k, pts)
        arr = sample_curve_span(sp, samples_per_span=24)
        arc = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
        segs.append(EdgeSegment(i, i, (i + 1) % 5, arc))
        spans.append(sp)
    pant = PanelIR("pant_front", "pant_front", vertices=verts, segments=segs)
    pant_c = build_panel_contour(pant, spans)
    cs, ce = pant_c.segment_param_range(2)
    assert pant_c.mean_signed_curvature(cs, ce) < -0.002
    extrema = detect_curvature_extrema(pant_c, min_prominence=0.002, min_separation_mm=15.0)
    assert any(cs <= e.param <= ce for e in extrema)

    # Sub-split at notches on a rectangle
    rect, r_spans = _make_rect_panel("sub", 200.0, 300.0)
    rect.notches = [Notch2D(x=200.0, y=150.0)]
    r_ctx = AssemblyContext(panel_curves={rect.panel_id: r_spans})
    r_c = build_panel_contour(rect, r_spans)
    r_anchors = extract_panel_anchors(rect, r_ctx)
    sub_ivs = segment_panel_boundaries(rect, r_anchors, r_c, include_notches=True)
    assert len(sub_ivs) == 5  # right edge split into 2 at notch

    # Smooth closed oval loop -> single BoundaryInterval(is_closed_loop=True)
    thetas = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    oval_pts = [(100.0 * math.cos(t), 60.0 * math.sin(t)) for t in thetas]
    oval_v = [Vertex2D(x, y, 2) for x, y in oval_pts]
    oval_segs = [
        EdgeSegment(0, 0, 0, 500.0),
    ]
    oval_spans = [CurveSpan(0, "spline", oval_pts + [oval_pts[0]])]
    oval = PanelIR("cuff_loop", "cuff_loop", vertices=oval_v[:1], segments=oval_segs)
    oval_c = build_panel_contour(oval, oval_spans)
    oval_ivs = segment_panel_boundaries(oval, [], oval_c)
    assert len(oval_ivs) == 1
    assert oval_ivs[0].is_closed_loop is True

    # Closed triangle dart & reverse_b=True DP alignment
    tri_dart = InternalShape2D(
        shape_index=0,
        shape_id="TRI_DART",
        kind="dart",
        points=[(90.0, 0.0), (100.0, 90.0), (110.0, 0.0)],
        is_closed=True,
        vertex_types=[0, 0, 0],
        arc_length_mm=200.0,
    )
    tri_res = extract_dart_features(rect, [tri_dart], r_c)
    assert len(tri_res) == 1
    assert tri_res[0].kind == "internal"

    a_chain = [
        BoundaryInterval("A", 0.0, 0.3, length_mm=120.0, mean_curvature=0.01),
        BoundaryInterval("A", 0.3, 0.5, length_mm=80.0, mean_curvature=-0.01),
    ]
    b_chain = [
        BoundaryInterval("B", 0.1, 0.3, length_mm=80.0, mean_curvature=0.01),
        BoundaryInterval("B", 0.3, 0.6, length_mm=120.0, mean_curvature=-0.01),
    ]
    rev_aligned = dp_match_intervals(a_chain, b_chain, direction_a=True, direction_b=False, reverse_b=True)
    assert len(rev_aligned) == 2
    assert rev_aligned[0][0].start_param == pytest.approx(0.0)
    assert rev_aligned[0][1].start_param == pytest.approx(0.6)
    assert rev_aligned[0][1].end_param == pytest.approx(0.3)
    assert rev_aligned[1][1].start_param == pytest.approx(0.3)
    assert rev_aligned[1][1].end_param == pytest.approx(0.1)


def test_gate2_regressions_triangle_apex0_diamond_reverse_b_notches_and_se_wrap():
    rect, r_spans = _make_rect_panel("reg_panel", 300.0, 400.0)
    r_c = build_panel_contour(rect, r_spans)

    # 1. Closed 3-vertex triangle dart with apex_idx == 0:
    #    vertex 0 = apex (150, 120), vertex 1 = m2 (165, 0), vertex 2 = m1 (135, 0)
    tri_apex0 = InternalShape2D(
        shape_index=0,
        shape_id="TRI_APEX0",
        kind="dart",
        points=[(150.0, 120.0), (165.0, 0.0), (135.0, 0.0)],
        is_closed=True,
        vertex_types=[0, 0, 0],
        arc_length_mm=271.8,
    )
    tri_darts = extract_dart_features(rect, [tri_apex0], r_c)
    assert len(tri_darts) == 1
    td = tri_darts[0]
    assert td.apex_param == pytest.approx(0.0, abs=1e-6)
    assert td.leg_a_interval is not None and td.leg_b_interval is not None
    # Leg A: m1 -> apex at 1.0 (forward), Leg B: m2 -> apex at 0.0 (reverse)
    assert td.leg_a_interval.end_param == pytest.approx(1.0)
    assert td.leg_a_interval.direction is True
    assert td.leg_a_interval.start_param > 0.5
    assert td.leg_b_interval.end_param == pytest.approx(0.0)
    assert td.leg_b_interval.direction is False
    assert td.leg_b_interval.start_param < 0.5

    # 2. Closed 4-vertex diamond dart with odd apex_idx == 1 produces full leg_pairs
    diamond = InternalShape2D(
        shape_index=1,
        shape_id="DIAMOND_ODD",
        kind="dart",
        points=[(135.0, 200.0), (150.0, 320.0), (165.0, 200.0), (150.0, 80.0)],
        is_closed=True,
        vertex_types=[0, 0, 0, 0],
        arc_length_mm=483.7,
    )
    dia_darts = extract_dart_features(rect, [diamond], r_c)
    assert len(dia_darts) == 1
    dd = dia_darts[0]
    assert abs(abs(dd.leg_a[1] - dd.leg_a[0]) - 0.5) < 0.05
    assert abs(abs(dd.leg_b[1] - dd.leg_b[0]) - 0.5) < 0.05
    assert len(dd.leg_pairs) == 2
    cov_a = sum(abs(a.end_param - a.start_param) for a, _ in dd.leg_pairs)
    cov_b = sum(abs(b.end_param - b.start_param) for _, b in dd.leg_pairs)
    assert cov_a == pytest.approx(0.5, abs=0.05)
    assert cov_b == pytest.approx(0.5, abs=0.05)

    # 3. dp_match_intervals with reverse_b=True and asymmetric notches across len(sub_b) >= 2:
    #    A: 1 interval of 200mm with notch at 0.20 along A (0.0 + 0.20 * 0.5 = 0.10)
    #    B: 2 intervals [B0(0.1->0.3, len=80, notch=0.14), B1(0.3->0.6, len=120, notch=0.52)]
    #    Traversed in reverse (0.6 -> 0.1):
    #      B1 (0.6->0.3, len=120): notch 0.52 is at (0.6-0.52)/0.3 * 120 = 32mm -> 32/200 = 0.16
    #      B0 (0.3->0.1, len=80): notch 0.14 is at 120 + (0.3-0.14)/0.2 * 80 = 184mm -> 184/200 = 0.92
    a_single = [
        BoundaryInterval("A", 0.0, 0.5, length_mm=200.0, mean_curvature=0.0, notch_params=[0.08, 0.46]),
    ]
    b_two = [
        BoundaryInterval("B", 0.1, 0.3, length_mm=80.0, mean_curvature=0.0, notch_params=[0.14]),
        BoundaryInterval("B", 0.3, 0.6, length_mm=120.0, mean_curvature=0.0, notch_params=[0.52]),
    ]
    aligned_asym = dp_match_intervals(a_single, b_two, direction_a=True, direction_b=False, reverse_b=True)
    assert len(aligned_asym) == 1
    _, _, cost = aligned_asym[0]
    # Exact notch match ([0.16, 0.92] vs [0.16, 0.92]) + 1:2 split penalty (0.15)
    assert cost == pytest.approx(0.15, abs=1e-4)

    # 4. Merged chain wrap-around when s == e across [0.8, 1.0] + [0.0, 0.8]
    wrap_chain = [
        BoundaryInterval("W", 0.8, 1.0, length_mm=100.0, mean_curvature=0.0),
        BoundaryInterval("W", 0.0, 0.8, length_mm=400.0, mean_curvature=0.0),
    ]
    target_chain = [
        BoundaryInterval("T", 0.0, 1.0, length_mm=500.0, mean_curvature=0.0),
    ]
    aligned_se = dp_match_intervals(wrap_chain, target_chain, direction_a=True, direction_b=False)
    assert len(aligned_se) == 2
    assert aligned_se[0][0].start_param == pytest.approx(0.8)
    assert aligned_se[0][0].end_param == pytest.approx(1.0)
    assert aligned_se[0][1].start_param == pytest.approx(1.0)
    assert aligned_se[0][1].end_param == pytest.approx(0.8)
    assert aligned_se[1][0].start_param == pytest.approx(0.0)
    assert aligned_se[1][0].end_param == pytest.approx(0.8)
    assert aligned_se[1][1].start_param == pytest.approx(0.8)
    assert aligned_se[1][1].end_param == pytest.approx(0.0)
    for na, nb, _ in aligned_se:
        na.validate()
        nb.validate()

