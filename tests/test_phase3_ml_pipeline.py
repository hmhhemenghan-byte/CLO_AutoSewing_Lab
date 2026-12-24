"""
Phase 3 Tier-2 ML Pipeline tests:
- 24-D AutoSew-inspired geometric interval feature extraction (`features_24d.py`)
- Pairwise compatibility feature matrix (`build_pair_feature_matrix`)
- Log-domain Sinkhorn-Knopp Optimal Transport seam scorer with dustbin (`SinkhornGeometricScorer`)
- ONNXRuntime seam scorer (`OnnxSeamScorer`) with real ONNX model bytes & session injection
- Active-learning designer correction store & `.npz` exporter (`FeedbackStore`)
"""

from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
import pytest

from core_engine.geometry import (
    BoundaryInterval,
    build_panel_contour,
    extract_panel_anchors,
    segment_panel_boundaries,
)
from core_engine.ir import (
    ArrangementSpec,
    AssemblyContext,
    AssemblyMetadata,
    CurveSpan,
    EdgeSegment,
    GarmentAssembly,
    InternalShape2D,
    NormalizedInterval,
    Notch2D,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
    Vertex2D,
)
from core_engine.ml import (
    FEATURE_NAMES_24D,
    PAIR_FEATURE_NAMES,
    EdgeFeatureVector,
    FeedbackRecord,
    FeedbackStore,
    OnnxSeamScorer,
    SeamScorer,
    SinkhornGeometricScorer,
    build_pair_feature_matrix,
    extract_interval_features_24d,
)


# ---------------------------------------------------------------------------
# Pure-Python minimal ONNX protobuf builder (IR v7, opset 13) for real ORT tests
# ---------------------------------------------------------------------------

def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_int64(field_num: int, val: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(val)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(payload)) + payload


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _onnx_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    f32 = np.asarray(arr, dtype=np.float32)
    parts: List[bytes] = []
    for d in f32.shape:
        parts.append(_pb_int64(1, int(d)))  # dims
    parts.append(_pb_int64(2, 1))  # data_type = FLOAT (1)
    parts.append(_pb_str(8, name))  # name
    parts.append(_pb_bytes(9, f32.tobytes()))  # raw_data
    return b"".join(parts)


def _onnx_value_info(name: str, dims: Sequence[Any]) -> bytes:
    # TensorShapeProto.Dimension: field 1 = dim_value (int64), field 2 = dim_param (str)
    dim_msgs: List[bytes] = []
    for d in dims:
        if isinstance(d, int):
            dim_msgs.append(_pb_bytes(1, _pb_int64(1, d)))
        else:
            dim_msgs.append(_pb_bytes(1, _pb_str(2, str(d))))
    shape_proto = b"".join(dim_msgs)
    # TypeProto.Tensor: field 1 = elem_type (1=FLOAT), field 2 = shape
    tensor_type = _pb_int64(1, 1) + _pb_bytes(2, shape_proto)
    # TypeProto: field 1 = tensor_type
    type_proto = _pb_bytes(1, tensor_type)
    # ValueInfoProto: field 1 = name, field 2 = type
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _onnx_node(op_type: str, inputs: Sequence[str], outputs: Sequence[str], name: str) -> bytes:
    parts: List[bytes] = []
    for inp in inputs:
        parts.append(_pb_str(1, inp))
    for out in outputs:
        parts.append(_pb_str(2, out))
    parts.append(_pb_str(3, name))
    parts.append(_pb_str(4, op_type))
    return b"".join(parts)


def _build_linear_onnx_scorer_bytes(
    weights: np.ndarray,
    bias: float,
    *,
    with_sigmoid: bool = True,
) -> bytes:
    """
    Build a real ONNX IR-7 / opset-13 model:
      input  'pair_features': float32 [N, D_pair]
      output 'scores':        float32 [N, 1]
      graph: MatMul(pair_features, W) -> Add(b) [-> Sigmoid]
    """
    w_col = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
    b_arr = np.asarray([bias], dtype=np.float32)
    d_pair = int(w_col.shape[0])

    nodes = [
        _onnx_node("MatMul", ["pair_features", "W"], ["mm_out"], "matmul_0"),
        _onnx_node(
            "Add",
            ["mm_out", "B"],
            ["logits"] if with_sigmoid else ["scores"],
            "add_0",
        ),
    ]
    if with_sigmoid:
        nodes.append(_onnx_node("Sigmoid", ["logits"], ["scores"], "sigmoid_0"))

    graph_parts: List[bytes] = []
    for n in nodes:
        graph_parts.append(_pb_bytes(1, n))  # GraphProto.node
    graph_parts.append(_pb_str(2, "linear_seam_scorer"))  # GraphProto.name
    graph_parts.append(_pb_bytes(5, _onnx_tensor_proto("W", w_col)))  # initializer
    graph_parts.append(_pb_bytes(5, _onnx_tensor_proto("B", b_arr)))  # initializer
    graph_parts.append(_pb_bytes(11, _onnx_value_info("pair_features", ["N", d_pair])))  # input
    graph_parts.append(_pb_bytes(12, _onnx_value_info("scores", ["N", 1])))  # output
    graph_proto = b"".join(graph_parts)

    opset_import = _pb_str(1, "") + _pb_int64(2, 13)
    model_parts = [
        _pb_int64(1, 7),  # ir_version = 7
        _pb_str(2, "clo_autosewing_test"),  # producer_name
        _pb_bytes(7, graph_proto),  # graph
        _pb_bytes(8, opset_import),  # opset_import
    ]
    return b"".join(model_parts)


# ---------------------------------------------------------------------------
# Synthetic realistic pattern geometry helpers
# ---------------------------------------------------------------------------

def _make_bodice_panel(
    panel_id: str,
    *,
    role: str = "front_bodice",
    side: str = "center",
    clockwise: bool = False,
    with_dart: bool = False,
) -> Tuple[PanelIR, AssemblyContext]:
    """
    Create a bodice-like panel with:
    - straight bottom hem (width 240mm)
    - straight right side seam (height 350mm, 1 notch at 40% up)
    - concave curved armhole (cubic Bezier scooping inward, 2 notches)
    - straight top shoulder (width 130mm)
    - straight left CF edge (height 480mm)
    """
    # CCW vertices:
    # 0: (0, 0) bottom-left
    # 1: (240, 0) bottom-right (hem = 240mm)
    # 2: (240, 350) underarm (right side = 350mm)
    # 3: (130, 500) shoulder tip (armhole concave Bezier from (240,350) -> (130,500))
    # 4: (0, 500) neck corner (shoulder = 130mm)
    raw_verts = [
        (0.0, 0.0),
        (240.0, 0.0),
        (240.0, 350.0),
        (130.0, 500.0),
        (0.0, 500.0),
    ]
    # Concave armhole Bezier handles pulling inward toward panel interior (left/down)
    armhole_pts_ccw = [
        (240.0, 350.0),
        (165.0, 370.0),
        (140.0, 435.0),
        (130.0, 500.0),
    ]

    if not clockwise:
        pts_order = raw_verts
        spans = [
            CurveSpan(0, "straight", [pts_order[0], pts_order[1]]),
            CurveSpan(1, "straight", [pts_order[1], pts_order[2]]),
            CurveSpan(2, "bezier", armhole_pts_ccw),
            CurveSpan(3, "straight", [pts_order[3], pts_order[4]]),
            CurveSpan(4, "straight", [pts_order[4], pts_order[0]]),
        ]
    else:
        pts_order = [raw_verts[0], raw_verts[4], raw_verts[3], raw_verts[2], raw_verts[1]]
        spans = [
            CurveSpan(0, "straight", [pts_order[0], pts_order[1]]),
            CurveSpan(1, "straight", [pts_order[1], pts_order[2]]),
            CurveSpan(2, "bezier", list(reversed(armhole_pts_ccw))),
            CurveSpan(3, "straight", [pts_order[3], pts_order[4]]),
            CurveSpan(4, "straight", [pts_order[4], pts_order[0]]),
        ]

    vertices = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in pts_order]
    segments = []
    n = len(pts_order)
    for i in range(n):
        p0 = pts_order[i]
        p1 = pts_order[(i + 1) % n]
        approx_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        segments.append(
            EdgeSegment(
                segment_index=i,
                start_vertex=i,
                end_vertex=(i + 1) % n,
                arc_length_mm=approx_len,
            )
        )

    # Side seam notch at y=140 (40% along right side seam from bottom)
    # Armhole notch near midpoint of Bezier
    notches = [
        Notch2D(x=240.0, y=140.0, notch_type="single"),
        Notch2D(x=162.0, y=418.0, notch_type="single"),
    ]

    panel = PanelIR(
        panel_id=panel_id,
        name=panel_id,
        semantic_role=role,
        side=side,
        vertices=vertices,
        segments=segments,
        notches=notches,
        arrangement=ArrangementSpec(
            target_point_name="Body_Front_Center_Chest",
            shape_style="Curved",
            position_x=0,
            position_y=50,
            offset=20,
            orientation_deg=0,
            confidence=0.9,
        ),
    )

    internal_shapes = []
    if with_dart:
        internal_shapes.append(
            InternalShape2D(
                shape_index=0,
                shape_id=f"{panel_id}_waist_dart",
                kind="dart",
                points=[(100.0, 40.0), (115.0, 180.0), (130.0, 40.0)],
                is_closed=False,
                arc_length_mm=282.0,
            )
        )

    ctx = AssemblyContext(
        panel_curves={panel_id: spans},
        panel_internal_shapes={panel_id: internal_shapes} if internal_shapes else {},
    )
    return panel, ctx


def _make_sleeve_panel(panel_id: str = "sleeve_L") -> Tuple[PanelIR, AssemblyContext]:
    """
    Create a sleeve-like panel whose top edge is a CONVEX cubic Bezier sleeve cap
    with complementary curvature and closely matched length to the bodice armhole.
    """
    # CCW vertices:
    # 0: (0, 0) cuff-left
    # 1: (180, 0) cuff-right (cuff = 180mm)
    # 2: (180, 350) underarm-right (underarm seam = 350mm, matching bodice side seam)
    # 3: (0, 350) underarm-left -> actually put convex cap between (180, 350) -> (0, 350)
    # Outward-convex Bezier bulging UP (+Y) outside the rectangle!
    pts = [
        (0.0, 0.0),
        (180.0, 0.0),
        (180.0, 350.0),
        (0.0, 350.0),
    ]
    # Armhole arc is ~198mm (concave kappa ~ -0.0059).
    # Make sleeve cap chord 180mm with outward bulge up to y=405 -> arc ~204mm (~3% ease), positive (convex) curvature!
    cap_bezier = [
        (180.0, 350.0),
        (150.0, 405.0),
        (30.0, 405.0),
        (0.0, 350.0),
    ]
    spans = [
        CurveSpan(0, "straight", [pts[0], pts[1]]),
        CurveSpan(1, "straight", [pts[1], pts[2]]),
        CurveSpan(2, "bezier", cap_bezier),
        CurveSpan(3, "straight", [pts[3], pts[0]]),
    ]
    vertices = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in pts]
    segments = [
        EdgeSegment(i, i, (i + 1) % 4, float(np.hypot(pts[(i + 1) % 4][0] - pts[i][0], pts[(i + 1) % 4][1] - pts[i][1])))
        for i in range(4)
    ]
    # Notch on convex cap at midpoint
    notches = [Notch2D(x=90.0, y=391.0, notch_type="single")]

    panel = PanelIR(
        panel_id=panel_id,
        name=panel_id,
        semantic_role="sleeve",
        side="left",
        vertices=vertices,
        segments=segments,
        notches=notches,
    )
    ctx = AssemblyContext(panel_curves={panel_id: spans})
    return panel, ctx


def _make_rect_panel(
    panel_id: str,
    width: float,
    height: float,
    *,
    role: str = "front_bodice",
    side: str = "center",
    arrangement_target: str = "Body_Front_Center_Chest",
) -> Tuple[PanelIR, AssemblyContext]:
    pts = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    vertices = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in pts]
    segments = [
        EdgeSegment(0, 0, 1, width),
        EdgeSegment(1, 1, 2, height),
        EdgeSegment(2, 2, 3, width),
        EdgeSegment(3, 3, 0, height),
    ]
    spans = [CurveSpan(i, "straight", [pts[i], pts[(i + 1) % 4]]) for i in range(4)]
    panel = PanelIR(
        panel_id=panel_id,
        name=panel_id,
        semantic_role=role,
        side=side,
        vertices=vertices,
        segments=segments,
        arrangement=ArrangementSpec(target_point_name=arrangement_target, offset=15),
    )
    ctx = AssemblyContext(panel_curves={panel_id: spans})
    return panel, ctx


def _make_synthetic_edge(
    panel_id: str,
    idx: int,
    *,
    arc_len: float,
    tortuosity: float = 1.0,
    mean_curv: float = 0.0,
    notch_count: int = 0,
    first_notch: float = 0.0,
    last_notch: float = 0.0,
    mid_cos: float = 0.0,
    mid_sin: float = 1.0,
    centroid_y: float = 0.5,
) -> EdgeFeatureVector:
    vec = np.zeros(24, dtype=np.float64)
    vec[0] = arc_len
    vec[1] = np.log1p(arc_len)
    vec[2] = min(1.0, arc_len / 1200.0)
    vec[3] = arc_len * tortuosity
    vec[4] = tortuosity
    vec[5], vec[6] = mid_cos, mid_sin
    vec[7], vec[8] = mid_cos, mid_sin
    vec[9], vec[10] = mid_cos, mid_sin
    vec[11] = mean_curv
    vec[12] = abs(mean_curv) * 0.15
    vec[13] = min(0.0, mean_curv)
    vec[14] = max(0.0, mean_curv)
    vec[15] = 0.0 if abs(mean_curv) < 1e-5 else (1.0 if mean_curv > 0 else -1.0)
    vec[16] = float(notch_count)
    vec[17] = first_notch if notch_count > 0 else 0.0
    vec[18] = last_notch if notch_count > 0 else 0.0
    vec[19] = np.log1p(80000.0)
    vec[20] = 0.6
    vec[21] = 0.0
    vec[22] = centroid_y
    vec[23] = 0.5
    s = idx * 0.2
    e = min(1.0, s + 0.2)
    return EdgeFeatureVector(
        panel_id=panel_id,
        interval_index=idx,
        start_param=s,
        end_param=e,
        vector=vec,
        feature_names=FEATURE_NAMES_24D,
    )


# ---------------------------------------------------------------------------
# 1. 24-D Feature Extractor & Pairwise Compatibility Matrix Tests
# ---------------------------------------------------------------------------

def test_extract_interval_features_24d_shape_names_and_determinism():
    panel, ctx = _make_bodice_panel("front_1", with_dart=True)
    contour = build_panel_contour(panel, ctx.panel_curves["front_1"])
    anchors = extract_panel_anchors(panel, ctx)
    intervals = segment_panel_boundaries(panel, anchors, contour)

    assert len(FEATURE_NAMES_24D) == 24
    assert len(set(FEATURE_NAMES_24D)) == 24

    feats_run1 = extract_interval_features_24d(panel, ctx, intervals)
    feats_run2 = extract_interval_features_24d(panel, ctx, intervals)

    assert len(feats_run1) == len(intervals)
    assert len(feats_run1) >= 4

    for f1, f2 in zip(feats_run1, feats_run2):
        assert isinstance(f1, EdgeFeatureVector)
        assert f1.panel_id == "front_1"
        assert f1.vector.shape == (24,)
        assert f1.feature_names == FEATURE_NAMES_24D
        assert np.all(np.isfinite(f1.vector))
        assert np.array_equal(f1.vector, f2.vector)
        fmap = f1.feature_map()
        assert fmap["panel_dart_count"] == pytest.approx(1.0)
        assert fmap["panel_area_log"] > 10.0
        assert 0.0 <= fmap["length_ratio_to_perimeter"] <= 1.0
        assert 0.0 <= fmap["chord_arc_tortuosity"] <= 1.0
        assert 0.0 <= fmap["interval_centroid_y_ratio"] <= 1.0
        assert 0.0 <= fmap["interval_centroid_x_ratio"] <= 1.0


def test_features_24d_distinguish_curved_armhole_sleeve_vs_straight_side_seam():
    bodice, bodice_ctx = _make_bodice_panel("front_bodice")
    sleeve, sleeve_ctx = _make_sleeve_panel("sleeve_L")

    bodice_contour = build_panel_contour(bodice, bodice_ctx.panel_curves["front_bodice"])
    bodice_ivs = [
        BoundaryInterval(
            panel_id="front_bodice",
            start_param=bodice_contour.segment_param_range(i)[0],
            end_param=bodice_contour.segment_param_range(i)[1],
            length_mm=bodice_contour.interval_length_mm(*bodice_contour.segment_param_range(i)),
            mean_curvature=bodice_contour.mean_signed_curvature(*bodice_contour.segment_param_range(i)),
        )
        for i in range(5)
    ]
    bodice_feats = extract_interval_features_24d(bodice, bodice_ctx, bodice_ivs)

    sleeve_contour = build_panel_contour(sleeve, sleeve_ctx.panel_curves["sleeve_L"])
    sleeve_ivs = [
        BoundaryInterval(
            panel_id="sleeve_L",
            start_param=sleeve_contour.segment_param_range(i)[0],
            end_param=sleeve_contour.segment_param_range(i)[1],
            length_mm=sleeve_contour.interval_length_mm(*sleeve_contour.segment_param_range(i)),
            mean_curvature=sleeve_contour.mean_signed_curvature(*sleeve_contour.segment_param_range(i)),
        )
        for i in range(4)
    ]
    sleeve_feats = extract_interval_features_24d(sleeve, sleeve_ctx, sleeve_ivs)

    side_seam_f = bodice_feats[1].feature_map()  # straight right side seam
    armhole_f = bodice_feats[2].feature_map()    # concave armhole Bezier
    sleeve_cap_f = sleeve_feats[2].feature_map()  # convex sleeve cap Bezier

    # Straight side seam has zero curvature and ~1.0 chord/arc tortuosity
    assert abs(side_seam_f["mean_signed_curvature"]) < 1e-6
    assert side_seam_f["curvature_sign_balance"] == pytest.approx(0.0)
    assert side_seam_f["chord_arc_tortuosity"] == pytest.approx(1.0, abs=1e-4)
    assert side_seam_f["notch_count"] == pytest.approx(1.0)
    assert side_seam_f["first_notch_ratio"] == pytest.approx(140.0 / 350.0, abs=0.03)

    # Concave armhole has negative signed curvature & tortuosity < 0.99
    assert armhole_f["mean_signed_curvature"] < -1e-3
    assert armhole_f["curvature_sign_balance"] < -0.5
    assert armhole_f["chord_arc_tortuosity"] < 0.98
    assert armhole_f["notch_count"] == pytest.approx(1.0)

    # Convex sleeve cap has positive signed curvature & tortuosity < 0.99
    assert sleeve_cap_f["mean_signed_curvature"] > 1e-3
    assert sleeve_cap_f["curvature_sign_balance"] > 0.5
    assert sleeve_cap_f["chord_arc_tortuosity"] < 0.98

    # Winding invariance: CW bodice produces identical concave curvature sign on armhole
    cw_bodice, cw_ctx = _make_bodice_panel("front_cw", clockwise=True)
    cw_contour = build_panel_contour(cw_bodice, cw_ctx.panel_curves["front_cw"])
    cw_arm_s, cw_arm_e = cw_contour.segment_param_range(2)
    cw_arm_iv = BoundaryInterval(
        panel_id="front_cw",
        start_param=cw_arm_s,
        end_param=cw_arm_e,
        length_mm=cw_contour.interval_length_mm(cw_arm_s, cw_arm_e),
        mean_curvature=cw_contour.mean_signed_curvature(cw_arm_s, cw_arm_e),
    )
    cw_arm_f = extract_interval_features_24d(cw_bodice, cw_ctx, [cw_arm_iv])[0].feature_map()
    assert cw_arm_f["mean_signed_curvature"] == pytest.approx(
        armhole_f["mean_signed_curvature"], rel=0.05
    )

    # Pairwise feature tensor verifies complementarity of concave armhole + convex sleeve cap
    pair_mat = build_pair_feature_matrix(bodice_feats, sleeve_feats)
    assert pair_mat.shape == (5, 4, len(PAIR_FEATURE_NAMES))
    assert np.all(np.isfinite(pair_mat))
    curv_comp_arm_cap = pair_mat[2, 2, 1]
    curv_comp_arm_straight = pair_mat[2, 1, 1]
    assert curv_comp_arm_cap < curv_comp_arm_straight


# ---------------------------------------------------------------------------
# 2. SinkhornGeometricScorer (Optimal Transport + Dustbin) Tests
# ---------------------------------------------------------------------------

def test_sinkhorn_geometric_scorer_matches_true_seams_and_dustbins_unmatched():
    # Panel A edges:
    # 0: concave armhole (240mm, kappa=-0.008, 2 notches at 0.30, 0.70)
    # 1: straight side seam (360mm, kappa=0.0, 1 notch at 0.40)
    # 2: straight shoulder (130mm, kappa=0.0, 0 notches, top y=0.95)
    # 3: unmatched hem (540mm, kappa=0.0, 0 notches, bottom y=0.05)
    edges_a = [
        _make_synthetic_edge(
            "panel_a", 0, arc_len=240.0, tortuosity=0.88, mean_curv=-0.008,
            notch_count=2, first_notch=0.30, last_notch=0.70, centroid_y=0.75,
        ),
        _make_synthetic_edge(
            "panel_a", 1, arc_len=360.0, tortuosity=1.0, mean_curv=0.0,
            notch_count=1, first_notch=0.40, last_notch=0.40, centroid_y=0.45,
        ),
        _make_synthetic_edge(
            "panel_a", 2, arc_len=130.0, tortuosity=1.0, mean_curv=0.0,
            notch_count=0, centroid_y=0.95,
        ),
        _make_synthetic_edge(
            "panel_a", 3, arc_len=540.0, tortuosity=1.0, mean_curv=0.0,
            notch_count=0, centroid_y=0.05,
        ),
    ]

    # Panel B edges:
    # 0: convex sleeve cap (242mm, kappa=+0.008, 2 mirrored notches at 0.30, 0.70)
    # 1: straight side seam (360mm, kappa=0.0, 1 mirrored notch at 0.60 -> 1 - 0.60 = 0.40)
    # 2: straight shoulder (130mm, kappa=0.0, 0 notches, top y=0.95)
    # 3: unmatched neckline (190mm, concave kappa=-0.012, tortuosity=0.82, 0 notches)
    edges_b = [
        _make_synthetic_edge(
            "panel_b", 0, arc_len=242.0, tortuosity=0.88, mean_curv=+0.008,
            notch_count=2, first_notch=0.30, last_notch=0.70, centroid_y=0.75,
        ),
        _make_synthetic_edge(
            "panel_b", 1, arc_len=360.0, tortuosity=1.0, mean_curv=0.0,
            notch_count=1, first_notch=0.60, last_notch=0.60, centroid_y=0.45,
        ),
        _make_synthetic_edge(
            "panel_b", 2, arc_len=130.0, tortuosity=1.0, mean_curv=0.0,
            notch_count=0, centroid_y=0.95,
        ),
        _make_synthetic_edge(
            "panel_b", 3, arc_len=190.0, tortuosity=0.82, mean_curv=-0.012,
            notch_count=0, centroid_y=0.90,
        ),
    ]

    scorer = SinkhornGeometricScorer()
    assert isinstance(scorer, SeamScorer)

    probs = scorer.score_pair_matrix(edges_a, edges_b)
    assert probs.shape == (4, 4)
    assert np.all(np.isfinite(probs))
    assert float(np.min(probs)) >= 0.0
    assert float(np.max(probs)) <= 1.0
    # Doubly substochastic (dustbin absorbs leftover mass)
    assert np.all(np.sum(probs, axis=1) <= 1.0 + 1e-6)
    assert np.all(np.sum(probs, axis=0) <= 1.0 + 1e-6)

    # True matches dominate their rows and columns
    assert int(np.argmax(probs[0])) == 0
    assert int(np.argmax(probs[1])) == 1
    assert int(np.argmax(probs[2])) == 2
    assert probs[0, 0] > 0.70
    assert probs[1, 1] > 0.70
    assert probs[2, 2] > 0.60

    # Unmatched hem (row 3) and unmatched neckline (col 3) are suppressed via dustbin
    assert float(np.max(probs[3, :])) < 0.25
    assert float(np.max(probs[:, 3])) < 0.25
    assert probs[3, 3] < 0.15

    # Self-pairing diagonal suppression when scoring a panel against itself
    self_probs = scorer.score_pair_matrix(edges_a, edges_a)
    assert np.all(np.diag(self_probs) < 1e-3)

    # Empty input handling
    assert scorer.score_pair_matrix([], edges_b).shape == (0, 4)
    assert scorer.score_pair_matrix(edges_a, []).shape == (4, 0)


# ---------------------------------------------------------------------------
# 3. OnnxSeamScorer (Real ONNXRuntime + Session Injection & Validation) Tests
# ---------------------------------------------------------------------------

def test_onnx_seam_scorer_real_onnxruntime_end_to_end(tmp_path: Path):
    # Weights aligned with PAIR_FEATURE_NAMES (len=8):
    # [len_diff, curv_comp, tort_diff, notch_match, mirrored_align, cos_sim, cy_diff, curv_abs_diff]
    weights = np.array([-8.0, -40.0, -3.0, 2.0, 2.5, 0.0, -0.5, -10.0], dtype=np.float32)
    bias = 0.5
    model_bytes = _build_linear_onnx_scorer_bytes(weights, bias, with_sigmoid=True)

    edges_a = [
        _make_synthetic_edge("pA", 0, arc_len=300.0, mean_curv=-0.006, notch_count=1, first_notch=0.3, last_notch=0.3),
        _make_synthetic_edge("pA", 1, arc_len=500.0, mean_curv=0.0, notch_count=0),
    ]
    edges_b = [
        _make_synthetic_edge("pB", 0, arc_len=300.0, mean_curv=+0.006, notch_count=1, first_notch=0.7, last_notch=0.7),
        _make_synthetic_edge("pB", 1, arc_len=140.0, mean_curv=-0.015, notch_count=0),
    ]

    # 1. Load directly from ONNX bytes via real onnxruntime.InferenceSession
    scorer_bytes = OnnxSeamScorer(model_bytes)
    probs_bytes = scorer_bytes.score_pair_matrix(edges_a, edges_b)
    assert probs_bytes.shape == (2, 2)
    assert np.all(np.isfinite(probs_bytes))
    assert float(np.min(probs_bytes)) >= 0.0
    assert float(np.max(probs_bytes)) <= 1.0
    assert probs_bytes[0, 0] > 0.85
    assert probs_bytes[0, 0] > probs_bytes[0, 1]
    assert probs_bytes[0, 0] > probs_bytes[1, 0]

    # 2. Load from disk .onnx file path and verify identical output
    onnx_file = tmp_path / "seam_scorer.onnx"
    onnx_file.write_bytes(model_bytes)
    scorer_file = OnnxSeamScorer(onnx_file)
    probs_file = scorer_file.score_pair_matrix(edges_a, edges_b)
    assert np.allclose(probs_bytes, probs_file, atol=1e-6)

    # 3. Raw logits ONNX model with apply_sinkhorn=True
    logits_bytes = _build_linear_onnx_scorer_bytes(weights, bias, with_sigmoid=False)
    scorer_sinkhorn = OnnxSeamScorer(logits_bytes, apply_sinkhorn=True)
    probs_ot = scorer_sinkhorn.score_pair_matrix(edges_a, edges_b)
    assert probs_ot.shape == (2, 2)
    assert np.all(probs_ot >= 0.0) and np.all(probs_ot <= 1.0)
    assert probs_ot[0, 0] > probs_ot[1, 1]


class _MetaStub:
    def __init__(self, name: str, shape: List[Any]):
        self.name = name
        self.shape = shape


class _FakeOrtSession:
    def __init__(self, inputs: List[_MetaStub], outputs: List[_MetaStub], fn):
        self._inputs = inputs
        self._outputs = outputs
        self._fn = fn

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feed_dict):
        return [self._fn(feed_dict)]


def test_onnx_seam_scorer_session_injection_and_validation(tmp_path: Path):
    edges_a = [_make_synthetic_edge("pA", 0, arc_len=200.0), _make_synthetic_edge("pA", 1, arc_len=300.0)]
    edges_b = [_make_synthetic_edge("pB", 0, arc_len=200.0), _make_synthetic_edge("pB", 1, arc_len=400.0)]

    # Dual-input edge_pair mode via injected session
    dual_sess = _FakeOrtSession(
        inputs=[_MetaStub("a", ["Na", 24]), _MetaStub("b", ["Nb", 24])],
        outputs=[_MetaStub("scores", ["Na", "Nb"])],
        fn=lambda fd: np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32),
    )
    dual_scorer = OnnxSeamScorer(session=dual_sess)
    assert dual_scorer.input_mode == "edge_pair"
    out = dual_scorer.score_pair_matrix(edges_a, edges_b)
    assert out.shape == (2, 2)
    assert np.allclose(out, [[0.9, 0.1], [0.2, 0.8]])

    # Out-of-range output raises ValueError unless apply_sigmoid=True
    logit_sess = _FakeOrtSession(
        inputs=[_MetaStub("x", ["Na", "Nb", len(PAIR_FEATURE_NAMES)])],
        outputs=[_MetaStub("logits", ["Na", "Nb", 1])],
        fn=lambda fd: np.array([[[2.5], [-3.0]], [[-1.0], [1.5]]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        OnnxSeamScorer(session=logit_sess).score_pair_matrix(edges_a, edges_b)

    sig_out = OnnxSeamScorer(session=logit_sess, apply_sigmoid=True).score_pair_matrix(edges_a, edges_b)
    assert sig_out.shape == (2, 2)
    assert np.all((sig_out >= 0.0) & (sig_out <= 1.0))
    assert sig_out[0, 0] > 0.9

    # Bad output shape raises ValueError
    bad_shape_sess = _FakeOrtSession(
        inputs=[_MetaStub("x", ["Na", "Nb", len(PAIR_FEATURE_NAMES)])],
        outputs=[_MetaStub("scores", ["Na", 5])],
        fn=lambda fd: np.zeros((2, 5), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="cannot be reshaped"):
        OnnxSeamScorer(session=bad_shape_sess).score_pair_matrix(edges_a, edges_b)

    # Non-finite output raises ValueError
    nan_sess = _FakeOrtSession(
        inputs=[_MetaStub("x", ["Na", "Nb", len(PAIR_FEATURE_NAMES)])],
        outputs=[_MetaStub("scores", ["Na", "Nb"])],
        fn=lambda fd: np.array([[0.5, np.nan], [0.2, 0.3]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="NaN or Inf"):
        OnnxSeamScorer(session=nan_sess).score_pair_matrix(edges_a, edges_b)

    # Missing ONNX file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        OnnxSeamScorer(tmp_path / "does_not_exist.onnx")


# ---------------------------------------------------------------------------
# 4. FeedbackStore (Active-Learning Correction Logger & .npz Export) Tests
# ---------------------------------------------------------------------------

def test_feedback_store_record_reload_and_export_npz(tmp_path: Path):
    front_before, f_ctx = _make_rect_panel(
        "front", 260.0, 420.0, role="unknown", side="center", arrangement_target="Body_Front_Center_Chest"
    )
    back_before, b_ctx = _make_rect_panel(
        "back", 260.0, 420.0, role="back_bodice", side="center", arrangement_target="Body_Back_Center_Chest"
    )

    front_after = PanelIR.from_dict(front_before.to_dict())
    front_after.semantic_role = "front_bodice"
    front_after.arrangement = ArrangementSpec(
        target_point_name="Body_Front_Center_Waist",
        shape_style="Curved",
        position_x=0,
        position_y=45,
        offset=25,
        orientation_deg=0,
        confidence=1.0,
    )
    back_after = PanelIR.from_dict(back_before.to_dict())

    before_ctx = AssemblyContext(
        panel_curves={**f_ctx.panel_curves, **b_ctx.panel_curves},
        seam_intervals=[
            SeamIntervalPair(
                seam_id="seam_side_L",
                first=NormalizedInterval("front", 0.70, 1.0, direction=True),
                second=NormalizedInterval("back", 1.0, 0.70, direction=False),
            ),
            SeamIntervalPair(
                seam_id="seam_shoulder",
                first=NormalizedInterval("front", 0.50, 0.70, direction=True),
                second=NormalizedInterval("back", 0.50, 0.70, direction=True),
            ),
            SeamIntervalPair(
                seam_id="seam_bogus_hem",
                first=NormalizedInterval("front", 0.0, 0.20, direction=True),
                second=NormalizedInterval("back", 0.20, 0.0, direction=False),
            ),
        ],
    )
    after_ctx = AssemblyContext(
        panel_curves={**f_ctx.panel_curves, **b_ctx.panel_curves},
        seam_intervals=[
            SeamIntervalPair(
                seam_id="seam_side_L",
                first=NormalizedInterval("front", 0.70, 1.0, direction=True),
                second=NormalizedInterval("back", 1.0, 0.70, direction=False),
            ),
            SeamIntervalPair(
                seam_id="seam_shoulder",
                first=NormalizedInterval("front", 0.50, 0.70, direction=True),
                second=NormalizedInterval("back", 0.70, 0.50, direction=False),
            ),
            SeamIntervalPair(
                seam_id="seam_side_R",
                first=NormalizedInterval("front", 0.20, 0.50, direction=True),
                second=NormalizedInterval("back", 0.50, 0.20, direction=False),
            ),
        ],
    )

    before_assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front_before, back_before],
        seams=[
            SeamPair("seam_side_L", "front", 3, "back", 3, direction_a=True, direction_b=False),
            SeamPair("seam_shoulder", "front", 2, "back", 2, direction_a=True, direction_b=True),
            SeamPair("seam_bogus_hem", "front", 0, "back", 0, direction_a=True, direction_b=False),
        ],
    )
    after_assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front_after, back_after],
        seams=[
            SeamPair("seam_side_L", "front", 3, "back", 3, direction_a=True, direction_b=False),
            SeamPair("seam_shoulder", "front", 2, "back", 2, direction_a=True, direction_b=False),
            SeamPair("seam_side_R", "front", 1, "back", 1, direction_a=True, direction_b=False),
        ],
    )

    jsonl_path = tmp_path / "feedback" / "corrections.jsonl"
    store = FeedbackStore(jsonl_path)

    # Empty store check
    assert store.load_records() == []
    empty_npz = tmp_path / "empty.npz"
    empty_stats = store.export_training_npz(empty_npz)
    assert empty_stats["total_pairs"] == 0
    assert empty_npz.is_file()

    # Record first correction
    rec = store.record_correction(
        before_assembly,
        after_assembly,
        before_ctx,
        after_ctx,
        source_name="tshirt_sample.dxf",
        notes="Flipped shoulder seam direction, removed hem seam, added right side seam, fixed front role.",
    )
    assert isinstance(rec, FeedbackRecord)
    assert rec.source_name == "tshirt_sample.dxf"
    assert len(rec.panel_edits) == 1
    assert rec.panel_edits[0]["panel_id"] == "front"
    assert set(rec.panel_edits[0]["changed_fields"]) == {"semantic_role", "arrangement"}
    assert rec.panel_edits[0]["before_role"] == "unknown"
    assert rec.panel_edits[0]["after_role"] == "front_bodice"

    assert len(rec.kept_seams) == 1
    assert rec.kept_seams[0]["seam_id"] == "seam_side_L"
    assert len(rec.flipped_seams) == 1
    assert rec.flipped_seams[0]["seam_id"] == "seam_shoulder"
    assert len(rec.removed_seams) == 1
    assert rec.removed_seams[0]["seam_id"] == "seam_bogus_hem"
    assert len(rec.added_seams) == 1
    assert rec.added_seams[0]["seam_id"] == "seam_side_R"

    # 24-D features stored for both panels
    assert set(rec.edge_features.keys()) == {"front", "back"}
    assert len(rec.edge_features["front"]) == 4
    assert len(rec.edge_features["back"]) == 4

    # Lossless JSONL roundtrip
    loaded = store.load_records()
    assert len(loaded) == 1
    assert loaded[0].to_dict() == rec.to_dict()

    # Append a second record and verify multi-record JSONL
    store.record_correction(
        before_assembly,
        after_assembly,
        before_ctx,
        after_ctx,
        source_name="tshirt_sample_v2.dxf",
    )
    loaded_two = store.load_records()
    assert len(loaded_two) == 2
    assert loaded_two[1].source_name == "tshirt_sample_v2.dxf"

    # Export training .npz and validate arrays
    npz_path = tmp_path / "exports" / "tier2_train.npz"
    stats = store.export_training_npz(npz_path)
    assert npz_path.is_file()
    assert stats["num_records"] == 2
    assert stats["positive_pairs"] == 6  # 3 positive seams x 2 records
    assert stats["negative_pairs"] >= 2  # at least 1 removed hard-neg x 2 + contrastive
    assert stats["total_pairs"] == stats["positive_pairs"] + stats["negative_pairs"]
    assert stats["feature_dim"] == len(PAIR_FEATURE_NAMES)

    with np.load(npz_path) as data:
        x_pairs = data["X_pairs"]
        x_edge_a = data["X_edge_a"]
        x_edge_b = data["X_edge_b"]
        y_labels = data["y_labels"]

        assert x_pairs.shape == (stats["total_pairs"], len(PAIR_FEATURE_NAMES))
        assert x_edge_a.shape == (stats["total_pairs"], 24)
        assert x_edge_b.shape == (stats["total_pairs"], 24)
        assert y_labels.shape == (stats["total_pairs"],)
        assert x_pairs.dtype == np.float32
        assert y_labels.dtype == np.int64
        assert np.all(np.isfinite(x_pairs))
        assert np.all(np.isfinite(x_edge_a))
        assert np.all(np.isfinite(x_edge_b))
        assert set(np.unique(y_labels).tolist()) == {0, 1}


def test_real_bodice_vs_sleeve_end_to_end_scoring_and_edge_cases(tmp_path: Path):
    # Real 24-D extraction -> SinkhornGeometricScorer on bodice vs sleeve
    bodice, bodice_ctx = _make_bodice_panel("front_bodice")
    sleeve, sleeve_ctx = _make_sleeve_panel("sleeve_L")

    bodice_contour = build_panel_contour(bodice, bodice_ctx.panel_curves["front_bodice"])
    bodice_ivs = [
        BoundaryInterval(
            panel_id="front_bodice",
            start_param=bodice_contour.segment_param_range(i)[0],
            end_param=bodice_contour.segment_param_range(i)[1],
            length_mm=bodice_contour.interval_length_mm(*bodice_contour.segment_param_range(i)),
            mean_curvature=bodice_contour.mean_signed_curvature(*bodice_contour.segment_param_range(i)),
        )
        for i in range(5)
    ]
    sleeve_contour = build_panel_contour(sleeve, sleeve_ctx.panel_curves["sleeve_L"])
    sleeve_ivs = [
        BoundaryInterval(
            panel_id="sleeve_L",
            start_param=sleeve_contour.segment_param_range(i)[0],
            end_param=sleeve_contour.segment_param_range(i)[1],
            length_mm=sleeve_contour.interval_length_mm(*sleeve_contour.segment_param_range(i)),
            mean_curvature=sleeve_contour.mean_signed_curvature(*sleeve_contour.segment_param_range(i)),
        )
        for i in range(4)
    ]

    bodice_feats = extract_interval_features_24d(bodice, bodice_ctx, bodice_ivs)
    sleeve_feats = extract_interval_features_24d(sleeve, sleeve_ctx, sleeve_ivs)

    probs = SinkhornGeometricScorer().score_pair_matrix(bodice_feats, sleeve_feats)
    assert probs.shape == (5, 4)
    # Armhole (bodice idx 2) best matches convex sleeve cap (sleeve idx 2)
    assert int(np.argmax(probs[2])) == 2
    assert probs[2, 2] > 0.65
    # Unmatched 480mm center-front edge (bodice idx 4) stays low across all sleeve edges
    assert float(np.max(probs[4, :])) < 0.25

    # Wrap-around BoundaryInterval extraction stays finite and accurate
    wrap_iv = BoundaryInterval(
        panel_id="front_bodice",
        start_param=0.90,
        end_param=0.10,
        length_mm=bodice_contour.interval_length_mm(0.90, 0.10, wrap=True),
        mean_curvature=bodice_contour.mean_signed_curvature(0.90, 0.10, wrap=True),
    )
    assert wrap_iv.wraps_origin is True
    wrap_feats = extract_interval_features_24d(bodice, bodice_ctx, [wrap_iv])
    assert len(wrap_feats) == 1
    assert wrap_feats[0].vector.shape == (24,)
    assert np.all(np.isfinite(wrap_feats[0].vector))
    assert wrap_feats[0].feature_map()["arc_length_mm"] > 100.0

    # EdgeFeatureVector validation rejects bad shape and non-finite entries
    with pytest.raises(ValueError, match="shape"):
        EdgeFeatureVector("p", 0, 0.0, 0.5, np.zeros(10))
    bad_vec = np.zeros(24)
    bad_vec[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        EdgeFeatureVector("p", 0, 0.0, 0.5, bad_vec)

    # FeedbackStore works with context=None and rejects malformed JSONL lines
    front_p, _ = _make_rect_panel("f", 200.0, 300.0)
    back_p, _ = _make_rect_panel("b", 200.0, 300.0)
    asm_before = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front_p, back_p],
        seams=[SeamPair("s1", "f", 1, "b", 1, direction_a=True, direction_b=True)],
    )
    asm_after = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front_p, back_p],
        seams=[SeamPair("s1", "f", 1, "b", 1, direction_a=True, direction_b=False)],
    )
    store = FeedbackStore(tmp_path / "no_ctx.jsonl")
    rec = store.record_correction(asm_before, asm_after, None, None, source_name="plain.dxf")
    assert len(rec.flipped_seams) == 1

    bad_jsonl = tmp_path / "corrupt.jsonl"
    bad_jsonl.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        FeedbackStore(bad_jsonl).load_records()
