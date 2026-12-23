"""Unit & integration tests for M3: Semantics, VLM interface, Arrangement & Seam Matching."""

import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest

from core_engine.geometry.curves import sample_curve_span
from core_engine.ir import (
    AssemblyContext,
    AssemblyMetadata,
    CurveSpan,
    EdgeSegment,
    FoldSpec,
    GarmentAssembly,
    Grainline2D,
    InternalShape2D,
    Notch2D,
    PanelIR,
    Vertex2D,
)
from core_engine.semantics import (
    ArrangementMapper,
    GeometryRuleClassifier,
    MockVLMClassifier,
    PanelClassification,
    SeamMatcher,
    apply_semantics_and_matching,
    load_avatar_arrangement_points,
    render_pattern_sheet,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"


# ---------------------------------------------------------------------------
# Programmatic Pattern Fixture Helpers
# ---------------------------------------------------------------------------


def _build_panel_from_edges(
    panel_id: str,
    name: str,
    edges: Sequence[Tuple[str, List[Tuple[float, float]]]],
    *,
    cw: bool = False,
    notches: Optional[List[Notch2D]] = None,
    internal_shapes: Optional[List[InternalShape2D]] = None,
    add_grainline: bool = True,
) -> Tuple[PanelIR, List[CurveSpan], List[InternalShape2D]]:
    ordered = (
        [(k, list(reversed(pts))) for k, pts in reversed(edges)]
        if cw
        else list(edges)
    )
    verts: List[Vertex2D] = []
    segs: List[EdgeSegment] = []
    spans: List[CurveSpan] = []
    n = len(ordered)
    for i, (kind, pts) in enumerate(ordered):
        vt = 3 if kind == "bezier" else (2 if kind == "spline" else 0)
        verts.append(Vertex2D(x=pts[0][0], y=pts[0][1], vertex_type=vt))
        sp = CurveSpan(segment_index=i, kind=kind, points=pts)
        sampled = sample_curve_span(sp, samples_per_span=16)
        arc = float(np.sum(np.hypot(np.diff(sampled[:, 0]), np.diff(sampled[:, 1]))))
        segs.append(EdgeSegment(segment_index=i, start_vertex=i, end_vertex=(i + 1) % n, arc_length_mm=arc))
        spans.append(sp)

    ishapes = list(internal_shapes) if internal_shapes else []
    for sh in ishapes:
        pts_sh = list(sh.points)
        if sh.is_closed and len(pts_sh) >= 2 and math.hypot(pts_sh[0][0] - pts_sh[-1][0], pts_sh[0][1] - pts_sh[-1][1]) > 1e-4:
            pts_sh.append(pts_sh[0])
        base_v = len(verts)
        for pt in pts_sh:
            verts.append(Vertex2D(x=pt[0], y=pt[1], vertex_type=0))
        for k in range(len(pts_sh) - 1):
            p0, p1 = pts_sh[k], pts_sh[k + 1]
            arc = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            segs.append(
                EdgeSegment(
                    segment_index=len(segs),
                    start_vertex=base_v + k,
                    end_vertex=base_v + k + 1,
                    arc_length_mm=arc,
                    is_internal=True,
                    inner_shape_index=sh.shape_index,
                )
            )

    grainline = None
    if add_grainline and verts:
        xs = [v.x for v in verts[:n]]
        ys = [v.y for v in verts[:n]]
        cx = 0.5 * (min(xs) + max(xs))
        y0 = min(ys) + 0.2 * (max(ys) - min(ys))
        y1 = min(ys) + 0.8 * (max(ys) - min(ys))
        grainline = Grainline2D(cx, y0, cx, y1)

    panel = PanelIR(
        panel_id=panel_id,
        name=name,
        vertices=verts,
        segments=segs,
        notches=list(notches) if notches else [],
        grainline=grainline,
    )
    return panel, spans, ishapes


def _make_bodice_edges(
    *,
    is_front: bool = True,
    scale: float = 1.0,
    total_height: float = 460.0,
    with_boundary_dart: bool = False,
) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """CCW bodice/dress panel with hem, side seams, concave armholes, shoulders, neckline."""
    w = 220.0 * scale
    h = total_height * scale
    underarm_y = h - 200.0 * scale
    shoulder_x = 155.0 * scale
    shoulder_y = h - 25.0 * scale
    neck_x = 75.0 * scale
    neck_top_y = h
    neck_depth = (95.0 if is_front else 32.0) * scale

    edges: List[Tuple[str, List[Tuple[float, float]]]] = []
    if with_boundary_dart:
        # Split bottom hem around a centered inward V-dart (depth 90mm, mouth 30mm)
        edges.append(("straight", [(-w, 0.0), (-15.0 * scale, 0.0)]))
        edges.append(("straight", [(-15.0 * scale, 0.0), (0.0, 90.0 * scale)]))
        edges.append(("straight", [(0.0, 90.0 * scale), (15.0 * scale, 0.0)]))
        edges.append(("straight", [(15.0 * scale, 0.0), (w, 0.0)]))
    else:
        edges.append(("straight", [(-w, 0.0), (w, 0.0)]))

    edges.extend([
        ("straight", [(w, 0.0), (w, underarm_y)]),
        ("bezier", [(w, underarm_y), (165.0 * scale, underarm_y + 25.0 * scale), (155.0 * scale, shoulder_y - 70.0 * scale), (shoulder_x, shoulder_y)]),
        ("straight", [(shoulder_x, shoulder_y), (neck_x, neck_top_y)]),
        ("bezier", [(neck_x, neck_top_y), (40.0 * scale, neck_top_y - neck_depth), (-40.0 * scale, neck_top_y - neck_depth), (-neck_x, neck_top_y)]),
        ("straight", [(-neck_x, neck_top_y), (-shoulder_x, shoulder_y)]),
        ("bezier", [(-shoulder_x, shoulder_y), (-155.0 * scale, shoulder_y - 70.0 * scale), (-165.0 * scale, underarm_y + 25.0 * scale), (-w, underarm_y)]),
        ("straight", [(-w, underarm_y), (-w, 0.0)]),
    ])
    return edges


def _make_sleeve_edges(mirror_asym: float = 0.0) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """CCW sleeve with flat hem, two underarm edges, and convex sleeve cap."""
    # Total armhole arc on bodice is ~210 mm per side -> ~420 mm sleeve cap
    return [
        ("straight", [(-105.0, 0.0), (105.0, 0.0)]),
        ("straight", [(105.0, 0.0), (155.0 + mirror_asym, 320.0)]),
        ("bezier", [(155.0 + mirror_asym, 320.0), (90.0, 480.0), (-90.0, 480.0), (-155.0 + mirror_asym, 320.0)]),
        ("straight", [(-155.0 + mirror_asym, 320.0), (-105.0, 0.0)]),
    ]


def _make_rect_edges(w: float, h: float) -> List[Tuple[str, List[Tuple[float, float]]]]:
    return [
        ("straight", [(0.0, 0.0), (w, 0.0)]),
        ("straight", [(w, 0.0), (w, h)]),
        ("straight", [(w, h), (0.0, h)]),
        ("straight", [(0.0, h), (0.0, 0.0)]),
    ]


def _make_pant_edges(*, is_back: bool = False, is_right: bool = False) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """CCW pant leg with ankle hem, outseam, waist, curved crotch_rise, and inseam."""
    crotch_ext = 95.0 if is_back else 55.0
    hip_w = 260.0 if is_back else 220.0
    waist_y = 950.0 if is_back else 920.0
    ankle_w = 150.0 if is_back else 135.0
    crotch_y = 660.0
    # Crotch on +X side when left leg; mirrored to -X when right leg
    pts_left_leg = [
        ("straight", [(0.0, 0.0), (ankle_w, 0.0)]),
        ("straight", [(ankle_w, 0.0), (hip_w + crotch_ext, crotch_y)]),
        ("bezier", [(hip_w + crotch_ext, crotch_y), (hip_w - 15.0, crotch_y + 10.0), (hip_w - 20.0, crotch_y + 140.0), (hip_w - 15.0, waist_y)]),
        ("straight", [(hip_w - 15.0, waist_y), (0.0, waist_y)]),
        ("straight", [(0.0, waist_y), (0.0, 0.0)]),
    ]
    if not is_right:
        return pts_left_leg
    # Mirror X across x = 150 and keep CCW winding
    mirrored = [(k, [(300.0 - x, y) for x, y in pts]) for k, pts in pts_left_leg]
    return [(k, list(reversed(pts))) for k, pts in reversed(mirrored)]


def _make_skirt_edges(*, is_front: bool = True) -> List[Tuple[str, List[Tuple[float, float]]]]:
    waist_half = 175.0
    hem_half = 260.0
    h = 540.0
    drop = 20.0 if is_front else 8.0
    return [
        ("straight", [(-hem_half, 0.0), (hem_half, 0.0)]),
        ("straight", [(hem_half, 0.0), (waist_half, h)]),
        ("bezier", [(waist_half, h), (70.0, h - drop), (-70.0, h - drop), (-waist_half, h)]),
        ("straight", [(-waist_half, h), (-hem_half, 0.0)]),
    ]


def _assemble(
    items: Sequence[Tuple[PanelIR, List[CurveSpan], List[InternalShape2D]]],
    *,
    category: str = "other",
) -> Tuple[GarmentAssembly, AssemblyContext]:
    ctx = AssemblyContext()
    panels: List[PanelIR] = []
    for p, spans, ishapes in items:
        panels.append(p)
        ctx.panel_curves[p.panel_id] = spans
        if ishapes:
            ctx.panel_internal_shapes[p.panel_id] = ishapes
    asm = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category=category, units="mm"),
        panels=panels,
    )
    return asm, ctx


# ---------------------------------------------------------------------------
# 1. VLM Sheet Rendering & Offline MockVLMClassifier
# ---------------------------------------------------------------------------


def test_render_pattern_sheet_and_mock_vlm_offline():
    p_front, sp_f, sh_f = _build_panel_from_edges(
        "P1",
        "Front",
        _make_bodice_edges(is_front=True),
        notches=[Notch2D(220.0, 140.0)],
        internal_shapes=[
            InternalShape2D(
                shape_index=0,
                shape_id="DART_1",
                kind="dart",
                points=[(-60.0, 100.0), (-45.0, 240.0), (-30.0, 100.0)],
                is_closed=False,
                arc_length_mm=283.0,
            )
        ],
    )
    p_back, sp_b, sh_b = _build_panel_from_edges("P2", "Back", _make_bodice_edges(is_front=False))
    asm, ctx = _assemble([(p_front, sp_f, sh_f), (p_back, sp_b, sh_b)], category="top")

    sheet = render_pattern_sheet(asm, ctx, width=640, height=480)
    assert isinstance(sheet, Image.Image)
    assert sheet.size == (640, 480)
    # Non-blank pixels present
    arr = np.asarray(sheet)
    assert arr.std() > 5.0

    # MockVLMClassifier with overrides + response_fn + fallback (zero network/API keys)
    seen_imgs: List[Image.Image] = []

    def _custom_fn(img, assembly):
        seen_imgs.append(img)
        return {
            "P1": PanelClassification("P1", "bodice_front", "center", 0.99, "top", ["fn"]),
        }

    mock = MockVLMClassifier(
        overrides={"Back": ("bodice_back", "center", 0.97, "top")},
        response_fn=_custom_fn,
    )
    res = mock.classify_panels(asm, ctx)
    assert len(seen_imgs) == 1 and seen_imgs[0].size == (1024, 1024)
    assert res["P1"].semantic_role == "bodice_front"
    assert res["P1"].confidence == pytest.approx(0.99)
    assert res["P2"].semantic_role == "bodice_back"
    assert res["P2"].confidence == pytest.approx(0.97)


# ---------------------------------------------------------------------------
# 2. GeometryRuleClassifier across Top, Bottom, Dress (including obfuscated)
# ---------------------------------------------------------------------------


def test_geometry_classifier_top_with_obfuscated_names():
    # Completely obfuscated panel names: Piece_1 .. Piece_7
    bf = _build_panel_from_edges("Piece_1", "Piece_1", _make_bodice_edges(is_front=True))
    bb = _build_panel_from_edges("Piece_2", "Piece_2", _make_bodice_edges(is_front=False))
    sl = _build_panel_from_edges("Piece_3", "Piece_3", _make_sleeve_edges(mirror_asym=-12.0))
    sr = _build_panel_from_edges("Piece_4", "Piece_4", _make_sleeve_edges(mirror_asym=12.0))
    col = _build_panel_from_edges("Piece_5", "Piece_5", _make_rect_edges(360.0, 75.0))
    cf1 = _build_panel_from_edges("Piece_6", "Piece_6", _make_rect_edges(210.0, 55.0))
    cf2 = _build_panel_from_edges("Piece_7", "Piece_7", _make_rect_edges(210.0, 55.0))

    asm, ctx = _assemble([bf, bb, sl, sr, col, cf1, cf2], category="other")
    cls = GeometryRuleClassifier().classify_panels(asm, ctx)

    assert asm.metadata.garment_category == "top"
    assert cls["Piece_1"].semantic_role == "bodice_front"
    assert cls["Piece_2"].semantic_role == "bodice_back"
    assert {cls["Piece_3"].semantic_role, cls["Piece_4"].semantic_role} == {
        "sleeve_left",
        "sleeve_right",
    }
    assert cls["Piece_5"].semantic_role == "collar"
    assert {cls["Piece_6"].semantic_role, cls["Piece_7"].semantic_role} == {
        "cuff_left",
        "cuff_right",
    }


def test_geometry_classifier_bottom_pants_and_skirt_obfuscated():
    # Pants + waistband with obfuscated names
    pfl = _build_panel_from_edges("Panel_A", "Panel_A", _make_pant_edges(is_back=False, is_right=False))
    pfr = _build_panel_from_edges("Panel_B", "Panel_B", _make_pant_edges(is_back=False, is_right=True))
    pbl = _build_panel_from_edges("Panel_C", "Panel_C", _make_pant_edges(is_back=True, is_right=False))
    pbr = _build_panel_from_edges("Panel_D", "Panel_D", _make_pant_edges(is_back=True, is_right=True))
    wb = _build_panel_from_edges("Panel_E", "Panel_E", _make_rect_edges(760.0, 60.0))

    asm, ctx = _assemble([pfl, pfr, pbl, pbr, wb], category="other")
    cls = GeometryRuleClassifier().classify_panels(asm, ctx)

    assert asm.metadata.garment_category == "bottom"
    assert cls["Panel_E"].semantic_role == "waistband"
    assert {cls["Panel_A"].semantic_role, cls["Panel_B"].semantic_role} == {
        "pant_front_left",
        "pant_front_right",
    }
    assert {cls["Panel_C"].semantic_role, cls["Panel_D"].semantic_role} == {
        "pant_back_left",
        "pant_back_right",
    }

    # Skirt + waistband with obfuscated names
    sf = _build_panel_from_edges("P_S1", "P_S1", _make_skirt_edges(is_front=True))
    sb = _build_panel_from_edges("P_S2", "P_S2", _make_skirt_edges(is_front=False))
    swb = _build_panel_from_edges("P_S3", "P_S3", _make_rect_edges(700.0, 50.0))
    asm_sk, ctx_sk = _assemble([sf, sb, swb], category="other")
    cls_sk = GeometryRuleClassifier().classify_panels(asm_sk, ctx_sk)
    assert asm_sk.metadata.garment_category == "bottom"
    assert {cls_sk["P_S1"].semantic_role, cls_sk["P_S2"].semantic_role} == {
        "skirt_front",
        "skirt_back",
    }
    assert cls_sk["P_S3"].semantic_role == "waistband"


def test_geometry_classifier_dress_with_lining_collar_and_named_roles():
    # Obfuscated dress + smaller lining companions + collar
    df = _build_panel_from_edges("Piece_1", "Piece_1", _make_bodice_edges(is_front=True, total_height=820.0))
    db = _build_panel_from_edges("Piece_2", "Piece_2", _make_bodice_edges(is_front=False, total_height=820.0))
    lf = _build_panel_from_edges("Piece_3", "Piece_3", _make_bodice_edges(is_front=True, total_height=700.0, scale=0.94))
    lb = _build_panel_from_edges("Piece_4", "Piece_4", _make_bodice_edges(is_front=False, total_height=700.0, scale=0.94))
    col = _build_panel_from_edges("Piece_5", "Piece_5", _make_rect_edges(350.0, 70.0))

    asm, ctx = _assemble([df, db, lf, lb, col], category="other")
    cls = GeometryRuleClassifier().classify_panels(asm, ctx)

    assert asm.metadata.garment_category == "dress"
    assert cls["Piece_1"].semantic_role == "dress_front"
    assert cls["Piece_2"].semantic_role == "dress_back"
    assert cls["Piece_3"].semantic_role == "lining_front"
    assert cls["Piece_4"].semantic_role == "lining_back"
    assert cls["Piece_5"].semantic_role == "collar"


# ---------------------------------------------------------------------------
# 3. ArrangementMapper & 110-Point Avatar Validation
# ---------------------------------------------------------------------------


def test_arrangement_mapper_validates_110_points_and_uses_json_offsets():
    raw_points = json.loads(ARRANGEMENT_LIST_PATH.read_text(encoding="utf-8"))
    valid_point_names = {entry["ArrangementName"] for entry in raw_points}
    assert len(valid_point_names) == 110

    expected_offsets = {
        entry["ArrangementName"]: (int(entry["ArrangementOffsetX"]), int(entry["ArrangementOffsetY"]))
        for entry in raw_points
    }

    mapper = ArrangementMapper()
    assert len(mapper.avatar_points) == 110

    # Also test fallback embedded snapshot when path does not exist
    fallback_mapper = ArrangementMapper(arrangement_list_path=REPO_ROOT / "nonexistent_arr.json")
    assert set(fallback_mapper.avatar_points.keys()) == valid_point_names

    all_roles = [
        ("bodice_front", "center", "top"),
        ("bodice_back", "center", "top"),
        ("sleeve_left", "left", "top"),
        ("sleeve_right", "right", "top"),
        ("collar", "center", "top"),
        ("collar_stand", "center", "dress"),
        ("cuff_left", "left", "top"),
        ("cuff_right", "right", "top"),
        ("hood", "center", "top"),
        ("yoke_front", "center", "top"),
        ("yoke_back", "center", "top"),
        ("pocket", "left", "top"),
        ("placket", "center", "top"),
        ("facing", "center", "dress"),
        ("waistband", "center", "bottom"),
        ("skirt_front", "center", "bottom"),
        ("skirt_back", "center", "bottom"),
        ("pant_front_left", "left", "bottom"),
        ("pant_front_right", "right", "bottom"),
        ("pant_back_left", "left", "bottom"),
        ("pant_back_right", "right", "bottom"),
        ("dress_front", "center", "dress"),
        ("dress_back", "center", "dress"),
        ("lining_front", "center", "dress"),
        ("lining_back", "center", "dress"),
    ]

    ctx = AssemblyContext()
    for idx, (role, side, cat) in enumerate(all_roles):
        p = PanelIR(panel_id=f"p_{idx}", name=role, semantic_role=role, side=side)
        spec = mapper.map_panel(p, garment_category=cat, context=ctx)
        assert spec.target_point_name in valid_point_names
        exp_x, exp_y = expected_offsets[spec.target_point_name]
        assert spec.position_x == exp_x
        assert spec.position_y == exp_y
        if role.startswith("lining") or role == "facing":
            assert ctx.panel_superimpose[p.panel_id] == "Under"
            assert spec.offset < 0
        else:
            assert ctx.panel_superimpose[p.panel_id] == "None"

    # Specifically verify Body_Front_Center_3 gets x=50, y=55 (NOT placeholder x=0 from default_avatar_roles.json)
    bf_spec = mapper.map_panel(
        PanelIR(panel_id="bf", name="bf", semantic_role="bodice_front", side="center"),
        garment_category="top",
    )
    assert bf_spec.target_point_name == "Body_Front_Center_3"
    assert (bf_spec.position_x, bf_spec.position_y) == (50, 55)


# ---------------------------------------------------------------------------
# 4. Seam Matching: Top, Bottom, Dress + Collars + Darts + Linings
# ---------------------------------------------------------------------------


def test_seam_matching_top_with_sleeves_and_1n_collar():
    bf = _build_panel_from_edges("F", "Bodice_Front", _make_bodice_edges(is_front=True))
    bb = _build_panel_from_edges("B", "Bodice_Back", _make_bodice_edges(is_front=False))
    sl = _build_panel_from_edges("SL", "Sleeve_Left", _make_sleeve_edges(-8.0))
    sr = _build_panel_from_edges("SR", "Sleeve_Right", _make_sleeve_edges(8.0))
    # Neckline arc length ~ 190 (front) + 155 (back) = 345
    col = _build_panel_from_edges("COL", "Collar", _make_rect_edges(345.0, 65.0))

    asm, ctx = _assemble([bf, bb, sl, sr, col], category="other")
    out = apply_semantics_and_matching(asm, ctx, render_sheet=True)
    assert out["sheet_image"] is not None

    # Validate IR round-trip & segment bounds
    rt = GarmentAssembly.from_dict(asm.to_dict())
    panel_segs = {p.panel_id: {s.segment_index for s in p.segments} for p in rt.panels}
    for seam in rt.seams:
        assert seam.segment_a in panel_segs[seam.panel_a]
        assert seam.segment_b in panel_segs[seam.panel_b]

    # Check shoulder & side seams between F and B
    fb_seams = [
        sp for sp in ctx.seam_intervals
        if {sp.first.panel_id, sp.second.panel_id} == {"F", "B"}
    ]
    assert len(fb_seams) >= 4  # 2 sides + 2 shoulders
    for sp in fb_seams:
        assert sp.fold == FoldSpec(angle=180, strength=5, is_turned=False)
        assert sp.first.direction is True and sp.first.start_param <= sp.first.end_param
        assert sp.second.direction is False and sp.second.start_param >= sp.second.end_param

    # Check 1:N collar <-> F + B neckline with FoldSpec(angle=0)
    col_seams = [sp for sp in ctx.seam_intervals if "COL" in (sp.first.panel_id, sp.second.panel_id)]
    assert len(col_seams) == 2
    col_targets = {
        sp.second.panel_id if sp.first.panel_id == "COL" else sp.first.panel_id
        for sp in col_seams
    }
    assert col_targets == {"F", "B"}
    for sp in col_seams:
        assert sp.fold.angle == 0

    # Check sleeve underarm self-seams (panel_a == panel_b) and 1:N sleeve cap <-> F + B armhole
    for slv_id in ("SL", "SR"):
        self_seams = [s for s in asm.seams if s.panel_a == slv_id and s.panel_b == slv_id]
        assert len(self_seams) == 1
        arm_seams = [
            sp for sp in ctx.seam_intervals
            if slv_id in (sp.first.panel_id, sp.second.panel_id)
            and sp.first.panel_id != sp.second.panel_id
        ]
        assert len(arm_seams) == 2
        arm_targets = {
            sp.second.panel_id if sp.first.panel_id == slv_id else sp.first.panel_id
            for sp in arm_seams
        }
        assert arm_targets == {"F", "B"}


def test_seam_matching_bottom_pants_and_1n_waistband():
    pfl = _build_panel_from_edges("PFL", "Pant_Front_Left", _make_pant_edges(is_back=False, is_right=False))
    pfr = _build_panel_from_edges("PFR", "Pant_Front_Right", _make_pant_edges(is_back=False, is_right=True))
    pbl = _build_panel_from_edges("PBL", "Pant_Back_Left", _make_pant_edges(is_back=True, is_right=False))
    pbr = _build_panel_from_edges("PBR", "Pant_Back_Right", _make_pant_edges(is_back=True, is_right=True))
    wb = _build_panel_from_edges("WB", "Waistband", _make_rect_edges(900.0, 55.0))

    asm, ctx = _assemble([pfl, pfr, pbl, pbr, wb], category="other")
    apply_semantics_and_matching(asm, ctx)

    assert asm.metadata.garment_category == "bottom"
    # Waistband attaches to all 4 pant waist edges (1:N)
    wb_seams = [sp for sp in ctx.seam_intervals if "WB" in (sp.first.panel_id, sp.second.panel_id)]
    assert len(wb_seams) == 4
    wb_targets = {
        sp.second.panel_id if sp.first.panel_id == "WB" else sp.first.panel_id
        for sp in wb_seams
    }
    assert wb_targets == {"PFL", "PFR", "PBL", "PBR"}

    # Front & back center crotch seams + left & right inseams/outseams
    pair_sets = {frozenset((s.panel_a, s.panel_b)) for s in asm.seams}
    assert frozenset(("PFL", "PFR")) in pair_sets
    assert frozenset(("PBL", "PBR")) in pair_sets
    assert frozenset(("PFL", "PBL")) in pair_sets
    assert frozenset(("PFR", "PBR")) in pair_sets


def test_seam_matching_dress_shell_lining_isolation_and_both_dart_types():
    # Dress front with boundary-cut V-dart + Dress back with internal V-dart + Collar + Lining Front/Back
    df = _build_panel_from_edges(
        "DF",
        "Dress_Front",
        _make_bodice_edges(is_front=True, total_height=780.0, with_boundary_dart=True),
    )
    db = _build_panel_from_edges(
        "DB",
        "Dress_Back",
        _make_bodice_edges(is_front=False, total_height=780.0),
        internal_shapes=[
            InternalShape2D(
                shape_index=0,
                shape_id="BACK_DART_0",
                kind="dart",
                points=[(60.0, 220.0), (75.0, 360.0), (90.0, 220.0)],
                is_closed=False,
                arc_length_mm=2.0 * math.hypot(15.0, 140.0),
            )
        ],
    )
    lf = _build_panel_from_edges("LF", "Lining_Front", _make_bodice_edges(is_front=True, total_height=680.0, scale=0.95))
    lb = _build_panel_from_edges("LB", "Lining_Back", _make_bodice_edges(is_front=False, total_height=680.0, scale=0.95))
    col = _build_panel_from_edges("COL", "Collar", _make_rect_edges(330.0, 60.0))

    asm, ctx = _assemble([df, db, lf, lb, col], category="other")
    apply_semantics_and_matching(asm, ctx)

    assert asm.metadata.garment_category == "dress"

    # 1. Shell vs. Lining Isolation: lining_front NEVER stitches to dress_back, nor lining_back to dress_front
    bad_cross = [
        s for s in asm.seams
        if {s.panel_a, s.panel_b} in ({"LF", "DB"}, {"LB", "DF"}, {"LF", "COL"}, {"LB", "COL"})
    ]
    assert bad_cross == []

    # Lining front <-> lining back paired cleanly (sides & shoulders)
    lining_pairs = [
        sp for sp in ctx.seam_intervals
        if {sp.first.panel_id, sp.second.panel_id} == {"LF", "LB"}
    ]
    assert len(lining_pairs) >= 4

    # 2. Boundary-cut V-dart on DF: panel_a == panel_b == "DF", seam_type="outline_outline", FoldSpec(angle=0)
    df_dart_seams = [
        (s, iv) for s, iv in zip(asm.seams, ctx.seam_intervals)
        if s.panel_a == "DF" and s.panel_b == "DF" and s.seam_type == "outline_outline"
    ]
    assert len(df_dart_seams) == 1
    assert df_dart_seams[0][1].fold == FoldSpec(angle=0, strength=5, is_turned=False)

    # 3. Internal V-dart on DB: panel_a == panel_b == "DB", seam_type="inner_inner", ShapeID="BACK_DART_0"
    db_dart_seams = [
        (s, iv) for s, iv in zip(asm.seams, ctx.seam_intervals)
        if s.panel_a == "DB" and s.panel_b == "DB" and s.seam_type == "inner_inner"
    ]
    assert len(db_dart_seams) == 1
    s_dart, iv_dart = db_dart_seams[0]
    assert s_dart.inner_shape_a == 0 and s_dart.inner_shape_b == 0
    assert iv_dart.first.shape_id == "BACK_DART_0"
    assert iv_dart.second.shape_id == "BACK_DART_0"
    assert iv_dart.first.is_internal and iv_dart.second.is_internal
    assert iv_dart.fold == FoldSpec(angle=0, strength=5, is_turned=False)


def test_direction_matching_mixed_winding_and_wraparound_origin_split():
    # Front is CCW (+1), Back is CW (-1) -> matched seam intervals must have direction_a=True, direction_b=True
    pf, sp_f, _ = _build_panel_from_edges("F_CCW", "Bodice_Front", _make_rect_edges(300.0, 400.0), cw=False)
    pb, sp_b, _ = _build_panel_from_edges("B_CW", "Bodice_Back", _make_rect_edges(300.0, 400.0), cw=True)
    pf.semantic_role = "bodice_front"
    pb.semantic_role = "bodice_back"
    asm, ctx = _assemble([(pf, sp_f, []), (pb, sp_b, [])], category="top")

    SeamMatcher().match_assembly(asm, ctx)
    assert len(ctx.seam_intervals) >= 2
    for sp in ctx.seam_intervals:
        assert sp.first.direction is True
        assert sp.first.start_param <= sp.first.end_param
        # Opposite winding -> direction_b is True!
        assert sp.second.direction is True
        assert sp.second.start_param <= sp.second.end_param

    # Wrap-around test: start Front contour in the middle of the right side seam (x=300, y=200)
    wrap_edges = [
        ("straight", [(300.0, 200.0), (300.0, 400.0)]),
        ("straight", [(300.0, 400.0), (0.0, 400.0)]),
        ("straight", [(0.0, 400.0), (0.0, 0.0)]),
        ("straight", [(0.0, 0.0), (300.0, 0.0)]),
        ("straight", [(300.0, 0.0), (300.0, 200.0)]),
    ]
    pw, sp_w, _ = _build_panel_from_edges("F_WRAP", "Bodice_Front", wrap_edges, cw=False)
    pb2, sp_b2, _ = _build_panel_from_edges("B_CCW", "Bodice_Back", _make_rect_edges(300.0, 400.0), cw=False)
    pw.semantic_role = "bodice_front"
    pb2.semantic_role = "bodice_back"
    asm_w, ctx_w = _assemble([(pw, sp_w, []), (pb2, sp_b2, [])], category="top")
    SeamMatcher().match_assembly(asm_w, ctx_w)

    wrap_groups = [sp for sp in ctx_w.seam_intervals if sp.group_key is not None]
    assert len(wrap_groups) >= 2
    # All intervals must strictly satisfy 0.0 <= param <= 1.0 and non-wrapping invariants
    for sp in ctx_w.seam_intervals:
        sp.validate()


def test_seam_matching_yoke_collar_stand_cuff_two_piece_dress_and_freesew_fixture():
    # 1. Two-piece dress with bodice + skirt + collar + collar_stand + cuffs + sleeves + facing
    bf = _build_panel_from_edges("BF", "Bodice_Front", _make_bodice_edges(is_front=True, total_height=420.0))
    bb = _build_panel_from_edges("BB", "Bodice_Back", _make_bodice_edges(is_front=False, total_height=420.0))
    sf = _build_panel_from_edges("SF", "Skirt_Front", _make_skirt_edges(is_front=True))
    sb = _build_panel_from_edges("SB", "Skirt_Back", _make_skirt_edges(is_front=False))
    # Set bodice bottom width = 350 to match skirt waist width = 350
    col = _build_panel_from_edges("COL", "Collar", _make_rect_edges(345.0, 55.0))
    cs = _build_panel_from_edges("CS", "Collar_Stand", _make_rect_edges(345.0, 32.0))
    sl = _build_panel_from_edges("SL", "Sleeve_Left", _make_sleeve_edges(-8.0))
    cl = _build_panel_from_edges("CL", "Cuff_Left", _make_rect_edges(210.0, 50.0))

    asm, ctx = _assemble([bf, bb, sf, sb, col, cs, sl, cl], category="other")
    apply_semantics_and_matching(asm, ctx)

    assert asm.metadata.garment_category == "dress"
    pair_sets = {frozenset((s.panel_a, s.panel_b)) for s in asm.seams}
    assert frozenset(("COL", "CS")) in pair_sets
    assert frozenset(("CS", "BF")) in pair_sets
    assert frozenset(("CS", "BB")) in pair_sets
    assert frozenset(("CL", "SL")) in pair_sets
    assert frozenset(("CL", "CL")) in pair_sets  # cuff tube self-seam

    # 2. Yoke + hood + pocket + placket classification
    yf = _build_panel_from_edges("YF", "Yoke_Front", _make_rect_edges(320.0, 110.0))
    yb = _build_panel_from_edges("YB", "Yoke_Back", _make_rect_edges(320.0, 120.0))
    hd = _build_panel_from_edges("HD", "Hood_Panel", _make_rect_edges(280.0, 340.0))
    pk = _build_panel_from_edges("PK", "Front_Pocket_L", _make_rect_edges(130.0, 150.0))
    pl = _build_panel_from_edges("PL", "Center_Placket", _make_rect_edges(45.0, 360.0))
    asm_extra, ctx_extra = _assemble([bf, bb, yf, yb, hd, pk, pl], category="top")
    cls_extra = GeometryRuleClassifier().classify_panels(asm_extra, ctx_extra)
    assert cls_extra["YF"].semantic_role == "yoke_front"
    assert cls_extra["YB"].semantic_role == "yoke_back"
    assert cls_extra["HD"].semantic_role == "hood"
    assert cls_extra["PK"].semantic_role == "pocket"
    assert cls_extra["PL"].semantic_role == "placket"

    # 3. Re-match real phase0_output/test_freesew_roundtrip.json
    from core_engine.ingest import CLOPatternJSONIngestor

    freesew_path = REPO_ROOT / "phase0_output" / "test_freesew_roundtrip.json"
    ing = CLOPatternJSONIngestor().ingest(freesew_path)
    apply_semantics_and_matching(ing.assembly, ing.context)
    assert len(ing.assembly.seams) >= 3
    assert len(ing.context.seam_intervals) >= 3
    for p in ing.assembly.panels:
        assert p.arrangement is not None
        assert p.arrangement.target_point_name in load_avatar_arrangement_points()


def test_seam_matching_closed_diamond_internal_dart_odd_apex_emits_leg_pairs_group():
    # Closed 4-vertex diamond dart with odd apex_idx=1 (vertex 0 is side waist)
    diamond = InternalShape2D(
        shape_index=0,
        shape_id="DIAMOND_DART_ODD",
        kind="dart",
        points=[
            (-20.0, 200.0),
            (0.0, 320.0),
            (20.0, 200.0),
            (0.0, 80.0),
        ],
        is_closed=True,
        arc_length_mm=4.0 * math.hypot(20.0, 120.0),
    )
    pf = _build_panel_from_edges(
        "DF_DIAMOND",
        "Bodice_Front",
        _make_bodice_edges(is_front=True),
        internal_shapes=[diamond],
    )
    pb = _build_panel_from_edges(
        "DB_DIAMOND",
        "Bodice_Back",
        _make_bodice_edges(is_front=False),
    )
    asm, ctx = _assemble([pf, pb], category="top")
    apply_semantics_and_matching(asm, ctx)

    dart_seams = [
        (s, iv)
        for s, iv in zip(asm.seams, ctx.seam_intervals)
        if s.panel_a == "DF_DIAMOND" and s.panel_b == "DF_DIAMOND" and s.seam_type == "inner_inner"
    ]
    assert len(dart_seams) == 2
    group_keys = {iv.group_key for _, iv in dart_seams}
    assert len(group_keys) == 1
    assert next(iter(group_keys)) is not None

    covered = 0.0
    for s, iv in dart_seams:
        assert s.inner_shape_a == 0 and s.inner_shape_b == 0
        assert iv.first.shape_id == "DIAMOND_DART_ODD"
        assert iv.second.shape_id == "DIAMOND_DART_ODD"
        assert iv.fold == FoldSpec(angle=0, strength=5, is_turned=False)
        iv.validate()
        covered += abs(iv.first.end_param - iv.first.start_param)
        covered += abs(iv.second.end_param - iv.second.start_param)
    assert covered == pytest.approx(1.0, abs=1e-6)


