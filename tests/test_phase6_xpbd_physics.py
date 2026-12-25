"""
Phase 6 Vectorized 3D XPBD Pre-Drape Cloth Simulation Verifier tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from core_engine.ingest import ingest_pattern
from core_engine.ir import (
    ArrangementSpec,
    AssemblyContext,
    AssemblyMetadata,
    EdgeSegment,
    GarmentAssembly,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
    Vertex2D,
)
from core_engine.physics import (
    AvatarProxy,
    DrapeSimConfig,
    DrapeSimResult,
    audit_assembly_physics,
    auto_repair_assembly,
    build_avatar_collision_primitives,
    simulate_garment_drape,
    triangulate_panel_2d,
)
from core_engine.semantics import apply_semantics_and_matching
from tests.fixtures.garment_builders import (
    build_dress_dxf,
    build_pants_dxf,
    build_skirt_dxf,
    build_top_dxf,
)
from tests.test_phase3_physics_repair import (
    _build_clean_two_panel_bodice,
    _make_rect_panel,
)


def test_triangulate_panel_2d_deterministic_and_degenerate_fallbacks() -> None:
    assembly, context = _build_clean_two_panel_bodice()
    panel = assembly.panels[0]

    v1, t1, bi1, bp1 = triangulate_panel_2d(panel, context, target_edge_mm=40.0, max_verts=140)
    v2, t2, bi2, bp2 = triangulate_panel_2d(panel, context, target_edge_mm=40.0, max_verts=140)

    assert np.array_equal(v1, v2)
    assert np.array_equal(t1, t2)
    assert np.array_equal(bi1, bi2)
    assert np.array_equal(bp1, bp2)

    assert len(v1) <= 140
    assert len(t1) >= 4
    assert int(t1.min()) >= 0
    assert int(t1.max()) < len(v1)
    assert len(bi1) == len(bp1)
    assert np.all((bp1 >= 0.0) & (bp1 < 1.0))

    # Thin / degenerate collar strap fallback
    thin_panel = _make_rect_panel(
        "thin_strap",
        240.0,
        6.0,
        role="collar",
        side="center",
        anchor="Neck_Back",
    )
    vt, tt, bit, bpt = triangulate_panel_2d(thin_panel, AssemblyContext(), target_edge_mm=40.0, max_verts=80)
    assert len(vt) >= 3
    assert len(tt) >= 1
    assert int(tt.max()) < len(vt)
    assert len(bit) == len(bpt)

    # Empty / <3 vertex and zero-length fallbacks
    collinear_panel = PanelIR(
        panel_id="collinear",
        name="collinear",
        semantic_role="unknown",
        side="center",
        vertices=[Vertex2D(0.0, 0.0), Vertex2D(10.0, 0.0)],
        segments=[EdgeSegment(0, 0, 1, 10.0)],
    )
    ve, te, bie, bpe = triangulate_panel_2d(collinear_panel, None)
    assert len(ve) >= 3
    assert len(te) >= 1
    assert len(bie) == len(bpe)

    zero_panel = PanelIR(
        panel_id="empty",
        name="empty",
        semantic_role="unknown",
        side="center",
        vertices=[],
        segments=[],
    )
    vz, tz, biz, bpz = triangulate_panel_2d(zero_panel, None)
    assert len(vz) == 3
    assert len(tz) == 1
    assert len(biz) == len(bpz) == 3


def test_build_avatar_collision_primitives_matches_proxy_radii() -> None:
    proxy = AvatarProxy()
    prims1 = build_avatar_collision_primitives(proxy)
    prims2 = build_avatar_collision_primitives(proxy)
    assert prims1 == prims2

    by_id = {p["id"]: p for p in prims1}
    regions = {p["region"] for p in prims1}
    assert {"torso", "neck", "head", "arm_l", "arm_r", "leg_l", "leg_r"}.issubset(regions)

    assert by_id["torso_upper"]["radius_mm"] == pytest.approx(
        proxy.get_anchor_pose("Body_Front_Center_3").radius_mm - 2.0
    )
    assert by_id["torso_upper"]["z_scale"] == pytest.approx(0.75)
    assert by_id["torso_waist"]["radius_mm"] == pytest.approx(
        proxy.get_anchor_pose("Body_Front_Waist").radius_mm - 2.0
    )
    assert by_id["neck"]["radius_mm"] == pytest.approx(
        proxy.get_anchor_pose("Neck_Back").radius_mm - 2.0
    )
    assert by_id["head"]["radius_mm"] == pytest.approx(
        proxy.get_anchor_pose("Head_Front").radius_mm - 2.0
    )
    assert by_id["arm_l_upper"]["radius_mm"] == pytest.approx(
        proxy.get_anchor_pose("Arm_Outside_2_L").radius_mm - 2.0
    )
    assert by_id["leg_r_thigh"]["radius_mm"] == pytest.approx(
        proxy.get_anchor_pose("Leg_Front_R").radius_mm - 2.0
    )


@pytest.mark.parametrize("garment_kind", ["bodice", "top", "dress", "pants", "skirt"])
def test_clean_garments_simulate_without_defects_and_preview_schema(
    tmp_path: Path, garment_kind: str
) -> None:
    proxy = AvatarProxy()
    if garment_kind == "bodice":
        assembly, context = _build_clean_two_panel_bodice()
    else:
        builders = {
            "top": (build_top_dxf, "top"),
            "dress": (build_dress_dxf, "dress"),
            "pants": (build_pants_dxf, "bottom"),
            "skirt": (build_skirt_dxf, "bottom"),
        }
        builder, cat = builders[garment_kind]
        dxf_path = builder(tmp_path / f"{garment_kind}.dxf")
        ing = ingest_pattern(dxf_path, garment_category=cat)
        apply_semantics_and_matching(ing.assembly, ing.context)
        auto_repair_assembly(ing.assembly, ing.context, proxy=proxy)
        assembly, context = ing.assembly, ing.context

    res = simulate_garment_drape(assembly, context, proxy=proxy)
    assert isinstance(res, DrapeSimResult)
    assert res.issues == []
    assert res.metrics["exploded"] is False
    assert res.metrics["body_clip_ratio"] == 0.0
    assert res.metrics["max_penetration_mm"] == 0.0
    assert res.metrics["dropped_panels"] == []
    assert res.metrics["sim_ms"] < 2000.0

    # Determinism check
    res2 = simulate_garment_drape(assembly, context, proxy=proxy)
    assert np.allclose(res.vertices_3d, res2.vertices_3d, atol=1e-9)

    # Exact Web UI v2 to_preview_dict() schema check
    preview = res.to_preview_dict()
    encoded = json.dumps(preview, allow_nan=False)
    decoded = json.loads(encoded)
    assert set(decoded.keys()) == {
        "sim_metrics",
        "avatar_primitives",
        "panels",
        "seams_3d",
        "issues",
    }
    assert len(decoded["panels"]) == len(assembly.panels)
    for pan in decoded["panels"]:
        assert set(pan.keys()) == {
            "panel_id",
            "semantic_role",
            "vertices",
            "triangles",
            "outline_3d",
        }
        nv = len(pan["vertices"])
        assert nv >= 3
        for tri in pan["triangles"]:
            assert len(tri) == 3
            assert all(0 <= idx < nv for idx in tri)
        assert len(pan["outline_3d"]) >= 3

    for sm in decoded["seams_3d"]:
        assert set(sm.keys()) == {
            "seam_id",
            "points_a",
            "points_b",
            "mean_gap_mm",
            "strain_ratio",
        }
        assert len(sm["points_a"]) == len(sm["points_b"]) >= 2

    # Zero-step config smoke check
    zero_res = simulate_garment_drape(
        assembly, context, proxy=proxy, config=DrapeSimConfig(num_steps=0, gravity_mm_s2=0.0)
    )
    assert zero_res.metrics["vertex_count"] == res.metrics["vertex_count"]
    assert zero_res.metrics["exploded"] is False
    assert len(zero_res.to_preview_dict()["panels"]) == len(assembly.panels)


def test_body_clipping_detected_and_auto_repaired() -> None:
    assembly, context = _build_clean_two_panel_bodice()
    assert assembly.panels[0].arrangement is not None
    assembly.panels[0].arrangement.offset = -30
    assembly.panels[0].arrangement.shape_style = "Flat"

    before, after = auto_repair_assembly(assembly, context)
    assert before.passed is False
    clip_issues = [i for i in before.issues if i.code == "BODY_CLIPPING"]
    assert len(clip_issues) == 1
    assert clip_issues[0].severity == "error"
    assert clip_issues[0].panel_ids == ["front"]
    assert before.metrics["sim_max_penetration_mm"] > 12.0

    assert after.passed is True
    assert after.score == pytest.approx(1.0)
    assert after.metrics["sim_max_penetration_mm"] == 0.0
    assert assembly.panels[0].arrangement.offset > -30
    assert any("clipping panel 'front'" in r.lower() for r in after.repairs_applied)


def test_body_clipping_auto_repair_handles_missing_panel_arrangement() -> None:
    # PanelIR with arrangement=None and negative offset in raw_clo_pattern_json
    w, h = 420.0, 440.0
    perim = 2.0 * (w + h)
    front_no_arr = PanelIR(
        panel_id="front",
        name="front",
        semantic_role="bodice_front",
        side="center",
        vertices=[
            Vertex2D(-w / 2, 0.0),
            Vertex2D(w / 2, 0.0),
            Vertex2D(w / 2, h),
            Vertex2D(-w / 2, h),
        ],
        segments=[
            EdgeSegment(0, 0, 1, w),
            EdgeSegment(1, 1, 2, h),
            EdgeSegment(2, 2, 3, w),
            EdgeSegment(3, 3, 0, h),
        ],
        arrangement=None,
    )
    back = _make_rect_panel(
        "back",
        w,
        h,
        role="bodice_back",
        side="center",
        anchor="Body_Back_Center_3",
    )
    s1_a, s1_b = w / perim, (w + h) / perim
    s3_a, s3_b = (2.0 * w + h) / perim, 1.0
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="clo_scene", garment_category="top"),
        panels=[front_no_arr, back],
        seams=[
            SeamPair("s1", "front", 1, "back", 3, True, False),
            SeamPair("s2", "front", 3, "back", 1, True, False),
        ],
    )

    # Custom proxy with negative fabric_clearance_mm to force BODY_CLIPPING when arrangement is None
    tight_proxy = AvatarProxy(fabric_clearance_mm=-18.0)
    context = AssemblyContext(
        seam_intervals=[
            SeamIntervalPair(
                "s1",
                NormalizedInterval("front", s1_a, s1_b, True),
                NormalizedInterval("back", s3_b, s3_a, False),
            ),
            SeamIntervalPair(
                "s2",
                NormalizedInterval("front", s3_a, s3_b, True),
                NormalizedInterval("back", s1_b, s1_a, False),
            ),
        ]
    )

    before, after = auto_repair_assembly(assembly, context, proxy=tight_proxy)
    assert before.passed is False
    assert any(i.code == "BODY_CLIPPING" for i in before.issues)
    assert front_no_arr.arrangement is not None
    assert after.passed is True
    assert after.score > before.score
    assert any("Materialized missing ArrangementSpec" in r for r in after.repairs_applied)


def test_seam_strain_spike_detected_and_auto_repaired(tmp_path: Path) -> None:
    # 1. Direct simulator detection on cross-body seam mismatch (closed torso + closed right sleeve)
    front = _make_rect_panel(
        "front", 420.0, 440.0, role="bodice_front", side="center", anchor="Body_Front_Center_3"
    )
    back = _make_rect_panel(
        "back", 420.0, 440.0, role="bodice_back", side="center", anchor="Body_Back_Center_3"
    )
    sleeve_r = _make_rect_panel(
        "slv_r", 220.0, 360.0, role="sleeve_right", side="right", anchor="Arm_Outside_2_R"
    )
    perim_f = 2.0 * (420.0 + 440.0)
    perim_s = 2.0 * (220.0 + 360.0)
    bad_asm = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front, back, sleeve_r],
        seams=[
            SeamPair("s_r", "front", 3, "back", 1, True, False),
            SeamPair("s_l", "front", 1, "back", 3, True, False),
            SeamPair("s_slv", "slv_r", 1, "slv_r", 3, True, False),
            SeamPair("bad_cross_seam", "front", 1, "slv_r", 3, True, False),
        ],
    )
    bad_ctx = AssemblyContext(
        seam_intervals=[
            SeamIntervalPair(
                "s_r",
                NormalizedInterval("front", (2.0 * 420.0 + 440.0) / perim_f, 1.0, True),
                NormalizedInterval("back", (420.0 + 440.0) / perim_f, 420.0 / perim_f, False),
            ),
            SeamIntervalPair(
                "s_l",
                NormalizedInterval("front", 420.0 / perim_f, (420.0 + 440.0) / perim_f, True),
                NormalizedInterval("back", 1.0, (2.0 * 420.0 + 440.0) / perim_f, False),
            ),
            SeamIntervalPair(
                "s_slv",
                NormalizedInterval("slv_r", 220.0 / perim_s, (220.0 + 360.0) / perim_s, True),
                NormalizedInterval("slv_r", 1.0, (2.0 * 220.0 + 360.0) / perim_s, False),
            ),
            SeamIntervalPair(
                "bad_cross_seam",
                NormalizedInterval("front", 420.0 / perim_f, (420.0 + 440.0) / perim_f, True),
                NormalizedInterval("slv_r", 1.0, (2.0 * 220.0 + 360.0) / perim_s, False),
            ),
        ]
    )
    sim_res = simulate_garment_drape(bad_asm, bad_ctx)
    strain_issues = [i for i in sim_res.issues if i.code == "SEAM_STRAIN_SPIKE"]
    assert len(strain_issues) == 1
    assert strain_issues[0].severity == "error"
    assert strain_issues[0].seam_id == "bad_cross_seam"
    assert sim_res.metrics["max_seam_gap_mm"] > 95.0

    # 2. Swapped L/R sleeves repaired via auto_repair_assembly with simulation enabled
    top_dxf = build_top_dxf(tmp_path / "top_strain.dxf")
    ing = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing.assembly, ing.context)
    auto_repair_assembly(ing.assembly, ing.context)

    by_id = {p.panel_id: p for p in ing.assembly.panels}
    by_id["Sleeve_Left"].arrangement, by_id["Sleeve_Right"].arrangement = (
        by_id["Sleeve_Right"].arrangement,
        by_id["Sleeve_Left"].arrangement,
    )
    sim_swapped = simulate_garment_drape(ing.assembly, ing.context)
    assert any(i.code in ("SEAM_STRAIN_SPIKE", "DRAPE_EXPLOSION") for i in sim_swapped.issues)

    before, after = auto_repair_assembly(ing.assembly, ing.context)
    assert before.passed is False
    assert after.passed is True
    assert after.score > before.score


def test_gravity_drop_orphan_warning_and_sewn_component_error() -> None:
    # 1. 0-seam orphan panel drops under gravity -> warning in simulate_garment_drape
    orphan = _make_rect_panel(
        "pocket_orphan",
        120.0,
        140.0,
        role="pocket",
        side="left",
        anchor="Body_Front_4_L",
        shape_style="Flat",
    )
    asm_orphan = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[orphan],
        seams=[],
    )
    ctx_orphan = AssemblyContext(seam_intervals=[])
    sim_orphan = simulate_garment_drape(asm_orphan, ctx_orphan)
    drop_issues = [i for i in sim_orphan.issues if i.code == "GRAVITY_DROP"]
    assert len(drop_issues) == 1
    assert drop_issues[0].severity == "warning"
    assert drop_issues[0].panel_ids == ["pocket_orphan"]
    assert sim_orphan.metrics["max_gravity_drop_mm"] > 120.0

    # audit_assembly_physics suppresses duplicate GRAVITY_DROP warning when ORPHAN_PANEL already flagged
    audit_orphan = audit_assembly_physics(asm_orphan, ctx_orphan)
    assert audit_orphan.passed is True
    assert [i.code for i in audit_orphan.issues] == ["ORPHAN_PANEL"]

    # 2. Disconnected / floating sewn component -> error + auto-repair recovery
    p1 = _make_rect_panel(
        "p1",
        120.0,
        140.0,
        role="pocket",
        side="left",
        anchor="Body_Front_4_L",
        shape_style="Flat",
        offset=80,
    )
    p2 = _make_rect_panel(
        "p2",
        120.0,
        140.0,
        role="pocket",
        side="right",
        anchor="Body_Front_4_R",
        shape_style="Flat",
        offset=80,
    )
    per = 2.0 * (120.0 + 140.0)
    asm_float = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[p1, p2],
        seams=[SeamPair("s_float", "p1", 1, "p2", 3, True, False)],
    )
    ctx_float = AssemblyContext(
        seam_intervals=[
            SeamIntervalPair(
                "s_float",
                NormalizedInterval("p1", 120.0 / per, (120.0 + 140.0) / per, True),
                NormalizedInterval("p2", 1.0, (240.0 + 140.0) / per, False),
            )
        ]
    )

    sim_float = simulate_garment_drape(asm_float, ctx_float)
    float_drops = [i for i in sim_float.issues if i.code == "GRAVITY_DROP"]
    assert len(float_drops) == 1
    assert float_drops[0].severity == "error"
    assert set(float_drops[0].panel_ids) == {"p1", "p2"}

    before, after = auto_repair_assembly(asm_float, ctx_float)
    assert before.passed is False
    assert any(i.code == "GRAVITY_DROP" and i.severity == "error" for i in before.issues)
    assert p1.arrangement is not None and p2.arrangement is not None
    assert p1.arrangement.offset == 0
    assert p2.arrangement.offset == 0
    assert any("Reset floating panel" in r for r in after.repairs_applied)


def test_drape_explosion_detection_and_repair() -> None:
    assembly, context = _build_clean_two_panel_bodice()

    # 1. Numerical explosion via extreme instability config
    unstable_cfg = DrapeSimConfig(
        num_steps=16,
        substeps=1,
        dt=0.45,
        cloth_compliance=1e-9,
        seam_compliance=1e-9,
        gravity_mm_s2=40000.0,
        damping=1.0,
    )
    sim_exp = simulate_garment_drape(assembly, context, config=unstable_cfg)
    assert sim_exp.metrics["exploded"] is True
    exp_issues = [i for i in sim_exp.issues if i.code == "DRAPE_EXPLOSION"]
    assert len(exp_issues) == 1
    assert exp_issues[0].severity == "error"

    # Preview export must remain finite & JSON-safe even after explosion
    preview_json = json.dumps(sim_exp.to_preview_dict(), allow_nan=False)
    assert "DRAPE_EXPLOSION" in preview_json

    # 2. Auto-repair recovers from extreme offset/Flat instability + normal audit toggle
    asm2, ctx2 = _build_clean_two_panel_bodice()
    assert asm2.panels[0].arrangement is not None
    asm2.panels[0].arrangement.offset = -140
    asm2.panels[0].arrangement.shape_style = "Flat"
    before, after = auto_repair_assembly(asm2, ctx2)
    assert before.passed is False
    assert after.passed is True
    assert after.score == pytest.approx(1.0)

    # Verify run_simulation=False skips simulation cleanly
    static_only = audit_assembly_physics(asm2, ctx2, run_simulation=False)
    assert static_only.passed is True
    assert "sim_ms" not in static_only.metrics
