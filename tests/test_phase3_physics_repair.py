"""
Phase 3 Pre-Drape 3D Physics Sanity Checker & Seam Auto-Repair Engine tests.
"""

import json
import math
from pathlib import Path
from typing import Tuple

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
    AnchorPose3D,
    AvatarProxy,
    Panel3DPlacement,
    PhysicsAuditReport,
    PhysicsIssue,
    audit_assembly_physics,
    auto_repair_assembly,
    place_panel_in_3d,
)
from core_engine.semantics import apply_semantics_and_matching
from tests.fixtures.garment_builders import build_dress_dxf, build_top_dxf


def _make_rect_panel(
    panel_id: str,
    width: float,
    height: float,
    *,
    role: str,
    side: str,
    anchor: str,
    shape_style: str = "Curved",
    orientation_deg: int = 0,
    position_x: int = 50,
    position_y: int = 50,
    offset: int = 0,
) -> PanelIR:
    hw = width / 2.0
    verts = [
        Vertex2D(-hw, 0.0),
        Vertex2D(hw, 0.0),
        Vertex2D(hw, height),
        Vertex2D(-hw, height),
    ]
    segs = [
        EdgeSegment(0, 0, 1, width),
        EdgeSegment(1, 1, 2, height),
        EdgeSegment(2, 2, 3, width),
        EdgeSegment(3, 3, 0, height),
    ]
    return PanelIR(
        panel_id=panel_id,
        name=panel_id,
        semantic_role=role,
        side=side,
        vertices=verts,
        segments=segs,
        arrangement=ArrangementSpec(
            target_point_name=anchor,
            shape_style=shape_style,
            position_x=position_x,
            position_y=position_y,
            offset=offset,
            orientation_deg=orientation_deg,
            confidence=0.95,
        ),
    )


def _build_clean_two_panel_bodice() -> Tuple[GarmentAssembly, AssemblyContext]:
    """Build a minimal matched front + back bodice with 2 clean side seams."""
    w, h = 420.0, 440.0
    perim = 2.0 * (w + h)
    front = _make_rect_panel(
        "front",
        w,
        h,
        role="bodice_front",
        side="center",
        anchor="Body_Front_Center_3",
    )
    back = _make_rect_panel(
        "back",
        w,
        h,
        role="bodice_back",
        side="center",
        anchor="Body_Back_Center_3",
    )

    # Segment 1 is right side (+x, bottom -> top): [w/perim, (w+h)/perim]
    # Segment 3 is left side (-x, top -> bottom): [(2w+h)/perim, 1.0]
    s1_a, s1_b = w / perim, (w + h) / perim
    s3_a, s3_b = (2.0 * w + h) / perim, 1.0

    seams = [
        SeamPair(
            seam_id="seam_left_side",
            panel_a="front",
            segment_a=1,
            panel_b="back",
            segment_b=3,
            direction_a=True,
            direction_b=False,
        ),
        SeamPair(
            seam_id="seam_right_side",
            panel_a="front",
            segment_a=3,
            panel_b="back",
            segment_b=1,
            direction_a=True,
            direction_b=False,
        ),
    ]
    intervals = [
        SeamIntervalPair(
            seam_id="seam_left_side",
            first=NormalizedInterval("front", s1_a, s1_b, direction=True),
            second=NormalizedInterval("back", s3_b, s3_a, direction=False),
            name="left_side_seam",
        ),
        SeamIntervalPair(
            seam_id="seam_right_side",
            first=NormalizedInterval("front", s3_a, s3_b, direction=True),
            second=NormalizedInterval("back", s1_b, s1_a, direction=False),
            name="right_side_seam",
        ),
    ]
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front, back],
        seams=seams,
    )
    context = AssemblyContext(seam_intervals=intervals)
    assembly.validate()
    context.validate()
    return assembly, context


# ---------------------------------------------------------------------------
# 1. AvatarProxy & 3D Placement Tests
# ---------------------------------------------------------------------------


def test_avatar_proxy_loads_all_110_points_with_orthonormal_frames() -> None:
    proxy = AvatarProxy()
    assert len(proxy.poses) == 110

    for name, pose in proxy.poses.items():
        assert isinstance(pose, AnchorPose3D)
        assert pose.radius_mm > 0.0
        u = np.asarray(pose.tangent_u_3d, dtype=np.float64)
        v = np.asarray(pose.tangent_v_3d, dtype=np.float64)
        n = np.asarray(pose.normal_3d, dtype=np.float64)
        assert np.all(np.isfinite(pose.center_3d))
        assert math.isclose(float(np.linalg.norm(u)), 1.0, abs_tol=1e-5), name
        assert math.isclose(float(np.linalg.norm(v)), 1.0, abs_tol=1e-5), name
        assert math.isclose(float(np.linalg.norm(n)), 1.0, abs_tol=1e-5), name
        assert abs(float(np.dot(u, v))) < 1e-5, name
        # Right-handed frame: u x v == n
        assert float(np.linalg.norm(np.cross(u, v) - n)) < 1e-4, name

    # Spot-check left/right X symmetry (+X = Avatar Left, -X = Avatar Right)
    assert proxy.get_anchor_pose("Arm_Outside_2_L").center_3d[0] > 150.0
    assert proxy.get_anchor_pose("Arm_Outside_2_R").center_3d[0] < -150.0
    assert proxy.get_anchor_pose("Body_Front_Center_3").center_3d[2] > 0.0
    assert proxy.get_anchor_pose("Body_Back_Center_3").center_3d[2] < 0.0
    assert proxy.mirror_anchor_name("Arm_Outside_2_L") == "Arm_Outside_2_R"
    assert proxy.mirror_anchor_name("Wrist_Front_R") == "Wrist_Front_L"
    assert proxy.mirror_anchor_name("Body_Front_Center_3") is None


def test_place_panel_in_3d_curved_vs_flat_and_offsets() -> None:
    proxy = AvatarProxy()
    ctx = AssemblyContext()

    curved_panel = _make_rect_panel(
        "p_curved",
        300.0,
        400.0,
        role="bodice_front",
        side="center",
        anchor="Body_Front_Center_3",
        shape_style="Curved",
    )
    flat_panel = _make_rect_panel(
        "p_flat",
        300.0,
        400.0,
        role="bodice_front",
        side="center",
        anchor="Body_Front_Center_3",
        shape_style="Flat",
    )
    shifted_panel = _make_rect_panel(
        "p_shifted",
        300.0,
        400.0,
        role="bodice_front",
        side="center",
        anchor="Body_Front_Center_3",
        shape_style="Flat",
        position_x=80,
        position_y=75,
        offset=10,
    )

    pl_curved = place_panel_in_3d(curved_panel, ctx, proxy)
    pl_flat = place_panel_in_3d(flat_panel, ctx, proxy)
    pl_shifted = place_panel_in_3d(shifted_panel, ctx, proxy)

    assert isinstance(pl_curved, Panel3DPlacement)
    assert pl_curved.radial_axis_dot > 0.99
    assert pl_flat.radial_axis_dot > 0.99

    # Any p in [0, 1] maps to finite 3D coordinates in mm
    for p_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        pt = pl_curved.param_to_3d(p_val)
        assert len(pt) == 3
        assert all(math.isfinite(c) for c in pt)

    # Flat keeps constant Z across panel width; Curved wraps backward in Z at panel edges
    flat_center_z = pl_flat.project_2d_to_3d(0.0, 200.0)[2]
    flat_edge_z = pl_flat.project_2d_to_3d(150.0, 200.0)[2]
    curved_center_z = pl_curved.project_2d_to_3d(0.0, 200.0)[2]
    curved_edge_z = pl_curved.project_2d_to_3d(150.0, 200.0)[2]

    assert math.isclose(flat_center_z, flat_edge_z, abs_tol=1e-4)
    assert curved_edge_z < curved_center_z - 30.0

    # Offset shifts panel in X, Y, and Z
    assert pl_shifted.center_3d[0] > pl_flat.center_3d[0] + 10.0
    assert pl_shifted.center_3d[1] > pl_flat.center_3d[1] + 10.0
    assert pl_shifted.center_3d[2] > pl_flat.center_3d[2] + 5.0


# ---------------------------------------------------------------------------
# 2. Clean Matched T-shirt & Dress Pass with High Score
# ---------------------------------------------------------------------------


def test_clean_matched_tshirt_and_dress_pass_with_high_score(tmp_path: Path) -> None:
    # (a1) Clean synthetic bodice passes directly without needing repairs
    assembly, context = _build_clean_two_panel_bodice()
    report = audit_assembly_physics(assembly, context)
    assert report.passed is True
    assert report.score == pytest.approx(1.0)
    assert report.issues == []

    # (a2) End-to-end T-shirt DXF through Phase 1/2 + Phase 3 auto-repair passes at score 1.0
    top_dxf = build_top_dxf(tmp_path / "top.dxf")
    top_ing = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(top_ing.assembly, top_ing.context)
    _, top_after = auto_repair_assembly(top_ing.assembly, top_ing.context)
    assert top_after.passed is True
    assert top_after.score >= 0.9

    # (a3) End-to-end Dress DXF through Phase 1/2 + Phase 3 auto-repair passes with high score
    dress_dxf = build_dress_dxf(tmp_path / "dress.dxf")
    dress_ing = ingest_pattern(dress_dxf, garment_category="dress")
    apply_semantics_and_matching(dress_ing.assembly, dress_ing.context)
    _, dress_after = auto_repair_assembly(dress_ing.assembly, dress_ing.context)
    assert dress_after.passed is True
    assert dress_after.score >= 0.9


# ---------------------------------------------------------------------------
# 3. Deliberately Twisted Seam Detected & Auto-Repaired
# ---------------------------------------------------------------------------


def test_twisted_seam_detected_and_auto_repaired() -> None:
    assembly, context = _build_clean_two_panel_bodice()

    # Deliberately twist seam_left_side by reversing second interval direction + endpoints
    target_pair = context.seam_intervals[0]
    target_pair.second.direction = True
    target_pair.second.start_param, target_pair.second.end_param = (
        target_pair.second.end_param,
        target_pair.second.start_param,
    )
    assembly.seams[0].direction_b = True
    assembly.validate()
    context.validate()

    before, after = auto_repair_assembly(assembly, context)

    # Before: SEAM_TWIST error detected
    assert before.passed is False
    twist_issues = [i for i in before.issues if i.code == "SEAM_TWIST"]
    assert len(twist_issues) == 1
    assert twist_issues[0].severity == "error"
    assert twist_issues[0].seam_id == "seam_left_side"

    # After: repaired cleanly with strictly lower 3D bridge energy & valid NormalizedInterval
    assert after.passed is True
    assert after.score > before.score
    assert after.metrics["total_bridge_energy_mm"] < before.metrics["total_bridge_energy_mm"]
    assert len(after.repairs_applied) >= 1
    assert target_pair.second.direction is False
    assert target_pair.second.start_param >= target_pair.second.end_param
    assert assembly.seams[0].direction_b is False

    # Validate IR invariants explicitly
    assembly.validate()
    context.validate()


# ---------------------------------------------------------------------------
# 4. Swapped Left/Right Sleeves Detected & Auto-Repaired
# ---------------------------------------------------------------------------


def test_swapped_left_right_sleeves_detected_and_auto_repaired(tmp_path: Path) -> None:
    top_dxf = build_top_dxf(tmp_path / "top_swapped.dxf")
    ing = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing.assembly, ing.context)

    # Establish clean baseline first
    _, baseline = auto_repair_assembly(ing.assembly, ing.context)
    assert baseline.passed is True

    panels_by_id = {p.panel_id: p for p in ing.assembly.panels}
    slv_l = panels_by_id["Sleeve_Left"]
    slv_r = panels_by_id["Sleeve_Right"]
    assert slv_l.arrangement is not None and slv_r.arrangement is not None
    assert slv_l.arrangement.target_point_name == "Arm_Outside_2_L"
    assert slv_r.arrangement.target_point_name == "Arm_Outside_2_R"

    # Deliberately swap left & right sleeve anchors
    slv_l.arrangement, slv_r.arrangement = slv_r.arrangement, slv_l.arrangement

    before, after = auto_repair_assembly(ing.assembly, ing.context)

    # Detected as SEAM_STRETCH_SPIKE before repair
    assert before.passed is False
    stretch_issues = [i for i in before.issues if i.code == "SEAM_STRETCH_SPIKE"]
    assert len(stretch_issues) >= 2
    assert all(i.severity == "error" for i in stretch_issues)

    # Auto-repaired back to correct left/right anchors with massive energy reduction
    assert after.passed is True
    assert after.score == pytest.approx(1.0)
    assert slv_l.arrangement.target_point_name == "Arm_Outside_2_L"
    assert slv_r.arrangement.target_point_name == "Arm_Outside_2_R"
    assert after.metrics["total_bridge_energy_mm"] < 0.75 * before.metrics["total_bridge_energy_mm"]
    assert any("Swapped symmetric arrangements" in msg for msg in after.repairs_applied)

    ing.assembly.validate()
    ing.context.validate()


# ---------------------------------------------------------------------------
# 5. Panel Normal Inversion Detected & Auto-Repaired
# ---------------------------------------------------------------------------


def test_inverted_panel_normal_detected_and_auto_repaired() -> None:
    assembly, context = _build_clean_two_panel_bodice()
    assert assembly.panels[0].arrangement is not None
    assembly.panels[0].arrangement.orientation_deg = 180

    before, after = auto_repair_assembly(assembly, context)

    assert before.passed is False
    inv_issues = [i for i in before.issues if i.code == "PANEL_NORMAL_INVERTED"]
    assert len(inv_issues) == 1
    assert inv_issues[0].severity == "error"
    assert inv_issues[0].panel_ids == ["front"]
    assert inv_issues[0].metric_value < 0.0

    assert after.passed is True
    assert after.score == pytest.approx(1.0)
    assert assembly.panels[0].arrangement.orientation_deg == 0
    assert any("orientation_deg 180 -> 0" in r for r in after.repairs_applied)
    assembly.validate()
    context.validate()


# ---------------------------------------------------------------------------
# 6. Length Mismatch & Orphan Panel Warnings (+ Shirred/Ease Exemption)
# ---------------------------------------------------------------------------


def test_length_mismatch_and_orphan_panel_warnings() -> None:
    # Front side = 440 mm, Back side = 220 mm => ratio = 2.0 > 1.45
    front = _make_rect_panel(
        "front", 420.0, 440.0, role="bodice_front", side="center", anchor="Body_Front_Center_3"
    )
    back = _make_rect_panel(
        "back", 420.0, 220.0, role="bodice_back", side="center", anchor="Body_Back_Center_3"
    )
    orphan = _make_rect_panel(
        "pocket_orphan", 120.0, 140.0, role="pocket", side="left", anchor="Body_Front_4_L", shape_style="Flat"
    )

    perim_f = 2.0 * (420.0 + 440.0)
    perim_b = 2.0 * (420.0 + 220.0)
    f_s1 = (420.0 / perim_f, (420.0 + 440.0) / perim_f)
    b_s3 = ((2.0 * 420.0 + 220.0) / perim_b, 1.0)

    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top"),
        panels=[front, back, orphan],
        seams=[
            SeamPair("seam_mismatch", "front", 1, "back", 3, direction_a=True, direction_b=False),
        ],
    )
    context = AssemblyContext(
        seam_intervals=[
            SeamIntervalPair(
                seam_id="seam_mismatch",
                first=NormalizedInterval("front", f_s1[0], f_s1[1], direction=True),
                second=NormalizedInterval("back", b_s3[1], b_s3[0], direction=False),
                name="side_seam",
                evidence=["bodice_side"],
            )
        ]
    )

    report = audit_assembly_physics(assembly, context)
    assert report.passed is True  # warnings alone do not fail pass gate
    assert report.score < 1.0

    len_issues = [i for i in report.issues if i.code == "SEAM_LENGTH_MISMATCH"]
    orphan_issues = [i for i in report.issues if i.code == "ORPHAN_PANEL"]
    assert len(len_issues) == 1
    assert len_issues[0].severity == "warning"
    assert len_issues[0].metric_value == pytest.approx(2.0, abs=0.05)

    assert len(orphan_issues) == 1
    assert orphan_issues[0].severity == "warning"
    assert orphan_issues[0].panel_ids == ["pocket_orphan"]

    # Marking seam as shirred/gathered exempts it from SEAM_LENGTH_MISMATCH
    context.seam_intervals[0].evidence.append("shirred_ease")
    report_shirred = audit_assembly_physics(assembly, context)
    assert [i for i in report_shirred.issues if i.code == "SEAM_LENGTH_MISMATCH"] == []


# ---------------------------------------------------------------------------
# 7. JSON Serialization (`to_dict()`)
# ---------------------------------------------------------------------------


def test_audit_report_to_dict_json_serialization() -> None:
    assembly, context = _build_clean_two_panel_bodice()
    assert assembly.panels[0].arrangement is not None
    assembly.panels[0].arrangement.orientation_deg = 180

    before, after = auto_repair_assembly(assembly, context)

    for rep in (before, after):
        assert isinstance(rep, PhysicsAuditReport)
        payload = rep.to_dict()
        dumped = json.dumps(payload, ensure_ascii=False)
        loaded = json.loads(dumped)
        assert set(loaded.keys()) == {"passed", "score", "issues", "repairs_applied", "metrics"}
        assert isinstance(loaded["passed"], bool)
        assert 0.0 <= loaded["score"] <= 1.0
        assert isinstance(loaded["issues"], list)
        assert isinstance(loaded["repairs_applied"], list)
        assert isinstance(loaded["metrics"], dict)

    assert len(before.to_dict()["issues"]) >= 1
    issue_dict = before.to_dict()["issues"][0]
    assert set(issue_dict.keys()) == {
        "code",
        "severity",
        "seam_id",
        "panel_ids",
        "metric_value",
        "message",
        "suggested_fix",
    }
    assert len(after.to_dict()["repairs_applied"]) >= 1
