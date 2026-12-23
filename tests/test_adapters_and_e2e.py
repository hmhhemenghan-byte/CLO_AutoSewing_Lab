"""End-to-end tests for M4: Lossless/Synthesis Writer, CLO3DAdapter, Pipeline & CLI."""

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from core_engine.adapters import CLO3DAdapter, write_clo_pattern_json
from core_engine.ir import (
    ArrangementSpec,
    AssemblyContext,
    AssemblyMetadata,
    EdgeSegment,
    FoldSpec,
    GarmentAssembly,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
    Vertex2D,
)
from core_engine.pipeline import run_auto_sewing_pipeline
from tests.fixtures import (
    CURVED_UNSEEN_JSON_PATH,
    build_dress_dxf,
    build_pants_dxf,
    build_skirt_dxf,
    build_top_dxf,
    load_curved_unseen_pattern_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"


def _assert_valid_length_params(clo_json: dict) -> None:
    groups = clo_json.get("SeamLinePairGroupList")
    assert isinstance(groups, list) and len(groups) > 0
    for grp in groups:
        assert "Name" in grp
        assert isinstance(grp.get("bIsTurned"), bool)
        fold = grp.get("FoldData")
        assert isinstance(fold, dict)
        assert 0 <= int(fold["iAngle"]) <= 360
        assert 1 <= int(fold["iStrength"]) <= 10
        pairs = grp.get("PairList")
        assert isinstance(pairs, list) and len(pairs) > 0
        for pair in pairs:
            for side_key in ("First", "Second"):
                ep = pair[side_key]
                assert isinstance(ep["ShapeID"], str) and ep["ShapeID"]
                lp = ep["LengthParam"]
                f_start = float(lp["fStart"])
                f_end = float(lp["fEnd"])
                direction = bool(ep["Direction"])
                assert 0.0 <= f_start <= 1.0
                assert 0.0 <= f_end <= 1.0
                if direction:
                    assert f_start <= f_end + 1e-6
                else:
                    assert f_start >= f_end - 1e-6


def test_e2e_top_dxf_pipeline_and_artifacts(tmp_path: Path) -> None:
    dxf_path = build_top_dxf(tmp_path / "top_tshirt.dxf")
    out_dir = tmp_path / "out_top"

    res = run_auto_sewing_pipeline(
        dxf_path,
        output_dir=out_dir,
        garment_category="auto",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
    )

    # Validate output files exist and round-trip via GarmentAssembly.from_dict
    assert res.pattern_json_path is not None and res.pattern_json_path.is_file()
    assert res.assembly_json_path is not None and res.assembly_json_path.is_file()
    assert res.report_path is not None and res.report_path.is_file()

    reloaded_assembly = GarmentAssembly.from_dict(
        json.loads(res.assembly_json_path.read_text(encoding="utf-8"))
    )
    assert reloaded_assembly.metadata.garment_category == "top"
    assert len(reloaded_assembly.panels) == 5

    roles = {p.semantic_role for p in reloaded_assembly.panels}
    assert {"bodice_front", "bodice_back", "sleeve_left", "sleeve_right", "collar"}.issubset(roles)
    assert all(p.arrangement is not None for p in reloaded_assembly.panels)

    clo_json = json.loads(res.pattern_json_path.read_text(encoding="utf-8"))
    assert len(clo_json["PatternList"]) == 5
    assert len(clo_json["FabricList"]) >= 1
    assert len(clo_json["SymmetricDataList"]) == 5
    assert len(clo_json["InstanceDataList"]) == 5
    _assert_valid_length_params(clo_json)

    # Check curves and notches synthesized into PatternJSON
    front_pat = next(p for p in clo_json["PatternList"] if "Front" in p["Name"])
    assert len(front_pat["NotchList"]) == 2
    assert any(
        pt["PointType"] in ("Bezier", "Spline")
        for ln in front_pat["ShapeInfo"]["LineList"]
        for pt in ln["PointList"]
    )
    assert "ArrangementPointDataMap" in front_pat
    assert front_pat["ArrangementPointDataMap"]["PointName"] == "Body_Front_Center_3"


def test_e2e_bottom_pants_and_skirt_dxf_pipelines(tmp_path: Path) -> None:
    pants_dxf = build_pants_dxf(tmp_path / "pants.dxf")
    pants_res = run_auto_sewing_pipeline(
        pants_dxf,
        output_dir=tmp_path / "out_pants",
        garment_category="bottom",
    )
    assert pants_res.assembly.metadata.garment_category == "bottom"
    pants_roles = {p.semantic_role for p in pants_res.assembly.panels}
    assert {
        "pant_front_left",
        "pant_front_right",
        "pant_back_left",
        "pant_back_right",
        "waistband",
    }.issubset(pants_roles)
    _assert_valid_length_params(pants_res.clo_pattern_json)
    assert len(pants_res.clo_pattern_json["SeamLinePairGroupList"]) >= 6

    skirt_dxf = build_skirt_dxf(tmp_path / "skirt.dxf")
    skirt_res = run_auto_sewing_pipeline(
        skirt_dxf,
        output_dir=tmp_path / "out_skirt",
        garment_category="auto",
    )
    assert skirt_res.assembly.metadata.garment_category == "bottom"
    skirt_roles = {p.semantic_role for p in skirt_res.assembly.panels}
    assert {"skirt_front", "skirt_back", "waistband"}.issubset(skirt_roles)
    _assert_valid_length_params(skirt_res.clo_pattern_json)


def test_e2e_dress_complex_darts_collar_and_lining_isolation(tmp_path: Path) -> None:
    dress_dxf = build_dress_dxf(tmp_path / "structured_dress.dxf")
    res = run_auto_sewing_pipeline(
        dress_dxf,
        output_dir=tmp_path / "out_dress",
        garment_category="dress",
    )

    assembly = GarmentAssembly.from_dict(res.garment_assembly_dict)
    assert assembly.metadata.garment_category == "dress"
    assert len(assembly.panels) == 7

    panel_by_id = {p.panel_id: p for p in assembly.panels}
    # Verify shell vs. lining isolation: never stitch lining_front <-> bodice_back
    for s in assembly.seams:
        ra = panel_by_id[s.panel_a].semantic_role
        rb = panel_by_id[s.panel_b].semantic_role
        assert not ({ra, rb} == {"lining_front", "bodice_back"})
        assert not ({ra, rb} == {"lining_back", "bodice_front"})

    # Verify both boundary V-dart (self-seam outline_outline) and internal dart (inner_inner)
    seam_types = {s.seam_type for s in assembly.seams}
    assert "outline_outline" in seam_types
    assert "inner_inner" in seam_types

    # Verify lining superimpose side and InternalLineList synthesis
    clo_json = res.clo_pattern_json
    _assert_valid_length_params(clo_json)
    pat_by_name = {p["Name"]: p for p in clo_json["PatternList"]}
    assert pat_by_name["Lining_Front"]["strSuperImposeSide"] == "Under"
    assert pat_by_name["Lining_Back"]["strSuperImposeSide"] == "Under"
    assert len(pat_by_name["Bodice_Back"]["InternalLineList"]) == 1

    internal_shape_id = pat_by_name["Bodice_Back"]["InternalLineList"][0]["ID"]
    all_seam_shape_ids = {
        pair[side]["ShapeID"]
        for grp in clo_json["SeamLinePairGroupList"]
        for pair in grp["PairList"]
        for side in ("First", "Second")
    }
    assert internal_shape_id in all_seam_shape_ids

    # Re-ingest synthesized PatternJSON to verify schema parity with CLOPatternJSONIngestor
    from core_engine.ingest import ingest_pattern

    re_ingested = ingest_pattern(res.pattern_json_path, garment_category="dress")
    assert len(re_ingested.assembly.panels) == 7
    re_back = next(p for p in re_ingested.assembly.panels if p.name == "Bodice_Back")
    assert len(re_ingested.context.panel_internal_shapes.get(re_back.panel_id, [])) == 1
    assert len(re_back.notches) == 2


def test_lossless_clo_pattern_json_roundtrip_preserves_curves_and_unseen_fields(
    tmp_path: Path,
) -> None:
    raw_input = load_curved_unseen_pattern_json()
    raw_snapshot = copy.deepcopy(raw_input)

    res = run_auto_sewing_pipeline(
        CURVED_UNSEEN_JSON_PATH,
        output_dir=tmp_path / "out_lossless",
        garment_category="top",
    )
    assert res.report["lossless_mode"] is True

    out_json = res.clo_pattern_json
    # Top-level lists preserved verbatim
    assert out_json["FabricList"] == raw_snapshot["FabricList"]
    assert out_json["GradingRuleTableList"] == raw_snapshot["GradingRuleTableList"]
    assert out_json["SymmetricDataList"] == raw_snapshot["SymmetricDataList"]
    assert out_json["InstanceDataList"] == raw_snapshot["InstanceDataList"]

    # Every PatternList geometry, curve, unseen field, notch, internal line, button, annotation preserved verbatim
    assert len(out_json["PatternList"]) == len(raw_snapshot["PatternList"])
    for pat_out, pat_orig in zip(out_json["PatternList"], raw_snapshot["PatternList"]):
        assert pat_out["ID"] == pat_orig["ID"]
        assert pat_out["CustomPatternTag"] == pat_orig["CustomPatternTag"]
        assert pat_out["ShapeInfo"] == pat_orig["ShapeInfo"]
        assert pat_out["InternalLineList"] == pat_orig["InternalLineList"]
        assert pat_out["NotchList"] == pat_orig["NotchList"]
        assert pat_out["ButtonHeadList"] == pat_orig["ButtonHeadList"]
        assert pat_out["ButtonHoleList"] == pat_orig["ButtonHoleList"]
        assert pat_out["AnnotationList"] == pat_orig["AnnotationList"]
        # Arrangement injected cleanly
        assert "ArrangementPointDataMap" in pat_out
        assert pat_out["ArrangementPointDataMap"]["PointName"] in (
            "Body_Front_Center_3",
            "Body_Back_Center_3",
        )

    _assert_valid_length_params(out_json)
    # Internal dart seam should reference CF_INT_DART_0
    shape_ids = {
        pair[side]["ShapeID"]
        for grp in out_json["SeamLinePairGroupList"]
        for pair in grp["PairList"]
        for side in ("First", "Second")
    }
    assert "CF_INT_DART_0" in shape_ids
    assert "CLO_CURVED_FRONT" in shape_ids
    assert "CLO_CURVED_BACK" in shape_ids


def test_writer_wraparound_group_key_and_segment_fallback(tmp_path: Path) -> None:
    def _rect_panel(pid: str, arr_pt: str) -> PanelIR:
        return PanelIR(
            panel_id=pid,
            name=pid,
            semantic_role="bodice_front" if "f" in pid else "bodice_back",
            side="center",
            vertices=[
                Vertex2D(0.0, 0.0, 0),
                Vertex2D(200.0, 0.0, 0),
                Vertex2D(200.0, 300.0, 0),
                Vertex2D(0.0, 300.0, 0),
            ],
            segments=[
                EdgeSegment(0, 0, 1, 200.0),
                EdgeSegment(1, 1, 2, 300.0),
                EdgeSegment(2, 2, 3, 200.0),
                EdgeSegment(3, 3, 0, 300.0),
            ],
            arrangement=ArrangementSpec(
                target_point_name=arr_pt,
                position_x=50,
                position_y=55,
                orientation_deg=0,
            ),
        )

    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top", units="mm"),
        panels=[_rect_panel("p_f", "Body_Front_Center_3"), _rect_panel("p_b", "Body_Back_Center_3")],
        seams=[
            SeamPair("s1", "p_f", 1, "p_b", 3, direction_a=True, direction_b=False),
        ],
    )
    # 1. Test group_key grouping (wrap-around split -> single SeamLinePairGroupList with 2 PairList items)
    ctx_grouped = AssemblyContext(
        panel_clo_ids={"p_f": "CLO_F", "p_b": "CLO_B"},
        seam_intervals=[
            SeamIntervalPair(
                seam_id="s1_a",
                first=NormalizedInterval("p_f", 0.9, 1.0, True),
                second=NormalizedInterval("p_b", 0.5, 0.4, False),
                fold=FoldSpec(angle=180, strength=5, is_turned=False),
                name="wrap_seam",
                group_key="wrap_key_1",
            ),
            SeamIntervalPair(
                seam_id="s1_b",
                first=NormalizedInterval("p_f", 0.0, 0.1, True),
                second=NormalizedInterval("p_b", 0.4, 0.3, False),
                fold=FoldSpec(angle=180, strength=5, is_turned=False),
                name="wrap_seam",
                group_key="wrap_key_1",
            ),
        ],
    )
    grouped_out = write_clo_pattern_json(assembly, ctx_grouped)
    assert len(grouped_out["SeamLinePairGroupList"]) == 1
    assert len(grouped_out["SeamLinePairGroupList"][0]["PairList"]) == 2

    # 2. Test fallback when seam_intervals is empty
    ctx_fallback = AssemblyContext(panel_clo_ids={"p_f": "CLO_F", "p_b": "CLO_B"}, seam_intervals=[])
    fallback_out = write_clo_pattern_json(assembly, ctx_fallback)
    assert len(fallback_out["SeamLinePairGroupList"]) == 1
    pair0 = fallback_out["SeamLinePairGroupList"][0]["PairList"][0]
    assert pair0["First"]["ShapeID"] == "CLO_F"
    assert pair0["First"]["LengthParam"] == {"fStart": 0.2, "fEnd": 0.5}
    assert pair0["Second"]["ShapeID"] == "CLO_B"
    assert pair0["Second"]["LengthParam"] == {"fStart": 1.0, "fEnd": 0.7}

    # 3. Test CLO3DAdapter write
    adapter = CLO3DAdapter()
    written = adapter.write(
        assembly,
        ctx_grouped,
        pattern_json_path=tmp_path / "adapter_pattern.json",
        assembly_json_path=tmp_path / "adapter_assembly.json",
    )
    assert Path(written["pattern_json_path"]).is_file()
    assert Path(written["assembly_json_path"]).is_file()


def test_e2e_svg_vector_and_cli_execution(tmp_path: Path) -> None:
    svg_path = tmp_path / "two_panel.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g id="Front_Bodice"><path d="M 0 0 L 400 0 L 400 500 L 0 500 Z" /></g>'
        '<g id="Back_Bodice"><path d="M 500 0 L 900 0 L 900 500 L 500 500 Z" /></g>'
        "</svg>",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "core_engine.pipeline",
            "--input",
            str(svg_path),
            "--output-dir",
            str(out_dir),
            "--category",
            "top",
            "--mock-vlm",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert (out_dir / "two_panel_autosew_pattern.json").is_file()
    assert (out_dir / "two_panel_garment_assembly.json").is_file()
    assert (out_dir / "two_panel_report.json").is_file()

    report = json.loads((out_dir / "two_panel_report.json").read_text(encoding="utf-8"))
    assert report["source_format"] == "ai_pdf"
    assert report["panel_count"] == 2
    assert report["seam_group_count"] >= 3


def test_lossless_writer_uses_panel_raw_indices_when_entries_skipped_or_id_empty() -> None:
    def _rect(pid: str, role: str, arr_pt: str) -> PanelIR:
        return PanelIR(
            panel_id=pid,
            name=pid,
            semantic_role=role,
            side="center",
            vertices=[
                Vertex2D(0.0, 0.0, 0),
                Vertex2D(100.0, 0.0, 0),
                Vertex2D(100.0, 100.0, 0),
                Vertex2D(0.0, 100.0, 0),
            ],
            segments=[
                EdgeSegment(0, 0, 1, 100.0),
                EdgeSegment(1, 1, 2, 100.0),
                EdgeSegment(2, 2, 3, 100.0),
                EdgeSegment(3, 3, 0, 100.0),
            ],
            arrangement=ArrangementSpec(target_point_name=arr_pt, position_x=50, position_y=55, orientation_deg=0),
        )

    raw_json = {
        "FabricList": [],
        "SeamLinePairGroupList": [],
        "GradingRuleTableList": [],
        "PatternList": [
            "MALFORMED_SKIPPED",
            {"ID": "FRONT_ID", "Name": "Front", "ShapeInfo": {"LineList": []}},
            {"ID": "", "Name": "Back", "ShapeInfo": {"LineList": []}},
        ],
    }
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="clo_scene", garment_category="top", units="mm"),
        panels=[
            _rect("p_front", "bodice_front", "Body_Front_Center_3"),
            _rect("p_back", "bodice_back", "Body_Back_Center_3"),
        ],
        seams=[],
    )
    ctx = AssemblyContext(
        panel_clo_ids={"p_front": "FRONT_ID", "p_back": "panel_2"},
        raw_clo_pattern_json=raw_json,
        source_metadata={"panel_raw_indices": {"p_front": 1, "p_back": 2}},
    )
    out = write_clo_pattern_json(assembly, ctx)
    assert out["PatternList"][0] == "MALFORMED_SKIPPED"
    assert out["PatternList"][1]["ArrangementPointDataMap"]["PointName"] == "Body_Front_Center_3"
    assert out["PatternList"][2]["ArrangementPointDataMap"]["PointName"] == "Body_Back_Center_3"
