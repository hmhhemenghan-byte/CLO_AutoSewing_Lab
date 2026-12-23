"""Unit and integration tests for M1: IR extensions & multi-format ingest."""

import ast
import copy
from pathlib import Path
from typing import List

import ezdxf
import pytest

from core_engine.ingest import (
    AamaDxfIngestor,
    CLOPatternJSONIngestor,
    IngestResult,
    SvgPathBackend,
    VectorPathPrimitive,
    VectorPatternBackend,
    VectorPatternIngestor,
    VectorShapeGroup,
    ingest_pattern,
)
from core_engine.ingest.base import signed_polygon_area
from core_engine.ir import (
    AssemblyContext,
    CurveSpan,
    FoldSpec,
    GarmentAssembly,
    InternalShape2D,
    NormalizedInterval,
    SeamIntervalPair,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE0_DIR = REPO_ROOT / "phase0_output"


# ---------------------------------------------------------------------------
# IR Extensions & Architectural DAG Invariants
# ---------------------------------------------------------------------------


def test_ir_extensions_validation():
    span = CurveSpan(segment_index=0, kind="bezier", points=[(0, 0), (10, 20), (30, 20), (40, 0)])
    assert span.points[0] == (0.0, 0.0)

    shape = InternalShape2D(
        shape_index=0,
        shape_id="dart_1",
        kind="dart",
        points=[(10, 0), (20, 80), (30, 0)],
        is_closed=False,
        vertex_types=[0, 0, 0],
        arc_length_mm=161.2,
    )
    assert shape.kind == "dart"

    fwd = NormalizedInterval(panel_id="p1", start_param=0.1, end_param=0.4, direction=True)
    rev = NormalizedInterval(panel_id="p2", start_param=0.9, end_param=0.6, direction=False)
    pair = SeamIntervalPair(seam_id="s1", first=fwd, second=rev, fold=FoldSpec(angle=180, strength=5))
    ctx = AssemblyContext(
        panel_curves={"p1": [span]},
        panel_internal_shapes={"p1": [shape]},
        seam_intervals=[pair],
    )
    ctx.validate()

    with pytest.raises(ValueError, match="start_param"):
        NormalizedInterval(panel_id="p1", start_param=-0.01, end_param=0.5, direction=True)
    with pytest.raises(ValueError, match="direction=True"):
        NormalizedInterval(panel_id="p1", start_param=0.6, end_param=0.3, direction=True)
    with pytest.raises(ValueError, match="direction=False"):
        NormalizedInterval(panel_id="p1", start_param=0.3, end_param=0.6, direction=False)
    with pytest.raises(ValueError, match="strength"):
        FoldSpec(angle=180, strength=11)


def test_ingest_has_no_geometry_or_clo_api_imports():
    ingest_dir = REPO_ROOT / "core_engine" / "ingest"
    forbidden = {"core_engine.geometry", "pattern_api", "utility_api", "import_api", "export_api"}
    for py_file in ingest_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert not mod.startswith(bad), f"{py_file} imports from {mod}"


# ---------------------------------------------------------------------------
# CLO PatternJSON Ingestor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "exported_pattern.json",
        "synthetic_2panel_exported.json",
        "test_freesew_roundtrip.json",
    ],
)
def test_clo_pattern_json_ingests_phase0_fixtures(filename: str):
    path = PHASE0_DIR / filename
    ingestor = CLOPatternJSONIngestor()
    assert ingestor.can_handle(path)

    res = ingestor.ingest(path, garment_category="top")
    assert isinstance(res, IngestResult)
    roundtrip = GarmentAssembly.from_dict(res.assembly.to_dict())
    assert len(roundtrip.panels) == 2
    assert res.assembly.metadata.source_format == "clo_scene"
    assert res.assembly.metadata.units == "mm"
    assert res.context.raw_clo_pattern_json is not None

    for panel in res.assembly.panels:
        assert panel.panel_id in res.context.panel_clo_ids
        assert panel.panel_id in res.context.panel_superimpose
        assert panel.grainline is not None
        assert panel.arrangement is not None
        outer_segs = [s for s in panel.segments if not s.is_internal]
        assert len(outer_segs) == len(res.context.panel_curves[panel.panel_id])
        # Deduplicated rectangle corners: 4 lines -> 4 vertices, 6 lines -> 6 vertices
        assert len(panel.vertices) == len(outer_segs)


def test_clo_pattern_json_arrangement_mapping_and_missing_cases():
    res = CLOPatternJSONIngestor().ingest(PHASE0_DIR / "exported_pattern.json")
    front, back = res.assembly.panels
    assert front.arrangement is not None
    assert front.arrangement.target_point_name == "Body_Front_Center_3"
    assert front.arrangement.position_x == 50
    assert front.arrangement.position_y == 55
    assert front.arrangement.orientation_deg == 0

    assert back.arrangement is not None
    assert back.arrangement.target_point_name == "Body_Back_Center_3"
    assert back.arrangement.position_x == 0
    assert back.arrangement.position_y == 55

    # Missing, None, {}, PointName="None" -> arrangement=None
    payload = copy.deepcopy(res.context.raw_clo_pattern_json)
    assert payload is not None
    payload["PatternList"][0]["ArrangementPointDataMap"] = None
    payload["PatternList"][1]["ArrangementPointDataMap"] = {"PointName": "None", "fOffSetX": 0.0, "fOffSetY": 0.0}
    res2 = CLOPatternJSONIngestor().ingest(payload)
    assert res2.assembly.panels[0].arrangement is None
    assert res2.assembly.panels[1].arrangement is None


def test_clo_pattern_json_preserves_cw_order_and_unseen_curve_fields():
    # CW rectangle: (0,0) -> (0,300) -> (200,300) -> (200,0) -> (0,0)
    payload = {
        "FabricList": [],
        "SeamLinePairGroupList": [],
        "GradingRuleTableList": [],
        "PatternList": [
            {
                "ID": "CURVE_CW_1",
                "Name": "Curved_Bodice",
                "fGrainlineAngle": 90.0,
                "strSuperImposeSide": "Under",
                "IsClosed": True,
                "ShapeInfo": {
                    "IsSlashed": False,
                    "LineList": [
                        {
                            "ID": "L0",
                            "PointList": [
                                {"ID": "P0", "PointType": "Straight", "Position": {"x": 0.0, "y": 0.0}},
                                {"ID": "P1", "PointType": "Straight", "Position": {"x": 0.0, "y": 300.0}},
                            ],
                        },
                        {
                            "ID": "L1",
                            "FirstHandle": {"x": 50.0, "y": 340.0},
                            "SecondHandle": {"x": 150.0, "y": 340.0},
                            "CustomUnknownLineKey": "keep_me",
                            "PointList": [
                                {
                                    "ID": "P1",
                                    "PointType": "Bezier",
                                    "Position": {"x": 0.0, "y": 300.0},
                                    "HandleOut": {"x": 50.0, "y": 340.0},
                                    "CustomPointMeta": {"weight": 1.2},
                                },
                                {
                                    "ID": "P2",
                                    "PointType": 3,
                                    "Position": {"x": 200.0, "y": 300.0},
                                    "HandleIn": {"x": 150.0, "y": 340.0},
                                },
                            ],
                        },
                        {
                            "ID": "L2",
                            "CurvePoints": [{"x": 210.0, "y": 150.0}],
                            "PointList": [
                                {"ID": "P2", "PointType": "Spline", "Position": {"x": 200.0, "y": 300.0}},
                                {"ID": "P2_mid", "PointType": 2, "Position": {"x": 215.0, "y": 150.0}},
                                {"ID": "P3", "PointType": "Straight", "Position": {"x": 200.0, "y": 0.0}},
                            ],
                        },
                        {
                            "ID": "L3_bad",
                            "PointList": [{"ID": "bad", "PointType": "Straight", "Position": {"x": 10.0, "y": 10.0}}],
                        },
                        {
                            "ID": "L3",
                            "PointList": [
                                {"ID": "P3", "PointType": "Straight", "Position": {"x": 200.0, "y": 0.0}},
                                {"ID": "P0", "PointType": "Straight", "Position": {"x": 0.0, "y": 0.0}},
                            ],
                        },
                    ],
                },
                "InternalLineList": [
                    {
                        "ID": "DART_1",
                        "IsClosed": False,
                        "PointList": [
                            {"ID": "D0", "PointType": "Straight", "Position": {"x": 80.0, "y": 0.0}},
                            {"ID": "D1", "PointType": "Straight", "Position": {"x": 100.0, "y": 110.0}},
                            {"ID": "D2", "PointType": "Straight", "Position": {"x": 120.0, "y": 0.0}},
                        ],
                    }
                ],
                "NotchList": [
                    {"ID": "N0", "Position": {"x": 200.0, "y": 150.0}, "LineID": "L2", "NotchType": "slit"},
                    {"ID": "N1", "x": 100.0, "y": 0.0},
                ],
                "ArrangementPointDataMap": {},
            }
        ],
    }

    res = CLOPatternJSONIngestor().ingest(payload)
    panel = res.assembly.panels[0]
    assert panel.arrangement is None
    assert res.context.panel_superimpose[panel.panel_id] == "Under"
    assert len(res.context.source_metadata["warnings"]) == 1  # L3_bad skipped with warning

    # Order MUST remain CW as stored in LineList: (0,0) -> (0,300) -> (200,300) -> (200,0)
    outer_verts = panel.vertices[:4]
    assert [(v.x, v.y) for v in outer_verts] == [(0.0, 0.0), (0.0, 300.0), (200.0, 300.0), (200.0, 0.0)]
    assert signed_polygon_area([(v.x, v.y) for v in outer_verts]) < 0.0

    # Check 1:1 outer segments and CurveSpans
    outer_segs = [s for s in panel.segments if not s.is_internal]
    assert len(outer_segs) == 4
    spans = res.context.panel_curves[panel.panel_id]
    assert spans[0].kind == "straight"
    assert spans[1].kind == "bezier"
    assert spans[1].raw_handles["line_extras"]["CustomUnknownLineKey"] == "keep_me"
    assert spans[1].raw_handles["line_extras"]["FirstHandle"] == {"x": 50.0, "y": 340.0}
    assert spans[1].raw_handles["point_handles"][0]["HandleOut"] == {"x": 50.0, "y": 340.0}
    assert spans[1].raw_handles["point_handles"][0]["CustomPointMeta"] == {"weight": 1.2}
    assert spans[2].kind == "spline"
    assert len(spans[2].points) == 3  # intermediate knot preserved without splitting EdgeSegment
    assert outer_segs[2].arc_length_mm > 300.0

    # Internal V-dart extracted into InternalShape2D + internal EdgeSegments
    shapes = res.context.panel_internal_shapes[panel.panel_id]
    assert len(shapes) == 1
    assert shapes[0].kind == "dart"
    internal_segs = [s for s in panel.segments if s.is_internal]
    assert len(internal_segs) == 2
    assert all(s.inner_shape_index == 0 for s in internal_segs)

    # Notches projected
    assert len(panel.notches) == 2
    assert panel.notches[0].segment_index == 2
    assert panel.notches[1].segment_index == 3
    assert panel.notches[1].arc_ratio == pytest.approx(0.5, abs=1e-4)


# ---------------------------------------------------------------------------
# AAMA / ASTM DXF Ingestor
# ---------------------------------------------------------------------------


def test_dxf_ingestor_reads_phase0_exported_scene():
    dxf_path = PHASE0_DIR / "exported_scene.dxf"
    ingestor = AamaDxfIngestor()
    assert ingestor.can_handle(dxf_path)

    res = ingestor.ingest(dxf_path)
    assert res.assembly.metadata.source_format == "dxf"
    assert res.assembly.metadata.units == "mm"
    assert len(res.assembly.panels) == 2  # BoundingBox_414 skipped, Layer 84 ignored

    names = [p.name for p in res.assembly.panels]
    assert names == ["FreeSew_Front", "FreeSew_Back"]
    for panel in res.assembly.panels:
        assert panel.grainline is not None
        assert len(panel.vertices) == 4
        assert len(panel.segments) == 4
        assert signed_polygon_area([(v.x, v.y) for v in panel.vertices]) > 0.0  # CCW


def test_dxf_ingestor_blocks_transforms_layers_curves_and_units(tmp_path: Path):
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 5  # cm -> multiply by 10.0 to mm

    blk = doc.blocks.new("BODICE_FRONT_M")
    # Layer 1: disconnected CW lines + ARC (10 cm = 100 mm)
    blk.add_line((0, 0), (0, 30), dxfattribs={"layer": "1"})
    blk.add_arc((10, 30), radius=10, start_angle=180, end_angle=0, dxfattribs={"layer": "1"})
    blk.add_line((20, 30), (20, 0), dxfattribs={"layer": "1"})
    blk.add_line((20, 0), (0, 0), dxfattribs={"layer": "1"})
    # Layer 2: turn/grade point
    blk.add_point((0, 0), dxfattribs={"layer": "2"})
    # Layer 4: notch slit along right edge
    blk.add_line((20, 15), (19.5, 15), dxfattribs={"layer": "4"})
    # Layer 7: grainline
    blk.add_line((10, 5), (10, 25), dxfattribs={"layer": "7"})
    # Layer 8: disconnected V-dart lines (2 lines meeting at (10, 12))
    blk.add_line((8, 0), (10, 12), dxfattribs={"layer": "8"})
    blk.add_line((10, 12), (12, 0), dxfattribs={"layer": "8"})
    # Layer 13: drill hole
    blk.add_point((10, 13), dxfattribs={"layer": "13"})
    # Layer 15: annotation
    blk.add_text("Front_Bodice", dxfattribs={"layer": "15", "insert": (5, 15)})
    # Layer 84: CLO duplicate (must be ignored)
    blk.add_lwpolyline([(0, 0), (20, 0), (20, 30), (0, 30)], close=True, dxfattribs={"layer": "84"})

    # BoundingBox block (must be skipped)
    bbox = doc.blocks.new("BoundingBox_1")
    bbox.add_lwpolyline([(-1, -1), (25, -1), (25, 45), (-1, 45)], close=True, dxfattribs={"layer": "1"})

    msp = doc.modelspace()
    msp.add_blockref("BoundingBox_1", (0, 0))
    # Normal placement
    msp.add_blockref("BODICE_FRONT_M", (0, 0))
    # Mirrored placement (negative scale) + translated
    msp.add_blockref("BODICE_FRONT_M", (100, 0), dxfattribs={"xscale": -1.0, "yscale": 1.0})

    dxf_file = tmp_path / "test_aama_blocks.dxf"
    doc.saveas(dxf_file)

    res = AamaDxfIngestor().ingest(dxf_file, garment_category="top")
    assert res.assembly.metadata.units == "mm"
    assert len(res.assembly.panels) == 2

    for panel in res.assembly.panels:
        assert panel.name == "Front_Bodice"
        assert panel.grainline is not None
        assert len(panel.notches) == 1
        assert panel.notches[0].segment_index is not None
        assert panel.notches[0].arc_ratio is not None

        # Outer contour normalized to CCW even on negative-scale mirrored piece
        outer_segs = [s for s in panel.segments if not s.is_internal]
        outer_poly = [(panel.vertices[s.start_vertex].x, panel.vertices[s.start_vertex].y) for s in outer_segs]
        assert signed_polygon_area(outer_poly) > 0.0

        # Check Bezier curve from ARC
        spans = res.context.panel_curves[panel.panel_id]
        assert any(sp.kind == "bezier" for sp in spans)
        assert any(v.vertex_type == 3 for v in panel.vertices)

        # Check Layer 8 V-dart + Layer 13 drill hole
        shapes = res.context.panel_internal_shapes[panel.panel_id]
        kinds = {sh.kind for sh in shapes}
        assert "dart" in kinds
        assert "drill_hole" in kinds
        internal_segs = [s for s in panel.segments if s.is_internal]
        assert len(internal_segs) >= 3  # 2 dart legs + 1 drill hole


def test_dxf_ingestor_flat_modelspace_spline_layer14_and_inches(tmp_path: Path):
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 1  # inches -> * 25.4 mm
    msp = doc.modelspace()

    # Layer 1 cut outline + Layer 14 sew line (prefer Layer 14) with SPLINE
    msp.add_lwpolyline([(0, 0), (10, 0), (10, 15), (0, 15)], close=True, dxfattribs={"layer": "1"})
    msp.add_line((0.5, 0.5), (9.5, 0.5), dxfattribs={"layer": "14"})
    msp.add_line((9.5, 0.5), (9.5, 14.5), dxfattribs={"layer": "14"})
    msp.add_spline([(9.5, 14.5), (5.0, 13.0), (0.5, 14.5)], dxfattribs={"layer": "14"})
    msp.add_line((0.5, 14.5), (0.5, 0.5), dxfattribs={"layer": "14"})
    msp.add_circle((5.0, 5.0), radius=0.25, dxfattribs={"layer": "13"})

    dxf_file = tmp_path / "flat_inches.dxf"
    doc.saveas(dxf_file)

    res = AamaDxfIngestor().ingest(dxf_file)
    assert len(res.assembly.panels) == 1
    panel = res.assembly.panels[0]
    assert res.context.source_metadata["panel_dxf_meta"][panel.panel_id]["boundary_layer"] == "14"

    # Width should be 9 inches * 25.4 = 228.6 mm
    xs = [v.x for v in panel.vertices if panel.segments]
    assert max(xs) - min(xs) == pytest.approx(9.0 * 25.4, abs=0.5)
    spans = res.context.panel_curves[panel.panel_id]
    assert any(sp.kind == "spline" for sp in spans)
    assert any(v.vertex_type == 2 for v in panel.vertices)
    shapes = res.context.panel_internal_shapes[panel.panel_id]
    assert any(sh.kind == "drill_hole" and sh.is_closed for sh in shapes)


# ---------------------------------------------------------------------------
# Vector PDF/AI Contract & SVG Backend
# ---------------------------------------------------------------------------


def test_vector_ingestor_svg_curves_ccw_and_internal_dart(tmp_path: Path):
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" width="300mm" height="400mm" viewBox="0 0 300 400">
  <g id="Sleeve_Left">
    <path d="M 0 0 L 0 250 C 50 320 150 320 200 250 Q 210 120 200 0 Z" />
    <polyline class="dart" points="90,0 100,90 110,0" />
    <circle class="notch" cx="100" cy="302.5" r="1" />
    <line class="grainline" x1="100" y1="40" x2="100" y2="220" />
  </g>
</svg>"""
    svg_file = tmp_path / "sleeve.svg"
    svg_file.write_text(svg_content, encoding="utf-8")

    ingestor = VectorPatternIngestor()
    assert ingestor.can_handle(svg_file)
    res = ingest_pattern(svg_file, garment_category="top")
    assert res.assembly.metadata.source_format == "ai_pdf"
    assert len(res.assembly.panels) == 1

    panel = res.assembly.panels[0]
    assert panel.name == "Sleeve_Left"
    assert panel.grainline is not None
    assert len(panel.notches) == 1
    assert panel.notches[0].segment_index is not None

    outer_segs = [s for s in panel.segments if not s.is_internal]
    outer_poly = [(panel.vertices[s.start_vertex].x, panel.vertices[s.start_vertex].y) for s in outer_segs]
    assert signed_polygon_area(outer_poly) > 0.0  # normalized to CCW from CW input

    spans = res.context.panel_curves[panel.panel_id]
    assert any(sp.kind == "bezier" for sp in spans)
    assert any(v.vertex_type == 3 for v in panel.vertices)

    internal_segs = [s for s in panel.segments if s.is_internal]
    assert len(internal_segs) == 2
    assert res.context.panel_internal_shapes[panel.panel_id][0].kind == "dart"


def test_vector_ingestor_pluggable_pdf_backend_contract(tmp_path: Path):
    class MockPdfBackend(VectorPatternBackend):
        def extract_shapes(self, source_path: Path) -> List[VectorShapeGroup]:
            return [
                VectorShapeGroup(
                    name="PDF_Skirt_Front",
                    primitives=[
                        VectorPathPrimitive("line", [(0.0, 0.0), (250.0, 0.0)], "outline", closed=True),
                        VectorPathPrimitive("line", [(250.0, 0.0), (220.0, 450.0)], "outline", closed=True),
                        VectorPathPrimitive("cubic_bezier", [(220.0, 450.0), (150.0, 430.0), (80.0, 430.0), (0.0, 450.0)], "outline", closed=True),
                        VectorPathPrimitive("line", [(0.0, 450.0), (0.0, 0.0)], "outline", closed=True),
                        VectorPathPrimitive("line", [(110.0, 440.0), (125.0, 320.0)], "dart", closed=False),
                        VectorPathPrimitive("line", [(125.0, 320.0), (140.0, 440.0)], "dart", closed=False),
                    ],
                    notches=[(250.0, 200.0)],
                )
            ]

    pdf_path = tmp_path / "skirt.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 mock")

    ingestor = VectorPatternIngestor(backend=MockPdfBackend())
    assert ingestor.can_handle(pdf_path)
    res = ingestor.ingest(pdf_path, garment_category="bottom")
    assert len(res.assembly.panels) == 1
    panel = res.assembly.panels[0]
    assert panel.name == "PDF_Skirt_Front"
    assert len([s for s in panel.segments if not s.is_internal]) == 4
    assert len([s for s in panel.segments if s.is_internal]) == 2
    assert res.context.panel_internal_shapes[panel.panel_id][0].kind == "dart"
    assert panel.notches[0].segment_index == 1


def test_clo_pattern_json_single_edge_closed_loop_and_bezier_handles_arc_length():
    payload = {
        "FabricList": [],
        "SeamLinePairGroupList": [],
        "GradingRuleTableList": [],
        "PatternList": [
            "SKIPPED_ENTRY",
            {
                "ID": "",
                "Name": "SingleLoop",
                "IsClosed": True,
                "ShapeInfo": {
                    "LineList": [
                        {
                            "ID": "LOOP_0",
                            "PointList": [
                                {"ID": "P0", "PointType": "Spline", "Position": {"x": 0.0, "y": 0.0}},
                                {"ID": "P1", "PointType": "Spline", "Position": {"x": 100.0, "y": 0.0}},
                                {"ID": "P2", "PointType": "Spline", "Position": {"x": 50.0, "y": 100.0}},
                                {"ID": "P0", "PointType": "Spline", "Position": {"x": 0.0, "y": 0.0}},
                            ],
                        }
                    ]
                },
            },
            {
                "ID": "BEZ_2PT",
                "Name": "TwoPointBezier",
                "IsClosed": True,
                "ShapeInfo": {
                    "LineList": [
                        {
                            "ID": "B0",
                            "PointList": [
                                {
                                    "ID": "B_P0",
                                    "PointType": "Bezier",
                                    "Position": {"x": 0.0, "y": 0.0},
                                    "HandleOut": {"x": 50.0, "y": 80.0},
                                },
                                {
                                    "ID": "B_P1",
                                    "PointType": "Bezier",
                                    "Position": {"x": 200.0, "y": 0.0},
                                    "HandleIn": {"x": 150.0, "y": 80.0},
                                },
                            ],
                        },
                        {
                            "ID": "B1",
                            "PointList": [
                                {"ID": "B_P1", "PointType": "Straight", "Position": {"x": 200.0, "y": 0.0}},
                                {"ID": "B_P0", "PointType": "Straight", "Position": {"x": 0.0, "y": 0.0}},
                            ],
                        },
                    ]
                },
            },
        ],
    }

    res = CLOPatternJSONIngestor().ingest(payload)
    assert len(res.assembly.panels) == 2

    p_loop, p_bez = res.assembly.panels
    assert res.context.source_metadata["panel_raw_indices"][p_loop.panel_id] == 1
    assert res.context.source_metadata["panel_raw_indices"][p_bez.panel_id] == 2
    assert p_loop.panel_id not in res.context.panel_clo_ids
    assert res.context.panel_clo_ids[p_bez.panel_id] == "BEZ_2PT"

    # Single-edge closed loop must close end_vertex == start_vertex == 0
    assert len(p_loop.vertices) == 1
    assert p_loop.segments[0].start_vertex == 0
    assert p_loop.segments[0].end_vertex == 0

    # 2-point Bezier with HandleOut/HandleIn must compute curved arc length > 200.0 chord
    assert p_bez.segments[0].arc_length_mm > 210.0


def test_vector_ingestor_single_edge_closed_loop(tmp_path: Path):
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
  <g id="SingleCurveLoop">
    <path d="M 0 0 C 120 0 120 120 0 0 Z" />
  </g>
</svg>"""
    svg_file = tmp_path / "single_loop.svg"
    svg_file.write_text(svg_content, encoding="utf-8")

    res = VectorPatternIngestor().ingest(svg_file)
    assert len(res.assembly.panels) == 1
    panel = res.assembly.panels[0]
    assert len(panel.vertices) == 1
    assert len(panel.segments) == 1
    assert panel.segments[0].start_vertex == 0
    assert panel.segments[0].end_vertex == 0
    assert panel.segments[0].arc_length_mm > 0.0


def test_dxf_ingestor_flat_modelspace_multi_panel_bucketing(tmp_path: Path):
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()

    # Panel 1 at [0..300, 0..400] with concave notch/label/internal dart
    msp.add_lwpolyline([(0, 0), (300, 0), (300, 400), (0, 400)], close=True, dxfattribs={"layer": "1"})
    msp.add_line((150, 50), (150, 350), dxfattribs={"layer": "7"})
    msp.add_line((300, 200), (295, 200), dxfattribs={"layer": "4"})
    msp.add_text("Front_Flat", dxfattribs={"layer": "15", "insert": (100, 200)})

    # Panel 2 at [500..800, 0..400]
    msp.add_lwpolyline([(500, 0), (800, 0), (800, 400), (500, 400)], close=True, dxfattribs={"layer": "1"})
    msp.add_line((650, 50), (650, 350), dxfattribs={"layer": "7"})
    msp.add_point((650, 250), dxfattribs={"layer": "13"})
    msp.add_text("Back_Flat", dxfattribs={"layer": "15", "insert": (600, 200)})

    dxf_file = tmp_path / "flat_multi.dxf"
    doc.saveas(dxf_file)

    res = AamaDxfIngestor().ingest(dxf_file)
    assert len(res.assembly.panels) == 2
    by_name = {p.name: p for p in res.assembly.panels}
    assert "Front_Flat" in by_name
    assert "Back_Flat" in by_name
    assert len(by_name["Front_Flat"].notches) == 1
    assert by_name["Front_Flat"].grainline is not None
    assert by_name["Back_Flat"].grainline is not None
    assert len(res.context.panel_internal_shapes[by_name["Back_Flat"].panel_id]) == 1
