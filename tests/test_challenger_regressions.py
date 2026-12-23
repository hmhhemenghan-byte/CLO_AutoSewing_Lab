"""
Gate 2 empirical challenger regression tests for reproducible edge-case bugs.
"""

from pathlib import Path

import ezdxf

from core_engine.geometry import build_panel_contour, build_presplit_ir, extract_dart_features
from core_engine.ingest import AamaDxfIngestor, CLOPatternJSONIngestor
from core_engine.ir import EdgeSegment, InternalShape2D, PanelIR, Vertex2D
from core_engine.adapters import write_clo_pattern_json
from core_engine.semantics import apply_semantics_and_matching


def test_lossless_writer_alignment_with_skipped_entry_and_empty_pattern_id() -> None:
    """
    Bug 1: When PatternList contains a skipped malformed item and a later item
    with empty `ID` (`""`), `write_clo_pattern_json` falls back to post-skip
    panel index `idx` on raw `PatternList` and writes Back Bodice's
    `ArrangementPointDataMap` onto `PatternList[1]` instead of `PatternList[2]`.
    """
    payload = {
        "FabricList": [{"FabricName": "F1", "FabricUUID": "U1"}],
        "SeamLinePairGroupList": [],
        "GradingRuleTableList": [],
        "PatternList": [
            "MALFORMED_NON_DICT_ENTRY",
            {
                "ID": "CW_PANEL",
                "Name": "Front Bodice",
                "IsClosed": True,
                "ShapeInfo": {
                    "IsSlashed": False,
                    "LineList": [
                        {
                            "ID": "L_TOP",
                            "PointList": [
                                {"ID": "P0", "PointType": "Spline", "Position": {"x": 0.0, "y": 500.0}},
                                {"ID": "P0m", "PointType": "Spline", "Position": {"x": 200.0, "y": 430.0}},
                                {"ID": "P1", "PointType": "Spline", "Position": {"x": 400.0, "y": 500.0}},
                            ],
                        },
                        {
                            "ID": "L_RIGHT",
                            "PointList": [
                                {"ID": "P1", "PointType": "Straight", "Position": {"x": 400.0, "y": 500.0}},
                                {"ID": "P2", "PointType": "Straight", "Position": {"x": 400.0, "y": 0.0}},
                            ],
                        },
                        {
                            "ID": "L_BOT",
                            "PointList": [
                                {"ID": "P2", "PointType": "Straight", "Position": {"x": 400.0, "y": 0.0}},
                                {"ID": "P3", "PointType": "Straight", "Position": {"x": 0.0, "y": 0.0}},
                            ],
                        },
                        {
                            "ID": "L_LEFT",
                            "PointList": [
                                {"ID": "P3", "PointType": "Straight", "Position": {"x": 0.0, "y": 0.0}},
                                {"ID": "P0", "PointType": "Straight", "Position": {"x": 0.0, "y": 500.0}},
                            ],
                        },
                    ],
                },
                "ArrangementPointDataMap": "None",
            },
            {
                "ID": "",
                "Name": "Back Bodice",
                "IsClosed": True,
                "ShapeInfo": {
                    "IsSlashed": False,
                    "LineList": [
                        {
                            "ID": "B0",
                            "PointList": [
                                {"Position": {"x": 500.0, "y": 0.0}},
                                {"Position": {"x": 900.0, "y": 0.0}},
                            ],
                        },
                        {
                            "ID": "B1",
                            "PointList": [
                                {"Position": {"x": 900.0, "y": 0.0}},
                                {"Position": {"x": 900.0, "y": 500.0}},
                            ],
                        },
                        {
                            "ID": "B2",
                            "PointList": [
                                {"Position": {"x": 900.0, "y": 500.0}},
                                {"Position": {"x": 500.0, "y": 500.0}},
                            ],
                        },
                        {
                            "ID": "B3",
                            "PointList": [
                                {"Position": {"x": 500.0, "y": 500.0}},
                                {"Position": {"x": 500.0, "y": 0.0}},
                            ],
                        },
                    ],
                },
                "ArrangementPointDataMap": {},
            },
        ],
    }

    res = CLOPatternJSONIngestor().ingest(payload)
    assert len(res.assembly.panels) == 2

    apply_semantics_and_matching(res.assembly, res.context)
    out = write_clo_pattern_json(res.assembly, res.context)

    assert out["PatternList"][1]["ArrangementPointDataMap"]["PointName"] == "Body_Front_Center_3"
    assert out["PatternList"][2]["ArrangementPointDataMap"]["PointName"] == "Body_Back_Center_3"


def test_dxf_single_closed_spline_preserves_topological_closure(tmp_path: Path) -> None:
    """
    Bug 2: A single closed SPLINE boundary in DXF has `n_edges == 1`, so
    `AamaDxfIngestor._build_panel_from_entities` checks `len(vertices) > 1`
    and fails to close `outer_segs[-1].end_vertex == outer_segs[0].start_vertex`,
    creating a duplicate closing vertex and breaking `build_presplit_ir`.
    """
    dxf_path = tmp_path / "closed_spline.dxf"
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4
    doc.modelspace().add_spline(
        [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)],
        dxfattribs={"layer": "1"},
    )
    doc.saveas(dxf_path)

    res = AamaDxfIngestor().ingest(dxf_path)
    panel = res.assembly.panels[0]
    outer_segs = [s for s in panel.segments if not s.is_internal]
    assert outer_segs[0].start_vertex == outer_segs[-1].end_vertex

    contour = build_panel_contour(panel, res.context.panel_curves[panel.panel_id])
    rebuilt = build_presplit_ir(panel, [0.25, 0.5, 0.75], contour)
    rebuilt_outer = [s for s in rebuilt.segments if not s.is_internal]
    assert rebuilt_outer[0].start_vertex == rebuilt_outer[-1].end_vertex


def test_dxf_imperial_spline_flattening_respects_mm_tolerance(tmp_path: Path) -> None:
    """
    Bug 3: `AamaDxfIngestor` calls `path.flattening(0.5)` in DXF native units
    before scaling to mm. In inches (`$INSUNITS=1`, `scale=25.4`), `0.5` is a
    `12.7 mm` chord tolerance, leaving coarse `>100 mm` segments on curves.
    """
    dxf_path = tmp_path / "inch_spline.dxf"
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 1
    msp = doc.modelspace()
    msp.add_open_spline(
        [(-10.0, 0.0), (-10.0, 13.3333), (10.0, 13.3333), (10.0, 0.0)],
        degree=3,
        dxfattribs={"layer": "1"},
    )
    msp.add_line((10.0, 0.0), (-10.0, 0.0), dxfattribs={"layer": "1"})
    doc.saveas(dxf_path)

    res = AamaDxfIngestor().ingest(dxf_path)
    panel = res.assembly.panels[0]
    spline_span = next(sp for sp in res.context.panel_curves[panel.panel_id] if sp.kind == "spline")
    assert len(spline_span.points) >= 16
    pts = spline_span.points
    max_step = max(
        ((pts[i + 1][0] - pts[i][0]) ** 2 + (pts[i + 1][1] - pts[i][1]) ** 2) ** 0.5
        for i in range(len(pts) - 1)
    )
    assert max_step < 50.0


def test_diamond_internal_dart_preserves_full_second_leg_when_apex_nonzero() -> None:
    """
    Bug 4: For a closed 4-vertex diamond internal dart where `apex_idx != 0`
    and `opp_idx != 0`, `extract_dart_features` drops the `[0.0, lo]` portion
    of Side B, emitting a 0.25-perimeter leg paired against a 0.50-perimeter leg.
    """
    panel = PanelIR(
        panel_id="diamond_panel",
        name="Bodice",
        vertices=[Vertex2D(0, 0), Vertex2D(400, 0), Vertex2D(400, 500), Vertex2D(0, 500)],
        segments=[
            EdgeSegment(0, 0, 1, 400.0),
            EdgeSegment(1, 1, 2, 500.0),
            EdgeSegment(2, 2, 3, 400.0),
            EdgeSegment(3, 3, 0, 500.0),
        ],
    )
    diamond = InternalShape2D(
        shape_index=0,
        shape_id="D_DIAMOND",
        kind="dart",
        points=[(185.0, 200.0), (200.0, 320.0), (215.0, 200.0), (200.0, 80.0)],
        is_closed=True,
        vertex_types=[0, 0, 0, 0],
        arc_length_mm=483.7,
    )
    contour = build_panel_contour(panel)
    darts = extract_dart_features(panel, [diamond], contour)
    assert len(darts) == 1
    d = darts[0]
    len_a = abs(d.leg_a[1] - d.leg_a[0])
    len_b = abs(d.leg_b[1] - d.leg_b[0])
    assert abs(len_a - 0.5) < 0.05
    assert abs(len_b - 0.5) < 0.05
