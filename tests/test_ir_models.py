"""Unit tests for core_engine.ir.models serialization and runtime validation."""

import copy

import pytest

from core_engine.ir.models import (
    SCHEMA_VERSION,
    ArrangementSpec,
    AssemblyMetadata,
    EdgeSegment,
    GarmentAssembly,
    Grainline2D,
    Notch2D,
    PanelIR,
    SeamPair,
    Vertex2D,
)


def _sample_assembly_dict():
    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "source_format": "dxf",
            "source_path": "samples/tshirt.dxf",
            "garment_category": "top",
            "units": "mm",
            "notes": "sample unit test payload",
        },
        "panels": [
            {
                "panel_id": "panel_front",
                "name": "Front",
                "semantic_role": "bodice_front",
                "side": "center",
                "vertices": [
                    {"x": 0.0, "y": 0.0, "vertex_type": 0, "is_sewing_split_point": False},
                    {"x": 400.0, "y": 0.0, "vertex_type": 0, "is_sewing_split_point": False},
                    {"x": 400.0, "y": 500.0, "vertex_type": 2, "is_sewing_split_point": True},
                    {"x": 0.0, "y": 500.0, "vertex_type": 3, "is_sewing_split_point": False},
                ],
                "segments": [
                    {
                        "segment_index": 0,
                        "start_vertex": 0,
                        "end_vertex": 1,
                        "arc_length_mm": 400.0,
                        "is_internal": False,
                        "inner_shape_index": None,
                    },
                    {
                        "segment_index": 1,
                        "start_vertex": 1,
                        "end_vertex": 2,
                        "arc_length_mm": 500.0,
                        "is_internal": False,
                        "inner_shape_index": None,
                    },
                ],
                "notches": [
                    {
                        "x": 400.0,
                        "y": 250.0,
                        "segment_index": 1,
                        "arc_ratio": 0.5,
                        "notch_type": "slit",
                    }
                ],
                "grainline": {
                    "start_x": 200.0,
                    "start_y": 50.0,
                    "end_x": 200.0,
                    "end_y": 450.0,
                },
                "arrangement": {
                    "target_point_name": "Body_Front_Center_3",
                    "shape_style": "Curved",
                    "position_x": 50,
                    "position_y": 55,
                    "offset": 0,
                    "orientation_deg": 0,
                    "confidence": 0.95,
                },
            },
            {
                "panel_id": "panel_back",
                "name": "Back",
                "semantic_role": "bodice_back",
                "side": "center",
                "vertices": [
                    {"x": 500.0, "y": 0.0, "vertex_type": 0, "is_sewing_split_point": False},
                    {"x": 900.0, "y": 0.0, "vertex_type": 0, "is_sewing_split_point": False},
                ],
                "segments": [
                    {
                        "segment_index": 0,
                        "start_vertex": 0,
                        "end_vertex": 1,
                        "arc_length_mm": 400.0,
                        "is_internal": False,
                        "inner_shape_index": None,
                    }
                ],
                "notches": [],
                "grainline": None,
                "arrangement": None,
            },
        ],
        "seams": [
            {
                "seam_id": "seam_1",
                "panel_a": "panel_front",
                "segment_a": 1,
                "inner_shape_a": None,
                "panel_b": "panel_back",
                "segment_b": 0,
                "inner_shape_b": None,
                "direction_a": True,
                "direction_b": False,
                "seam_type": "outline_outline",
                "confidence": 0.9,
                "evidence": ["notch_match", "arc_length"],
            }
        ],
    }


def test_round_trip_serialization():
    raw = _sample_assembly_dict()
    assembly = GarmentAssembly.from_dict(raw)
    assert isinstance(assembly, GarmentAssembly)
    assert isinstance(assembly.metadata, AssemblyMetadata)
    assert isinstance(assembly.panels[0], PanelIR)
    assert isinstance(assembly.panels[0].vertices[0], Vertex2D)
    assert isinstance(assembly.panels[0].segments[0], EdgeSegment)
    assert isinstance(assembly.panels[0].notches[0], Notch2D)
    assert isinstance(assembly.panels[0].grainline, Grainline2D)
    assert isinstance(assembly.panels[0].arrangement, ArrangementSpec)
    assert isinstance(assembly.seams[0], SeamPair)
    assert assembly.to_dict() == raw


def test_rejects_unsupported_schema_version():
    raw = _sample_assembly_dict()
    raw["schema_version"] = "2.0.0"
    with pytest.raises(ValueError, match="schema_version"):
        GarmentAssembly.from_dict(raw)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("source_format", "obj"),
        ("units", "inch"),
        ("garment_category", "shoes"),
    ],
)
def test_rejects_invalid_metadata_enums(field, bad_value):
    raw = _sample_assembly_dict()
    raw["metadata"][field] = bad_value
    with pytest.raises(ValueError):
        GarmentAssembly.from_dict(raw)


def test_rejects_invalid_vertex_type():
    raw = _sample_assembly_dict()
    raw["panels"][0]["vertices"][0]["vertex_type"] = 1
    with pytest.raises(ValueError, match="vertex_type"):
        GarmentAssembly.from_dict(raw)


def test_rejects_out_of_range_confidence():
    raw = _sample_assembly_dict()
    raw["seams"][0]["confidence"] = 1.5
    with pytest.raises(ValueError, match="confidence"):
        GarmentAssembly.from_dict(raw)


def test_rejects_out_of_range_arc_ratio():
    raw = _sample_assembly_dict()
    raw["panels"][0]["notches"][0]["arc_ratio"] = -0.1
    with pytest.raises(ValueError, match="arc_ratio"):
        GarmentAssembly.from_dict(raw)


def test_rejects_duplicate_panel_id():
    raw = _sample_assembly_dict()
    dup = copy.deepcopy(raw["panels"][0])
    raw["panels"].append(dup)
    with pytest.raises(ValueError, match="Duplicate panel_id"):
        GarmentAssembly.from_dict(raw)


@pytest.mark.parametrize("panel_key", ["panel_a", "panel_b"])
def test_rejects_unknown_panel_reference_in_seam(panel_key):
    raw = _sample_assembly_dict()
    raw["seams"][0][panel_key] = "nonexistent_panel"
    with pytest.raises(ValueError, match="unknown panel_id"):
        GarmentAssembly.from_dict(raw)


def test_rejects_boolean_passed_as_number():
    raw = _sample_assembly_dict()
    raw["panels"][0]["vertices"][0]["x"] = True
    with pytest.raises(ValueError, match="must be a number"):
        GarmentAssembly.from_dict(raw)
