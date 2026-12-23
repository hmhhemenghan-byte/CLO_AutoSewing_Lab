"""Phase 1 black-box acceptance reinforcement tests (R1-R6 / Gate 1)."""

import ast
import copy
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from core_engine.ir import GarmentAssembly
from core_engine.pipeline import run_auto_sewing_pipeline
from core_engine.semantics import MockVLMClassifier, PanelClassification, load_avatar_arrangement_points

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ENGINE_DIR = REPO_ROOT / "core_engine"
PHASE0_DIR = REPO_ROOT / "phase0_output"


def test_core_engine_decoupled_from_clo_bridge_and_clo_runtime_apis() -> None:
    forbidden_prefixes = (
        "clo_bridge",
        "pattern_api",
        "utility_api",
        "import_api",
        "export_api",
        "fabric_api",
        "rest_api",
        "ApiTypes",
    )
    py_files = sorted(CORE_ENGINE_DIR.rglob("*.py"))
    assert len(py_files) >= 15

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_file.relative_to(REPO_ROOT)} imports forbidden module {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{py_file.relative_to(REPO_ROOT)} imports from forbidden module {node.module!r}"
                )


def _assert_clo_schema_parity(candidate: Dict[str, Any], reference: Dict[str, Any]) -> None:
    assert set(reference.keys()).issubset(set(candidate.keys()))
    assert isinstance(candidate["FabricList"], list) and len(candidate["FabricList"]) >= 1
    assert set(reference["FabricList"][0].keys()).issubset(set(candidate["FabricList"][0].keys()))

    assert isinstance(candidate["SeamLinePairGroupList"], list) and len(candidate["SeamLinePairGroupList"]) >= 1
    ref_grp = reference["SeamLinePairGroupList"][0]
    ref_pair = ref_grp["PairList"][0]
    for grp in candidate["SeamLinePairGroupList"]:
        assert set(ref_grp.keys()).issubset(set(grp.keys()))
        assert set(ref_grp["FoldData"].keys()).issubset(set(grp["FoldData"].keys()))
        for pair in grp["PairList"]:
            assert set(ref_pair.keys()).issubset(set(pair.keys()))
            for side in ("First", "Second"):
                ep = pair[side]
                assert set(ref_pair[side].keys()).issubset(set(ep.keys()))
                assert set(ref_pair[side]["LengthParam"].keys()) == set(ep["LengthParam"].keys())

    ref_pat = reference["PatternList"][0]
    valid_arr_points = set(load_avatar_arrangement_points().keys())
    for pat in candidate["PatternList"]:
        assert set(ref_pat.keys()).issubset(set(pat.keys()))
        arr_map = pat["ArrangementPointDataMap"]
        assert set(ref_pat["ArrangementPointDataMap"].keys()) == set(arr_map.keys())
        assert "fOffSetZ" not in arr_map
        assert arr_map["PointName"] in valid_arr_points


@pytest.mark.parametrize(
    ("fixture_name", "expected_lossless"),
    [
        ("test_freesew_input.json", True),
        ("exported_scene.dxf", False),
    ],
)
def test_phase0_fixtures_e2e_and_schema_parity(tmp_path: Path, fixture_name: str, expected_lossless: bool) -> None:
    src_path = PHASE0_DIR / fixture_name
    ref_roundtrip = json.loads((PHASE0_DIR / "test_freesew_roundtrip.json").read_text(encoding="utf-8"))

    res = run_auto_sewing_pipeline(
        src_path,
        output_dir=tmp_path / src_path.stem,
        garment_category="top",
        arrangement_list_path=PHASE0_DIR / "arrangement_list.json",
    )

    assert res.report["lossless_mode"] is expected_lossless
    reloaded = GarmentAssembly.from_dict(res.garment_assembly_dict)
    assert len(reloaded.panels) == 2
    assert len(reloaded.seams) >= 3

    _assert_clo_schema_parity(res.clo_pattern_json, ref_roundtrip)

    if expected_lossless:
        orig = json.loads(src_path.read_text(encoding="utf-8"))
        orig_snap = copy.deepcopy(orig)
        assert res.clo_pattern_json["FabricList"] == orig_snap["FabricList"]
        for p_out, p_in in zip(res.clo_pattern_json["PatternList"], orig_snap["PatternList"]):
            assert p_out["ID"] == p_in["ID"]
            assert p_out["ShapeInfo"] == p_in["ShapeInfo"]


def test_pipeline_with_offline_mock_vlm_backend_no_api_key(tmp_path: Path) -> None:
    src_path = PHASE0_DIR / "exported_scene.dxf"
    mock_backend = MockVLMClassifier(
        overrides={
            "FreeSew_Front": ("bodice_front", "center", 0.98, "top"),
            "FreeSew_Back": ("bodice_back", "center", 0.97, "top"),
        }
    )

    res = run_auto_sewing_pipeline(
        src_path,
        output_dir=tmp_path / "mock_vlm_out",
        garment_category="auto",
        classifier_backend=mock_backend,
        arrangement_list_path=PHASE0_DIR / "arrangement_list.json",
    )

    assert res.assembly.metadata.garment_category == "top"
    roles = {p.name: p.semantic_role for p in res.assembly.panels}
    assert roles == {"FreeSew_Front": "bodice_front", "FreeSew_Back": "bodice_back"}
    valid_points = set(load_avatar_arrangement_points().keys())
    for p in res.assembly.panels:
        assert p.arrangement is not None
        assert p.arrangement.target_point_name in valid_points
