"""
Tests for M4: `clo_bridge` Python 3.7.9 compatibility (across ALL clo_bridge/*.py),
File-Based Handoff, Rollback, Subprocess Resolution, and One-Click Auto-Sew.
"""

import ast
import json
from pathlib import Path
import py_compile
import sys
from typing import Any, Dict, List, Optional

import pytest

from clo_bridge import auto_sew_bridge
from tests.fixtures import build_top_dxf

REPO_ROOT = Path(__file__).resolve().parents[1]
CLO_BRIDGE_DIR = REPO_ROOT / "clo_bridge"

_ALLOWED_CLO_RUNTIME_MODULES = frozenset(
    {
        "pattern_api",
        "utility_api",
        "import_api",
        "export_api",
        "fabric_api",
        "rest_api",
        "ApiTypes",
    }
)

# Modules introduced in Python 3.8+ (must NOT be imported in Python 3.7 bridge code)
_POST_37_STDLIB_MODULES = frozenset(
    {
        "zoneinfo",
        "graphlib",
        "tomllib",
        "importlib.metadata",
        "idlelib",
    }
)

_PEP585_CONTAINERS = frozenset(
    {"list", "dict", "set", "frozenset", "tuple", "type"}
)


class _MockPatternAPI:
    """In-memory mock of CLO's `pattern_api` for deterministic bridge testing."""

    def __init__(self, initial_patterns: Optional[List[Dict[str, Any]]] = None, fail_on_import: bool = False) -> None:
        self.patterns: List[Dict[str, Any]] = list(initial_patterns or [])
        self.seam_groups: List[Dict[str, Any]] = []
        self.deleted_indices: List[int] = []
        self.imported_paths: List[str] = []
        self.exported_paths: List[str] = []
        self.new_project_called = False
        self.fail_on_import = fail_on_import
        self.fail_paths: set = set()

    def NewProject(self) -> None:  # pragma: no cover - must never be called
        self.new_project_called = True
        self.patterns.clear()

    def GetPatternCount(self) -> int:
        return len(self.patterns)

    def DeletePatternPiece(self, idx: int) -> bool:
        self.deleted_indices.append(idx)
        self.patterns.pop(idx)
        return True

    def ExportPatternJSON(self, out_path: str) -> bool:
        self.exported_paths.append(out_path)
        payload = {
            "FabricList": [{"FabricName": "MOCK", "FabricUUID": "FAB_MOCK", "FabricType": "None", "strBaseColorHexCode": "#FFFFFF", "FabricContent": "None"}],
            "SeamLinePairGroupList": list(self.seam_groups),
            "GradingRuleTableList": [],
            "PatternList": list(self.patterns),
            "SymmetricDataList": [],
            "InstanceDataList": [],
        }
        Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return True

    def ImportPatternJSON(self, in_path: str) -> bool:
        self.imported_paths.append(in_path)
        if self.fail_on_import or in_path in self.fail_paths:
            return False
        data = json.loads(Path(in_path).read_text(encoding="utf-8"))
        self.patterns.extend(data.get("PatternList") or [])
        self.seam_groups.extend(data.get("SeamLinePairGroupList") or [])
        return True


class _MockUtilityAPI:
    def __init__(self) -> None:
        self.simulate_calls: List[int] = []
        self.messages: List[str] = []

    def Simulate(self, steps: int) -> bool:
        self.simulate_calls.append(steps)
        return True

    def DisplayMessageBox(self, msg: str) -> None:
        self.messages.append(msg)


def _annotation_contains_pep585_or_604(node: Optional[ast.AST]) -> Optional[str]:
    if node is None:
        return None
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
            if sub.value.id in _PEP585_CONTAINERS:
                return f"PEP 585 subscript '{sub.value.id}[...]'"
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
            return "PEP 604 union 'X | Y'"
    return None


def test_all_clo_bridge_files_are_strictly_python_37_stdlib_compatible(tmp_path: Path) -> None:
    py_files = sorted(CLO_BRIDGE_DIR.glob("*.py"))
    assert len(py_files) >= 4
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())

    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8")

        # 1. Python 3.7 parser check
        tree = ast.parse(src, filename=str(py_file), feature_version=(3, 7))

        # 2. Bytecode compilation check
        cfile = tmp_path / f"{py_file.stem}.pyc"
        py_compile.compile(str(py_file), cfile=str(cfile), doraise=True)
        assert cfile.is_file()

        # 3. Forbidden 3.8+ AST constructs, future annotations, PEP 585/604, and imports
        for node in ast.walk(tree):
            if isinstance(node, ast.NamedExpr):
                pytest.fail(f"{py_file.name}: walrus operator ':=' is forbidden in Python 3.7")
            if hasattr(ast, "Match") and isinstance(node, ast.Match):
                pytest.fail(f"{py_file.name}: match/case is forbidden in Python 3.7")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if getattr(node.args, "posonlyargs", []):
                    pytest.fail(f"{py_file.name}: positional-only '/' is forbidden in Python 3.7")
                for ann in [node.returns] + [a.annotation for a in node.args.args + node.args.kwonlyargs]:
                    bad = _annotation_contains_pep585_or_604(ann)
                    if bad:
                        pytest.fail(f"{py_file.name}: {bad} is forbidden in Python 3.7")
            if isinstance(node, ast.AnnAssign):
                bad = _annotation_contains_pep585_or_604(node.annotation)
                if bad:
                    pytest.fail(f"{py_file.name}: {bad} is forbidden in Python 3.7")
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                for alias in node.names:
                    if alias.name == "annotations":
                        pytest.fail(f"{py_file.name}: 'from __future__ import annotations' is forbidden")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert alias.name not in _POST_37_STDLIB_MODULES, f"{py_file.name}: 3.8+ stdlib {alias.name}"
                    assert (
                        top_mod in stdlib_names or alias.name in _ALLOWED_CLO_RUNTIME_MODULES
                    ), f"{py_file.name}: disallowed non-stdlib import {alias.name!r}"
            if isinstance(node, ast.ImportFrom) and node.module:
                top_mod = node.module.split(".")[0]
                assert node.module not in _POST_37_STDLIB_MODULES, f"{py_file.name}: 3.8+ stdlib {node.module}"
                assert (
                    top_mod in stdlib_names or node.module in _ALLOWED_CLO_RUNTIME_MODULES
                ), f"{py_file.name}: disallowed non-stdlib import {node.module!r}"


def test_file_based_handoff_reverse_delete_and_rollback(tmp_path: Path) -> None:
    initial_patterns = [
        {"ID": "ORIG_0", "Name": "Orig_0"},
        {"ID": "ORIG_1", "Name": "Orig_1"},
        {"ID": "ORIG_2", "Name": "Orig_2"},
    ]
    api = _MockPatternAPI(initial_patterns=initial_patterns)
    util = _MockUtilityAPI()

    backup_path = str(tmp_path / "scene_backup.json")
    exported = auto_sew_bridge.export_scene_for_engine(backup_path, pattern_api=api)
    assert Path(exported).is_file()

    # Valid import clears existing patterns in reverse order without NewProject()
    new_json_path = tmp_path / "new_autosew.json"
    new_payload = {
        "FabricList": [],
        "SeamLinePairGroupList": [{"Name": "S1", "bIsTurned": False, "FoldData": {"iAngle": 180, "iStrength": 5}, "PairList": []}],
        "GradingRuleTableList": [],
        "PatternList": [{"ID": "NEW_0", "Name": "New_0"}],
        "SymmetricDataList": [],
        "InstanceDataList": [],
    }
    new_json_path.write_text(json.dumps(new_payload), encoding="utf-8")

    res = auto_sew_bridge.import_engine_result(
        str(new_json_path),
        pattern_api=api,
        utility_api=util,
        simulate_steps=20,
        allow_append=False,
        backup_json_path=backup_path,
    )
    assert res["imported"] is True
    assert res["cleared_existing_count"] == 3
    assert api.deleted_indices == [2, 1, 0]
    assert api.new_project_called is False
    assert [p["ID"] for p in api.patterns] == ["NEW_0"]
    assert util.simulate_calls == [20]

    # Failure rollback test: fail ImportPatternJSON on bad_path -> rolls back to backup_path
    bad_path = tmp_path / "bad_import.json"
    bad_path.write_text(json.dumps(new_payload), encoding="utf-8")
    api_rb = _MockPatternAPI(initial_patterns=initial_patterns)
    api_rb.fail_paths.add(str(bad_path))

    with pytest.raises(RuntimeError, match="rolled_back=True"):
        auto_sew_bridge.import_engine_result(
            str(bad_path),
            pattern_api=api_rb,
            utility_api=util,
            allow_append=False,
            backup_json_path=backup_path,
        )
    assert api_rb.deleted_indices == [2, 1, 0]
    assert [p["ID"] for p in api_rb.patterns] == ["ORIG_0", "ORIG_1", "ORIG_2"]


def test_resolve_engine_command_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_py = tmp_path / "custom_python.exe"
    fake_py.write_text("", encoding="utf-8")

    monkeypatch.setenv("CLO_AUTOSEW_PYTHON", str(fake_py))
    assert auto_sew_bridge.resolve_engine_command(str(REPO_ROOT)) == [str(fake_py)]

    monkeypatch.delenv("CLO_AUTOSEW_PYTHON", raising=False)
    cmd = auto_sew_bridge.resolve_engine_command(str(REPO_ROOT))
    assert len(cmd) >= 1
    assert Path(cmd[0]).exists()


def test_one_click_auto_sew_subprocess_end_to_end(tmp_path: Path) -> None:
    dxf_path = build_top_dxf(tmp_path / "bridge_top.dxf")
    work_dir = tmp_path / "bridge_work"

    api = _MockPatternAPI(initial_patterns=[{"ID": "OLD_PIECE", "Name": "Old_Piece"}])
    util = _MockUtilityAPI()

    result = auto_sew_bridge.one_click_auto_sew(
        repo_root=str(REPO_ROOT),
        input_path=str(dxf_path),
        output_dir=str(work_dir),
        category="auto",
        simulate_steps=25,
        allow_append=False,
        mock_vlm=True,
        pattern_api=api,
        utility_api=util,
    )

    assert Path(result["output_pattern_json_path"]).is_file()
    assert Path(result["backup_json_path"]).is_file()
    assert api.new_project_called is False
    assert api.deleted_indices == [0]
    assert len(api.patterns) == 5
    assert len(api.seam_groups) >= 5
    assert util.simulate_calls == [25]
    assert len(util.messages) == 1
    assert "CLO Auto-Sew Complete" in util.messages[0]


def test_one_click_auto_sew_scene_export_and_failure_rollback(tmp_path: Path) -> None:
    # 1. input_path=None exports current scene and processes it through external pipeline
    scene_patterns = [
        {
            "ID": "SCENE_FRONT",
            "CurrentFabricUUID": "FAB_MOCK",
            "Name": "Front_Bodice",
            "fGrainlineAngle": 0.0,
            "strGrainlineOrientation": "One Way",
            "IsClosed": True,
            "strSuperImposeSide": "None",
            "IsHalfSymmetric": False,
            "ShapeInfo": {
                "IsSlashed": False,
                "LineList": [
                    {"ID": "L0", "PointList": [{"ID": "P0", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 0.0, "y": 0.0}}, {"ID": "P1", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 400.0, "y": 0.0}}]},
                    {"ID": "L1", "PointList": [{"ID": "P1", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 400.0, "y": 0.0}}, {"ID": "P2", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 400.0, "y": 500.0}}]},
                    {"ID": "L2", "PointList": [{"ID": "P2", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 400.0, "y": 500.0}}, {"ID": "P3", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 0.0, "y": 500.0}}]},
                    {"ID": "L3", "PointList": [{"ID": "P3", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 0.0, "y": 500.0}}, {"ID": "P0", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 0.0, "y": 0.0}}]},
                ],
            },
            "InternalLineList": [],
            "ButtonHeadList": [],
            "ButtonHoleList": [],
            "NotchList": [],
            "AnnotationList": [],
        },
        {
            "ID": "SCENE_BACK",
            "CurrentFabricUUID": "FAB_MOCK",
            "Name": "Back_Bodice",
            "fGrainlineAngle": 0.0,
            "strGrainlineOrientation": "One Way",
            "IsClosed": True,
            "strSuperImposeSide": "None",
            "IsHalfSymmetric": False,
            "ShapeInfo": {
                "IsSlashed": False,
                "LineList": [
                    {"ID": "B0", "PointList": [{"ID": "Q0", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 500.0, "y": 0.0}}, {"ID": "Q1", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 900.0, "y": 0.0}}]},
                    {"ID": "B1", "PointList": [{"ID": "Q1", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 900.0, "y": 0.0}}, {"ID": "Q2", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 900.0, "y": 500.0}}]},
                    {"ID": "B2", "PointList": [{"ID": "Q2", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 900.0, "y": 500.0}}, {"ID": "Q3", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 500.0, "y": 500.0}}]},
                    {"ID": "B3", "PointList": [{"ID": "Q3", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 500.0, "y": 500.0}}, {"ID": "Q0", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": 500.0, "y": 0.0}}]},
                ],
            },
            "InternalLineList": [],
            "ButtonHeadList": [],
            "ButtonHoleList": [],
            "NotchList": [],
            "AnnotationList": [],
        },
    ]
    api_ok = _MockPatternAPI(initial_patterns=scene_patterns)
    util_ok = _MockUtilityAPI()

    res_ok = auto_sew_bridge.one_click_auto_sew(
        repo_root=str(REPO_ROOT),
        input_path=None,
        output_dir=str(tmp_path / "scene_mode"),
        category="top",
        pattern_api=api_ok,
        utility_api=util_ok,
    )
    assert len(api_ok.patterns) == 2
    assert len(api_ok.seam_groups) >= 3
    assert Path(res_ok["output_pattern_json_path"]).is_file()

    # 2. Failure during ImportPatternJSON rolls back to scene_backup.json
    api_fail = _MockPatternAPI(initial_patterns=scene_patterns)
    expected_out = str((tmp_path / "rollback_mode" / "scene_backup_autosew_pattern.json").resolve())
    api_fail.fail_paths.add(expected_out)

    with pytest.raises(RuntimeError, match="rolled_back=True"):
        auto_sew_bridge.one_click_auto_sew(
            repo_root=str(REPO_ROOT),
            input_path=None,
            output_dir=str(tmp_path / "rollback_mode"),
            category="top",
            pattern_api=api_fail,
            utility_api=util_ok,
        )
    assert [p["ID"] for p in api_fail.patterns] == ["SCENE_FRONT", "SCENE_BACK"]
