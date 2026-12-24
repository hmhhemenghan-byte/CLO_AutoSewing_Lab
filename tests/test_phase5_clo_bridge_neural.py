"""
Phase 5 M3 tests for `clo_bridge` neural/VLM/config wiring and Python 3.7.9 compliance.
"""

import ast
import json
from pathlib import Path
import py_compile
import sys
from typing import Any, Dict, List, Optional

import pytest

from clo_bridge import auto_sew_bridge, run_auto_sew_in_clo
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

# Standard library modules added in Python 3.8+ (forbidden in CLO's Python 3.7.9)
_POST_37_STDLIB_MODULES = frozenset(
    {
        "zoneinfo",
        "graphlib",
        "tomllib",
        "importlib.metadata",
        "idlelib",
    }
)

_PEP585_CONTAINERS = frozenset({"list", "dict", "set", "frozenset", "tuple", "type"})


class _MockPatternAPI:
    def __init__(self, initial_patterns: Optional[List[Dict[str, Any]]] = None) -> None:
        self.patterns: List[Dict[str, Any]] = list(initial_patterns or [])
        self.seam_groups: List[Dict[str, Any]] = []
        self.deleted_indices: List[int] = []
        self.imported_paths: List[str] = []

    def GetPatternCount(self) -> int:
        return len(self.patterns)

    def DeletePatternPiece(self, idx: int) -> bool:
        self.deleted_indices.append(idx)
        self.patterns.pop(idx)
        return True

    def ExportPatternJSON(self, out_path: str) -> bool:
        payload = {
            "FabricList": [],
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


def test_clo_bridge_strict_python_37_syntax_and_stdlib_only(tmp_path: Path) -> None:
    py_files = sorted(CLO_BRIDGE_DIR.glob("*.py"))
    assert len(py_files) >= 4
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())

    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file), feature_version=(3, 7))

        cfile = tmp_path / f"{py_file.stem}.pyc"
        py_compile.compile(str(py_file), cfile=str(cfile), doraise=True)
        assert cfile.is_file()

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
                    assert top_mod not in ("core_engine", "web_ui"), (
                        f"{py_file.name}: forbidden internal import {alias.name!r}"
                    )
                    assert alias.name not in _POST_37_STDLIB_MODULES, (
                        f"{py_file.name}: Python 3.8+ stdlib {alias.name!r}"
                    )
                    assert (
                        top_mod in stdlib_names or alias.name in _ALLOWED_CLO_RUNTIME_MODULES
                    ), f"{py_file.name}: disallowed non-stdlib import {alias.name!r}"
            if isinstance(node, ast.ImportFrom) and node.module:
                top_mod = node.module.split(".")[0]
                assert top_mod not in ("core_engine", "web_ui"), (
                    f"{py_file.name}: forbidden internal import {node.module!r}"
                )
                assert node.module not in _POST_37_STDLIB_MODULES, (
                    f"{py_file.name}: Python 3.8+ stdlib {node.module!r}"
                )
                assert (
                    top_mod in stdlib_names or node.module in _ALLOWED_CLO_RUNTIME_MODULES
                ), f"{py_file.name}: disallowed non-stdlib import {node.module!r}"


def _clear_autosew_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "CLO_AUTOSEW_CONFIG",
        "CLO_AUTOSEW_MODE",
        "CLO_AUTOSEW_NEURAL",
        "CLO_AUTOSEW_VLM_PROVIDER",
        "CLO_AUTOSEW_SEAM_SCORER",
        "CLO_AUTOSEW_AUTO_REPAIR",
        "CLO_AUTOSEW_CATEGORY",
        "CLO_AUTOSEW_SIMULATE_STEPS",
        "CLO_OLLAMA_BASE_URL",
        "CLO_OLLAMA_MODEL",
        "CLO_OLLAMA_KEEP_ALIVE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_load_autosew_config_discovery_and_mode_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_autosew_env(monkeypatch)
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    fake_home = tmp_path / "home"
    (fake_home / ".clo_autosew").mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))

    # 1. Defaults when no config exists
    defaults = auto_sew_bridge.load_autosew_config(repo_root=str(fake_repo))
    assert defaults["mode"] == "rules"
    assert defaults["vlm_provider"] == "rules"
    assert defaults["seam_scorer"] == "rules"
    assert defaults["neural"] is False
    assert defaults["auto_repair"] is True
    assert defaults["simulate_steps"] == 50

    # 2. Home config fallback
    home_cfg = fake_home / ".clo_autosew" / "autosew_config.json"
    home_cfg.write_text(json.dumps({"mode": "ollama", "simulate_steps": 30}), encoding="utf-8")
    loaded_home = auto_sew_bridge.load_autosew_config(repo_root=str(fake_repo))
    assert loaded_home["mode"] == "ollama"
    assert loaded_home["vlm_provider"] == "ollama"
    assert loaded_home["seam_scorer"] == "rules"
    assert loaded_home["neural"] is False
    assert loaded_home["simulate_steps"] == 30

    # 3. Repo config overrides home config; minimal {"mode": "neural"} syncs defaults
    repo_cfg = fake_repo / "autosew_config.json"
    repo_cfg.write_text(
        json.dumps({"mode": "neural", "vlm_provider": "rules", "seam_scorer": "rules", "neural": False}),
        encoding="utf-8",
    )
    loaded_repo = auto_sew_bridge.load_autosew_config(repo_root=str(fake_repo))
    assert loaded_repo["mode"] == "neural"
    assert loaded_repo["vlm_provider"] == "neural"
    assert loaded_repo["seam_scorer"] == "onnx"
    assert loaded_repo["neural"] is True

    # 4. CLO_AUTOSEW_CONFIG overrides repo config
    env_cfg = tmp_path / "env_cfg.json"
    env_cfg.write_text(
        json.dumps(
            {
                "mode": "ollama",
                "seam_scorer": "onnx",
                "ollama_base_url": "http://127.0.0.1:11435/v1",
                "ollama_model": "qwen2.5vl:7b",
                "ollama_keep_alive": "10m",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CLO_AUTOSEW_CONFIG", str(env_cfg))
    loaded_env = auto_sew_bridge.load_autosew_config(repo_root=str(fake_repo))
    assert loaded_env["mode"] == "ollama"
    assert loaded_env["vlm_provider"] == "ollama"
    assert loaded_env["seam_scorer"] == "onnx"
    assert loaded_env["ollama_base_url"] == "http://127.0.0.1:11435/v1"
    assert loaded_env["ollama_keep_alive"] == "10m"


def test_resolve_bridge_options_precedence_and_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_autosew_env(monkeypatch)
    cfg_file = tmp_path / "autosew_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "mode": "neural",
                "category": "top",
                "auto_repair": True,
                "simulate_steps": 40,
                "ollama_base_url": "http://127.0.0.1:11434/v1",
                "ollama_model": "qwen2.5vl:7b",
                "ollama_keep_alive": "5m",
            }
        ),
        encoding="utf-8",
    )

    # Config baseline
    opts_cfg = auto_sew_bridge.resolve_bridge_options(config_path=str(cfg_file))
    assert opts_cfg["mode"] == "neural"
    assert opts_cfg["vlm_provider"] == "neural"
    assert opts_cfg["seam_scorer"] == "onnx"
    assert opts_cfg["neural"] is True
    assert opts_cfg["category"] == "top"
    assert opts_cfg["simulate_steps"] == 40
    assert opts_cfg["ollama_keep_alive"] == "5m"

    # Env CLO_AUTOSEW_MODE=ollama overrides config mode & syncs vlm/scorer/neural
    monkeypatch.setenv("CLO_AUTOSEW_MODE", "ollama")
    monkeypatch.setenv("CLO_AUTOSEW_AUTO_REPAIR", "0")
    monkeypatch.setenv("CLO_AUTOSEW_SIMULATE_STEPS", "75")
    opts_env = auto_sew_bridge.resolve_bridge_options(config_path=str(cfg_file))
    assert opts_env["mode"] == "ollama"
    assert opts_env["vlm_provider"] == "ollama"
    assert opts_env["seam_scorer"] == "rules"
    assert opts_env["neural"] is False
    assert opts_env["auto_repair"] is False
    assert opts_env["simulate_steps"] == 75

    # Explicit args override env vars; neural=True without vlm/scorer derives neural/onnx
    opts_arg = auto_sew_bridge.resolve_bridge_options(
        config_path=str(cfg_file),
        neural=True,
        auto_repair=True,
        category="dress",
        simulate_steps=15,
    )
    assert opts_arg["mode"] == "neural"
    assert opts_arg["vlm_provider"] == "neural"
    assert opts_arg["seam_scorer"] == "onnx"
    assert opts_arg["neural"] is True
    assert opts_arg["auto_repair"] is True
    assert opts_arg["category"] == "dress"
    assert opts_arg["simulate_steps"] == 15

    # Explicit mode="ollama" with explicit seam_scorer="sinkhorn" keeps explicit override
    opts_mixed = auto_sew_bridge.resolve_bridge_options(
        config_path=str(cfg_file),
        mode="ollama",
        seam_scorer="sinkhorn",
    )
    assert opts_mixed["mode"] == "ollama"
    assert opts_mixed["vlm_provider"] == "ollama"
    assert opts_mixed["seam_scorer"] == "sinkhorn"
    assert opts_mixed["neural"] is False

    # Env CLO_AUTOSEW_NEURAL=1 without mode/vlm/scorer overrides config mode="rules" -> neural/onnx
    _clear_autosew_env(monkeypatch)
    rules_cfg = tmp_path / "rules_config.json"
    rules_cfg.write_text(json.dumps({"mode": "rules"}), encoding="utf-8")
    monkeypatch.setenv("CLO_AUTOSEW_NEURAL", "1")
    opts_env_neural = auto_sew_bridge.resolve_bridge_options(config_path=str(rules_cfg))
    assert opts_env_neural["mode"] == "neural"
    assert opts_env_neural["vlm_provider"] == "neural"
    assert opts_env_neural["seam_scorer"] == "onnx"
    assert opts_env_neural["neural"] is True

    # Env CLO_AUTOSEW_NEURAL=0 without mode/vlm/scorer disables config mode="neural" -> rules
    _clear_autosew_env(monkeypatch)
    monkeypatch.setenv("CLO_AUTOSEW_NEURAL", "0")
    opts_env_disable_neural = auto_sew_bridge.resolve_bridge_options(config_path=str(cfg_file))
    assert opts_env_disable_neural["mode"] == "rules"
    assert opts_env_disable_neural["vlm_provider"] == "rules"
    assert opts_env_disable_neural["seam_scorer"] == "rules"
    assert opts_env_disable_neural["neural"] is False


def test_one_click_auto_sew_config_path_none_reads_env_and_repo_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_autosew_env(monkeypatch)
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    (fake_repo / "autosew_config.json").write_text(
        json.dumps(
            {
                "mode": "neural",
                "category": "top",
                "auto_repair": False,
                "simulate_steps": 20,
            }
        ),
        encoding="utf-8",
    )
    dxf_path = build_top_dxf(tmp_path / "repo_cfg_top.dxf")
    work_dir = tmp_path / "repo_cfg_work"
    work_dir.mkdir()

    recorded: Dict[str, Any] = {}

    def _fake_subproc(
        input_path,
        output_dir,
        repo_root=None,
        category="other",
        mock_vlm=False,
        vlm_provider=None,
        timeout_sec=120,
        seam_scorer=None,
        neural=False,
        auto_repair=True,
        ollama_env=None,
    ):
        recorded["category"] = category
        recorded["vlm_provider"] = vlm_provider
        recorded["seam_scorer"] = seam_scorer
        recorded["neural"] = neural
        recorded["auto_repair"] = auto_repair
        stem = Path(input_path).stem
        out_json = Path(output_dir) / f"{stem}_autosew_pattern.json"
        out_json.write_text(json.dumps({"PatternList": [], "SeamLinePairGroupList": []}), encoding="utf-8")
        rep_json = Path(output_dir) / f"{stem}_report.json"
        rep_json.write_text(json.dumps({"pattern_json_path": str(out_json)}), encoding="utf-8")
        return str(out_json)

    monkeypatch.setattr(auto_sew_bridge, "run_core_engine_subprocess", _fake_subproc)
    api = _MockPatternAPI()
    util = _MockUtilityAPI()

    # 1. Direct caller with config_path=None picks up <repo_root>/autosew_config.json
    auto_sew_bridge.one_click_auto_sew(
        repo_root=str(fake_repo),
        input_path=str(dxf_path),
        output_dir=str(work_dir),
        pattern_api=api,
        utility_api=util,
    )
    assert recorded["category"] == "top"
    assert recorded["vlm_provider"] == "neural"
    assert recorded["seam_scorer"] == "onnx"
    assert recorded["neural"] is True
    assert recorded["auto_repair"] is False
    assert util.simulate_calls == [20]

    # 2. CLO_AUTOSEW_CONFIG overrides <repo_root>/autosew_config.json, and explicit args override both
    env_cfg = tmp_path / "override_cfg.json"
    env_cfg.write_text(json.dumps({"mode": "ollama", "category": "dress", "simulate_steps": 12}), encoding="utf-8")
    monkeypatch.setenv("CLO_AUTOSEW_CONFIG", str(env_cfg))
    auto_sew_bridge.one_click_auto_sew(
        repo_root=str(fake_repo),
        input_path=str(dxf_path),
        output_dir=str(work_dir),
        category="bottom",
        seam_scorer="sinkhorn",
        pattern_api=api,
        utility_api=util,
    )
    assert recorded["category"] == "bottom"
    assert recorded["vlm_provider"] == "ollama"
    assert recorded["seam_scorer"] == "sinkhorn"
    assert recorded["neural"] is False
    assert util.simulate_calls == [20, 12]


def test_one_click_auto_sew_ollama_mode_forwards_ollama_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_autosew_env(monkeypatch)
    cfg_file = tmp_path / "ollama_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "mode": "ollama",
                "ollama_base_url": "http://127.0.0.1:11434/v1",
                "ollama_model": "qwen2.5vl:7b",
                "ollama_keep_alive": "15m",
            }
        ),
        encoding="utf-8",
    )
    dxf_path = build_top_dxf(tmp_path / "ollama_top.dxf")
    work_dir = tmp_path / "ollama_work"
    work_dir.mkdir()

    recorded: Dict[str, Any] = {}

    def _fake_subproc(
        input_path,
        output_dir,
        repo_root=None,
        category="other",
        mock_vlm=False,
        vlm_provider=None,
        timeout_sec=120,
        seam_scorer=None,
        neural=False,
        auto_repair=True,
        ollama_env=None,
    ):
        recorded["vlm_provider"] = vlm_provider
        recorded["seam_scorer"] = seam_scorer
        recorded["neural"] = neural
        recorded["auto_repair"] = auto_repair
        recorded["ollama_env"] = ollama_env
        stem = Path(input_path).stem
        out_json = Path(output_dir) / f"{stem}_autosew_pattern.json"
        out_json.write_text(json.dumps({"PatternList": [], "SeamLinePairGroupList": []}), encoding="utf-8")
        rep_json = Path(output_dir) / f"{stem}_report.json"
        rep_json.write_text(
            json.dumps(
                {
                    "pattern_json_path": str(out_json),
                    "physics_audit": {"after_score": 0.96, "passed": True},
                    "neural_models_used": {
                        "panel_classifier_provider": "ollama",
                        "seam_scorer": "rules",
                    },
                }
            ),
            encoding="utf-8",
        )
        return str(out_json)

    monkeypatch.setattr(auto_sew_bridge, "run_core_engine_subprocess", _fake_subproc)
    api = _MockPatternAPI()
    util = _MockUtilityAPI()
    res = auto_sew_bridge.one_click_auto_sew(
        repo_root=str(REPO_ROOT),
        input_path=str(dxf_path),
        output_dir=str(work_dir),
        mode="ollama",
        config_path=str(cfg_file),
        pattern_api=api,
        utility_api=util,
    )
    assert recorded["vlm_provider"] == "ollama"
    assert recorded["seam_scorer"] == "rules"
    assert recorded["neural"] is False
    assert recorded["ollama_env"] == {
        "CLO_OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
        "CLO_OLLAMA_MODEL": "qwen2.5vl:7b",
        "CLO_OLLAMA_KEEP_ALIVE": "15m",
    }
    assert res["physics_audit"]["after_score"] == 0.96
    assert "Mode: ollama/rules | Physics: 0.96 [PASS]" in util.messages[0]


def test_run_core_engine_subprocess_flags_ollama_env_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_autosew_env(monkeypatch)
    dxf_path = build_top_dxf(tmp_path / "sample_top.dxf")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    captured_calls: List[Dict[str, Any]] = []

    class _FakeProc:
        returncode = 0
        stdout = "{}"
        stderr = ""

    def _fake_run(cmd, cwd=None, env=None, stdout=None, stderr=None, universal_newlines=None, timeout=None, check=False):
        stem = dxf_path.stem
        pattern_json = out_dir / f"{stem}_autosew_pattern.json"
        pattern_json.write_text(json.dumps({"PatternList": [], "SeamLinePairGroupList": []}), encoding="utf-8")
        report_json = out_dir / f"{stem}_report.json"
        report_json.write_text(json.dumps({"pattern_json_path": str(pattern_json)}), encoding="utf-8")
        captured_calls.append({"cmd": list(cmd), "cwd": cwd, "env": dict(env or {}), "timeout": timeout})
        return _FakeProc()

    monkeypatch.setattr(auto_sew_bridge.subprocess, "run", _fake_run)

    # 1. Neural + no-auto-repair flags
    auto_sew_bridge.run_core_engine_subprocess(
        str(dxf_path),
        str(out_dir),
        repo_root=str(REPO_ROOT),
        category="top",
        vlm_provider="neural",
        seam_scorer="onnx",
        neural=True,
        auto_repair=False,
    )
    call1 = captured_calls[-1]
    assert "--neural" in call1["cmd"]
    assert call1["cmd"][call1["cmd"].index("--vlm-provider") + 1] == "neural"
    assert call1["cmd"][call1["cmd"].index("--seam-scorer") + 1] == "onnx"
    assert "--no-auto-repair" in call1["cmd"]
    assert call1["timeout"] == 120

    # 2. Ollama env forwarding via setdefault + default timeout bump 120 -> 180
    monkeypatch.setenv("CLO_OLLAMA_MODEL", "custom-env-model:latest")
    auto_sew_bridge.run_core_engine_subprocess(
        str(dxf_path),
        str(out_dir),
        repo_root=str(REPO_ROOT),
        category="top",
        vlm_provider="ollama",
        seam_scorer="rules",
        neural=False,
        auto_repair=True,
        ollama_env={
            "CLO_OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
            "CLO_OLLAMA_MODEL": "qwen2.5vl:7b",
            "CLO_OLLAMA_KEEP_ALIVE": None,
        },
    )
    call2 = captured_calls[-1]
    assert call2["timeout"] == 180
    assert call2["env"]["CLO_OLLAMA_BASE_URL"] == "http://127.0.0.1:11434/v1"
    assert call2["env"]["CLO_OLLAMA_MODEL"] == "custom-env-model:latest"  # setdefault preserves env
    assert "CLO_OLLAMA_KEEP_ALIVE" not in call2["env"]  # None omitted
    assert "--neural" not in call2["cmd"]
    assert "--no-auto-repair" not in call2["cmd"]

    # 3. Explicit non-default timeout is respected for ollama
    auto_sew_bridge.run_core_engine_subprocess(
        str(dxf_path),
        str(out_dir),
        repo_root=str(REPO_ROOT),
        vlm_provider="ollama",
        timeout_sec=45,
    )
    assert captured_calls[-1]["timeout"] == 45


def test_one_click_auto_sew_neural_end_to_end_and_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_autosew_env(monkeypatch)
    dxf_path = build_top_dxf(tmp_path / "neural_top.dxf")
    work_dir = tmp_path / "neural_work"

    api = _MockPatternAPI(initial_patterns=[{"ID": "OLD_1", "Name": "Old_1"}])
    util = _MockUtilityAPI()

    result = auto_sew_bridge.one_click_auto_sew(
        repo_root=str(REPO_ROOT),
        input_path=str(dxf_path),
        output_dir=str(work_dir),
        category="top",
        simulate_steps=10,
        vlm_provider="neural",
        seam_scorer="onnx",
        neural=True,
        auto_repair=False,
        pattern_api=api,
        utility_api=util,
    )

    assert Path(result["output_pattern_json_path"]).is_file()
    assert isinstance(result["physics_audit"], dict)
    assert result["physics_audit"]["enabled"] is False  # --no-auto-repair forwarded
    assert isinstance(result["neural_models_used"], dict)
    assert result["neural_models_used"]["panel_classifier_provider"] == "neural"
    assert result["neural_models_used"]["seam_scorer"] == "onnx"
    assert result["neural_models_used"]["panel_role_onnx_used"] is True
    assert result["neural_models_used"]["seam_gnn_onnx_used"] is True

    assert len(util.messages) == 1
    assert "Mode: neural/onnx" in util.messages[0]
    assert "Physics:" in util.messages[0]
    assert util.simulate_calls == [10]


def test_run_auto_sew_in_clo_forwards_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_autosew_env(monkeypatch)
    cfg_file = tmp_path / "user_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "mode": "neural",
                "category": "top",
                "simulate_steps": 35,
                "auto_repair": False,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "clo_run_out"
    dxf_path = build_top_dxf(tmp_path / "entry_top.dxf")

    monkeypatch.setenv("CLO_AUTOSEW_CONFIG", str(cfg_file))
    monkeypatch.setenv("CLO_AUTOSEW_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("CLO_AUTOSEW_INPUT_PATH", str(dxf_path))
    monkeypatch.setenv("CLO_AUTOSEW_SEAM_SCORER", "sinkhorn")

    captured_kwargs: Dict[str, Any] = {}

    class _FakeBridgeModule:
        resolve_bridge_options = staticmethod(auto_sew_bridge.resolve_bridge_options)

        @staticmethod
        def one_click_auto_sew(**kwargs: Any) -> Dict[str, Any]:
            captured_kwargs.update(kwargs)
            return {"status": "mocked", "kwargs": kwargs}

    monkeypatch.setattr(run_auto_sew_in_clo, "_load_bridge_module", lambda _root: _FakeBridgeModule())

    api = _MockPatternAPI()
    util = _MockUtilityAPI()
    res = run_auto_sew_in_clo.main(pattern_api=api, utility_api=util)

    assert res["status"] == "mocked"
    assert captured_kwargs["category"] == "top"
    assert captured_kwargs["simulate_steps"] == 35
    assert captured_kwargs["vlm_provider"] == "neural"
    assert captured_kwargs["seam_scorer"] == "sinkhorn"  # env override over config's onnx
    assert captured_kwargs["neural"] is True
    assert captured_kwargs["auto_repair"] is False
    assert captured_kwargs["config_path"] == str(cfg_file)
    assert captured_kwargs["mode"] == "neural"
    assert captured_kwargs["input_path"] == str(dxf_path)
    assert captured_kwargs["output_dir"] == str(out_dir)
