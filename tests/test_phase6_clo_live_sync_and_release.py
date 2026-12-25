"""
Phase 6 M4 tests:
  - Strict Python 3.7.9 AST & stdlib-only check across ALL `clo_bridge/*.py`
  - CLO Live-Sync bridge (`resolve_bridge_dir`, `enqueue_pattern_job`,
    `process_bridge_inbox_once`, `watch_bridge_inbox`, `run_live_sync_in_clo`)
    including backup, failure rollback, corrupt `.job.json` quarantine, and
    basename-only path-traversal rejection
  - Self-contained release packaging (`scripts/build_release.py`) & post-build
    verification (`QUICKSTART_DESIGNER.md`, `RELEASE_MANIFEST.json`, SHA-256,
    exclusions, Python 3.7.9 AST check, and `.zip` integrity)
"""

import ast
import hashlib
import json
from pathlib import Path
import py_compile
import shutil
import sys
import threading
from typing import Any, Dict, List, Optional
import zipfile

import pytest

from clo_bridge import live_sync_bridge, run_live_sync_in_clo
from scripts.build_release import (
    build_release_bundle,
    main as build_release_main,
    verify_release_bundle,
)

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
        self.exported_paths: List[str] = []
        self.fail_paths: set = set()
        self.fail_on_import = False

    def GetPatternCount(self) -> int:
        return len(self.patterns)

    def DeletePatternPiece(self, idx: int) -> bool:
        self.deleted_indices.append(idx)
        self.patterns.pop(idx)
        return True

    def ExportPatternJSON(self, out_path: str) -> bool:
        self.exported_paths.append(out_path)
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


def _sample_pattern_payload(tag: str = "NEW") -> Dict[str, Any]:
    return {
        "FabricList": [],
        "SeamLinePairGroupList": [
            {
                "Name": f"Seam_{tag}_1",
                "bIsTurned": False,
                "FoldData": {"iAngle": 180, "iStrength": 5},
                "PairList": [],
            }
        ],
        "GradingRuleTableList": [],
        "PatternList": [{"ID": f"{tag}_0", "Name": f"Panel_{tag}_0"}],
        "SymmetricDataList": [],
        "InstanceDataList": [],
    }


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


def test_all_clo_bridge_scripts_strict_python_37_and_no_sibling_direct_imports(
    tmp_path: Path,
) -> None:
    py_files = sorted(CLO_BRIDGE_DIR.glob("*.py"))
    names = {p.name for p in py_files}
    assert {"auto_sew_bridge.py", "live_sync_bridge.py", "run_auto_sew_in_clo.py", "run_live_sync_in_clo.py"} <= names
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
                for ann in [node.returns] + [
                    a.annotation for a in node.args.args + node.args.kwonlyargs
                ]:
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
                        pytest.fail(
                            f"{py_file.name}: 'from __future__ import annotations' is forbidden"
                        )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in ("core_engine", "web_ui", "auto_sew_bridge", "live_sync_bridge"), (
                        f"{py_file.name}: forbidden direct import {alias.name!r}"
                    )
                    assert alias.name not in _POST_37_STDLIB_MODULES
                    assert (
                        top_mod in stdlib_names or alias.name in _ALLOWED_CLO_RUNTIME_MODULES
                    ), f"{py_file.name}: disallowed non-stdlib import {alias.name!r}"
            if isinstance(node, ast.ImportFrom) and node.module:
                top_mod = node.module.split(".")[0]
                assert top_mod not in ("core_engine", "web_ui", "auto_sew_bridge", "live_sync_bridge"), (
                    f"{py_file.name}: forbidden direct import {node.module!r}"
                )
                assert node.module not in _POST_37_STDLIB_MODULES
                assert (
                    top_mod in stdlib_names or node.module in _ALLOWED_CLO_RUNTIME_MODULES
                ), f"{py_file.name}: disallowed non-stdlib import {node.module!r}"


def test_resolve_bridge_dir_precedence_and_read_only_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLO_AUTOSEW_BRIDGE_DIR", raising=False)
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()

    assert Path(live_sync_bridge.resolve_bridge_dir(repo_root=str(fake_repo))) == (
        fake_repo / "clo_live_sync"
    ).resolve()

    env_dir = tmp_path / "env_bridge"
    monkeypatch.setenv("CLO_AUTOSEW_BRIDGE_DIR", str(env_dir))
    assert Path(live_sync_bridge.resolve_bridge_dir(repo_root=str(fake_repo))) == env_dir.resolve()

    explicit_dir = tmp_path / "explicit_bridge"
    assert (
        Path(
            live_sync_bridge.resolve_bridge_dir(
                repo_root=str(fake_repo), bridge_dir=str(explicit_dir)
            )
        )
        == explicit_dir.resolve()
    )

    with pytest.raises(ValueError, match="read-only CLO"):
        live_sync_bridge.resolve_bridge_dir(
            bridge_dir=r"H:\Program Files\CLO Standalone OnlineAuth\bridge_test"
        )


def test_live_sync_inbox_roundtrip_backup_and_failure_rollback(tmp_path: Path) -> None:
    bridge_dir = tmp_path / "clo_live_sync"
    src_pattern = tmp_path / "garment.pattern.json"
    src_pattern.write_text(json.dumps(_sample_pattern_payload("SYNC"), indent=2), encoding="utf-8")

    queued = live_sync_bridge.enqueue_pattern_job(
        str(src_pattern),
        bridge_dir=str(bridge_dir),
        session_id="sess_123",
        source_name="top.dxf",
        simulate_steps=30,
        allow_append=False,
    )
    job_id = queued["job_id"]
    assert job_id.startswith("sync_")
    assert Path(queued["pattern_json_path"]).is_file()
    assert Path(queued["job_json_path"]).is_file()

    # 1. Successful round-trip with active scene backup
    api = _MockPatternAPI(initial_patterns=[{"ID": "ORIG_0", "Name": "Orig_0"}])
    util = _MockUtilityAPI()
    acks = live_sync_bridge.process_bridge_inbox_once(
        bridge_dir=str(bridge_dir), pattern_api=api, utility_api=util
    )
    assert len(acks) == 1
    ack = acks[0]
    assert ack["job_id"] == job_id
    assert ack["status"] == "succeeded"
    assert ack["pattern_count"] == 1
    assert ack["seam_group_count"] == 1
    assert ack["simulated_steps"] == 30
    assert ack["error"] is None

    assert [p["ID"] for p in api.patterns] == ["SYNC_0"]
    assert api.deleted_indices == [0]
    assert util.simulate_calls == [30]
    assert (bridge_dir / "backups" / f"{job_id}_backup.json").is_file()
    assert (bridge_dir / "processed" / f"{job_id}.pattern.json").is_file()
    assert (bridge_dir / "processed" / f"{job_id}.ack.json").is_file()
    assert not (bridge_dir / "inbox" / f"{job_id}.job.json").exists()
    assert not (bridge_dir / "inbox" / f"{job_id}.pattern.json").exists()
    hb = json.loads((bridge_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "watching"
    assert hb["poll_count"] == 1

    # 2. Import failure automatically rolls back active scene from backup
    src_fail = tmp_path / "fail.pattern.json"
    src_fail.write_text(json.dumps(_sample_pattern_payload("BAD"), indent=2), encoding="utf-8")
    queued_fail = live_sync_bridge.enqueue_pattern_job(
        str(src_fail),
        bridge_dir=str(bridge_dir),
        simulate_steps=15,
    )
    fail_id = queued_fail["job_id"]
    api_rb = _MockPatternAPI(
        initial_patterns=[{"ID": "KEEP_A", "Name": "Keep_A"}, {"ID": "KEEP_B", "Name": "Keep_B"}]
    )
    api_rb.fail_paths.add(str(Path(queued_fail["pattern_json_path"])))

    acks_fail = live_sync_bridge.process_bridge_inbox_once(
        bridge_dir=str(bridge_dir), pattern_api=api_rb, utility_api=util
    )
    assert len(acks_fail) == 1
    assert acks_fail[0]["job_id"] == fail_id
    assert acks_fail[0]["status"] == "failed"
    assert "rolled_back=True" in acks_fail[0]["error"]
    assert [p["ID"] for p in api_rb.patterns] == ["KEEP_A", "KEEP_B"]
    assert (bridge_dir / "backups" / f"{fail_id}_backup.json").is_file()
    assert (bridge_dir / "processed" / f"{fail_id}.ack.json").is_file()
    assert not (bridge_dir / "inbox" / f"{fail_id}.job.json").exists()


def test_live_sync_quarantines_corrupt_jobs_and_rejects_path_traversal(tmp_path: Path) -> None:
    bridge_dir = tmp_path / "quarantine_bridge"
    inbox = bridge_dir / "inbox"
    inbox.mkdir(parents=True)

    # Create a secret file outside inbox to ensure path traversal cannot read it
    outside_pattern = tmp_path / "outside_secret.json"
    outside_pattern.write_text(json.dumps(_sample_pattern_payload("OUTSIDE")), encoding="utf-8")

    # 1. Corrupt JSON file
    (inbox / "00_corrupt.job.json").write_text("{not valid json", encoding="utf-8")

    # 2. Path traversal attempts (.., /, \, drive letter)
    traversal_cases = [
        ("01_parent", "../outside_secret.json"),
        ("02_subdir", "sub/file.pattern.json"),
        ("03_backslash", r"..\outside_secret.json"),
        ("04_drive", r"C:\temp\evil.pattern.json"),
    ]
    for stem, bad_fn in traversal_cases:
        (inbox / f"{stem}.job.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "job_id": stem,
                    "created_at_utc": f"2026-12-25T08:00:0{stem[1]}+00:00",
                    "pattern_json_filename": bad_fn,
                    "simulate_steps": 0,
                    "allow_append": False,
                }
            ),
            encoding="utf-8",
        )

    # 3. Valid job queued behind the bad ones must still be processed cleanly
    valid_src = tmp_path / "valid.pattern.json"
    valid_src.write_text(json.dumps(_sample_pattern_payload("GOOD")), encoding="utf-8")
    valid_queued = live_sync_bridge.enqueue_pattern_job(
        str(valid_src), bridge_dir=str(bridge_dir), simulate_steps=10
    )

    api = _MockPatternAPI()
    util = _MockUtilityAPI()
    acks = live_sync_bridge.process_bridge_inbox_once(
        bridge_dir=str(bridge_dir), pattern_api=api, utility_api=util
    )

    by_id = {a["job_id"]: a for a in acks}
    assert by_id["00_corrupt"]["status"] == "failed"
    for stem, _ in traversal_cases:
        assert by_id[stem]["status"] == "failed"
        assert not (inbox / f"{stem}.job.json").exists()
        assert (bridge_dir / "processed" / f"{stem}.ack.json").is_file()

    assert not (inbox / "00_corrupt.job.json").exists()
    assert by_id[valid_queued["job_id"]]["status"] == "succeeded"
    assert [p["ID"] for p in api.patterns] == ["GOOD_0"]
    assert util.simulate_calls == [10]


def test_watch_bridge_inbox_and_run_live_sync_in_clo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge_dir = tmp_path / "watch_bridge"
    src_pattern = tmp_path / "watch.pattern.json"
    src_pattern.write_text(json.dumps(_sample_pattern_payload("WATCH")), encoding="utf-8")
    live_sync_bridge.enqueue_pattern_job(
        str(src_pattern), bridge_dir=str(bridge_dir), simulate_steps=5
    )

    api = _MockPatternAPI()
    util = _MockUtilityAPI()
    res = live_sync_bridge.watch_bridge_inbox(
        bridge_dir=str(bridge_dir),
        poll_interval_sec=0.01,
        max_iterations=3,
        pattern_api=api,
        utility_api=util,
    )
    assert res["poll_count"] == 3
    assert res["processed_count"] == 1
    hb = json.loads((bridge_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["poll_count"] == 3

    # Also test stop_event cancellation
    stop_event = threading.Event()
    stop_event.set()
    stopped = live_sync_bridge.watch_bridge_inbox(
        bridge_dir=str(bridge_dir), stop_event=stop_event, pattern_api=api, utility_api=util
    )
    assert stopped["poll_count"] == 0

    # Test run_live_sync_in_clo.main in once mode & timed watch mode
    live_sync_bridge.enqueue_pattern_job(
        str(src_pattern), bridge_dir=str(bridge_dir), simulate_steps=8
    )
    monkeypatch.setenv("CLO_AUTOSEW_BRIDGE_DIR", str(bridge_dir))
    monkeypatch.setenv("CLO_AUTOSEW_BRIDGE_ONCE", "1")
    monkeypatch.delenv("CLO_AUTOSEW_WATCH_SECONDS", raising=False)
    once_res = run_live_sync_in_clo.main(pattern_api=api, utility_api=util)
    assert once_res["processed_count"] == 1
    assert "CLO Live-Sync Complete (once)" in util.messages[-1]

    live_sync_bridge.enqueue_pattern_job(
        str(src_pattern), bridge_dir=str(bridge_dir), simulate_steps=12
    )
    monkeypatch.setenv("CLO_AUTOSEW_BRIDGE_ONCE", "0")
    monkeypatch.setenv("CLO_AUTOSEW_WATCH_SECONDS", "0.12")
    monkeypatch.setenv("CLO_AUTOSEW_POLL_INTERVAL", "0.02")
    watch_res = run_live_sync_in_clo.main(pattern_api=api, utility_api=util)
    assert watch_res["processed_count"] == 1
    assert watch_res["poll_count"] >= 1
    assert "CLO Live-Sync Complete (watch" in util.messages[-1]


def test_build_release_bundle_and_self_verification(tmp_path: Path) -> None:
    out_dir = tmp_path / "dist_out"
    result = build_release_bundle(
        repo_root=REPO_ROOT,
        output_dir=out_dir,
        version="0.6.0-test",
        include_checkpoints=False,
        create_zip=True,
    )

    assert result["status"] == "ok"
    assert result["verification"]["verified"] is True
    assert result["verification"]["clo_bridge_py37_ok"] is True
    assert result["verification"]["zip_verified"] is True

    bundle_dir = Path(result["bundle_dir"])
    zip_path = Path(result["zip_path"])
    assert bundle_dir.is_dir()
    assert zip_path.is_file()

    # Check QUICKSTART_DESIGNER.md covers inference-only uv sync, optional torch, and CLO Live-Sync
    quickstart = (bundle_dir / "QUICKSTART_DESIGNER.md").read_text(encoding="utf-8")
    assert "uv sync --python 3.12" in quickstart
    assert "torch" in quickstart
    assert "run_live_sync_in_clo.py" in quickstart
    assert "Push to CLO 3D" in quickstart

    # Check exclusions are strictly absent
    for excluded in (
        ".venv",
        ".git",
        ".pytest_cache",
        "clo_runs",
        "clo_live_sync",
        "dist",
        "data/datasets",
        "data/feedback",
    ):
        assert not (bundle_dir / excluded).exists(), f"Unexpected excluded path: {excluded}"

    # Check RELEASE_MANIFEST.json SHA-256 digests match files on disk
    manifest = json.loads((bundle_dir / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "0.6.0-test"
    assert manifest["file_count"] == len(manifest["files"])
    assert manifest["file_count"] > 20
    sample_entry = next(e for e in manifest["files"] if e["path"] == "pyproject.toml")
    actual_sha = hashlib.sha256((bundle_dir / "pyproject.toml").read_bytes()).hexdigest()
    assert sample_entry["sha256"] == actual_sha

    # Tamper detection in verify_release_bundle
    tampered_copy = tmp_path / "tampered_bundle"
    shutil.copytree(bundle_dir, tampered_copy)
    (tampered_copy / "README.md").write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="(Size mismatch|SHA-256 mismatch)"):
        verify_release_bundle(tampered_copy)

    # Zip archive check
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        assert f"{bundle_dir.name}/RELEASE_MANIFEST.json" in zf.namelist()
        assert f"{bundle_dir.name}/QUICKSTART_DESIGNER.md" in zf.namelist()

    # CLI --no-zip smoke test & --include-checkpoints test on synthetic mini-repo
    cli_out = tmp_path / "cli_dist"
    rc = build_release_main(
        [
            "--output-dir",
            str(cli_out),
            "--version",
            "0.6.1-cli",
            "--no-zip",
        ]
    )
    assert rc == 0
    assert (cli_out / "CLO_AutoSewing_Lab-0.6.1-cli" / "RELEASE_MANIFEST.json").is_file()
    assert not (cli_out / "CLO_AutoSewing_Lab-0.6.1-cli.zip").exists()

    # Test include_checkpoints=True copies .pt files when present
    mini_repo = tmp_path / "mini_repo"
    for rel_dir in ("core_engine", "web_ui", "clo_bridge", "models", "data", "docs"):
        shutil.copytree(REPO_ROOT / rel_dir, mini_repo / rel_dir)
    for fname in ("pyproject.toml", "uv.lock", "launch_autosew.bat", "README.md"):
        shutil.copy2(REPO_ROOT / fname, mini_repo / fname)
    (mini_repo / "models" / "panel_role.pt").write_bytes(b"MOCK_ROLE_CKPT")
    (mini_repo / "models" / "seam_gnn.pt").write_bytes(b"MOCK_SEAM_CKPT")

    ckpt_res = build_release_bundle(
        repo_root=mini_repo,
        output_dir=tmp_path / "ckpt_dist",
        version="0.6.0-ckpt",
        include_checkpoints=True,
        create_zip=False,
    )
    assert sorted(ckpt_res["verification"]["packaged_checkpoints"]) == [
        "panel_role.pt",
        "seam_gnn.pt",
    ]


def test_concurrent_process_bridge_inbox_once_no_double_imports_or_crashes(
    tmp_path: Path,
) -> None:
    bridge_dir = tmp_path / "concurrent_bridge"
    job_ids: List[str] = []
    for idx in range(4):
        src = tmp_path / f"job_{idx}.pattern.json"
        src.write_text(
            json.dumps(_sample_pattern_payload(f"C{idx}"), indent=2),
            encoding="utf-8",
        )
        queued = live_sync_bridge.enqueue_pattern_job(
            str(src),
            bridge_dir=str(bridge_dir),
            simulate_steps=0,
            allow_append=True,
        )
        job_ids.append(queued["job_id"])

    class _ThreadSafeMockPatternAPI(_MockPatternAPI):
        def __init__(self) -> None:
            super().__init__()
            self._lock = threading.Lock()

        def GetPatternCount(self) -> int:
            with self._lock:
                return len(self.patterns)

        def ExportPatternJSON(self, out_path: str) -> bool:
            with self._lock:
                return super().ExportPatternJSON(out_path)

        def ImportPatternJSON(self, in_path: str) -> bool:
            with self._lock:
                return super().ImportPatternJSON(in_path)

    api = _ThreadSafeMockPatternAPI()
    util = _MockUtilityAPI()
    num_workers = 6
    barrier = threading.Barrier(num_workers)
    worker_results: List[List[Dict[str, Any]]] = [[] for _ in range(num_workers)]
    worker_errors: List[BaseException] = []
    err_lock = threading.Lock()

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            res = live_sync_bridge.process_bridge_inbox_once(
                bridge_dir=str(bridge_dir),
                pattern_api=api,
                utility_api=util,
            )
            worker_results[idx] = res
        except BaseException as exc:  # pragma: no cover - regression failure capture
            with err_lock:
                worker_errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert worker_errors == []

    all_acks = [ack for batch in worker_results for ack in batch]
    assert len(all_acks) == 4
    assert all(ack["status"] == "succeeded" for ack in all_acks)
    assert sorted(ack["job_id"] for ack in all_acks) == sorted(job_ids)

    # Each job must be imported exactly once (no double-import)
    assert len(api.imported_paths) == 4
    assert len(api.patterns) == 4

    # Inbox must be completely drained (no leftover .job.json or .claiming files)
    assert list((bridge_dir / "inbox").iterdir()) == []
    assert len(list((bridge_dir / "processed").glob("*.ack.json"))) == 4
    assert len(list((bridge_dir / "processed").glob("*.pattern.json"))) == 4

    # Missing source file in _archive_file_to_processed must return cleanly without raising
    live_sync_bridge._archive_file_to_processed(
        str(tmp_path / "does_not_exist.pattern.json"),
        str(bridge_dir / "processed" / "never_created.pattern.json"),
    )
