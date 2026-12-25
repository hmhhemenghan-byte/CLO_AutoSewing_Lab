"""
Black-Box Cross-Milestone E2E Acceptance Tests for Phase 6 (`CLO_AutoSewing_Lab`):
  - Model artifacts & metrics gate (`panel_role.pt`, `panel_role.onnx`,
    `seam_gnn.pt`, `seam_gnn.onnx`, `training_report.json`)
  - Read-only CLO installation integrity (`H:\\Program Files\\CLO Standalone OnlineAuth`)
  - Full E2E cross-milestone workflow:
      Phase 6 Neural Pipeline (`mode="neural"` -> `PanelRoleNet` + `EdgeSeamGNN`)
      -> Web UI v2 session creation (`POST /api/analyze`)
      -> 3D XPBD Pre-Drape Preview (`GET` & `POST /api/sessions/<id>/preview-3d`)
      -> Interactive Seam `[fStart, fEnd]` Edit (`PATCH /api/sessions/<id>/seams/<id>`)
      -> Add New Outer Seam (`POST /api/sessions/<id>/seams`) & CLO JSON export check
      -> Push to CLO Live-Sync (`POST /api/sessions/<id>/push-to-clo`)
      -> CLO Live-Sync Bridge execution (`process_bridge_inbox_once` w/ mock CLO APIs)
      -> Live-Sync Status verification (`GET /api/clo-bridge/status`)
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from clo_bridge import live_sync_bridge
from tests.fixtures import build_top_dxf
from web_ui import SessionStore, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"
CLO_READONLY_DIR = Path(r"H:\Program Files\CLO Standalone OnlineAuth")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    data: Optional[bytes] = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), json.loads(raw)
    except HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return int(exc.code), json.loads(raw)


class _MockCLOPatternAPI:
    def __init__(self) -> None:
        self.patterns: List[Dict[str, Any]] = []
        self.seam_groups: List[Dict[str, Any]] = []
        self.imported_paths: List[str] = []

    def GetPatternCount(self) -> int:
        return len(self.patterns)

    def DeletePatternPiece(self, idx: int) -> bool:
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


class _MockCLOUtilityAPI:
    def __init__(self) -> None:
        self.simulate_calls: List[int] = []
        self.messages: List[str] = []

    def Simulate(self, steps: int) -> bool:
        self.simulate_calls.append(int(steps))
        return True

    def DisplayMessageBox(self, msg: str) -> None:
        self.messages.append(msg)


def test_phase6_models_and_training_report_acceptance() -> None:
    panel_pt = MODELS_DIR / "panel_role.pt"
    panel_onnx = MODELS_DIR / "panel_role.onnx"
    seam_pt = MODELS_DIR / "seam_gnn.pt"
    seam_onnx = MODELS_DIR / "seam_gnn.onnx"
    report_path = MODELS_DIR / "training_report.json"

    for artifact in (panel_pt, panel_onnx, seam_pt, seam_onnx, report_path):
        assert artifact.is_file(), f"Missing required Phase 6 model artifact: {artifact}"
        assert artifact.stat().st_size > 0, f"Empty model artifact: {artifact}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["panel_role_net"]["model_type"] == "SetTransformerPanelRoleNet"
    val_top1 = float(report["panel_role_net"]["best_metrics"]["val_top1_accuracy"])
    assert val_top1 > 0.84316, f"Expected val_top1_accuracy > 0.84316, got {val_top1}"

    seam_f1 = float(report["edge_seam_gnn"]["best_metrics"]["val_f1"])
    assert seam_f1 >= 0.95, f"Expected edge_seam_gnn.val_f1 >= 0.95, got {seam_f1}"


def test_clo_installation_remains_unmodified() -> None:
    if not CLO_READONLY_DIR.exists():
        pytest.skip(f"CLO installation directory not present on host: {CLO_READONLY_DIR}")

    cutoff_utc = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    recent_files = [
        p
        for p in CLO_READONLY_DIR.rglob("*")
        if p.is_file() and p.stat().st_mtime > cutoff_utc
    ]
    assert recent_files == [], f"Unexpected modified files inside read-only CLO dir: {recent_files}"

    injected_scripts = [
        p
        for p in CLO_READONLY_DIR.rglob("*")
        if "autosew" in p.name.lower() or "live_sync" in p.name.lower()
    ]
    assert injected_scripts == [], f"Unexpected AutoSew files inside CLO dir: {injected_scripts}"


def test_phase6_cross_milestone_e2e_acceptance(tmp_path: Path, monkeypatch) -> None:
    bridge_dir = tmp_path / "clo_live_sync"
    monkeypatch.setenv("CLO_AUTOSEW_BRIDGE_DIR", str(bridge_dir))

    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
        feedback_jsonl_path=tmp_path / "feedback" / "corrections.jsonl",
        config_path=tmp_path / "autosew_config.json",
    )
    server = create_server(host="127.0.0.1", port=0, store=store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = server.base_url
        top_dxf = build_top_dxf(tmp_path / "e2e_top.dxf")

        # 1. Create session using Phase 6 neural pipeline (PanelRoleNet + EdgeSeamGNN)
        st, sess = _http_json(
            f"{base}/api/analyze",
            method="POST",
            payload={
                "file_path": str(top_dxf),
                "category": "top",
                "mode": "neural",
                "auto_repair": True,
            },
        )
        assert st == 200
        sid = sess["session_id"]
        assert sess["mode"] == "neural"
        assert sess["vlm_provider"] == "neural"
        assert sess["seam_scorer"] == "onnx"
        assert sess["neural"] is True
        assert sess["summary"]["panel_count"] >= 4
        assert sess["summary"]["seam_interval_count"] >= 2
        assert len(sess["view"]["seams"]) >= 1

        # 2. Verify GET & POST /api/sessions/<id>/preview-3d (XPBD mesh, avatar, seam diagnostics)
        st, p3d_get = _http_json(f"{base}/api/sessions/{sid}/preview-3d")
        assert st == 200
        assert p3d_get["session_id"] == sid
        assert p3d_get["sim_metrics"]["vertex_count"] > 0
        assert p3d_get["sim_metrics"]["triangle_count"] > 0
        assert p3d_get["sim_metrics"]["exploded"] is False
        assert len(p3d_get["avatar_primitives"]) > 0
        assert len(p3d_get["panels"]) == sess["summary"]["panel_count"]
        assert len(p3d_get["seams_3d"]) == len(sess["view"]["seams"])
        for pan in p3d_get["panels"]:
            assert len(pan["vertices"]) >= 3
            assert len(pan["triangles"]) >= 1
        for seam3d in p3d_get["seams_3d"]:
            assert "mean_gap_mm" in seam3d and "strain_ratio" in seam3d
            assert len(seam3d["points_a"]) > 0 and len(seam3d["points_b"]) > 0

        st, p3d_post = _http_json(
            f"{base}/api/sessions/{sid}/preview-3d",
            method="POST",
            payload={"num_steps": 20, "gravity_enabled": True},
        )
        assert st == 200
        assert p3d_post["session_id"] == sid
        assert p3d_post["sim_metrics"]["vertex_count"] == p3d_get["sim_metrics"]["vertex_count"]

        # 3. Edit [fStart, fEnd] on an existing seam via PATCH /api/sessions/<id>/seams/<id>
        target_seam = sess["view"]["seams"][0]
        target_seam_id = target_seam["seam_id"]
        st, patched = _http_json(
            f"{base}/api/sessions/{sid}/seams/{quote(target_seam_id, safe='')}",
            method="PATCH",
            payload={
                "first": {"start_param": 0.15, "end_param": 0.42, "direction": True},
                "second": {"start_param": 0.82, "end_param": 0.55, "direction": False},
            },
        )
        assert st == 200
        assert patched["revision"] == sess["revision"] + 1
        edited_seam = next(
            s for s in patched["view"]["seams"] if s["seam_id"] == target_seam_id
        )
        assert edited_seam["first"]["start_param"] == pytest.approx(0.15, abs=1e-6)
        assert edited_seam["first"]["end_param"] == pytest.approx(0.42, abs=1e-6)
        assert edited_seam["second"]["start_param"] == pytest.approx(0.82, abs=1e-6)
        assert edited_seam["second"]["end_param"] == pytest.approx(0.55, abs=1e-6)

        # 4. Add a new outer seam via POST /api/sessions/<id>/seams
        panels = patched["view"]["panels"]
        pa_id = panels[0]["panel_id"]
        pb_id = panels[1]["panel_id"]
        prev_seam_count = patched["summary"]["seam_interval_count"]
        st, added = _http_json(
            f"{base}/api/sessions/{sid}/seams",
            method="POST",
            payload={
                "first": {"panel_id": pa_id, "start_param": 0.05, "end_param": 0.25, "direction": True},
                "second": {"panel_id": pb_id, "start_param": 0.45, "end_param": 0.25, "direction": False},
                "name": "e2e_added_seam",
                "fold_angle": 175,
                "fold_strength": 5,
                "is_turned": False,
            },
        )
        assert st == 201
        created_seam_id = added["created_seam_id"]
        assert added["summary"]["seam_interval_count"] == prev_seam_count + 1

        # Verify exported CLO JSON contains both the patched [fStart, fEnd] and new seam
        st, exported_clo = _http_json(f"{base}/api/sessions/{sid}/export/clo-json")
        assert st == 200
        assert any(
            grp.get("Name") == "e2e_added_seam"
            for grp in exported_clo.get("SeamLinePairGroupList", [])
        )
        assert any(
            abs(float(pair["First"]["LengthParam"]["fStart"]) - 0.15) < 1e-5
            and abs(float(pair["First"]["LengthParam"]["fEnd"]) - 0.42) < 1e-5
            for grp in exported_clo.get("SeamLinePairGroupList", [])
            for pair in grp.get("PairList", [])
        )

        # 5. Push updated garment to CLO live-sync bridge
        st, pushed = _http_json(
            f"{base}/api/sessions/{sid}/push-to-clo",
            method="POST",
            payload={"simulate_steps": 35, "allow_append": False},
        )
        assert st == 200
        assert pushed["status"] == "queued"
        assert Path(pushed["job_json_path"]).is_file()
        assert Path(pushed["pattern_json_path"]).is_file()

        # 6. Process live-sync inbox via clo_bridge.live_sync_bridge with mock CLO APIs
        mock_pattern_api = _MockCLOPatternAPI()
        mock_utility_api = _MockCLOUtilityAPI()
        acks = live_sync_bridge.process_bridge_inbox_once(
            bridge_dir=str(bridge_dir),
            pattern_api=mock_pattern_api,
            utility_api=mock_utility_api,
        )
        assert len(acks) == 1
        assert acks[0]["job_id"] == pushed["job_id"]
        assert acks[0]["status"] == "succeeded"
        assert acks[0]["pattern_count"] == added["summary"]["panel_count"]
        assert acks[0]["seam_group_count"] == len(exported_clo["SeamLinePairGroupList"])
        assert mock_utility_api.simulate_calls == [35]
        assert len(mock_pattern_api.patterns) == added["summary"]["panel_count"]
        assert created_seam_id != target_seam_id

        # 7. Verify GET /api/clo-bridge/status reflects processed job and succeeded ack
        st, bridge_status = _http_json(f"{base}/api/clo-bridge/status")
        assert st == 200
        assert bridge_status["pending_jobs"] == 0
        assert bridge_status["processed_jobs"] >= 1
        assert bridge_status["latest_ack"] is not None
        assert bridge_status["latest_ack"]["job_id"] == pushed["job_id"]
        assert bridge_status["latest_ack"]["status"] == "succeeded"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
