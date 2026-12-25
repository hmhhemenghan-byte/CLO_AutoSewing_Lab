"""
Integration & REST API tests for Phase 6 Interactive Web UI v2 (`web_ui/`):
  - 3D XPBD Pre-Drape Preview (`GET` & `POST /api/sessions/<id>/preview-3d`)
  - Interactive 2D Seam `[fStart, fEnd]` editing (`PATCH /api/sessions/<id>/seams/<seam_id>`)
    with `ContourParam.segment_param_ranges` sync & lossless CLO PatternJSON preservation
  - Create New Outer Seam (`POST /api/sessions/<id>/seams`)
  - Batch Processing (`POST /api/batch`, `GET /api/batch`, `GET /api/batch/<job_id>`)
  - CLO Live-Sync Bridge (`GET /api/clo-bridge/status`, `POST /api/sessions/<id>/push-to-clo`)
  - Read-only CLO install path guard (`H:\\Program Files\\CLO Standalone OnlineAuth`)
  - Graceful `torch`-absent startup & HTTP 503 `retrain_unavailable` guard
  - Offline Zero-CDN SPA & Phase 6 UI controls verification
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from core_engine.ml.retrain import RetrainJobManager
from tests.fixtures import (
    CURVED_UNSEEN_JSON_PATH,
    build_pants_dxf,
    build_top_dxf,
    load_curved_unseen_pattern_json,
)
from web_ui import SessionStore, create_server
from web_ui.server import WorkbenchHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"
MODELS_DIR = REPO_ROOT / "models"
CLO_READONLY_PATH = r"H:\Program Files\CLO Standalone OnlineAuth"


def _http_request(
    url: str,
    *,
    method: str = "GET",
    json_body: Optional[Mapping[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> Tuple[int, Mapping[str, str], bytes]:
    req_headers: Dict[str, str] = dict(headers or {})
    data: Optional[bytes] = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=30) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except HTTPError as exc:
        return int(exc.code), dict(exc.headers.items()), exc.read()


def _assert_clo_seam_invariants(clo_json: Mapping[str, Any]) -> None:
    groups = clo_json.get("SeamLinePairGroupList")
    assert isinstance(groups, list)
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


@pytest.fixture()
def v2_server(tmp_path: Path, monkeypatch):
    bridge_dir = tmp_path / "clo_live_sync"
    monkeypatch.setenv("CLO_AUTOSEW_BRIDGE_DIR", str(bridge_dir))
    cfg_path = tmp_path / "autosew_config.json"
    fb_path = tmp_path / "feedback" / "corrections.jsonl"
    out_models = tmp_path / "models_out"
    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
        feedback_jsonl_path=fb_path,
        config_path=cfg_path,
    )
    retrain_mgr = RetrainJobManager(
        feedback_jsonl_path=fb_path,
        models_dir=MODELS_DIR,
        output_models_dir=out_models,
    )
    server = create_server(
        host="127.0.0.1",
        port=0,
        store=store,
        retrain_manager=retrain_mgr,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, bridge_dir
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_html_zero_cdn_and_phase6_controls(v2_server) -> None:
    server, _ = v2_server
    st, headers, body = _http_request(f"{server.base_url}/")
    assert st == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf-8")

    # Zero external CDN URLs (only SVG namespace allowed)
    html_no_svg = html.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in html_no_svg
    assert "http://" not in html_no_svg

    # Phase 6 + preserved Phase 5 UI elements
    for token in (
        'id="btn-view-2d"',
        'id="btn-view-3d"',
        'id="btn-view-split"',
        'id="viewport-3d"',
        'id="btn-3d-reset"',
        'id="add-seam-form"',
        'id="btn-add-seam"',
        'id="tab-btn-batch"',
        'id="tab-batch"',
        'id="btn-run-batch"',
        'id="btn-push-clo"',
        'id="clo-sync-badge"',
        'id="mode-select"',
        'id="btn-retrain"',
        "/api/batch",
        "/api/clo-bridge/status",
        "/preview-3d",
        "/push-to-clo",
    ):
        assert token in html


def test_seam_interval_patch_syncs_segment_and_lossless_clo_json(
    v2_server,
    tmp_path: Path,
) -> None:
    server, _ = v2_server
    base = server.base_url

    # 1. DXF session: edit first/second [start_param, end_param] and verify segment sync + rollback
    top_dxf = build_top_dxf(tmp_path / "edit_top.dxf")
    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top", "mode": "rules"},
    )
    assert st == 200
    dxf_sess = json.loads(body.decode("utf-8"))
    sid = dxf_sess["session_id"]
    seam0 = dxf_sess["view"]["seams"][0]
    seam_id = seam0["seam_id"]
    orig_rev = dxf_sess["revision"]
    orig_first_start = seam0["first"]["start_param"]
    orig_first_end = seam0["first"]["end_param"]

    # Invalid PATCH -> 400 + atomic rollback
    for bad_payload in (
        {"first": {"start_param": True, "end_param": 0.5}},
        {"first": {"start_param": -0.1, "end_param": 0.5}},
        {"first": {"start_param": 0.2, "end_param": 1.2}},
        {"first": {"start_param": 0.6, "end_param": 0.2, "direction": True}},
        {"second": {"start_param": 0.2, "end_param": 0.6, "direction": False}},
        {"first": {"start_param": 0.2, "end_param": 0.6, "extra": 1}},
        {"second": "not-a-dict"},
    ):
        st, _, _ = _http_request(
            f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
            method="PATCH",
            json_body=bad_payload,
        )
        assert st == 400

    # Verify atomic rollback left original interval untouched
    st, _, body = _http_request(f"{base}/api/sessions/{sid}")
    assert st == 200
    after_err = json.loads(body.decode("utf-8"))
    assert after_err["revision"] == orig_rev
    unchanged = next(s for s in after_err["view"]["seams"] if s["seam_id"] == seam_id)
    assert unchanged["first"]["start_param"] == pytest.approx(orig_first_start, abs=1e-6)
    assert unchanged["first"]["end_param"] == pytest.approx(orig_first_end, abs=1e-6)

    # Valid PATCH with inferred direction (start > end -> direction=False) and explicit direction
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={
            "first": {"start_param": 0.55, "end_param": 0.78},
            "second": {"start_param": 0.80, "end_param": 0.57, "direction": False},
        },
    )
    assert st == 200
    patched = json.loads(body.decode("utf-8"))
    assert patched["revision"] == orig_rev + 1
    ed = next(s for s in patched["view"]["seams"] if s["seam_id"] == seam_id)
    assert ed["confidence"] == 1.0
    assert ed["first"]["start_param"] == pytest.approx(0.55, abs=1e-6)
    assert ed["first"]["end_param"] == pytest.approx(0.78, abs=1e-6)
    assert ed["first"]["direction"] is True
    assert ed["second"]["start_param"] == pytest.approx(0.80, abs=1e-6)
    assert ed["second"]["end_param"] == pytest.approx(0.57, abs=1e-6)
    assert ed["second"]["direction"] is False

    # 2. Lossless CLO PatternJSON: verify ShapeInfo/NotchList/InternalLineList preserved verbatim
    raw_bytes = CURVED_UNSEEN_JSON_PATH.read_bytes()
    orig_clo = load_curved_unseen_pattern_json()
    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={
            "filename": "curved_unseen.json",
            "content_base64": base64.b64encode(raw_bytes).decode("ascii"),
            "category": "auto",
        },
    )
    assert st == 200
    clo_sess = json.loads(body.decode("utf-8"))
    clo_sid = clo_sess["session_id"]
    outer_seam = next(
        s for s in clo_sess["view"]["seams"] if not s["first"]["is_internal"] and not s["second"]["is_internal"]
    )
    st, _, body = _http_request(
        f"{base}/api/sessions/{clo_sid}/seams/{quote(outer_seam['seam_id'], safe='')}",
        method="PATCH",
        json_body={
            "first": {"start_param": 0.12, "end_param": 0.34, "direction": True},
        },
    )
    assert st == 200

    st, _, body = _http_request(f"{base}/api/sessions/{clo_sid}/export/clo-json")
    assert st == 200
    exported = json.loads(body.decode("utf-8"))
    _assert_clo_seam_invariants(exported)
    assert exported["FabricList"] == orig_clo["FabricList"]
    for exp_pat, orig_pat in zip(exported["PatternList"], orig_clo["PatternList"]):
        assert exp_pat["ShapeInfo"] == orig_pat["ShapeInfo"]
        assert exp_pat["NotchList"] == orig_pat["NotchList"]
        assert exp_pat["InternalLineList"] == orig_pat["InternalLineList"]

    found_edited = False
    for grp in exported["SeamLinePairGroupList"]:
        for pair in grp["PairList"]:
            lp = pair["First"]["LengthParam"]
            if abs(float(lp["fStart"]) - 0.12) < 1e-5 and abs(float(lp["fEnd"]) - 0.34) < 1e-5:
                found_edited = True
    assert found_edited


def test_add_new_seam_endpoint_validation_and_export(v2_server, tmp_path: Path) -> None:
    server, _ = v2_server
    base = server.base_url
    top_dxf = build_top_dxf(tmp_path / "add_seam_top.dxf")

    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top"},
    )
    assert st == 200
    sess = json.loads(body.decode("utf-8"))
    sid = sess["session_id"]
    panels = sess["view"]["panels"]
    pa = panels[0]["panel_id"]
    pb = panels[1]["panel_id"]
    init_seam_count = sess["summary"]["seam_interval_count"]

    # 404 unknown panel
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/seams",
        method="POST",
        json_body={
            "first": {"panel_id": "NO_SUCH_PANEL", "start_param": 0.1, "end_param": 0.3},
            "second": {"panel_id": pb, "start_param": 0.3, "end_param": 0.1},
        },
    )
    assert st == 404

    # 400 invalid inputs (zero span, out-of-bounds, same-panel overlap, direction mismatch, bool)
    for bad in (
        {"first": {"panel_id": pa, "start_param": 0.2, "end_param": 0.2}, "second": {"panel_id": pb, "start_param": 0.1, "end_param": 0.3}},
        {"first": {"panel_id": pa, "start_param": -0.1, "end_param": 0.2}, "second": {"panel_id": pb, "start_param": 0.1, "end_param": 0.3}},
        {"first": {"panel_id": pa, "start_param": 0.1, "end_param": 0.3}, "second": {"panel_id": pa, "start_param": 0.2, "end_param": 0.4}},
        {"first": {"panel_id": pa, "start_param": 0.4, "end_param": 0.1, "direction": True}, "second": {"panel_id": pb, "start_param": 0.1, "end_param": 0.3}},
        {"first": {"panel_id": pa, "start_param": True, "end_param": 0.3}, "second": {"panel_id": pb, "start_param": 0.1, "end_param": 0.3}},
    ):
        st, _, _ = _http_request(
            f"{base}/api/sessions/{sid}/seams",
            method="POST",
            json_body=bad,
        )
        assert st == 400

    # Valid POST /api/sessions/<id>/seams -> 201
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/seams",
        method="POST",
        json_body={
            "first": {"panel_id": pa, "start_param": 0.05, "end_param": 0.25, "direction": True},
            "second": {"panel_id": pb, "start_param": 0.45, "end_param": 0.25, "direction": False},
            "name": "custom_shoulder_baste",
            "fold_angle": 150,
            "fold_strength": 6,
            "is_turned": True,
        },
    )
    assert st == 201
    created = json.loads(body.decode("utf-8"))
    new_id = created["created_seam_id"]
    assert new_id.startswith("manual_seam_")
    assert created["summary"]["seam_interval_count"] == init_seam_count + 1
    assert created["summary"]["seam_count"] == init_seam_count + 1

    created_seam = next(s for s in created["view"]["seams"] if s["seam_id"] == new_id)
    assert created_seam["name"] == "custom_shoulder_baste"
    assert created_seam["evidence"] == ["human_added"]
    assert created_seam["confidence"] == 1.0
    assert created_seam["fold"] == {"angle": 150, "strength": 6, "is_turned": True}
    assert created_seam["first"]["is_internal"] is False
    assert created_seam["second"]["is_internal"] is False

    # Exported CLO PatternJSON contains the new seam cleanly
    st, _, body = _http_request(f"{base}/api/sessions/{sid}/export/clo-json")
    assert st == 200
    exported = json.loads(body.decode("utf-8"))
    _assert_clo_seam_invariants(exported)
    assert any(grp["Name"] == "custom_shoulder_baste" for grp in exported["SeamLinePairGroupList"])


def test_preview_3d_input_validation(v2_server, tmp_path: Path) -> None:
    server, _ = v2_server
    base = server.base_url
    top_dxf = build_top_dxf(tmp_path / "p3d_val_top.dxf")

    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top"},
    )
    assert st == 200
    sid = json.loads(body.decode("utf-8"))["session_id"]

    # 404 on unknown session
    st, _, _ = _http_request(f"{base}/api/sessions/no_such_session/preview-3d")
    assert st == 404

    # 400 on invalid num_steps / gravity_enabled / unknown keys
    for bad in (
        {"num_steps": True},
        {"num_steps": -1},
        {"num_steps": 201},
        {"num_steps": "24"},
        {"gravity_enabled": "yes"},
        {"gravity_enabled": 1},
        {"unknown_opt": 123},
    ):
        st, _, _ = _http_request(
            f"{base}/api/sessions/{sid}/preview-3d",
            method="POST",
            json_body=bad,
        )
        assert st == 400

    st, _, _ = _http_request(f"{base}/api/sessions/{sid}/preview-3d?num_steps=notint")
    assert st == 400
    st, _, _ = _http_request(f"{base}/api/sessions/{sid}/preview-3d?num_steps=999")
    assert st == 400
    st, _, _ = _http_request(f"{base}/api/sessions/{sid}/preview-3d?gravity_enabled=maybe")
    assert st == 400


def test_preview_3d_real_simulation(v2_server, tmp_path: Path) -> None:
    server, _ = v2_server
    base = server.base_url
    top_dxf = build_top_dxf(tmp_path / "p3d_real_top.dxf")

    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top"},
    )
    assert st == 200
    sess = json.loads(body.decode("utf-8"))
    sid = sess["session_id"]
    seam_ui_by_id = {s["seam_id"]: s for s in sess["view"]["seams"]}

    # GET default preview-3d
    st, _, body = _http_request(f"{base}/api/sessions/{sid}/preview-3d")
    assert st == 200
    p3d = json.loads(body.decode("utf-8"))
    assert p3d["session_id"] == sid
    assert p3d["revision"] == sess["revision"]
    assert "sim_metrics" in p3d
    assert p3d["sim_metrics"]["vertex_count"] > 0
    assert p3d["sim_metrics"]["triangle_count"] > 0
    assert p3d["sim_metrics"]["exploded"] is False
    assert isinstance(p3d["avatar_primitives"], list) and len(p3d["avatar_primitives"]) > 0
    assert len(p3d["panels"]) == sess["summary"]["panel_count"]
    for pan in p3d["panels"]:
        n_verts = len(pan["vertices"])
        assert n_verts >= 3
        assert len(pan["triangles"]) >= 1
        for i0, i1, i2 in pan["triangles"]:
            assert 0 <= i0 < n_verts
            assert 0 <= i1 < n_verts
            assert 0 <= i2 < n_verts

    assert len(p3d["seams_3d"]) > 0
    for s3d in p3d["seams_3d"]:
        assert s3d["tag"].startswith("S")
        assert s3d["color"].startswith("#")
        if s3d["seam_id"] in seam_ui_by_id:
            assert s3d["tag"] == seam_ui_by_id[s3d["seam_id"]]["tag"]
            assert s3d["color"] == seam_ui_by_id[s3d["seam_id"]]["color"]

    # POST custom num_steps and gravity_enabled=False
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/preview-3d",
        method="POST",
        json_body={"num_steps": 10, "gravity_enabled": False},
    )
    assert st == 200
    p3d_nograv = json.loads(body.decode("utf-8"))
    assert p3d_nograv["session_id"] == sid
    assert len(p3d_nograv["panels"]) == sess["summary"]["panel_count"]


def test_batch_endpoints_sync_async_and_clo_guard(v2_server, tmp_path: Path) -> None:
    server, _ = v2_server
    base = server.base_url

    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    build_top_dxf(in_dir / "garment_top.dxf")
    build_pants_dxf(in_dir / "garment_pants.dxf")
    out_dir_sync = tmp_path / "batch_out_sync"
    out_dir_async = tmp_path / "batch_out_async"

    # Validation 400: missing/invalid dirs, read-only CLO guard, bad bools
    for bad in (
        {"input_dir": str(tmp_path / "nonexistent"), "output_dir": str(out_dir_sync)},
        {"input_dir": str(in_dir), "output_dir": CLO_READONLY_PATH},
        {"input_dir": str(in_dir), "output_dir": str(Path(CLO_READONLY_PATH) / "sub")},
        {"input_dir": str(in_dir), "output_dir": str(out_dir_sync), "background": "yes"},
        {"input_dir": str(in_dir), "output_dir": str(out_dir_sync), "recursive": 1},
        {"input_dir": str(in_dir), "output_dir": str(out_dir_sync), "unknown": 1},
    ):
        st, _, _ = _http_request(f"{base}/api/batch", method="POST", json_body=bad)
        assert st == 400

    # Sync batch -> 200
    st, _, body = _http_request(
        f"{base}/api/batch",
        method="POST",
        json_body={
            "input_dir": str(in_dir),
            "output_dir": str(out_dir_sync),
            "category": "auto",
            "mode": "rules",
            "auto_repair": True,
            "recursive": False,
            "render_diagnostic": False,
            "background": False,
        },
    )
    assert st == 200
    sync_job = json.loads(body.decode("utf-8"))
    assert sync_job["status"] == "succeeded"
    assert sync_job["summary"]["total_files"] == 2
    assert sync_job["summary"]["succeeded"] == 2
    assert sync_job["summary"]["failed"] == 0
    assert (out_dir_sync / "batch_summary.json").is_file()

    # Async batch -> 202 + poll GET /api/batch/<job_id>
    st, _, body = _http_request(
        f"{base}/api/batch",
        method="POST",
        json_body={
            "input_dir": str(in_dir),
            "output_dir": str(out_dir_async),
            "background": True,
        },
    )
    assert st == 202
    async_job = json.loads(body.decode("utf-8"))
    jid = async_job["job_id"]
    final_job = async_job
    for _ in range(80):
        st, _, b = _http_request(f"{base}/api/batch/{jid}")
        assert st == 200
        final_job = json.loads(b.decode("utf-8"))
        if final_job["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    assert final_job["status"] == "succeeded"
    assert final_job["summary"]["succeeded"] == 2

    # GET /api/batch lists both jobs
    st, _, body = _http_request(f"{base}/api/batch")
    assert st == 200
    jobs_list = json.loads(body.decode("utf-8"))["jobs"]
    assert len(jobs_list) >= 2
    assert any(j["job_id"] == jid for j in jobs_list)

    # 404 unknown batch job
    st, _, _ = _http_request(f"{base}/api/batch/does_not_exist")
    assert st == 404


def test_clo_live_sync_push_and_status_protocol(v2_server, tmp_path: Path) -> None:
    server, bridge_dir = v2_server
    base = server.base_url
    top_dxf = build_top_dxf(tmp_path / "push_top.dxf")

    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top"},
    )
    assert st == 200
    sess = json.loads(body.decode("utf-8"))
    sid = sess["session_id"]

    # Initial status: watcher inactive, 0 pending/processed
    st, _, body = _http_request(f"{base}/api/clo-bridge/status")
    assert st == 200
    st_init = json.loads(body.decode("utf-8"))
    assert Path(st_init["bridge_dir"]).resolve() == bridge_dir.resolve()
    assert st_init["watcher_active"] is False
    assert st_init["pending_jobs"] == 0
    assert st_init["processed_jobs"] == 0
    assert st_init["latest_ack"] is None

    # Read-only CLO path guard on both GET status and POST push-to-clo
    st, _, _ = _http_request(
        f"{base}/api/clo-bridge/status?bridge_dir={quote(CLO_READONLY_PATH, safe='')}"
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/push-to-clo",
        method="POST",
        json_body={"bridge_dir": CLO_READONLY_PATH},
    )
    assert st == 400

    # Validation 400 / 404
    for bad in (
        {"simulate_steps": True},
        {"simulate_steps": -5},
        {"simulate_steps": 10001},
        {"allow_append": "no"},
        {"unknown_field": 1},
    ):
        st, _, _ = _http_request(
            f"{base}/api/sessions/{sid}/push-to-clo",
            method="POST",
            json_body=bad,
        )
        assert st == 400
    st, _, _ = _http_request(f"{base}/api/sessions/unknown_sess/push-to-clo", method="POST", json_body={})
    assert st == 404

    # Push session to CLO live-sync inbox
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/push-to-clo",
        method="POST",
        json_body={"simulate_steps": 40, "allow_append": False},
    )
    assert st == 200
    pushed = json.loads(body.decode("utf-8"))
    assert pushed["status"] == "queued"
    assert pushed["session_id"] == sid
    assert re.match(r"^sync_\d{8}T\d{6}_[0-9a-f]{6}$", pushed["job_id"])

    pat_path = Path(pushed["pattern_json_path"])
    job_path = Path(pushed["job_json_path"])
    assert pat_path.is_file()
    assert job_path.is_file()

    job_obj = json.loads(job_path.read_text(encoding="utf-8"))
    assert job_obj["schema_version"] == "1.0.0"
    assert job_obj["job_id"] == pushed["job_id"]
    assert job_obj["session_id"] == sid
    assert job_obj["source_name"] == "push_top.dxf"
    assert job_obj["pattern_json_filename"] == pat_path.name
    assert job_obj["simulate_steps"] == 40
    assert job_obj["allow_append"] is False

    pat_obj = json.loads(pat_path.read_text(encoding="utf-8"))
    assert "PatternList" in pat_obj and "SeamLinePairGroupList" in pat_obj

    # Status reflects pending_jobs == 1
    st, _, body = _http_request(f"{base}/api/clo-bridge/status")
    assert st == 200
    assert json.loads(body.decode("utf-8"))["pending_jobs"] == 1

    # Fresh heartbeat -> watcher_active=True; processed acks -> latest_ack ordered by processed_at_utc
    bridge_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = bridge_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    (bridge_dir / "heartbeat.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "pid": 9999,
                "status": "watching",
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "poll_count": 3,
            }
        ),
        encoding="utf-8",
    )
    (proc_dir / "job_older.ack.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "job_id": "job_older",
                "status": "succeeded",
                "processed_at_utc": "2026-12-25T07:00:00+00:00",
                "pattern_count": 5,
                "seam_group_count": 8,
                "simulated_steps": 50,
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    (proc_dir / "job_newer.ack.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "job_id": "job_newer",
                "status": "succeeded",
                "processed_at_utc": "2026-12-25T08:00:00+00:00",
                "pattern_count": 5,
                "seam_group_count": 9,
                "simulated_steps": 40,
                "error": None,
            }
        ),
        encoding="utf-8",
    )

    st, _, body = _http_request(f"{base}/api/clo-bridge/status")
    assert st == 200
    st_active = json.loads(body.decode("utf-8"))
    assert st_active["watcher_active"] is True
    assert st_active["processed_jobs"] == 2
    assert st_active["latest_ack"]["job_id"] == "job_newer"

    # Stale heartbeat (> 10s ago) -> watcher_active=False
    stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    (bridge_dir / "heartbeat.json").write_text(
        json.dumps({"schema_version": "1.0.0", "updated_at_utc": stale_ts}),
        encoding="utf-8",
    )
    st, _, body = _http_request(f"{base}/api/clo-bridge/status")
    assert st == 200
    assert json.loads(body.decode("utf-8"))["watcher_active"] is False


def test_torch_absent_graceful_retrain_503_guard(tmp_path: Path, monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _block_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    # Block ONLY torch / torch.* (do NOT patch RetrainJobManager or block core_engine.ml.retrain)
    monkeypatch.setattr(builtins, "__import__", _block_torch)
    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
    )
    server = create_server(host="127.0.0.1", port=0, store=store)
    assert server.retrain_manager is None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        st, _, body = _http_request(f"{server.base_url}/api/ml/status")
        assert st == 200
        ml_st = json.loads(body.decode("utf-8"))
        assert ml_st["retrain_available"] is False

        st, _, body = _http_request(
            f"{server.base_url}/api/ml/retrain",
            method="POST",
            json_body={"mode": "feedback", "epochs": 2, "background": False},
        )
        assert st == 503
        err_obj = json.loads(body.decode("utf-8"))
        assert err_obj["code"] == "retrain_unavailable"

        st, _, body = _http_request(f"{server.base_url}/api/ml/retrain/fakejob123")
        assert st == 503
        err_obj2 = json.loads(body.decode("utf-8"))
        assert err_obj2["code"] == "retrain_unavailable"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Verify fresh subprocess with ONLY torch blocked imports web_ui.server cleanly and sets retrain_manager=None
    blocker_code = (
        "import builtins, json, tempfile, threading\n"
        "from urllib.error import HTTPError\n"
        "from urllib.request import Request, urlopen\n"
        "real_imp = builtins.__import__\n"
        "def block_torch(name, *a, **kw):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "        raise ModuleNotFoundError('No module named torch')\n"
        "    return real_imp(name, *a, **kw)\n"
        "builtins.__import__ = block_torch\n"
        "import web_ui, web_ui.server as s\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    srv = s.create_server(host='127.0.0.1', port=0, storage_dir=td)\n"
        "    assert srv.retrain_manager is None\n"
        "    t = threading.Thread(target=srv.serve_forever, daemon=True)\n"
        "    t.start()\n"
        "    try:\n"
        "        with urlopen(srv.base_url + '/api/ml/status', timeout=10) as r:\n"
        "            assert r.status == 200\n"
        "            assert json.loads(r.read())['retrain_available'] is False\n"
        "        req = Request(srv.base_url + '/api/ml/retrain', data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')\n"
        "        try:\n"
        "            urlopen(req, timeout=10)\n"
        "            raise AssertionError('Expected HTTP 503')\n"
        "        except HTTPError as e:\n"
        "            assert e.code == 503\n"
        "            assert json.loads(e.read())['code'] == 'retrain_unavailable'\n"
        "    finally:\n"
        "        srv.shutdown(); srv.server_close(); t.join(timeout=5)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", blocker_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
