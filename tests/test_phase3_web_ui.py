"""
Integration & API tests for the Phase 3 Local Interactive Visual Inspector &
Human-in-the-Loop Garment Editor (`web_ui/`).

Starts the real stdlib ThreadingHTTPServer on an ephemeral port (`port=0`)
and exercises all REST endpoints via `urllib.request`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from tests.fixtures import (
    CURVED_UNSEEN_JSON_PATH,
    build_top_dxf,
    load_curved_unseen_pattern_json,
)
from web_ui import SessionStore, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"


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
        with urlopen(req, timeout=15) as resp:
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
def live_server(tmp_path: Path):
    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
    )
    server = create_server(host="127.0.0.1", port=0, store=store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_health_index_and_110_arrangement_points(live_server) -> None:
    base = live_server.base_url

    # Static offline SPA
    status, headers, body = _http_request(f"{base}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf-8")
    assert "CLO Auto-Sewing Workbench" in html
    assert "https://cdn." not in html
    assert "fonts.googleapis" not in html

    # Health endpoint
    status, _, body = _http_request(f"{base}/api/health")
    assert status == 200
    health = json.loads(body.decode("utf-8"))
    assert health["status"] == "ok"

    # 110 CLO avatar arrangement points
    status, _, body = _http_request(f"{base}/api/arrangement-points")
    assert status == 200
    pts = json.loads(body.decode("utf-8"))
    assert pts["count"] == 110
    assert len(pts["names"]) == 110
    assert len(pts["points"]) == 110
    for expected in ("Body_Front_Center_3", "Arm_Outside_2_L", "Neck_Collar", "Leg_Skirt_Front"):
        assert expected in pts["names"]


def test_analyze_file_path_dxf_and_session_fetch(live_server, tmp_path: Path) -> None:
    base = live_server.base_url
    dxf_path = build_top_dxf(tmp_path / "tshirt_top.dxf")

    status, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(dxf_path), "category": "auto"},
    )
    assert status == 200
    payload = json.loads(body.decode("utf-8"))

    sid = payload["session_id"]
    assert payload["source_name"] == "tshirt_top.dxf"
    assert payload["category"] == "top"
    assert payload["lossless_mode"] is False
    assert payload["summary"]["panel_count"] == 5
    assert payload["summary"]["seam_interval_count"] > 0
    assert "panels" in payload["triage"]
    assert "seams" in payload["triage"]

    panels = payload["view"]["panels"]
    seams = payload["view"]["seams"]
    assert len(panels) == 5
    assert len(seams) == payload["summary"]["seam_interval_count"]
    for p in panels:
        assert len(p["outline"]) >= 3
        assert p["arrangement"] is not None
        assert p["arrangement"]["target_point_name"]
    for s in seams:
        assert s["tag"].startswith("S")
        assert len(s["first"]["points"]) >= 2
        assert len(s["second"]["points"]) >= 2

    # GET /api/sessions/<id>
    status2, _, body2 = _http_request(f"{base}/api/sessions/{sid}")
    assert status2 == 200
    fetched = json.loads(body2.decode("utf-8"))
    assert fetched["session_id"] == sid
    assert fetched["summary"]["panel_count"] == 5

    # Disk persistence verified
    sdir = live_server.store.storage_dir / sid
    for fname in ("meta.json", "pattern.json", "assembly.json", "report.json"):
        assert (sdir / fname).is_file()


def test_base64_upload_lossless_edits_and_export(live_server, tmp_path: Path) -> None:
    base = live_server.base_url
    raw_bytes = CURVED_UNSEEN_JSON_PATH.read_bytes()
    original_clo = load_curved_unseen_pattern_json()
    b64_str = base64.b64encode(raw_bytes).decode("ascii")

    # 1. Analyze via base64 JSON upload
    status, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={
            "filename": "curved_unseen_garment.json",
            "content_base64": b64_str,
            "category": "auto",
        },
    )
    assert status == 200
    session = json.loads(body.decode("utf-8"))
    sid = session["session_id"]
    assert session["lossless_mode"] is True
    assert session["revision"] == 1
    assert len(session["view"]["panels"]) == len(original_clo["PatternList"])
    assert len(session["view"]["seams"]) > 0

    # 2. PATCH panel arrangement override
    target_panel = session["view"]["panels"][0]
    pid = target_panel["panel_id"]
    status, _, body = _http_request(
        f"{base}/api/sessions/{sid}/panels/{quote(pid, safe='')}",
        method="PATCH",
        json_body={
            "semantic_role": "yoke_front",
            "side": "left",
            "target_point_name": "Shoulder_L",
            "shape_style": "Flat",
            "orientation_deg": 45,
        },
    )
    assert status == 200
    updated = json.loads(body.decode("utf-8"))
    assert updated["revision"] == 2
    patched_panel = next(p for p in updated["view"]["panels"] if p["panel_id"] == pid)
    assert patched_panel["semantic_role"] == "yoke_front"
    assert patched_panel["side"] == "left"
    assert patched_panel["arrangement"]["target_point_name"] == "Shoulder_L"
    assert patched_panel["arrangement"]["shape_style"] == "Flat"
    assert patched_panel["arrangement"]["orientation_deg"] == 45
    assert patched_panel["arrangement"]["confidence"] == 1.0

    # 3. PATCH seam direction flip + fold angle edit
    target_seam = updated["view"]["seams"][0]
    seam_id = target_seam["seam_id"]
    orig_dir = target_seam["second"]["direction"]
    orig_start = target_seam["second"]["start_param"]
    orig_end = target_seam["second"]["end_param"]

    status, _, body = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={"flip_second_direction": True, "fold_angle": 90},
    )
    assert status == 200
    after_seam_edit = json.loads(body.decode("utf-8"))
    assert after_seam_edit["revision"] == 3
    edited_seam = next(s for s in after_seam_edit["view"]["seams"] if s["seam_id"] == seam_id)
    assert edited_seam["second"]["direction"] is (not orig_dir)
    assert edited_seam["second"]["start_param"] == pytest.approx(orig_end, abs=1e-6)
    assert edited_seam["second"]["end_param"] == pytest.approx(orig_start, abs=1e-6)
    assert edited_seam["fold"]["angle"] == 90

    # 4. Download lossless CLO PatternJSON and verify edits + untouched geometry
    status, headers, body = _http_request(f"{base}/api/sessions/{sid}/export/clo-json")
    assert status == 200
    cd = headers.get("Content-Disposition", "")
    assert "attachment;" in cd
    assert "_autosew_pattern.json" in cd

    exported = json.loads(body.decode("utf-8"))
    _assert_clo_seam_invariants(exported)

    # Lossless guarantee: ShapeInfo, NotchList, InternalLineList, FabricList identical verbatim
    assert exported["FabricList"] == original_clo["FabricList"]
    assert len(exported["PatternList"]) == len(original_clo["PatternList"])
    for exp_pat, orig_pat in zip(exported["PatternList"], original_clo["PatternList"]):
        assert exp_pat["ShapeInfo"] == orig_pat["ShapeInfo"]
        assert exp_pat["NotchList"] == orig_pat["NotchList"]
        assert exp_pat["InternalLineList"] == orig_pat["InternalLineList"]

    # Panel arrangement edit reflected in CLO PatternJSON
    exp_first_pat = exported["PatternList"][0]
    assert exp_first_pat["ArrangementPointDataMap"]["PointName"] == "Shoulder_L"
    assert exp_first_pat["ArrangementPointDataMap"]["fAngle"] == pytest.approx(45.0)

    # Seam direction flip + fold angle reflected in CLO PatternJSON
    first_group = exported["SeamLinePairGroupList"][0]
    assert first_group["FoldData"]["iAngle"] == 90
    first_pair_second = first_group["PairList"][0]["Second"]
    assert first_pair_second["Direction"] is (not orig_dir)
    assert first_pair_second["LengthParam"]["fStart"] == pytest.approx(orig_end, abs=1e-6)
    assert first_pair_second["LengthParam"]["fEnd"] == pytest.approx(orig_start, abs=1e-6)

    # Direct store disk export helper
    out_file = tmp_path / "exported_out.json"
    written = live_server.store.export_clo_json(sid, output_path=out_file)
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8")) == written

    # 5. PATCH seam delete
    count_before = len(after_seam_edit["view"]["seams"])
    status, _, body = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={"delete": True},
    )
    assert status == 200
    after_delete = json.loads(body.decode("utf-8"))
    assert len(after_delete["view"]["seams"]) == count_before - 1
    assert all(s["seam_id"] != seam_id for s in after_delete["view"]["seams"])

    status, _, body = _http_request(f"{base}/api/sessions/{sid}/export/clo-json")
    assert status == 200
    exported_after_del = json.loads(body.decode("utf-8"))
    _assert_clo_seam_invariants(exported_after_del)
    assert len(exported_after_del["SeamLinePairGroupList"]) < len(exported["SeamLinePairGroupList"])


def test_raw_binary_upload_and_open_file_preload(live_server, tmp_path: Path) -> None:
    base = live_server.base_url
    dxf_path = build_top_dxf(tmp_path / "raw_upload_top.dxf")
    raw_bytes = dxf_path.read_bytes()

    status, _, body = _http_request(
        f"{base}/api/analyze?category=top",
        method="POST",
        raw_body=raw_bytes,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Filename": "raw_upload_top.dxf",
        },
    )
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert data["source_name"] == "raw_upload_top.dxf"
    assert data["summary"]["panel_count"] == 5

    # Preloaded server via open_file
    preload_server = create_server(
        host="127.0.0.1",
        port=0,
        storage_dir=tmp_path / "preload_sessions",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
        open_file=dxf_path,
        category="top",
    )
    t = threading.Thread(target=preload_server.serve_forever, daemon=True)
    t.start()
    try:
        st, _, b = _http_request(f"{preload_server.base_url}/api/health")
        assert st == 200
        h = json.loads(b.decode("utf-8"))
        assert h["initial_session_id"] is not None
        st2, _, b2 = _http_request(
            f"{preload_server.base_url}/api/sessions/{h['initial_session_id']}"
        )
        assert st2 == 200
        assert json.loads(b2.decode("utf-8"))["summary"]["panel_count"] == 5
    finally:
        preload_server.shutdown()
        preload_server.server_close()
        t.join(timeout=5)


def test_error_handling_404_and_400_with_atomic_rollback(live_server, tmp_path: Path) -> None:
    base = live_server.base_url

    # 404 unknown session / route
    st, _, _ = _http_request(f"{base}/api/sessions/does_not_exist")
    assert st == 404
    st, _, _ = _http_request(f"{base}/api/sessions/does_not_exist/export/clo-json")
    assert st == 404
    st, _, _ = _http_request(f"{base}/api/unknown-endpoint")
    assert st == 404

    # 400 invalid analyze payloads
    st, _, _ = _http_request(f"{base}/api/analyze", method="POST", raw_body=b"{not-json", headers={"Content-Type": "application/json"})
    assert st == 400
    st, _, _ = _http_request(f"{base}/api/analyze", method="POST", json_body={})
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(tmp_path / "missing.dxf")},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"filename": "bad.exe", "content_base64": base64.b64encode(b"abc").decode("ascii")},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"filename": "bad.json", "content_base64": "!!!not-base64!!!"},
    )
    assert st == 400

    # Create a real session to test PATCH 404 & 400 + atomic rollback
    dxf_path = build_top_dxf(tmp_path / "err_test.dxf")
    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(dxf_path), "category": "top"},
    )
    assert st == 200
    sess = json.loads(body.decode("utf-8"))
    sid = sess["session_id"]
    pid = sess["view"]["panels"][0]["panel_id"]
    orig_arr = sess["view"]["panels"][0]["arrangement"]["target_point_name"]
    seam_id = sess["view"]["seams"][0]["seam_id"]
    orig_fold = sess["view"]["seams"][0]["fold"]["angle"]

    # 404 unknown panel / seam
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/panels/no_such_panel",
        method="PATCH",
        json_body={"side": "left"},
    )
    assert st == 404
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/seams/no_such_seam",
        method="PATCH",
        json_body={"flip_second_direction": True},
    )
    assert st == 404

    # 400 invalid arrangement point name (not in 110 CLO points)
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/panels/{quote(pid, safe='')}",
        method="PATCH",
        json_body={"target_point_name": "Invalid_CLO_Point_XYZ"},
    )
    assert st == 400

    # 400 invalid shape_style & orientation
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/panels/{quote(pid, safe='')}",
        method="PATCH",
        json_body={"shape_style": "Triangular"},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/panels/{quote(pid, safe='')}",
        method="PATCH",
        json_body={"orientation_deg": "ninety"},
    )
    assert st == 400

    # 400 invalid fold_angle & non-boolean flip
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={"fold_angle": 999},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={"flip_second_direction": "yes"},
    )
    assert st == 400

    # Verify atomic rollback: state untouched after failed PATCH calls
    st, _, body = _http_request(f"{base}/api/sessions/{sid}")
    assert st == 200
    after = json.loads(body.decode("utf-8"))
    assert after["revision"] == 1
    assert after["view"]["panels"][0]["arrangement"]["target_point_name"] == orig_arr
    assert after["view"]["seams"][0]["fold"]["angle"] == orig_fold
