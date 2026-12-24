"""
Integration & REST API tests for Phase 5 Web UI (`web_ui/`):
  - Mode Selector (`rules`, `neural`, mocked `ollama`) & `POST /api/analyze`
  - Live `physics_audit` repair endpoint (`POST /api/sessions/<id>/repair`)
  - Active-learning feedback store (`POST /api/sessions/<id>/feedback`)
  - Retrain orchestrator & concurrency guard (`POST /api/ml/retrain`, `GET /api/ml/retrain/<job_id>`, `GET /api/ml/status`)
  - Persistent config (`GET /api/config`, `PUT /api/config`) with allowlist + mode sync
  - Static HTML zero-CDN and UI control checks
  - CLI `web_ui.server:main` arg parsing & server isolation
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from core_engine.config import AutosewConfig, save_config
from core_engine.ml.retrain import RetrainJobManager
from tests.fixtures import build_pants_dxf, build_top_dxf
from web_ui import SessionStore, create_server
from web_ui.server import _build_arg_parser

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"
MODELS_DIR = REPO_ROOT / "models"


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


@pytest.fixture()
def isolated_server(tmp_path: Path):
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
        yield server, cfg_path, fb_path, out_models
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_html_zero_cdn_and_phase5_controls(isolated_server) -> None:
    server, _, _, _ = isolated_server
    status, headers, body = _http_request(f"{server.base_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf-8")

    # Preserve Phase 3 brand and zero external CDN/font URLs
    assert "CLO Auto-Sewing Workbench" in html
    html_no_svg_ns = html.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in html_no_svg_ns
    assert "http://" not in html_no_svg_ns
    assert "https://cdn." not in html
    assert "fonts.googleapis" not in html

    # Phase 5 Mode Selector, Physics Repair Panel, and Active-Learning UI controls
    for required_token in (
        'id="mode-select"',
        'id="chk-auto-repair"',
        'id="btn-save-config"',
        'id="physics-badge"',
        'id="physics-scores"',
        'id="btn-run-repair"',
        'id="feedback-notes"',
        'id="btn-save-feedback"',
        "Save Correction to Feedback Store",
        'id="btn-retrain"',
        "Retrain Models",
        "/api/config",
        "/api/ml/retrain",
    ):
        assert required_token in html


def test_session_store_relative_paths_and_test_isolation(tmp_path: Path, monkeypatch) -> None:
    # Even if CWD is outside the repo, relative feedback/config paths resolve against repo_root
    outside_cwd = tmp_path / "elsewhere"
    outside_cwd.mkdir()
    monkeypatch.chdir(outside_cwd)

    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        arrangement_list_path="phase0_output/arrangement_list.json",
    )
    assert store.arrangement_list_path == (REPO_ROOT / "phase0_output" / "arrangement_list.json").resolve()
    # Custom storage_dir must default feedback_jsonl_path inside storage_dir, never repo data/feedback
    expected_fb = (tmp_path / "sessions" / "feedback" / "corrections.jsonl").resolve()
    assert store.feedback_jsonl_path == expected_fb
    assert store.feedback_store is not None
    assert store.feedback_store.jsonl_path == expected_fb

    rel_store = SessionStore(
        storage_dir=tmp_path / "sessions2",
        feedback_jsonl_path="data/feedback/custom_rel.jsonl",
        config_path="autosew_config.json",
    )
    assert rel_store.feedback_jsonl_path == (REPO_ROOT / "data" / "feedback" / "custom_rel.jsonl").resolve()
    assert rel_store.config_path == (REPO_ROOT / "autosew_config.json").resolve()


def test_analyze_modes_rules_neural_and_mocked_ollama(
    isolated_server,
    tmp_path: Path,
    monkeypatch,
) -> None:
    server, cfg_path, _, _ = isolated_server
    base = server.base_url
    top_dxf = build_top_dxf(tmp_path / "mode_top.dxf")

    # 1. Rules mode
    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top", "mode": "rules"},
    )
    assert st == 200
    rules_payload = json.loads(body.decode("utf-8"))
    assert rules_payload["mode"] == "rules"
    assert rules_payload["vlm_provider"] == "rules"
    assert rules_payload["seam_scorer"] == "rules"
    assert rules_payload["neural"] is False
    assert rules_payload["auto_repair"] is True
    assert rules_payload["feedback_count"] == 0

    # 2. Neural mode (ONNX EdgeSeamGNN + PanelRoleNet)
    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top", "mode": "neural"},
    )
    assert st == 200
    neural_payload = json.loads(body.decode("utf-8"))
    assert neural_payload["mode"] == "neural"
    assert neural_payload["vlm_provider"] == "neural"
    assert neural_payload["seam_scorer"] == "onnx"
    assert neural_payload["neural"] is True
    nmu = neural_payload["neural_models_used"]
    assert nmu["seam_gnn_onnx_used"] is True
    assert nmu["panel_role_onnx_used"] is True
    assert nmu["neuro_symbolic_fusion"] is True

    # 3. Raw upload with query params (neural + no auto_repair)
    st, _, body = _http_request(
        f"{base}/api/analyze?category=top&mode=neural&auto_repair=false",
        method="POST",
        raw_body=top_dxf.read_bytes(),
        headers={"Content-Type": "application/octet-stream", "X-Filename": "raw_neural.dxf"},
    )
    assert st == 200
    raw_payload = json.loads(body.decode("utf-8"))
    assert raw_payload["mode"] == "neural"
    assert raw_payload["auto_repair"] is False
    assert raw_payload["physics_audit"]["enabled"] is False

    # 4. Ollama mode with config forwarding verified via mocked transport
    save_config(
        AutosewConfig(
            mode="ollama",
            vlm_provider="ollama",
            seam_scorer="rules",
            neural=False,
            ollama_base_url="http://127.0.0.1:11434/v1",
            ollama_model="qwen2.5vl:7b",
            ollama_keep_alive="5m",
        ),
        config_path=cfg_path,
    )
    monkeypatch.delenv("CLO_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_KEEP_ALIVE", raising=False)

    captured: List[Dict[str, Any]] = []

    def _fake_ollama_post(
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_sec: int,
    ) -> Dict[str, Any]:
        captured.append({"url": url, "payload": dict(payload), "timeout_sec": timeout_sec})
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "garment_category_hint": "top",
                                "panels": [],
                            }
                        )
                    }
                }
            ]
        }

    import core_engine.semantics.vlm_providers as vlm_mod

    monkeypatch.setattr(vlm_mod, "_default_json_post", _fake_ollama_post)

    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top", "mode": "ollama"},
    )
    assert st == 200
    ollama_payload = json.loads(body.decode("utf-8"))
    assert ollama_payload["mode"] == "ollama"
    assert ollama_payload["vlm_provider"] == "ollama"
    assert len(captured) == 1
    assert captured[0]["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured[0]["payload"]["model"] == "qwen2.5vl:7b"
    assert captured[0]["payload"].get("keep_alive") == "5m"
    # Env vars must be restored cleanly after ollama_env_context
    assert "CLO_OLLAMA_BASE_URL" not in os.environ

    # Validation 400 on bad types
    st, _, _ = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "neural": "yes"},
    )
    assert st == 400


def test_physics_repair_endpoint_preserves_before_score(isolated_server, tmp_path: Path) -> None:
    server, _, _, _ = isolated_server
    base = server.base_url
    pants_dxf = build_pants_dxf(tmp_path / "repair_pants.dxf")

    # Analyze with auto_repair=False
    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={
            "file_path": str(pants_dxf),
            "category": "bottom",
            "mode": "rules",
            "auto_repair": False,
        },
    )
    assert st == 200
    sess = json.loads(body.decode("utf-8"))
    sid = sess["session_id"]
    assert sess["physics_audit"]["enabled"] is False
    seam_id = sess["view"]["seams"][0]["seam_id"]

    # Induce a seam twist via PATCH so repair_session has tangible work to fix
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={"flip_second_direction": True},
    )
    assert st == 200
    twisted = json.loads(body.decode("utf-8"))
    orig_before = twisted["physics_audit"]["before_score"]
    twisted_after = twisted["physics_audit"]["after_score"]
    rev_before_repair = twisted["revision"]

    # Run POST /api/sessions/<id>/repair
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/repair",
        method="POST",
        json_body={},
    )
    assert st == 200
    repaired = json.loads(body.decode("utf-8"))
    assert repaired["revision"] == rev_before_repair + 1
    assert repaired["auto_repair"] is True
    pa = repaired["physics_audit"]
    assert pa["enabled"] is True
    assert pa["before_score"] == pytest.approx(orig_before, abs=1e-4)
    assert pa["after_score"] >= twisted_after
    assert len(pa["repairs_applied"]) >= 1

    # Second repair preserves before_score and accumulates repairs_applied cleanly
    st, _, body = _http_request(f"{base}/api/sessions/{sid}/repair", method="POST")
    assert st == 200
    repaired2 = json.loads(body.decode("utf-8"))
    assert repaired2["physics_audit"]["before_score"] == pytest.approx(orig_before, abs=1e-4)
    assert len(repaired2["physics_audit"]["repairs_applied"]) >= len(pa["repairs_applied"])

    # 404 on unknown session
    st, _, _ = _http_request(f"{base}/api/sessions/nonexistent/repair", method="POST")
    assert st == 404


def test_feedback_and_retrain_flow_with_409_guard(isolated_server, tmp_path: Path) -> None:
    server, _, fb_path, out_models = isolated_server
    base = server.base_url
    top_dxf = build_top_dxf(tmp_path / "feedback_top.dxf")

    st, _, body = _http_request(
        f"{base}/api/analyze",
        method="POST",
        json_body={"file_path": str(top_dxf), "category": "top", "mode": "rules"},
    )
    assert st == 200
    sess = json.loads(body.decode("utf-8"))
    sid = sess["session_id"]
    seam_id = sess["view"]["seams"][0]["seam_id"]

    # Apply human edit so feedback diff captures a real correction
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/seams/{quote(seam_id, safe='')}",
        method="PATCH",
        json_body={"flip_second_direction": True},
    )
    assert st == 200

    # Validation errors -> 400
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/feedback",
        method="POST",
        raw_body=b"{invalid",
        headers={"Content-Type": "application/json"},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/feedback",
        method="POST",
        json_body={"notes": 12345},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/sessions/{sid}/feedback",
        method="POST",
        json_body={"notes": "x" * 2001},
    )
    assert st == 400

    # Save valid feedback -> isolated strictly inside tmp_path
    st, _, body = _http_request(
        f"{base}/api/sessions/{sid}/feedback",
        method="POST",
        json_body={"notes": "Flipped sleeve seam direction"},
    )
    assert st == 200
    fb_resp = json.loads(body.decode("utf-8"))
    assert fb_resp["status"] == "ok"
    assert fb_resp["session_id"] == sid
    assert fb_resp["flipped_seams_count"] >= 1
    assert fb_resp["labeled_pairs_count"] > 0
    assert fb_resp["total_feedback_records"] == 1
    assert fb_path.is_file()

    # Session payload reflects live feedback_count
    st, _, body = _http_request(f"{base}/api/sessions/{sid}")
    assert st == 200
    assert json.loads(body.decode("utf-8"))["feedback_count"] == 1

    # Synchronous retrain exports ONNX cleanly into tmp_path out_models
    st, _, body = _http_request(
        f"{base}/api/ml/retrain",
        method="POST",
        json_body={"mode": "feedback", "epochs": 2, "background": False},
    )
    assert st == 200
    sync_job = json.loads(body.decode("utf-8"))
    assert sync_job["status"] == "succeeded"
    assert (out_models / "seam_gnn.onnx").is_file()
    assert sync_job["result"]["num_graphs"] >= 1

    # GET /api/ml/retrain/<job_id> & 404 unknown job
    st, _, body = _http_request(f"{base}/api/ml/retrain/{sync_job['job_id']}")
    assert st == 200
    assert json.loads(body.decode("utf-8"))["job_id"] == sync_job["job_id"]
    st, _, _ = _http_request(f"{base}/api/ml/retrain/missing_job")
    assert st == 404

    # GET /api/ml/status
    st, _, body = _http_request(f"{base}/api/ml/status")
    assert st == 200
    ml_status = json.loads(body.decode("utf-8"))
    assert ml_status["feedback_record_count"] == 1
    assert ml_status["models"]["seam_gnn_exists"] is True
    assert ml_status["models"]["panel_role_exists"] is True
    assert ml_status["latest_job"]["job_id"] == sync_job["job_id"]

    # Validation errors on POST /api/ml/retrain -> 400
    st, _, _ = _http_request(
        f"{base}/api/ml/retrain",
        method="POST",
        json_body={"mode": "invalid_mode"},
    )
    assert st == 400
    st, _, _ = _http_request(
        f"{base}/api/ml/retrain",
        method="POST",
        json_body={"epochs": 999},
    )
    assert st == 400


def test_retrain_409_conflict_when_job_running(tmp_path: Path, monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def _slow_retrain(**kwargs):
        started.set()
        release.wait(timeout=5.0)
        return {"status": "skipped", "reason": "test_mock"}

    import core_engine.ml.retrain as retrain_mod

    monkeypatch.setattr(retrain_mod, "retrain_from_feedback", _slow_retrain)

    fb_path = tmp_path / "fb.jsonl"
    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        feedback_jsonl_path=fb_path,
        config_path=tmp_path / "cfg.json",
    )
    mgr = RetrainJobManager(
        feedback_jsonl_path=fb_path,
        models_dir=MODELS_DIR,
        output_models_dir=tmp_path / "out",
    )
    server = create_server(host="127.0.0.1", port=0, store=store, retrain_manager=mgr)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        st, _, body = _http_request(
            f"{server.base_url}/api/ml/retrain",
            method="POST",
            json_body={"mode": "feedback", "epochs": 2, "background": True},
        )
        assert st == 202
        job1 = json.loads(body.decode("utf-8"))
        assert started.wait(timeout=3.0)

        # Concurrent request must receive 409 Conflict
        st2, _, body2 = _http_request(
            f"{server.base_url}/api/ml/retrain",
            method="POST",
            json_body={"mode": "feedback", "epochs": 2, "background": True},
        )
        assert st2 == 409
        err = json.loads(body2.decode("utf-8"))
        assert err["code"] == "retrain_in_progress"
        assert err["job_id"] == job1["job_id"]

        release.set()
        deadline = time.time() + 5.0
        final_job = None
        while time.time() < deadline:
            st3, _, body3 = _http_request(f"{server.base_url}/api/ml/retrain/{job1['job_id']}")
            assert st3 == 200
            final_job = json.loads(body3.decode("utf-8"))
            if final_job["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert final_job is not None and final_job["status"] == "skipped"
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_get_and_put_config_with_allowlist_and_mode_sync(isolated_server) -> None:
    server, cfg_path, _, _ = isolated_server
    base = server.base_url

    # GET /api/config returns valid defaults
    st, _, body = _http_request(f"{base}/api/config")
    assert st == 200
    cfg = json.loads(body.decode("utf-8"))
    assert cfg["mode"] == "rules"
    assert cfg["vlm_provider"] == "rules"
    assert cfg["seam_scorer"] == "rules"
    assert cfg["neural"] is False

    # PUT /api/config with mode="neural" syncs vlm_provider/seam_scorer/neural and writes cfg_path
    st, _, body = _http_request(
        f"{base}/api/config",
        method="PUT",
        json_body={"mode": "neural", "category": "top", "auto_repair": False},
    )
    assert st == 200
    updated = json.loads(body.decode("utf-8"))
    assert updated["mode"] == "neural"
    assert updated["vlm_provider"] == "neural"
    assert updated["seam_scorer"] == "onnx"
    assert updated["neural"] is True
    assert updated["category"] == "top"
    assert updated["auto_repair"] is False
    assert cfg_path.is_file()
    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted["mode"] == "neural"
    assert persisted["seam_scorer"] == "onnx"

    # Disallowed key (feedback_jsonl_path, web_ui_port, unknown) -> 400
    for bad_payload in (
        {"feedback_jsonl_path": "evil.jsonl"},
        {"web_ui_port": 9999},
        {"unknown_key": 1},
        {"mode": "bogus_mode"},
        {},
    ):
        st, _, _ = _http_request(
            f"{base}/api/config",
            method="PUT",
            json_body=bad_payload,
        )
        assert st == 400


def test_server_cli_parser_and_create_server_flags(tmp_path: Path) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--neural",
            "--seam-scorer",
            "onnx",
            "--no-auto-repair",
            "--config",
            str(tmp_path / "cfg.json"),
            "--feedback-jsonl",
            str(tmp_path / "fb.jsonl"),
        ]
    )
    assert args.neural is True
    assert args.seam_scorer == "onnx"
    assert args.auto_repair is False
    assert args.config == str(tmp_path / "cfg.json")
    assert args.feedback_jsonl == str(tmp_path / "fb.jsonl")

    dxf_path = build_top_dxf(tmp_path / "preload_neural.dxf")
    srv = create_server(
        host="127.0.0.1",
        port=0,
        storage_dir=tmp_path / "srv_sessions",
        open_file=dxf_path,
        category="top",
        neural=True,
        seam_scorer="onnx",
        auto_repair=False,
        config_path=tmp_path / "srv_cfg.json",
        feedback_jsonl_path=tmp_path / "srv_fb.jsonl",
    )
    try:
        assert srv.initial_session_id is not None
        sess = srv.store.get_session(srv.initial_session_id).to_payload()
        assert sess["mode"] == "neural"
        assert sess["seam_scorer"] == "onnx"
        assert sess["neural"] is True
        assert sess["auto_repair"] is False
        assert not (tmp_path / "srv_cfg.json").exists()
    finally:
        srv.server_close()


def test_put_config_ollama_updates_take_effect_without_restart(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """
    Regression test: `web_ui.server:main()` must NOT pin startup `CLO_OLLAMA_*`
    env vars around `serve_forever()`, so `PUT /api/config` updates to
    `ollama_model` / `ollama_base_url` take effect on subsequent `POST /api/analyze`
    calls without restarting the server.
    """
    import core_engine.semantics.vlm_providers as vlm_mod
    import web_ui.server as server_mod

    monkeypatch.delenv("CLO_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_KEEP_ALIVE", raising=False)

    cfg_path = tmp_path / "runtime_cfg.json"
    save_config(
        AutosewConfig(
            mode="ollama",
            vlm_provider="ollama",
            ollama_base_url="http://127.0.0.1:11434/v1",
            ollama_model="qwen2.5vl:7b",
            ollama_keep_alive="2m",
        ),
        config_path=cfg_path,
    )

    top_dxf = build_top_dxf(tmp_path / "ollama_hot_reload.dxf")
    captured: List[Dict[str, Any]] = []

    def _fake_ollama_post(
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_sec: int,
    ) -> Dict[str, Any]:
        captured.append({"url": url, "model": payload.get("model"), "keep_alive": payload.get("keep_alive")})
        return {"choices": [{"message": {"content": json.dumps({"garment_category_hint": "top", "panels": []})}}]}

    monkeypatch.setattr(vlm_mod, "_default_json_post", _fake_ollama_post)

    # Intercept serve_forever inside web_ui.server.main to run HTTP calls against the live main() server
    real_create_server = server_mod.create_server
    observed_env_inside_serve: Dict[str, Optional[str]] = {}
    loop_results: Dict[str, Any] = {}

    def _fake_create_server(*args, **kwargs):
        srv = real_create_server(*args, **kwargs)

        def _run_and_stop() -> None:
            observed_env_inside_serve["CLO_OLLAMA_MODEL"] = os.environ.get("CLO_OLLAMA_MODEL")
            observed_env_inside_serve["CLO_OLLAMA_BASE_URL"] = os.environ.get("CLO_OLLAMA_BASE_URL")

            # Run requests on a worker thread while serve_forever handles them
            def _client_flow() -> None:
                try:
                    # 1. Analyze with initial config
                    st1, _, _ = _http_request(
                        f"{srv.base_url}/api/analyze",
                        method="POST",
                        json_body={"file_path": str(top_dxf), "category": "top", "mode": "ollama"},
                    )
                    loop_results["st1"] = st1

                    # 2. Update ollama_base_url, ollama_model, ollama_keep_alive via PUT /api/config
                    st_put, _, put_body = _http_request(
                        f"{srv.base_url}/api/config",
                        method="PUT",
                        json_body={
                            "ollama_base_url": "http://127.0.0.1:22445/v1",
                            "ollama_model": "llama3.2-vision:11b",
                            "ollama_keep_alive": "15m",
                        },
                    )
                    loop_results["st_put"] = st_put
                    loop_results["put_body"] = json.loads(put_body.decode("utf-8"))

                    # 3. Analyze again without restarting the server -> must pick up updated config
                    st2, _, _ = _http_request(
                        f"{srv.base_url}/api/analyze",
                        method="POST",
                        json_body={"file_path": str(top_dxf), "category": "top", "mode": "ollama"},
                    )
                    loop_results["st2"] = st2
                finally:
                    srv.shutdown()

            t = threading.Thread(target=_client_flow, daemon=True)
            t.start()
            server_mod.WorkbenchHTTPServer.serve_forever(srv)
            t.join(timeout=5)

        monkeypatch.setattr(srv, "serve_forever", _run_and_stop)
        return srv

    monkeypatch.setattr(server_mod, "create_server", _fake_create_server)

    rc = server_mod.main(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--storage-dir",
            str(tmp_path / "main_sessions"),
            "--config",
            str(cfg_path),
            "--feedback-jsonl",
            str(tmp_path / "main_fb.jsonl"),
        ]
    )
    assert rc == 0
    assert observed_env_inside_serve == {"CLO_OLLAMA_MODEL": None, "CLO_OLLAMA_BASE_URL": None}
    assert loop_results["st1"] == 200
    assert loop_results["st_put"] == 200
    assert loop_results["st2"] == 200
    assert len(captured) == 2
    assert captured[0]["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured[0]["model"] == "qwen2.5vl:7b"
    assert captured[0]["keep_alive"] == "2m"
    assert captured[1]["url"] == "http://127.0.0.1:22445/v1/chat/completions"
    assert captured[1]["model"] == "llama3.2-vision:11b"
    assert captured[1]["keep_alive"] == "15m"
