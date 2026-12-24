"""
Milestone M5 acceptance smoke tests for live local Ollama (`qwen2.5vl:7b`) integration.

Probes `http://127.0.0.1:11434/api/tags` (or configured `CLO_OLLAMA_BASE_URL`) with a
short timeout (~2s) and cleanly skips via `pytest.skip(...)` when Ollama or the
configured model (`qwen2.5vl:7b` / `CLO_OLLAMA_MODEL`) is unavailable so CI without
Ollama never fails.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from core_engine.config import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_MODEL
from core_engine.doctor import derive_ollama_origin
from core_engine.pipeline import run_auto_sewing_pipeline
from tests.fixtures import build_top_dxf
from web_ui import SessionStore, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRANGEMENT_LIST_PATH = REPO_ROOT / "phase0_output" / "arrangement_list.json"


def _ollama_model_matches(target: str, available: list[str]) -> bool:
    want = target.strip()
    if not want:
        return False
    for name in available:
        cand = name.strip()
        if cand == want:
            return True
        if ":" not in want and cand == f"{want}:latest":
            return True
        if want.endswith(":latest") and cand == want[: -len(":latest")]:
            return True
    return False


def _probe_live_ollama(*, timeout_sec: float = 2.0) -> Tuple[str, str]:
    base_url = (os.environ.get("CLO_OLLAMA_BASE_URL") or "").strip() or DEFAULT_OLLAMA_BASE_URL
    model = (os.environ.get("CLO_OLLAMA_MODEL") or "").strip() or DEFAULT_OLLAMA_MODEL
    origin = derive_ollama_origin(base_url)
    tags_url = f"{origin}/api/tags"

    try:
        req = Request(tags_url, method="GET")
        with urlopen(req, timeout=timeout_sec) as resp:
            if int(resp.status) != 200:
                pytest.skip(f"Ollama /api/tags returned HTTP {resp.status} at {tags_url}")
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (URLError, HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        pytest.skip(f"Local Ollama unreachable at {tags_url}: {exc}")

    raw_models = payload.get("models") if isinstance(payload, dict) else None
    names = [
        str(m.get("name") or m.get("model") or "").strip()
        for m in (raw_models or [])
        if isinstance(m, Mapping)
    ]
    if not _ollama_model_matches(model, names):
        pytest.skip(
            f"Ollama model {model!r} not present at {tags_url} (available: {names})"
        )
    return origin, model


@pytest.fixture()
def live_ollama_env() -> Tuple[str, str]:
    return _probe_live_ollama(timeout_sec=2.0)


def _http_post_json(
    url: str,
    body: Mapping[str, Any],
    *,
    timeout_sec: int = 180,
) -> Tuple[int, Dict[str, Any]]:
    req = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_live_ollama_pipeline_top_dxf_smoke(
    live_ollama_env: Tuple[str, str],
    tmp_path: Path,
) -> None:
    _, model_name = live_ollama_env
    top_dxf = build_top_dxf(tmp_path / "live_ollama_top.dxf")
    out_dir = tmp_path / "out"

    result = run_auto_sewing_pipeline(
        top_dxf,
        output_dir=out_dir,
        garment_category="top",
        vlm_provider="ollama",
        seam_scorer="rules",
        arrangement_list_path=ARRANGEMENT_LIST_PATH if ARRANGEMENT_LIST_PATH.exists() else None,
        render_diagnostic=False,
        auto_repair=True,
    )

    assert len(result.assembly.panels) == 5
    assert len(result.context.seam_intervals) > 0
    seam_groups = result.clo_pattern_json.get("SeamLinePairGroupList") or []
    assert len(seam_groups) > 0

    warnings = list(result.report.get("warnings") or [])
    assert not any(
        "OllamaVLMClassifier fallback triggered" in str(w) for w in warnings
    ), f"Expected live Ollama {model_name} call to succeed without fallback: {warnings}"

    nmu = result.report.get("neural_models_used") or {}
    assert nmu.get("panel_classifier_provider") == "ollama"
    assert nmu.get("seam_scorer") == "rules"

    pa = result.report.get("physics_audit")
    assert isinstance(pa, dict)
    assert pa.get("enabled") is True
    assert 0.0 <= float(pa["before_score"]) <= 1.0
    assert 0.0 <= float(pa["after_score"]) <= 1.0
    assert float(pa["after_score"]) >= 0.75
    assert pa.get("passed") is True


def test_live_ollama_web_ui_analyze_smoke(
    live_ollama_env: Tuple[str, str],
    tmp_path: Path,
) -> None:
    _, model_name = live_ollama_env
    top_dxf = build_top_dxf(tmp_path / "live_ollama_webui_top.dxf")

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
        status, payload = _http_post_json(
            f"{server.base_url}/api/analyze",
            {
                "file_path": str(top_dxf),
                "category": "top",
                "mode": "ollama",
            },
            timeout_sec=180,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == 200, f"Unexpected HTTP {status}: {payload}"
    assert payload["mode"] == "ollama"
    assert payload["vlm_provider"] == "ollama"
    assert payload["seam_scorer"] == "rules"
    assert payload["neural"] is False
    assert payload["auto_repair"] is True
    assert payload["feedback_count"] == 0

    summary = payload["summary"]
    assert summary["panel_count"] == 5
    assert summary["seam_interval_count"] > 0
    assert len(payload["view"]["panels"]) == 5
    assert len(payload["view"]["seams"]) == summary["seam_interval_count"]

    warnings = list(payload.get("warnings") or [])
    assert not any(
        "OllamaVLMClassifier fallback triggered" in str(w) for w in warnings
    ), f"Expected live Ollama {model_name} Web UI analyze to succeed without fallback: {warnings}"

    pa = payload.get("physics_audit")
    assert isinstance(pa, dict)
    assert pa.get("enabled") is True
    assert 0.0 <= float(pa["before_score"]) <= 1.0
    assert 0.0 <= float(pa["after_score"]) <= 1.0
    assert float(pa["after_score"]) >= 0.75
    assert pa.get("passed") is True
