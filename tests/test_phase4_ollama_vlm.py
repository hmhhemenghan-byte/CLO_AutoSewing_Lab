"""Phase 4 offline unit tests for local Ollama VLM classifier preset (zero network/server required)."""

import json
from typing import Any, Dict, List, Tuple

import pytest

from core_engine.ingest import ingest_pattern
from core_engine.semantics import apply_semantics_and_matching, create_vlm_classifier
from core_engine.semantics.vlm_providers import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TIMEOUT_SEC,
    OllamaVLMClassifier,
    OpenAICompatibleVLMClassifier,
)
from tests.fixtures.garment_builders import load_curved_unseen_pattern_json


def _load_top_fixture():
    return ingest_pattern(load_curved_unseen_pattern_json(), garment_category="top")


def test_create_vlm_classifier_ollama_defaults_without_api_keys(monkeypatch):
    for var in (
        "OPENAI_API_KEY",
        "CLO_VLM_API_KEY",
        "GEMINI_API_KEY",
        "CLO_OLLAMA_API_KEY",
        "CLO_OLLAMA_BASE_URL",
        "CLO_OLLAMA_MODEL",
        "CLO_OLLAMA_KEEP_ALIVE",
    ):
        monkeypatch.delenv(var, raising=False)

    clf = create_vlm_classifier("ollama")
    assert isinstance(clf, OllamaVLMClassifier)
    assert isinstance(clf, OpenAICompatibleVLMClassifier)
    assert clf.base_url == DEFAULT_OLLAMA_BASE_URL == "http://127.0.0.1:11434/v1"
    assert clf.model == DEFAULT_OLLAMA_MODEL == "qwen2.5vl:7b"
    assert clf.timeout_sec == DEFAULT_OLLAMA_TIMEOUT_SEC == 120
    assert clf.keep_alive is None


def test_ollama_env_overrides_and_explicit_kwargs(monkeypatch):
    monkeypatch.setenv("CLO_OLLAMA_BASE_URL", "http://127.0.0.1:22434/v1/")
    monkeypatch.setenv("CLO_OLLAMA_MODEL", "qwen2.5vl:3b")
    monkeypatch.setenv("CLO_OLLAMA_KEEP_ALIVE", "0")

    clf_env = create_vlm_classifier("ollama")
    assert isinstance(clf_env, OllamaVLMClassifier)
    assert clf_env.base_url == "http://127.0.0.1:22434/v1"
    assert clf_env.model == "qwen2.5vl:3b"
    assert clf_env.keep_alive == 0

    monkeypatch.setenv("CLO_OLLAMA_KEEP_ALIVE", "5m")
    clf_dur = OllamaVLMClassifier()
    assert clf_dur.keep_alive == "5m"

    clf_kw = OllamaVLMClassifier(
        base_url="http://localhost:11434/v1/",
        model="llama3.2-vision:11b",
        timeout_sec=180,
        keep_alive=0,
    )
    assert clf_kw.base_url == "http://localhost:11434/v1"
    assert clf_kw.model == "llama3.2-vision:11b"
    assert clf_kw.timeout_sec == 180
    assert clf_kw.keep_alive == 0


def test_ollama_multimodal_payload_and_keep_alive(monkeypatch):
    for var in ("CLO_OLLAMA_BASE_URL", "CLO_OLLAMA_MODEL", "CLO_OLLAMA_KEEP_ALIVE"):
        monkeypatch.delenv(var, raising=False)

    res = _load_top_fixture()
    panels = res.assembly.panels
    pid0, pid1 = panels[0].panel_id, panels[1].panel_id
    captured: List[Tuple[str, Dict[str, str], Dict[str, Any], int]] = []

    def fake_transport(
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout: int,
    ) -> Dict[str, Any]:
        captured.append((url, headers, payload, timeout))
        body = json.dumps(
            {
                "garment_category": "top",
                "panels": [
                    {
                        "panel_id": pid0,
                        "semantic_role": "bodice_front",
                        "side": "center",
                        "confidence": 0.93,
                        "rationale": ["deeper front scoop neckline"],
                    },
                    {
                        "panel_id": pid1,
                        "semantic_role": "bodice_back",
                        "side": "center",
                        "confidence": 0.91,
                        "rationale": ["higher back neckline"],
                    },
                ],
            }
        )
        return {"choices": [{"message": {"content": f"```json\n{body}\n```"}}]}

    # Without keep_alive -> key omitted from payload
    clf_default = create_vlm_classifier("ollama", transport=fake_transport)
    out = clf_default.classify_panels(res.assembly, res.context)
    assert out[pid0].semantic_role == "bodice_front"
    assert out[pid0].confidence == pytest.approx(0.93)
    assert "vlm_provider:ollama:qwen2.5vl:7b" in out[pid0].rationale
    assert out[pid1].semantic_role == "bodice_back"

    url, headers, payload, timeout = captured[0]
    assert url == "http://127.0.0.1:11434/v1/chat/completions"
    assert headers["Authorization"] == "Bearer ollama"
    assert timeout == 120
    assert payload["model"] == "qwen2.5vl:7b"
    assert payload["response_format"] == {"type": "json_object"}
    assert "keep_alive" not in payload
    content_parts = payload["messages"][0]["content"]
    assert any(pt.get("type") == "text" and pid0 in pt.get("text", "") for pt in content_parts)
    assert any(
        pt.get("type") == "image_url"
        and str(pt["image_url"]["url"]).startswith("data:image/png;base64,")
        for pt in content_parts
    )

    # With keep_alive=0 -> included in payload so Ollama frees VRAM immediately
    clf_ephemeral = create_vlm_classifier(
        "ollama",
        keep_alive=0,
        timeout_sec=150,
        transport=fake_transport,
    )
    res2 = _load_top_fixture()
    clf_ephemeral.classify_panels(res2.assembly, res2.context)
    assert captured[1][2]["keep_alive"] == 0
    assert captured[1][3] == 150


def test_ollama_offline_server_graceful_fallback():
    res = _load_top_fixture()

    def offline_transport(url, headers, payload, timeout):
        raise RuntimeError(
            "VLM network error: [WinError 10061] No connection could be made to ollama 127.0.0.1:11434"
        )

    clf = create_vlm_classifier("ollama", transport=offline_transport)
    out = clf.classify_panels(res.assembly, res.context)

    assert set(out.keys()) == {p.panel_id for p in res.assembly.panels}
    warnings = res.context.source_metadata.get("warnings") or []
    assert any("OllamaVLMClassifier fallback triggered" in w for w in warnings)
    # Default dummy api_key='ollama' must not corrupt readable error messages
    assert any("ollama 127.0.0.1:11434" in w for w in warnings)

    # Custom secret API key for proxied Ollama must still be redacted
    custom_secret = "sk-local-proxy-secret-999"

    def auth_error_transport(url, headers, payload, timeout):
        raise RuntimeError(f"proxy rejected token {custom_secret}")

    res_secret = _load_top_fixture()
    clf_secret = OllamaVLMClassifier(api_key=custom_secret, transport=auth_error_transport)
    clf_secret.classify_panels(res_secret.assembly, res_secret.context)
    secret_warnings = res_secret.context.source_metadata.get("warnings") or []
    assert any("OllamaVLMClassifier fallback triggered" in w for w in secret_warnings)
    assert all(custom_secret not in w for w in secret_warnings)


def test_ollama_apply_semantics_and_matching_integration():
    res = _load_top_fixture()
    panels = res.assembly.panels

    def full_transport(url, headers, payload, timeout):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "garment_category": "top",
                                "panels": [
                                    {
                                        "panel_id": panels[0].panel_id,
                                        "semantic_role": "bodice_front",
                                        "side": "center",
                                        "confidence": 0.92,
                                        "rationale": ["front scoop neck"],
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }

    clf = create_vlm_classifier("ollama", keep_alive=0, transport=full_transport)
    sem_out = apply_semantics_and_matching(res.assembly, res.context, classifier_backend=clf)
    assert panels[0].semantic_role == "bodice_front"
    assert len(sem_out["classifications"]) == len(panels)
    assert len(sem_out["arrangements"]) == len(panels)


def test_ollama_resolves_numeric_panel_index_ids():
    """Local VLMs like qwen2.5vl:7b often emit '0', '[1]', or int index as panel_id."""
    res = _load_top_fixture()
    panels = res.assembly.panels

    def index_id_transport(url, headers, payload, timeout):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "garment_category": "top",
                                "panels": [
                                    {
                                        "panel_id": "0",
                                        "semantic_role": "bodice_front",
                                        "side": "center",
                                        "confidence": 0.90,
                                        "rationale": ["U-shaped front neckline"],
                                    },
                                    {
                                        "panel_id": "[1]",
                                        "semantic_role": "bodice_back",
                                        "side": "center",
                                        "confidence": 0.89,
                                        "rationale": ["higher back neckline"],
                                    },
                                ],
                            }
                        )
                    }
                }
            ]
        }

    clf = create_vlm_classifier("ollama", transport=index_id_transport)
    out = clf.classify_panels(res.assembly, res.context)
    assert out[panels[0].panel_id].semantic_role == "bodice_front"
    assert "vlm_provider:ollama:qwen2.5vl:7b" in out[panels[0].panel_id].rationale
    assert out[panels[1].panel_id].semantic_role == "bodice_back"
    assert "vlm_provider:ollama:qwen2.5vl:7b" in out[panels[1].panel_id].rationale

