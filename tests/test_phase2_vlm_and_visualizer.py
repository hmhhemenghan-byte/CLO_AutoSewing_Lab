"""Phase 2 tests for live VLM classifier adapters, confidence triage, and diagnostic PNG."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
import pytest

from core_engine.ingest import ingest_pattern
from core_engine.semantics import (
    GeminiVLMClassifier,
    GeometryRuleClassifier,
    MockVLMClassifier,
    OpenAICompatibleVLMClassifier,
    apply_semantics_and_matching,
    compute_confidence_triage,
    create_vlm_classifier,
    render_assembly_diagnostic,
)
from tests.fixtures.garment_builders import load_curved_unseen_pattern_json


def _load_top_fixture():
    return ingest_pattern(load_curved_unseen_pattern_json(), garment_category="top")


def test_openai_vlm_classifier_valid_and_fenced_json():
    res = _load_top_fixture()
    panels = res.assembly.panels
    pid0, pid1 = panels[0].panel_id, panels[1].panel_id
    captured: List[Tuple[str, Dict[str, str], Dict[str, Any]]] = []

    def fake_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        captured.append((url, headers, payload))
        body = json.dumps(
            {
                "garment_category": "top",
                "panels": [
                    {
                        "panel_id": pid0,
                        "semantic_role": "bodice_front",
                        "side": "center",
                        "confidence": 0.96,
                        "rationale": ["curved neckline"],
                    },
                    {
                        "panel_id": pid1,
                        "semantic_role": "bodice_back",
                        "side": "center",
                        "confidence": 0.94,
                        "rationale": ["higher neckline"],
                    },
                ],
            }
        )
        return {"choices": [{"message": {"content": f"```json\n{body}\n```"}}]}

    clf = OpenAICompatibleVLMClassifier(
        api_key="sk-test-secret-123",
        base_url="https://example.test/v1/",
        model="gpt-test",
        transport=fake_transport,
    )
    out = clf.classify_panels(res.assembly, res.context)
    assert out[pid0].semantic_role == "bodice_front"
    assert out[pid0].confidence == pytest.approx(0.96)
    assert out[pid1].semantic_role == "bodice_back"
    assert captured[0][0] == "https://example.test/v1/chat/completions"
    assert captured[0][1]["Authorization"] == "Bearer sk-test-secret-123"
    # Verify image_url base64 PNG was attached
    content_parts = captured[0][2]["messages"][0]["content"]
    assert any(
        pt.get("type") == "image_url" and str(pt["image_url"]["url"]).startswith("data:image/png;base64,")
        for pt in content_parts
    )


def test_openai_vlm_classifier_partial_merge_and_error_sanitization():
    res = _load_top_fixture()
    panels = res.assembly.panels
    pid0 = panels[0].panel_id

    # Partial response merges remaining panels from fallback GeometryRuleClassifier
    def partial_transport(url, headers, payload, timeout):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "panels": [
                                    {
                                        "panel_id": pid0,
                                        "semantic_role": "bodice_front",
                                        "side": "center",
                                        "confidence": 0.99,
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }

    clf = OpenAICompatibleVLMClassifier(api_key="sk-super-secret", transport=partial_transport)
    out = clf.classify_panels(res.assembly, res.context)
    assert set(out.keys()) == {p.panel_id for p in panels}
    assert out[pid0].confidence == pytest.approx(0.99)

    # Error fallback must never leak secret API key into warnings
    secret = "sk-NEVER-LEAK-THIS"

    def failing_transport(url, headers, payload, timeout):
        raise RuntimeError(f"upstream failed for key {secret}")

    fail_clf = OpenAICompatibleVLMClassifier(api_key=secret, transport=failing_transport)
    res2 = _load_top_fixture()
    out2 = fail_clf.classify_panels(res2.assembly, res2.context)
    assert set(out2.keys()) == {p.panel_id for p in res2.assembly.panels}
    warnings = res2.context.source_metadata.get("warnings") or []
    assert any("fallback triggered" in w for w in warnings)
    assert all(secret not in w for w in warnings)


def test_vlm_classifiers_require_api_key_without_transport(monkeypatch):
    monkeypatch.delenv("CLO_VLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        OpenAICompatibleVLMClassifier()
    with pytest.raises(ValueError, match="API key"):
        GeminiVLMClassifier()


def test_gemini_vlm_classifier_uses_header_not_query_param():
    res = _load_top_fixture()
    pid0 = res.assembly.panels[0].panel_id
    secret = "gm-secret-xyz"
    seen: List[Tuple[str, Dict[str, str], Dict[str, Any]]] = []

    def fake_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        seen.append((url, headers, payload))
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "garment_category": "top",
                                        "panels": [
                                            {
                                                "panel_id": pid0,
                                                "semantic_role": "bodice_front",
                                                "side": "center",
                                                "confidence": 0.91,
                                            }
                                        ],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

    clf = GeminiVLMClassifier(api_key=secret, model="gemini-test", transport=fake_transport)
    out = clf.classify_panels(res.assembly, res.context)
    assert out[pid0].semantic_role == "bodice_front"
    assert len(seen) == 1
    assert secret not in seen[0][0]
    assert seen[0][1]["x-goog-api-key"] == secret
    parts = seen[0][2]["contents"][0]["parts"]
    assert any(pt.get("inline_data", {}).get("mime_type") == "image/png" for pt in parts)


def test_gemini_malformed_json_falls_back_gracefully():
    res = _load_top_fixture()

    def bad_transport(url, headers, payload, timeout):
        return {"candidates": [{"content": {"parts": [{"text": "not valid json {{"}]}}]}

    clf = GeminiVLMClassifier(api_key="gm-dummy", transport=bad_transport)
    out = clf.classify_panels(res.assembly, res.context)
    assert set(out.keys()) == {p.panel_id for p in res.assembly.panels}
    assert any("fallback triggered" in w for w in res.context.source_metadata.get("warnings") or [])


def test_create_vlm_classifier_factory(monkeypatch):
    assert isinstance(create_vlm_classifier("rules"), GeometryRuleClassifier)
    assert isinstance(create_vlm_classifier("mock"), MockVLMClassifier)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-env-test")
    assert isinstance(create_vlm_classifier("openai"), OpenAICompatibleVLMClassifier)
    assert isinstance(create_vlm_classifier("gemini"), GeminiVLMClassifier)
    with pytest.raises(ValueError, match="Unknown VLM provider"):
        create_vlm_classifier("unknown_xyz")


def test_confidence_triage_and_diagnostic_png(tmp_path: Path):
    res = _load_top_fixture()
    apply_semantics_and_matching(res.assembly, res.context)

    triage_default = compute_confidence_triage(res.assembly, res.context)
    assert sum(triage_default["panels"].values()) == len(res.assembly.panels)
    assert sum(triage_default["seams"].values()) == len(res.context.seam_intervals)

    # Force one panel & seam into low confidence bucket
    if res.assembly.panels[0].arrangement is not None:
        res.assembly.panels[0].arrangement.confidence = 0.42
    if res.context.seam_intervals:
        res.context.seam_intervals[0].confidence = 0.50

    triage_low = compute_confidence_triage(res.assembly, res.context)
    assert triage_low["needs_manual_review"] is True
    assert res.assembly.panels[0].panel_id in triage_low["low_confidence_panel_ids"]
    if res.context.seam_intervals:
        assert res.context.seam_intervals[0].seam_id in triage_low["low_confidence_seam_ids"]

    out_png = tmp_path / "diag" / "top_diagnostic.png"
    img = render_assembly_diagnostic(res.assembly, res.context, output_path=out_png, width=1280, height=960)
    assert isinstance(img, Image.Image)
    assert img.size == (1280, 960)
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000
    with Image.open(out_png) as reopened:
        assert reopened.format == "PNG"
        assert reopened.size == (1280, 960)
