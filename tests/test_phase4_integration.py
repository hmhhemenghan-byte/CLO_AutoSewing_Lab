"""
Phase 4 end-to-end integration tests (`tests/test_phase4_integration.py`):
- Public exports in `core_engine.ml` and `core_engine.semantics`
- `run_auto_sewing_pipeline(..., vlm_provider="neural")` with trained `panel_role.onnx`
- `run_auto_sewing_pipeline(..., vlm_provider="neural", seam_scorer="onnx" | "sinkhorn")`
- CLI `--neural` convenience flag end-to-end (panel_role.onnx + seam_gnn.onnx + physics auto-repair)
- Missing-weights graceful fallback & invalid `seam_scorer` validation
- `core_engine.batch` `--vlm-provider neural|ollama` and `--neural` end-to-end
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_engine.batch import _build_arg_parser as build_batch_parser, run_batch_pipeline
from core_engine.ml import (
    DEFAULT_PANEL_ROLE_ONNX_PATH,
    DEFAULT_SEAM_GNN_ONNX_PATH,
    NeuralPanelClassifier,
    NeuralSeamMatcher,
    load_default_seam_scorer,
)
from core_engine.pipeline import main as pipeline_main, run_auto_sewing_pipeline
from core_engine.semantics import OllamaVLMClassifier, create_vlm_classifier
from tests.fixtures.garment_builders import build_skirt_dxf, build_top_dxf


def test_phase4_package_exports_and_factories():
    assert DEFAULT_PANEL_ROLE_ONNX_PATH.is_file()
    assert DEFAULT_SEAM_GNN_ONNX_PATH.is_file()
    assert callable(load_default_seam_scorer)
    assert issubclass(OllamaVLMClassifier, object)

    clf_neural = create_vlm_classifier("neural")
    assert isinstance(clf_neural, NeuralPanelClassifier)
    assert clf_neural.using_onnx is True

    clf_ollama = create_vlm_classifier("ollama")
    assert isinstance(clf_ollama, OllamaVLMClassifier)

    matcher = NeuralSeamMatcher()
    assert matcher.using_onnx is True


def test_pipeline_vlm_provider_neural_and_seam_scorers(tmp_path: Path):
    top_dxf = build_top_dxf(tmp_path / "phase4_top.dxf")

    # 1. vlm_provider="neural" + default seam_scorer="rules"
    out_neural_rules = run_auto_sewing_pipeline(
        top_dxf,
        output_dir=tmp_path / "out_neural_rules",
        garment_category="auto",
        vlm_provider="neural",
        render_diagnostic=False,
    )
    nm = out_neural_rules.report["neural_models_used"]
    assert nm["panel_classifier_provider"] == "neural"
    assert nm["panel_role_onnx_used"] is True
    assert nm["panel_role_model_path"] is not None
    assert nm["panel_role_latency_ms"] is not None and nm["panel_role_latency_ms"] < 100.0
    assert nm["seam_scorer"] == "rules"
    assert nm["seam_gnn_onnx_used"] is False
    assert out_neural_rules.report["panel_count"] == 5
    assert out_neural_rules.report["seam_group_count"] >= 4
    assert out_neural_rules.pattern_json_path is not None and out_neural_rules.pattern_json_path.is_file()

    # 2. vlm_provider="neural" + seam_scorer="onnx"
    out_neural_onnx = run_auto_sewing_pipeline(
        top_dxf,
        output_dir=tmp_path / "out_neural_onnx",
        garment_category="auto",
        vlm_provider="neural",
        seam_scorer="onnx",
        render_diagnostic=True,
    )
    nm_onnx = out_neural_onnx.report["neural_models_used"]
    assert nm_onnx["panel_role_onnx_used"] is True
    assert nm_onnx["seam_scorer"] == "onnx"
    assert nm_onnx["seam_gnn_onnx_used"] is True
    assert nm_onnx["seam_gnn_model_path"] is not None
    assert nm_onnx["seam_scorer_latency_ms"] is not None
    assert out_neural_onnx.report["seam_group_count"] >= 4
    assert out_neural_onnx.report["physics_audit"]["enabled"] is True
    assert out_neural_onnx.diagnostic_png_path is not None and out_neural_onnx.diagnostic_png_path.is_file()

    # 3. seam_scorer="sinkhorn"
    out_sinkhorn = run_auto_sewing_pipeline(
        top_dxf,
        output_dir=tmp_path / "out_sinkhorn",
        garment_category="top",
        vlm_provider="rules",
        seam_scorer="sinkhorn",
        render_diagnostic=False,
    )
    nm_sink = out_sinkhorn.report["neural_models_used"]
    assert nm_sink["seam_scorer"] == "sinkhorn"
    assert nm_sink["seam_gnn_onnx_used"] is False
    assert nm_sink["panel_role_onnx_used"] is False
    assert out_sinkhorn.report["seam_group_count"] >= 4

    # 4. Invalid seam_scorer rejected cleanly
    with pytest.raises(ValueError, match="Unknown seam_scorer"):
        run_auto_sewing_pipeline(top_dxf, seam_scorer="invalid_scorer")


def test_pipeline_cli_neural_flag_e2e(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    skirt_dxf = build_skirt_dxf(tmp_path / "cli_skirt.dxf")
    out_dir = tmp_path / "out_cli_neural"

    rc = pipeline_main(
        [
            "--input",
            str(skirt_dxf),
            "--output-dir",
            str(out_dir),
            "--neural",
            "--no-diagnostic",
        ]
    )
    assert rc == 0

    stdout_payload = json.loads(capsys.readouterr().out.strip())
    assert stdout_payload["status"] == "ok"
    assert stdout_payload["panel_count"] == 3
    assert stdout_payload["seam_group_count"] >= 2
    assert stdout_payload["physics_audit"]["enabled"] is True
    assert stdout_payload["neural_models_used"]["panel_role_onnx_used"] is True
    assert stdout_payload["neural_models_used"]["seam_gnn_onnx_used"] is True
    assert stdout_payload["neural_models_used"]["seam_scorer"] == "onnx"

    report_path = out_dir / "cli_skirt_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["neural_models_used"]["panel_role_onnx_used"] is True
    assert report["neural_models_used"]["seam_gnn_onnx_used"] is True
    assert report["physics_audit"]["enabled"] is True


def test_pipeline_neural_missing_weights_falls_back_to_rules(tmp_path: Path):
    top_dxf = build_top_dxf(tmp_path / "fallback_top.dxf")
    missing_clf = NeuralPanelClassifier(
        model_path=tmp_path / "nonexistent_panel_role.onnx",
        fallback_to_rules_if_missing=True,
    )
    assert missing_clf.using_onnx is False

    out = run_auto_sewing_pipeline(
        top_dxf,
        output_dir=tmp_path / "out_missing",
        garment_category="top",
        classifier_backend=missing_clf,
        render_diagnostic=False,
    )
    assert out.report["neural_models_used"]["panel_role_onnx_used"] is False
    assert out.report["panel_count"] == 5
    assert out.report["seam_group_count"] >= 4


def test_batch_cli_and_runner_support_ollama_and_neural(tmp_path: Path):
    parser = build_batch_parser()
    parsed_ollama = parser.parse_args(
        ["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "o"), "--vlm-provider", "ollama"]
    )
    assert parsed_ollama.vlm_provider == "ollama"

    parsed_neural = parser.parse_args(
        ["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "n"), "--neural"]
    )
    assert parsed_neural.neural is True

    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()
    build_top_dxf(in_dir / "top.dxf")
    build_skirt_dxf(in_dir / "skirt.dxf")

    summary = run_batch_pipeline(
        in_dir,
        out_dir,
        garment_category="auto",
        vlm_provider="neural",
        seam_scorer="onnx",
        render_diagnostic=False,
    )
    assert summary["total_files"] == 2
    assert summary["succeeded"] == 2
    assert summary["failed"] == 0
    assert summary["vlm_provider"] == "neural"
    assert summary["seam_scorer"] == "onnx"
