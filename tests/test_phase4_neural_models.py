"""
Phase 4 Neural AI Sewing model tests (`tests/test_phase4_neural_models.py`):
- Trained ONNX model artifacts (`models/seam_gnn.onnx`, `models/panel_role.onnx`,
  `models/panel_role_labels.json`, `models/training_report.json`)
- ONNXRuntime execution, finite `[0, 1]` output range, dynamic shapes, < 100 ms latency
- `NeuralSeamMatcher` & `load_default_seam_scorer` runtime scoring
- `NeuralPanelClassifier` classification on synthetic Top/Pants/Skirt garments &
  end-to-end integration with `apply_semantics_and_matching`
- `gcd_loader.py` GarmentCodeData v2 `_specification.json` parsing (quadratic,
  cubic, circle curves, cm->mm scaling, canonical roles, ground-truth stitches)
- Validation performance checks against `models/training_report.json`
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import pytest

from core_engine.ingest import ingest_pattern
from core_engine.ml.features_24d import extract_interval_features_24d
from core_engine.ml.neural_classifier import (
    CANONICAL_PANEL_ROLES,
    DEFAULT_PANEL_ROLE_LABELS_PATH,
    DEFAULT_PANEL_ROLE_ONNX_PATH,
    PANEL_ROLE_FEATURE_DIM,
    NeuralPanelClassifier,
    extract_assembly_panel_role_features,
)
from core_engine.ml.neural_matcher import (
    DEFAULT_SEAM_GNN_ONNX_PATH,
    NeuralSeamMatcher,
    load_default_seam_scorer,
)
from core_engine.ml.scorer import OnnxSeamScorer, SinkhornGeometricScorer
from core_engine.ml.train.gcd_loader import (
    extract_sample_features,
    map_gcd_panel_to_canonical_role,
    parse_gcd_specification,
)
from core_engine.semantics import apply_semantics_and_matching
from tests.fixtures.garment_builders import (
    build_pants_dxf,
    build_skirt_dxf,
    build_top_dxf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
TRAINING_REPORT_PATH = MODELS_DIR / "training_report.json"


# ---------------------------------------------------------------------------
# 1. Trained ONNX Artifacts & Runtime Latency Tests
# ---------------------------------------------------------------------------

def test_seam_gnn_onnx_exists_valid_range_and_fast():
    assert DEFAULT_SEAM_GNN_ONNX_PATH.is_file(), (
        f"Missing trained ONNX model: {DEFAULT_SEAM_GNN_ONNX_PATH}"
    )
    assert DEFAULT_SEAM_GNN_ONNX_PATH.stat().st_size > 1024

    sess = ort.InferenceSession(
        str(DEFAULT_SEAM_GNN_ONNX_PATH), providers=["CPUExecutionProvider"]
    )
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert len(inputs) == 2
    assert len(outputs) == 1

    rng = np.random.default_rng(7)
    for na, nb in ((4, 4), (8, 6), (5, 11)):
        ea = rng.normal(size=(na, 24)).astype(np.float32)
        eb = rng.normal(size=(nb, 24)).astype(np.float32)
        ea[:, 0] = np.abs(ea[:, 0]) * 120.0 + 40.0
        eb[:, 0] = np.abs(eb[:, 0]) * 120.0 + 40.0

        t0 = time.perf_counter()
        out = sess.run([outputs[0].name], {inputs[0].name: ea, inputs[1].name: eb})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert out.shape == (na, nb)
        assert bool(np.all(np.isfinite(out)))
        assert float(np.min(out)) >= -1e-5
        assert float(np.max(out)) <= 1.0 + 1e-5
        assert elapsed_ms < 100.0, f"seam_gnn.onnx latency too high: {elapsed_ms:.2f} ms"


def test_panel_role_onnx_exists_valid_probs_and_fast():
    assert DEFAULT_PANEL_ROLE_ONNX_PATH.is_file(), (
        f"Missing trained ONNX model: {DEFAULT_PANEL_ROLE_ONNX_PATH}"
    )
    assert DEFAULT_PANEL_ROLE_LABELS_PATH.is_file(), (
        f"Missing labels file: {DEFAULT_PANEL_ROLE_LABELS_PATH}"
    )
    lbl_payload = json.loads(DEFAULT_PANEL_ROLE_LABELS_PATH.read_text(encoding="utf-8"))
    assert tuple(lbl_payload["labels"]) == CANONICAL_PANEL_ROLES
    assert int(lbl_payload["feature_dim"]) == PANEL_ROLE_FEATURE_DIM

    sess = ort.InferenceSession(
        str(DEFAULT_PANEL_ROLE_ONNX_PATH), providers=["CPUExecutionProvider"]
    )
    inp = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]

    rng = np.random.default_rng(11)
    for n_panels in (1, 5, 12):
        feats = rng.normal(size=(n_panels, PANEL_ROLE_FEATURE_DIM)).astype(np.float32)
        t0 = time.perf_counter()
        probs = sess.run([out_meta.name], {inp.name: feats})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert probs.shape == (n_panels, len(CANONICAL_PANEL_ROLES))
        assert bool(np.all(np.isfinite(probs)))
        assert float(np.min(probs)) >= -1e-5
        assert float(np.max(probs)) <= 1.0 + 1e-5
        assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-3)
        assert elapsed_ms < 100.0, f"panel_role.onnx latency too high: {elapsed_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 2. NeuralSeamMatcher & load_default_seam_scorer Tests
# ---------------------------------------------------------------------------

def test_neural_seam_matcher_scores_real_top_panels(tmp_path: Path):
    scorer = load_default_seam_scorer()
    assert isinstance(scorer, OnnxSeamScorer)
    assert scorer.input_mode == "edge_pair"

    # Missing model path gracefully falls back to SinkhornGeometricScorer
    fallback_scorer = load_default_seam_scorer(tmp_path / "missing.onnx", fallback_to_sinkhorn=True)
    assert isinstance(fallback_scorer, SinkhornGeometricScorer)
    with pytest.raises(FileNotFoundError):
        load_default_seam_scorer(tmp_path / "missing.onnx", fallback_to_sinkhorn=False)

    top_dxf = build_top_dxf(tmp_path / "top.dxf")
    ingest = ingest_pattern(top_dxf, garment_category="top")
    assembly, ctx = ingest.assembly, ingest.context

    matcher = NeuralSeamMatcher()
    assert matcher.using_onnx

    front = next(p for p in assembly.panels if "front" in p.name.lower())
    back = next(p for p in assembly.panels if "back" in p.name.lower())
    probs, fa, fb = matcher.score_panels(front, back, ctx)

    assert probs.shape == (len(fa), len(fb))
    assert bool(np.all(np.isfinite(probs)))
    assert float(np.min(probs)) >= 0.0
    assert float(np.max(probs)) <= 1.0
    assert matcher.last_latency_ms < 100.0
    # Front and back bodices share multiple true seams (sides + shoulders)
    assert float(np.max(probs)) >= 0.45

    # Self-panel diagonal is strictly zeroed
    sleeve = next(p for p in assembly.panels if "sleeve" in p.name.lower())
    self_probs, _, _ = matcher.score_panels(sleeve, sleeve, ctx)
    assert np.allclose(np.diag(self_probs), 0.0)

    # Assembly-wide scoring produces calibrated non-overlapping candidates
    cands = matcher.score_assembly(assembly, ctx, threshold=0.35)
    assert len(cands) >= 2
    seen_edges = set()
    for c in cands:
        assert 0.35 <= c.probability <= 1.0
        assert (c.panel_a, c.interval_index_a) not in seen_edges
        assert (c.panel_b, c.interval_index_b) not in seen_edges
        seen_edges.add((c.panel_a, c.interval_index_a))
        seen_edges.add((c.panel_b, c.interval_index_b))


# ---------------------------------------------------------------------------
# 3. NeuralPanelClassifier & apply_semantics_and_matching Integration Tests
# ---------------------------------------------------------------------------

def test_neural_panel_classifier_pure_and_integration(tmp_path: Path):
    top_dxf = build_top_dxf(tmp_path / "top.dxf")
    pants_dxf = build_pants_dxf(tmp_path / "pants.dxf")
    skirt_dxf = build_skirt_dxf(tmp_path / "skirt.dxf")

    pure_clf = NeuralPanelClassifier(use_rule_fallback=False)
    assert pure_clf.using_onnx

    # 1. Pure neural classification (pure geometry, obfuscated panel names!)
    top_ingest = ingest_pattern(top_dxf, garment_category="other")
    for idx, p in enumerate(top_ingest.assembly.panels):
        p.name = f"Piece_{idx + 1}"
    top_probs = pure_clf.predict_probabilities(top_ingest.assembly, top_ingest.context)
    assert top_probs.shape == (len(top_ingest.assembly.panels), len(CANONICAL_PANEL_ROLES))
    assert np.allclose(np.sum(top_probs, axis=1), 1.0, atol=1e-3)
    assert pure_clf.last_latency_ms < 100.0

    top_res = pure_clf.classify_panels(top_ingest.assembly, top_ingest.context)
    assert len(top_res) == len(top_ingest.assembly.panels)
    top_roles = {c.semantic_role for c in top_res.values()}
    assert any(r.startswith("bodice_") for r in top_roles)
    assert any(r.startswith("sleeve_") for r in top_roles)
    assert "collar" in top_roles

    # 2. Pure neural classification on pants (obfuscated names!)
    pants_ingest = ingest_pattern(pants_dxf, garment_category="other")
    for idx, p in enumerate(pants_ingest.assembly.panels):
        p.name = f"Panel_{idx + 1}"
    pants_res = pure_clf.classify_panels(pants_ingest.assembly, pants_ingest.context)
    pants_roles = [c.semantic_role for c in pants_res.values()]
    assert sum(1 for r in pants_roles if r.startswith("pant_")) >= 3
    assert "waistband" in pants_roles

    # 3. End-to-end integration with apply_semantics_and_matching (hybrid neural + rule fallback)
    skirt_ingest = ingest_pattern(skirt_dxf, garment_category="other")
    hybrid_clf = NeuralPanelClassifier(use_rule_fallback=True)
    sem_out = apply_semantics_and_matching(
        skirt_ingest.assembly,
        skirt_ingest.context,
        classifier_backend=hybrid_clf,
    )
    assert len(sem_out["classifications"]) == len(skirt_ingest.assembly.panels)
    assert len(sem_out["arrangements"]) == len(skirt_ingest.assembly.panels)
    assert len(sem_out["seam_intervals"]) >= 2
    assert skirt_ingest.assembly.metadata.garment_category == "bottom"

    # 4. Graceful missing-weights fallback
    missing_clf = NeuralPanelClassifier(
        model_path=tmp_path / "nonexistent_role.onnx",
        fallback_to_rules_if_missing=True,
    )
    assert not missing_clf.using_onnx
    fb_res = missing_clf.classify_panels(skirt_ingest.assembly, skirt_ingest.context)
    assert len(fb_res) == len(skirt_ingest.assembly.panels)
    assert all("neural_fallback_missing_weights" in c.rationale for c in fb_res.values())


# ---------------------------------------------------------------------------
# 4. GarmentCodeData v2 Specification Loader Tests
# ---------------------------------------------------------------------------

def test_gcd_loader_parses_curves_roles_and_stitches():
    sample_spec = {
        "properties": {
            "curvature_coords": "relative",
            "units_in_meter": 100,
        },
        "pattern": {
            "panel_order": ["top_front", "top_back", "left_sleeve"],
            "panels": {
                "top_front": {
                    "translation": [0.0, 120.0, 15.0],
                    "rotation": [0.0, 0.0, 0.0],
                    "vertices": [
                        [-20.0, 0.0],
                        [20.0, 0.0],
                        [20.0, 30.0],
                        [12.0, 48.0],
                        [-12.0, 48.0],
                        [-20.0, 30.0],
                    ],
                    "edges": [
                        {"endpoints": [0, 1]},
                        {"endpoints": [1, 2]},
                        {"endpoints": [2, 3], "curvature": {"type": "quadratic", "params": [[0.5, 0.25]]}},
                        {"endpoints": [3, 4], "curvature": {"type": "cubic", "params": [[0.3, -0.25], [0.7, -0.25]]}},
                        {"endpoints": [4, 5], "curvature": {"type": "circle", "params": [25.0, False, False]}},
                        {"endpoints": [5, 0]},
                    ],
                },
                "top_back": {
                    "translation": [0.0, 120.0, -15.0],
                    "rotation": [0.0, 180.0, 0.0],
                    "vertices": [
                        [-20.0, 0.0],
                        [20.0, 0.0],
                        [20.0, 30.0],
                        [12.0, 48.0],
                        [-12.0, 48.0],
                        [-20.0, 30.0],
                    ],
                    "edges": [
                        {"endpoints": [0, 1]},
                        {"endpoints": [1, 2]},
                        {"endpoints": [2, 3], "curvature": [0.5, 0.2]},
                        {"endpoints": [3, 4]},
                        {"endpoints": [4, 5], "curvature": [0.5, 0.2]},
                        {"endpoints": [5, 0]},
                    ],
                },
                "left_sleeve": {
                    "translation": [28.0, 125.0, 0.0],
                    "rotation": [0.0, 0.0, -45.0],
                    "vertices": [
                        [-10.0, 0.0],
                        [10.0, 0.0],
                        [15.0, 35.0],
                        [-15.0, 35.0],
                    ],
                    "edges": [
                        {"endpoints": [0, 1]},
                        {"endpoints": [1, 2]},
                        {"endpoints": [2, 3], "curvature": {"type": "quadratic", "params": [[0.5, -0.35]]}},
                        {"endpoints": [3, 0]},
                    ],
                },
            },
            "stitches": [
                [{"panel": "top_front", "edge": 1}, {"panel": "top_back", "edge": 5}],
                [{"panel": "top_front", "edge": 5}, {"panel": "top_back", "edge": 1}],
                [{"panel": "left_sleeve", "edge": 1}, {"panel": "left_sleeve", "edge": 3}],
            ],
        },
    }

    parsed = parse_gcd_specification(sample_spec, garment_id="unit_test_gcd")
    assert parsed is not None
    assert len(parsed.assembly.panels) == 3
    assert parsed.panel_roles["top_front"] == "bodice_front"
    assert parsed.panel_roles["top_back"] == "bodice_back"
    assert parsed.panel_roles["left_sleeve"] == "sleeve_left"
    assert len(parsed.stitches) == 3
    assert parsed.assembly.metadata.garment_category == "top"

    # Verify cm -> mm scaling (40 cm hem -> 400 mm)
    front_panel = parsed.assembly.panels[0]
    assert front_panel.segments[0].arc_length_mm == pytest.approx(400.0, abs=1e-3)

    # Verify curved spans produced valid non-straight CurveSpans
    front_curves = parsed.context.panel_curves["top_front"]
    assert front_curves[2].kind == "bezier" and len(front_curves[2].points) == 3
    assert front_curves[3].kind == "bezier" and len(front_curves[3].points) == 4
    assert front_curves[4].kind == "polyline" and len(front_curves[4].points) >= 10

    # Feature extraction produces exact 24-D edge features and 48-D panel features
    extract_sample_features(parsed)
    assert len(parsed.edge_features["top_front"]) == 6
    assert len(parsed.edge_features["left_sleeve"]) == 4
    assert parsed.panel_role_matrix is not None
    assert parsed.panel_role_matrix.shape == (3, PANEL_ROLE_FEATURE_DIM)
    assert bool(np.all(np.isfinite(parsed.panel_role_matrix)))

    # Canonical role mapper checks across categories
    assert map_gcd_panel_to_canonical_role("Lfront")[0] == "pant_front_left"
    assert map_gcd_panel_to_canonical_role("Rback")[0] == "pant_back_right"
    assert map_gcd_panel_to_canonical_role("wb_front")[0] == "waistband"
    assert map_gcd_panel_to_canonical_role("skirt_back")[0] == "skirt_back"
    assert map_gcd_panel_to_canonical_role("right_cuff")[0] == "cuff_right"
    assert map_gcd_panel_to_canonical_role("collar_stand")[0] == "collar"


# ---------------------------------------------------------------------------
# 5. Training Report & Validation Performance Assertions
# ---------------------------------------------------------------------------

def test_training_report_non_trivial_validation_performance():
    assert TRAINING_REPORT_PATH.is_file(), (
        f"Missing training report: {TRAINING_REPORT_PATH}"
    )
    report = json.loads(TRAINING_REPORT_PATH.read_text(encoding="utf-8"))

    # GPU verification
    gpu = report["gpu"]
    assert gpu["cuda_available"] is True
    assert gpu.get("sm120_matmul_ok") is True

    # Dataset counts recorded clearly
    ds = report["dataset"]
    assert ds["total_garments"] >= 500
    assert ds["train_garments"] > ds["val_garments"] > 0

    # EdgeSeamGNN non-trivial validation metrics
    seam_best = report["edge_seam_gnn"]["best_metrics"]
    assert seam_best["val_f1"] >= 0.70, f"EdgeSeamGNN val_f1 too low: {seam_best}"
    assert seam_best["val_auc"] >= 0.85, f"EdgeSeamGNN val_auc too low: {seam_best}"
    assert seam_best["val_precision"] >= 0.65
    assert seam_best["val_recall"] >= 0.65

    # PanelRoleNet non-trivial validation metrics
    role_best = report["panel_role_net"]["best_metrics"]
    assert role_best["val_top1_accuracy"] >= 0.75, f"PanelRoleNet top1 too low: {role_best}"
    assert role_best["val_top3_accuracy"] >= 0.90, f"PanelRoleNet top3 too low: {role_best}"

    # ONNX parity & latency verification
    onnx_info = report["onnx_exports"]
    assert onnx_info["seam_gnn_onnx"]["max_abs_diff_vs_pytorch"] < 1e-3
    assert onnx_info["panel_role_onnx"]["max_abs_diff_vs_pytorch"] < 1e-3
    assert onnx_info["seam_gnn_onnx"]["cpu_latency_ms"] < 50.0
    assert onnx_info["panel_role_onnx"]["cpu_latency_ms"] < 50.0
