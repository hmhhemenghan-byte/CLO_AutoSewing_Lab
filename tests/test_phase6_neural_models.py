"""
Phase 6 Neural AI Models & Warm-Started Fine-Tuning tests (`tests/test_phase6_neural_models.py`):
- Set-Transformer `PanelRoleNet` permutation equivariance, cross-panel context sensitivity,
  batched masked parity, and `N=1` `(1, 48) -> (1, 15)` shape preservation
- `M-E.GarmentCodeData` multi-edge merge augmentation (`augment_multi_edge_merge`)
  with vertex/segment/stitch remapping & train/val split isolation
- Trained `.pt` checkpoints (`models/panel_role.pt`, `models/seam_gnn.pt`) + ONNX exports
  (`N=1, 2, 5, 12` parity `< 1e-3`, CPU latency `< 50 ms`) + metric gates
  (`val_top1_accuracy > 0.84316`, `edge_seam_gnn.val_f1 >= 0.95`)
- `FeedbackRecord.panel_role_features` backward-compat & warm-started
  `retrain_from_feedback(mode="feedback")` for both `EdgeSeamGNN` and `PanelRoleNet`
  (including role-only feedback & `panel_role_feedback.onnx` production protection)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort
import pytest
import torch

from core_engine.ingest import ingest_pattern
from core_engine.ml import (
    CANONICAL_PANEL_ROLES,
    DEFAULT_PANEL_ROLE_ONNX_PATH,
    DEFAULT_SEAM_GNN_ONNX_PATH,
    FeedbackRecord,
    FeedbackStore,
    PANEL_ROLE_FEATURE_DIM,
    reconstruct_panel_role_examples_from_records,
    retrain_from_feedback,
)
from core_engine.ml.train.gcd_loader import (
    augment_multi_edge_merge,
    extract_sample_features,
    generate_parametric_garments,
)
from core_engine.ml.train.models_torch import EdgeSeamGNN, PanelRoleNet
from core_engine.semantics import apply_semantics_and_matching
from tests.fixtures.garment_builders import build_top_dxf

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
PANEL_ROLE_PT_PATH = MODELS_DIR / "panel_role.pt"
SEAM_GNN_PT_PATH = MODELS_DIR / "seam_gnn.pt"
TRAINING_REPORT_PATH = MODELS_DIR / "training_report.json"


# ---------------------------------------------------------------------------
# 1. Set-Transformer PanelRoleNet Unit Tests
# ---------------------------------------------------------------------------

def test_set_transformer_permutation_equivariance_context_and_n1(tmp_path: Path):
    torch.manual_seed(42)
    model = PanelRoleNet(
        in_dim=PANEL_ROLE_FEATURE_DIM,
        num_classes=len(CANONICAL_PANEL_ROLES),
        hidden_dim=192,
        num_blocks=3,
        num_heads=4,
        num_attn_layers=3,
        dropout=0.0,
    ).eval()

    x = torch.randn(5, PANEL_ROLE_FEATURE_DIM)
    with torch.no_grad():
        logits = model.forward_logits(x)
        probs = model(x)
        assert logits.shape == (5, len(CANONICAL_PANEL_ROLES))
        assert probs.shape == (5, len(CANONICAL_PANEL_ROLES))

        # 1. Permutation equivariance (no positional encoding)
        perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
        logits_perm = model.forward_logits(x[perm])
        assert torch.allclose(logits_perm, logits[perm], atol=1e-5)

        # 2. Cross-panel context sensitivity: modifying panel 4 changes panel 0's logits
        x_mod = x.clone()
        x_mod[4] = x_mod[4] + 3.5
        logits_mod = model.forward_logits(x_mod)
        assert not torch.allclose(logits_mod[0], logits[0], atol=1e-4)

        # 3. Batched masked parity vs single-garment forward_logits
        x_pad = torch.zeros((2, 7, PANEL_ROLE_FEATURE_DIM))
        mask = torch.zeros((2, 7), dtype=torch.bool)
        x_pad[0, :5] = x
        mask[0, :5] = True
        x_pad[1, :3] = x[:3]
        mask[1, :3] = True
        batched = model.forward_logits_batched(x_pad, mask)
        assert torch.allclose(batched[0, :5], logits, atol=1e-5)
        assert torch.allclose(batched[0, 5:], torch.zeros_like(batched[0, 5:]), atol=1e-6)

        # 4. N=1 preserves (1, 15) in PyTorch & ONNXRuntime (no bare .squeeze() bug)
        x1 = torch.randn(1, PANEL_ROLE_FEATURE_DIM)
        l1 = model.forward_logits(x1)
        p1 = model(x1)
        assert l1.shape == (1, len(CANONICAL_PANEL_ROLES))
        assert p1.shape == (1, len(CANONICAL_PANEL_ROLES))

    onnx_path = tmp_path / "test_set_role.onnx"
    torch.onnx.export(
        model,
        (torch.randn(4, PANEL_ROLE_FEATURE_DIM),),
        str(onnx_path),
        input_names=["panel_features"],
        output_names=["role_probs"],
        dynamic_axes={
            "panel_features": {0: "num_panels"},
            "role_probs": {0: "num_panels"},
        },
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for n in (1, 2, 5):
        arr = np.random.default_rng(n).normal(size=(n, PANEL_ROLE_FEATURE_DIM)).astype(np.float32)
        with torch.no_grad():
            pt_p = model(torch.from_numpy(arr)).numpy()
        ort_p = sess.run(["role_probs"], {"panel_features": arr})[0]
        assert ort_p.shape == (n, len(CANONICAL_PANEL_ROLES))
        assert float(np.max(np.abs(pt_p - ort_p))) < 1e-4
        assert np.allclose(np.sum(ort_p, axis=1), 1.0, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. M-E.GarmentCodeData Multi-Edge Merge Augmentation Tests
# ---------------------------------------------------------------------------

def test_me_garmentcodedata_multi_edge_merge_and_split_isolation():
    base_samples = generate_parametric_garments(count=12, seed=19)
    for s in base_samples:
        extract_sample_features(s)

    train_base = base_samples[:10]
    val_base = base_samples[10:]
    val_ids = {s.garment_id for s in val_base}

    augmented = augment_multi_edge_merge(train_base, fraction=0.5, seed=42)
    assert len(augmented) == 5

    for aug in augmented:
        assert aug.source == "me_gcd_merged"
        base_id = aug.garment_id.split("__me_merged")[0]
        assert base_id not in val_ids
        aug.assembly.validate()
        aug.context.validate()

        # Verify at least one panel had an edge & vertex cleanly merged
        orig = next(s for s in train_base if s.garment_id == base_id)
        orig_seg_total = sum(len(p.segments) for p in orig.assembly.panels)
        aug_seg_total = sum(len(p.segments) for p in aug.assembly.panels)
        assert aug_seg_total < orig_seg_total

        # Verify remapped stitches stay within valid segment bounds & features match
        seg_counts = {p.panel_id: len(p.segments) for p in aug.assembly.panels}
        for pa, ea, pb, eb in aug.stitches:
            assert 0 <= ea < seg_counts[pa]
            assert 0 <= eb < seg_counts[pb]
        assert aug.panel_role_matrix is not None
        assert aug.panel_role_matrix.shape == (len(aug.assembly.panels), PANEL_ROLE_FEATURE_DIM)
        for p in aug.assembly.panels:
            assert len(aug.edge_features[p.panel_id]) == len(p.segments)


# ---------------------------------------------------------------------------
# 3. Trained Checkpoints, ONNX Parity & Phase 6 Accuracy Gates
# ---------------------------------------------------------------------------

def test_trained_checkpoints_onnx_parity_and_accuracy_improvement():
    assert PANEL_ROLE_PT_PATH.is_file(), f"Missing checkpoint: {PANEL_ROLE_PT_PATH}"
    assert SEAM_GNN_PT_PATH.is_file(), f"Missing checkpoint: {SEAM_GNN_PT_PATH}"
    assert DEFAULT_PANEL_ROLE_ONNX_PATH.is_file()
    assert DEFAULT_SEAM_GNN_ONNX_PATH.is_file()
    assert TRAINING_REPORT_PATH.is_file()

    # 1. Load .pt checkpoints cleanly and check parity with exported ONNX
    role_ckpt = torch.load(str(PANEL_ROLE_PT_PATH), map_location="cpu", weights_only=True)
    assert role_ckpt["model_type"] == "SetTransformerPanelRoleNet"
    assert tuple(role_ckpt["labels"]) == CANONICAL_PANEL_ROLES
    role_model = PanelRoleNet(**role_ckpt["model_config"]).eval()
    role_model.load_state_dict(role_ckpt["model_state_dict"])

    seam_ckpt = torch.load(str(SEAM_GNN_PT_PATH), map_location="cpu", weights_only=True)
    assert seam_ckpt["model_type"] == "EdgeSeamGNN"
    seam_model = EdgeSeamGNN(**seam_ckpt["model_config"]).eval()
    seam_model.load_state_dict(seam_ckpt["model_state_dict"])

    role_sess = ort.InferenceSession(
        str(DEFAULT_PANEL_ROLE_ONNX_PATH), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(77)
    for n in (1, 2, 5, 12):
        feats = rng.normal(size=(n, PANEL_ROLE_FEATURE_DIM)).astype(np.float32)
        with torch.no_grad():
            pt_probs = role_model(torch.from_numpy(feats)).numpy()
        t0 = time.perf_counter()
        ort_probs = role_sess.run(["role_probs"], {"panel_features": feats})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        assert ort_probs.shape == (n, len(CANONICAL_PANEL_ROLES))
        assert float(np.max(np.abs(pt_probs - ort_probs))) < 1e-3
        assert np.allclose(np.sum(ort_probs, axis=1), 1.0, atol=1e-3)
        assert ms < 50.0

    # 2. Verify Phase 6 accuracy improvement over Phase 4 baseline (0.84316) & no SeamGNN regression
    report = json.loads(TRAINING_REPORT_PATH.read_text(encoding="utf-8"))
    role_best = report["panel_role_net"]["best_metrics"]
    seam_best = report["edge_seam_gnn"]["best_metrics"]
    assert role_best["val_top1_accuracy"] > 0.84316, (
        f"Expected SetTransformer PanelRoleNet val_top1_accuracy > 0.84316, got {role_best['val_top1_accuracy']}"
    )
    assert seam_best["val_f1"] >= 0.95, (
        f"Expected EdgeSeamGNN val_f1 >= 0.95 without regression, got {seam_best['val_f1']}"
    )
    assert report["me_augmentation"]["augmented_train_garments"] > 0
    assert report["onnx_exports"]["panel_role_onnx"]["n1_max_abs_diff_vs_pytorch"] < 1e-3


# ---------------------------------------------------------------------------
# 4. Warm-Started Incremental Fine-Tuning (EdgeSeamGNN + PanelRoleNet)
# ---------------------------------------------------------------------------

def test_warm_started_retrain_both_models_role_only_and_protection(tmp_path: Path):
    top_dxf = build_top_dxf(tmp_path / "retrain_top.dxf")

    # 1. Backward compatibility: old FeedbackRecord JSON without panel_role_features loads cleanly
    legacy_raw = {
        "record_id": "legacy_001",
        "timestamp_utc": "2026-12-24T00:00:00+00:00",
        "source_name": "legacy.dxf",
        "panel_edits": [],
        "added_seams": [],
        "removed_seams": [],
        "flipped_seams": [],
        "kept_seams": [],
        "edge_features": {},
        "labeled_pairs": [],
    }
    legacy_rec = FeedbackRecord.from_dict(legacy_raw)
    assert legacy_rec.panel_role_features == {}

    # 2. Record combined seam + panel role correction
    ing_before = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing_before.assembly, ing_before.context)

    ing_after = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing_after.assembly, ing_after.context)
    # Edit panel semantic_role & flip a seam direction
    target_panel = ing_after.assembly.panels[0]
    target_panel.semantic_role = "bodice_front" if target_panel.semantic_role != "bodice_front" else "bodice_back"
    if ing_after.assembly.seams:
        ing_after.assembly.seams[0].direction_b = not ing_after.assembly.seams[0].direction_b

    fb_both = tmp_path / "fb_both.jsonl"
    store_both = FeedbackStore(fb_both)
    rec_both = store_both.record_correction(
        ing_before.assembly,
        ing_after.assembly,
        ing_before.context,
        ing_after.context,
        source_name="retrain_top.dxf",
        notes="panel role + seam direction fix",
    )
    assert len(rec_both.panel_role_features) == len(ing_after.assembly.panels)
    role_exs = reconstruct_panel_role_examples_from_records([rec_both])
    assert len(role_exs) == 1
    assert role_exs[0]["num_edited"] == 1

    # Snapshot production hashes to verify tests never mutate repo models/
    orig_role_hash = hashlib.sha256(DEFAULT_PANEL_ROLE_ONNX_PATH.read_bytes()).hexdigest()
    orig_seam_hash = hashlib.sha256(DEFAULT_SEAM_GNN_ONNX_PATH.read_bytes()).hexdigest()

    iso_out = tmp_path / "iso_warm"
    res_warm = retrain_from_feedback(
        feedback_jsonl_path=fb_both,
        models_dir=MODELS_DIR,
        output_models_dir=iso_out,
        base_checkpoint_path=SEAM_GNN_PT_PATH,
        base_role_checkpoint_path=PANEL_ROLE_PT_PATH,
        mode="feedback",
        epochs=2,
    )
    assert res_warm["status"] == "succeeded"
    assert res_warm["base_checkpoint_used"] is True
    assert res_warm["production_protected"] is False
    assert (iso_out / "seam_gnn.onnx").is_file()
    assert (iso_out / "seam_gnn.pt").is_file()

    pr_res = res_warm["panel_role_retrain"]
    assert pr_res["status"] == "succeeded"
    assert pr_res["base_checkpoint_used"] is True
    assert pr_res["num_garments"] == 1
    assert pr_res["num_edited_panels"] == 1
    assert (iso_out / "panel_role.onnx").is_file()
    assert (iso_out / "panel_role.pt").is_file()

    # Verify exported panel_role.onnx works for N=1 and multi-panel
    sess = ort.InferenceSession(str(iso_out / "panel_role.onnx"), providers=["CPUExecutionProvider"])
    for n in (1, len(ing_after.assembly.panels)):
        out = sess.run(["role_probs"], {"panel_features": np.zeros((n, PANEL_ROLE_FEATURE_DIM), dtype=np.float32)})[0]
        assert out.shape == (n, len(CANONICAL_PANEL_ROLES))
        assert np.allclose(np.sum(out, axis=1), 1.0, atol=1e-3)

    # 3. Role-only feedback (no seam pairs, only panel_edits) must NOT skip with no_feedback_pairs
    ing_b2 = ingest_pattern(top_dxf, garment_category="top")
    ing_a2 = ingest_pattern(top_dxf, garment_category="top")
    ing_a2.assembly.panels[0].semantic_role = "bodice_front"
    fb_role_only = tmp_path / "fb_role_only.jsonl"
    FeedbackStore(fb_role_only).record_correction(
        ing_b2.assembly,
        ing_a2.assembly,
        ing_b2.context,
        ing_a2.context,
        source_name="role_only.dxf",
    )
    iso_role = tmp_path / "iso_role_only"
    res_role_only = retrain_from_feedback(
        feedback_jsonl_path=fb_role_only,
        models_dir=MODELS_DIR,
        output_models_dir=iso_role,
        base_role_checkpoint_path=PANEL_ROLE_PT_PATH,
        mode="feedback",
        epochs=2,
    )
    assert res_role_only["status"] == "succeeded"
    assert res_role_only["num_graphs"] == 0
    assert res_role_only["panel_role_retrain"]["status"] == "succeeded"
    assert (iso_role / "panel_role.onnx").is_file()
    assert (iso_role / "panel_role.pt").is_file()

    # 4. Production protection for PanelRoleNet when output_models_dir is None & no panel_role.pt exists
    fake_prod = tmp_path / "fake_prod_models"
    fake_prod.mkdir(parents=True, exist_ok=True)
    sentinel_role = fake_prod / "panel_role.onnx"
    sentinel_role.write_bytes(b"SENTINEL_PRODUCTION_PANEL_ROLE_ONNX")
    sentinel_hash = hashlib.sha256(sentinel_role.read_bytes()).hexdigest()

    res_prot = retrain_from_feedback(
        feedback_jsonl_path=fb_role_only,
        models_dir=fake_prod,
        output_models_dir=None,
        mode="feedback",
        epochs=2,
    )
    assert res_prot["status"] == "succeeded"
    assert res_prot["panel_role_retrain"]["production_protected"] is True
    assert hashlib.sha256(sentinel_role.read_bytes()).hexdigest() == sentinel_hash
    assert (fake_prod / "panel_role_feedback.onnx").is_file()
    assert (fake_prod / "panel_role_feedback.pt").is_file()

    # Verify repo production models remained completely untouched during all tests
    assert hashlib.sha256(DEFAULT_PANEL_ROLE_ONNX_PATH.read_bytes()).hexdigest() == orig_role_hash
    assert hashlib.sha256(DEFAULT_SEAM_GNN_ONNX_PATH.read_bytes()).hexdigest() == orig_seam_hash


def test_retrain_lazy_torch_import_in_inference_bundle():
    code = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def block_torch(name, *args, **kwargs):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "        raise ModuleNotFoundError('No module named torch')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = block_torch\n"
        "import core_engine.ml\n"
        "import core_engine.pipeline\n"
        "from core_engine.ml import FeedbackStore, RetrainJobManager, retrain_from_feedback\n"
        "try:\n"
        "    retrain_from_feedback()\n"
        "except RuntimeError as exc:\n"
        "    assert 'PyTorch is required' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected RuntimeError when torch is absent')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"

