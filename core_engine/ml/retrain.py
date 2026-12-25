"""
Phase 5 Active-Learning Feedback Retrain Orchestrator (`core_engine.ml.retrain`).

Reconstructs full panel-pair cyclic graphs from `FeedbackStore` JSONL records,
fine-tunes `EdgeSeamGNN`, validates ONNX exports + CPU ORT + non-regression,
protects production `models/seam_gnn.onnx` when no base `.pt` checkpoint exists,
and provides a thread-safe single-flight `RetrainJobManager` for CLI / Web UI.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import random
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np

from core_engine.ml.features_24d import EdgeFeatureVector
from core_engine.ml.feedback_store import FeedbackRecord, FeedbackStore
from core_engine.ml.neural_classifier import (
    CANONICAL_PANEL_ROLES,
    PANEL_ROLE_FEATURE_DIM,
    ROLE_TO_INDEX,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR: Path = REPO_ROOT / "models"
DEFAULT_FEEDBACK_JSONL_PATH: Path = REPO_ROOT / "data" / "feedback" / "corrections.jsonl"
VALID_RETRAIN_MODES = ("feedback", "full")


def _require_torch() -> Tuple[Any, Any]:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for retraining (`retrain_from_feedback`). "
            "Install `torch` in your environment to enable model retraining."
        ) from exc
    return torch, F


class RetrainInProgressError(RuntimeError):
    """Raised when a retrain job is requested while another job is queued/running."""

    def __init__(self, message: str, *, job_id: Optional[str] = None) -> None:
        super().__init__(message)
        self.job_id = job_id


def reconstruct_panel_pair_graphs_from_records(
    records: Sequence[FeedbackRecord],
) -> List[Dict[str, Any]]:
    """
    Reconstruct full panel-pair cyclic graphs `(va, vb, gt, valid_pair, is_self)`
    from `FeedbackRecord.edge_features` and `FeedbackRecord.labeled_pairs`.
    """
    graphs: List[Dict[str, Any]] = []

    for rec in records:
        edges_by_panel: Dict[str, List[EdgeFeatureVector]] = {}
        idx_map_by_panel: Dict[str, Dict[int, int]] = {}
        for pid, items in rec.edge_features.items():
            parsed = sorted(
                (EdgeFeatureVector.from_dict(it) for it in items),
                key=lambda ef: ef.interval_index,
            )
            if not parsed:
                continue
            edges_by_panel[pid] = parsed
            idx_map_by_panel[pid] = {
                ef.interval_index: pos for pos, ef in enumerate(parsed)
            }

        grouped: Dict[Tuple[str, str], List[Tuple[int, int, int]]] = {}
        for lp in rec.labeled_pairs:
            pa = str(lp["panel_a"])
            pb = str(lp["panel_b"])
            ia = int(lp["interval_a"])
            ib = int(lp["interval_b"])
            lbl = 1 if int(lp["label"]) != 0 else 0
            if pa not in edges_by_panel or pb not in edges_by_panel:
                continue
            if ia not in idx_map_by_panel[pa] or ib not in idx_map_by_panel[pb]:
                continue
            if pa <= pb:
                grouped.setdefault((pa, pb), []).append(
                    (idx_map_by_panel[pa][ia], idx_map_by_panel[pb][ib], lbl)
                )
            else:
                grouped.setdefault((pb, pa), []).append(
                    (idx_map_by_panel[pb][ib], idx_map_by_panel[pa][ia], lbl)
                )

        for (pa, pb), pairs in sorted(grouped.items()):
            fa = edges_by_panel[pa]
            fb = edges_by_panel[pb]
            na, nb = len(fa), len(fb)
            if na == 0 or nb == 0:
                continue
            va = np.stack([ef.vector for ef in fa], axis=0).astype(np.float32)
            vb = np.stack([ef.vector for ef in fb], axis=0).astype(np.float32)
            gt = np.zeros((na, nb), dtype=np.float32)
            valid_mask = np.zeros((na, nb), dtype=bool)
            is_self = pa == pb

            for ra, rb, lbl in pairs:
                if is_self and ra == rb:
                    continue
                valid_mask[ra, rb] = True
                if lbl == 1:
                    gt[ra, rb] = 1.0
                if is_self:
                    valid_mask[rb, ra] = True
                    if lbl == 1:
                        gt[rb, ra] = 1.0

            if not bool(np.any(valid_mask)):
                continue

            graphs.append(
                {
                    "va": va,
                    "vb": vb,
                    "gt": gt,
                    "valid_pair": valid_mask,
                    "is_self": is_self,
                    "source": "designer_feedback",
                    "garment_id": rec.record_id,
                }
            )

    return graphs


def _collate_feedback_batch(
    batch: Sequence[Dict[str, Any]],
    device: Any,
) -> Dict[str, Any]:
    """Collate feedback graphs while preserving explicit `valid_pair` supervision masks."""
    torch, _ = _require_torch()
    from core_engine.ml.train.train_and_export import _collate_pair_batch

    collated = _collate_pair_batch(batch, device)
    bsz = len(batch)
    la = collated["gt"].shape[1]
    lb = collated["gt"].shape[2]
    vp_np = np.zeros((bsz, la, lb), dtype=bool)
    for b, ex in enumerate(batch):
        na, nb = ex["va"].shape[0], ex["vb"].shape[0]
        vp_np[b, :na, :nb] = ex["valid_pair"]
    collated["valid_pair"] = torch.from_numpy(vp_np).to(device, non_blocking=True)
    return collated


def _evaluate_feedback_graphs(
    model: Any,
    graphs: Sequence[Dict[str, Any]],
    device: Any,
    *,
    batch_size: int = 32,
) -> Dict[str, float]:
    torch, _ = _require_torch()
    from core_engine.ml.train.train_and_export import (
        _binary_metrics,
        _seam_loss_batched_fn,
    )

    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            chunk = graphs[start : start + batch_size]
            b = _collate_feedback_batch(chunk, device)
            probs, log_plan, logits = model.forward_batched_with_plan(
                b["va"], b["vb"], b["mask_a"], b["mask_b"], b["len_a"], b["len_b"]
            )
            loss = _seam_loss_batched_fn(
                log_plan, logits, b["gt"], b["mask_a"], b["mask_b"], b["valid_pair"]
            )
            total_loss += float(loss.item())
            n_batches += 1

            probs_np = probs.detach().cpu().numpy()
            valid_np = b["valid_pair"].detach().cpu().numpy()
            gt_np = b["gt"].detach().cpu().numpy()
            for i in range(len(chunk)):
                m = valid_np[i]
                all_y.append(gt_np[i][m].reshape(-1))
                all_p.append(probs_np[i][m].reshape(-1))

    y_cat = np.concatenate(all_y, axis=0) if all_y else np.zeros((0,), dtype=np.float32)
    p_cat = np.concatenate(all_p, axis=0) if all_p else np.zeros((0,), dtype=np.float32)
    bm = _binary_metrics(y_cat, p_cat, threshold=0.50) if y_cat.size else {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    return {
        "loss": round(total_loss / max(1, n_batches), 5),
        "f1": round(float(bm["f1"]), 5),
        "precision": round(float(bm["precision"]), 5),
        "recall": round(float(bm["recall"]), 5),
        "num_supervised_pairs": int(y_cat.size),
    }


def _validate_exported_onnx(
    onnx_path: Path,
    sample_graph: Dict[str, Any],
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if len(inputs) != 2 or len(outputs) != 1:
        raise ValueError(
            f"Expected 2 inputs and 1 output in exported ONNX, got {len(inputs)} / {len(outputs)}"
        )

    rng = np.random.default_rng(7)
    ea_dummy = np.abs(rng.normal(size=(4, 24)).astype(np.float32)) * 50.0 + 20.0
    eb_dummy = np.abs(rng.normal(size=(5, 24)).astype(np.float32)) * 50.0 + 20.0
    out_dummy = sess.run([outputs[0].name], {inputs[0].name: ea_dummy, inputs[1].name: eb_dummy})[0]
    if out_dummy.shape != (4, 5):
        raise ValueError(f"Dummy ONNX shape mismatch: {out_dummy.shape} != (4, 5)")
    if not bool(np.all(np.isfinite(out_dummy))):
        raise ValueError("Dummy ONNX output contains NaN/Inf")
    if float(np.min(out_dummy)) < -1e-5 or float(np.max(out_dummy)) > 1.0 + 1e-5:
        raise ValueError(
            f"Dummy ONNX output out of [0, 1]: [{np.min(out_dummy)}, {np.max(out_dummy)}]"
        )

    va = sample_graph["va"].astype(np.float32)
    vb = sample_graph["vb"].astype(np.float32)
    out_real = sess.run([outputs[0].name], {inputs[0].name: va, inputs[1].name: vb})[0]
    if out_real.shape != (va.shape[0], vb.shape[0]) or not bool(np.all(np.isfinite(out_real))):
        raise ValueError("Feedback graph ONNX verification failed")

    return {
        "dummy_shape": list(out_dummy.shape),
        "dummy_min": round(float(np.min(out_dummy)), 6),
        "dummy_max": round(float(np.max(out_dummy)), 6),
        "size_bytes": int(onnx_path.stat().st_size),
    }


def reconstruct_panel_role_examples_from_records(
    records: Sequence[FeedbackRecord],
) -> List[Dict[str, Any]]:
    """
    Reconstruct full-garment Set-Transformer examples from `FeedbackRecord`s
    that carry `panel_role_features` and `panel_edits` targeting canonical roles.
    """
    examples: List[Dict[str, Any]] = []
    for rec in records:
        if not rec.panel_role_features:
            continue
        edited_targets: Dict[str, int] = {}
        for edit in rec.panel_edits:
            if not isinstance(edit, dict):
                continue
            if edit.get("change_type") not in ("panel_modified", "panel_added"):
                continue
            pid = str(edit.get("panel_id", ""))
            after_role = edit.get("after_role")
            if (
                pid
                and pid in rec.panel_role_features
                and isinstance(after_role, str)
                and after_role in ROLE_TO_INDEX
            ):
                edited_targets[pid] = int(ROLE_TO_INDEX[after_role])

        if not edited_targets:
            continue

        panel_ids = sorted(rec.panel_role_features.keys())
        rows: List[np.ndarray] = []
        edited_mask: List[bool] = []
        targets: List[int] = []
        for pid in panel_ids:
            vec = np.asarray(rec.panel_role_features[pid], dtype=np.float32)
            if vec.shape != (PANEL_ROLE_FEATURE_DIM,):
                continue
            rows.append(vec)
            if pid in edited_targets:
                edited_mask.append(True)
                targets.append(edited_targets[pid])
            else:
                edited_mask.append(False)
                targets.append(0)

        if not rows or not any(edited_mask):
            continue

        examples.append(
            {
                "x": np.stack(rows, axis=0).astype(np.float32),
                "edited_mask": np.asarray(edited_mask, dtype=bool),
                "targets": np.asarray(targets, dtype=np.int64),
                "garment_id": rec.record_id,
                "num_edited": int(sum(1 for flag in edited_mask if flag)),
            }
        )
    return examples


def _evaluate_panel_role_examples(
    model: Any,
    examples: Sequence[Dict[str, Any]],
    device: Any,
) -> Dict[str, Any]:
    torch, F = _require_torch()
    model.eval()
    total_loss = 0.0
    correct = 0
    total_edited = 0

    with torch.no_grad():
        for ex in examples:
            x = torch.from_numpy(ex["x"]).to(device)
            mask = torch.from_numpy(ex["edited_mask"]).to(device)
            targets = torch.from_numpy(ex["targets"]).to(device)
            logits = model.forward_logits(x)
            loss = F.cross_entropy(logits[mask], targets[mask])
            n_ed = int(mask.sum().item())
            total_loss += float(loss.item()) * n_ed
            preds = torch.argmax(logits[mask], dim=-1)
            correct += int((preds == targets[mask]).sum().item())
            total_edited += n_ed

    return {
        "loss": round(total_loss / max(1, total_edited), 5),
        "top1_accuracy": round(float(correct) / max(1, total_edited), 5),
        "num_edited_panels": int(total_edited),
    }


def _validate_exported_role_onnx(
    onnx_path: Path,
    sample_x: np.ndarray,
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output in exported role ONNX, got {len(inputs)} / {len(outputs)}"
        )

    num_classes = len(CANONICAL_PANEL_ROLES)
    rng = np.random.default_rng(13)
    x1 = rng.normal(size=(1, PANEL_ROLE_FEATURE_DIM)).astype(np.float32)
    out1 = sess.run([outputs[0].name], {inputs[0].name: x1})[0]
    if out1.shape != (1, num_classes):
        raise ValueError(f"PanelRoleNet ONNX N=1 shape mismatch: {out1.shape} != (1, {num_classes})")
    if not bool(np.all(np.isfinite(out1))) or not np.allclose(np.sum(out1, axis=1), 1.0, atol=1e-3):
        raise ValueError("PanelRoleNet ONNX N=1 probability check failed")

    xr = np.asarray(sample_x, dtype=np.float32)
    outr = sess.run([outputs[0].name], {inputs[0].name: xr})[0]
    if outr.shape != (xr.shape[0], num_classes) or not bool(np.all(np.isfinite(outr))):
        raise ValueError("PanelRoleNet ONNX multi-panel verification failed")

    return {
        "n1_shape": list(out1.shape),
        "sample_shape": list(outr.shape),
        "size_bytes": int(onnx_path.stat().st_size),
    }


def _atomic_swap_with_backup(tmp_path: Path, target_path: Path) -> Optional[Path]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Optional[Path] = None
    if target_path.exists():
        backup_path = Path(str(target_path) + ".bak")
        shutil.copy2(str(target_path), str(backup_path))
    os.replace(str(tmp_path), str(target_path))
    return backup_path


def _load_seam_model_from_checkpoint(
    ckpt_path: Optional[Path],
    device: Any,
) -> Tuple[Any, Dict[str, Any]]:
    torch, _ = _require_torch()
    from core_engine.ml.train.models_torch import EdgeSeamGNN

    default_cfg: Dict[str, Any] = {
        "edge_in_dim": 24,
        "pair_in_dim": 8,
        "hidden_dim": 128,
        "num_gnn_layers": 5,
        "num_heads": 4,
        "dropout": 0.10,
        "sinkhorn_iters": 25,
    }
    if ckpt_path is not None and ckpt_path.is_file():
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            cfg = dict(default_cfg)
            if isinstance(payload.get("model_config"), dict):
                cfg.update(payload["model_config"])
            model = EdgeSeamGNN(**cfg).to(device)
            model.load_state_dict(payload["model_state_dict"])
            return model, cfg
        model = EdgeSeamGNN(**default_cfg).to(device)
        model.load_state_dict(payload)
        return model, default_cfg
    return EdgeSeamGNN(**default_cfg).to(device), default_cfg


def _load_role_model_from_checkpoint(
    ckpt_path: Optional[Path],
    device: Any,
) -> Tuple[Any, Dict[str, Any]]:
    torch, _ = _require_torch()
    from core_engine.ml.train.models_torch import PanelRoleNet

    default_cfg: Dict[str, Any] = {
        "in_dim": PANEL_ROLE_FEATURE_DIM,
        "num_classes": len(CANONICAL_PANEL_ROLES),
        "hidden_dim": 192,
        "num_blocks": 3,
        "num_heads": 4,
        "num_attn_layers": 3,
        "dropout": 0.15,
    }
    if ckpt_path is not None and ckpt_path.is_file():
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            cfg = dict(default_cfg)
            if isinstance(payload.get("model_config"), dict):
                cfg.update(payload["model_config"])
            model = PanelRoleNet(**cfg).to(device)
            model.load_state_dict(payload["model_state_dict"])
            return model, cfg
        model = PanelRoleNet(**default_cfg).to(device)
        model.load_state_dict(payload)
        return model, default_cfg
    return PanelRoleNet(**default_cfg).to(device), default_cfg


def _finetune_panel_role_from_examples(
    role_examples: Sequence[Dict[str, Any]],
    *,
    prod_models_dir: Path,
    output_models_dir: Optional[Union[str, Path]],
    base_role_checkpoint_path: Optional[Union[str, Path]],
    device: Any,
    epochs_int: int,
    lr: float,
    seed: int,
) -> Dict[str, Any]:
    torch, F = _require_torch()
    from core_engine.ml.train.train_and_export import _export_single_file_onnx
    role_ckpt_path = (
        Path(base_role_checkpoint_path)
        if base_role_checkpoint_path is not None
        else (prod_models_dir / "panel_role.pt")
    )
    has_role_ckpt = role_ckpt_path.is_file()

    if output_models_dir is not None:
        target_dir = Path(output_models_dir)
        target_onnx = target_dir / "panel_role.onnx"
        target_ckpt = target_dir / "panel_role.pt"
        production_protected = False
    elif has_role_ckpt:
        target_dir = prod_models_dir
        target_onnx = prod_models_dir / "panel_role.onnx"
        target_ckpt = prod_models_dir / "panel_role.pt"
        production_protected = False
    else:
        target_dir = prod_models_dir
        target_onnx = prod_models_dir / "panel_role_feedback.onnx"
        target_ckpt = prod_models_dir / "panel_role_feedback.pt"
        production_protected = True

    role_model, role_cfg = _load_role_model_from_checkpoint(
        role_ckpt_path if has_role_ckpt else None, device
    )
    if not has_role_ckpt:
        all_rows = np.concatenate([ex["x"] for ex in role_examples], axis=0)
        r_mean = torch.from_numpy(np.mean(all_rows, axis=0).astype(np.float32))
        r_std = torch.from_numpy(np.maximum(np.std(all_rows, axis=0), 1e-4).astype(np.float32))
        role_model.set_normalization_stats(r_mean, r_std)

    before_m = _evaluate_panel_role_examples(role_model, role_examples, device)
    optimizer = torch.optim.AdamW(role_model.parameters(), lr=float(lr), weight_decay=1e-4)
    rng = random.Random(int(seed))

    for _epoch in range(epochs_int):
        role_model.train()
        shuffled = list(role_examples)
        rng.shuffle(shuffled)
        for ex in shuffled:
            x = torch.from_numpy(ex["x"]).to(device)
            mask = torch.from_numpy(ex["edited_mask"]).to(device)
            targets = torch.from_numpy(ex["targets"]).to(device)
            logits = role_model.forward_logits(x)
            loss = F.cross_entropy(logits[mask], targets[mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(role_model.parameters(), max_norm=2.0)
            optimizer.step()

    after_m = _evaluate_panel_role_examples(role_model, role_examples, device)
    num_edited_panels = int(after_m["num_edited_panels"])

    if has_role_ckpt and (
        after_m["loss"] > before_m["loss"] * 1.25 + 0.05
        and after_m["top1_accuracy"] < before_m["top1_accuracy"] - 0.15
    ):
        return {
            "status": "skipped",
            "reason": "feedback_regression_detected",
            "num_garments": len(role_examples),
            "num_edited_panels": num_edited_panels,
            "before_top1": before_m["top1_accuracy"],
            "after_top1": after_m["top1_accuracy"],
            "before_loss": before_m["loss"],
            "after_loss": after_m["loss"],
            "onnx_path": None,
            "checkpoint_path": None,
            "base_checkpoint_used": has_role_ckpt,
            "production_protected": production_protected,
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_onnx = Path(str(target_onnx) + ".tmp")
    tmp_ckpt = Path(str(target_ckpt) + ".tmp")
    try:
        _export_single_file_onnx(
            role_model,
            (torch.randn(4, PANEL_ROLE_FEATURE_DIM),),
            tmp_onnx,
            input_names=["panel_features"],
            output_names=["role_probs"],
            dynamic_axes={
                "panel_features": {0: "num_panels"},
                "role_probs": {0: "num_panels"},
            },
            opset_version=17,
        )
        onnx_check = _validate_exported_role_onnx(tmp_onnx, role_examples[0]["x"])
        backup_onnx = _atomic_swap_with_backup(tmp_onnx, target_onnx)

        ckpt_payload = {
            "schema_version": "1.0.0",
            "model_type": "SetTransformerPanelRoleNet",
            "model_config": dict(role_cfg),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in role_model.state_dict().items()
            },
            "labels": list(CANONICAL_PANEL_ROLES),
            "best_metrics": {
                "feedback_top1_accuracy": after_m["top1_accuracy"],
                "feedback_loss": after_m["loss"],
            },
        }
        torch.save(ckpt_payload, str(tmp_ckpt))
        _atomic_swap_with_backup(tmp_ckpt, target_ckpt)
    finally:
        if tmp_onnx.exists():
            tmp_onnx.unlink(missing_ok=True)
        if tmp_ckpt.exists():
            tmp_ckpt.unlink(missing_ok=True)

    return {
        "status": "succeeded",
        "num_garments": len(role_examples),
        "num_edited_panels": num_edited_panels,
        "before_top1": before_m["top1_accuracy"],
        "after_top1": after_m["top1_accuracy"],
        "before_loss": before_m["loss"],
        "after_loss": after_m["loss"],
        "onnx_path": str(target_onnx),
        "checkpoint_path": str(target_ckpt),
        "backup_onnx_path": str(backup_onnx) if backup_onnx is not None else None,
        "base_checkpoint_used": has_role_ckpt,
        "production_protected": production_protected,
        "onnx_check": onnx_check,
    }


def retrain_from_feedback(
    *,
    feedback_jsonl_path: Union[str, Path] = DEFAULT_FEEDBACK_JSONL_PATH,
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
    output_models_dir: Optional[Union[str, Path]] = None,
    base_checkpoint_path: Optional[Union[str, Path]] = None,
    base_role_checkpoint_path: Optional[Union[str, Path]] = None,
    mode: str = "feedback",
    epochs: int = 5,
    lr: float = 5e-4,
    seed: int = 42,
    npz_export_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Warm-started incremental fine-tuning of `EdgeSeamGNN` and `PanelRoleNet`
    Set-Transformer on active-learning `FeedbackStore` records (or full training
    when `mode="full"`).

    Safety guarantees:
    - Never overwrites production `models/seam_gnn.onnx` or `models/panel_role.onnx`
      from freshly initialized weights when no base `.pt` checkpoint exists; writes
      to `models/*_feedback.onnx` unless the base `.pt` checkpoint exists or an
      explicit `output_models_dir` is passed.
    - Runs ONNX checker + CPU ORT dummy check (including `N=1` for `PanelRoleNet`)
      + feedback non-regression check before `.bak` backup + atomic `os.replace(...)`.
    """
    norm_mode = (mode or "feedback").strip().lower()
    if norm_mode not in VALID_RETRAIN_MODES:
        raise ValueError(
            f"Unknown retrain mode {mode!r}; expected one of {VALID_RETRAIN_MODES}"
        )
    epochs_int = max(1, int(epochs))

    prod_models_dir = Path(models_dir)
    torch, _ = _require_torch()
    if norm_mode == "full":
        from core_engine.ml.train.train_and_export import run_training_pipeline

        target_dir = Path(output_models_dir) if output_models_dir is not None else prod_models_dir
        report = run_training_pipeline(
            models_dir=target_dir,
            seam_epochs=epochs_int,
            seed=int(seed),
        )
        return {
            "status": "succeeded",
            "mode": "full",
            "models_dir": str(target_dir),
            "onnx_path": str(target_dir / "seam_gnn.onnx"),
            "report": report,
        }

    fb_path = Path(feedback_jsonl_path)
    store = FeedbackStore(fb_path)
    records = store.load_records()

    # Export .npz audit/dataset stats cleanly
    if npz_export_path is not None:
        npz_stats = store.export_training_npz(npz_export_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            npz_stats = store.export_training_npz(Path(td) / "feedback_pairs.npz")

    graphs = reconstruct_panel_pair_graphs_from_records(records)
    role_examples = reconstruct_panel_role_examples_from_records(records)
    has_seam_data = (npz_stats.get("total_pairs", 0) > 0) and bool(graphs)
    has_role_data = bool(role_examples)

    if not has_seam_data and not has_role_data:
        return {
            "status": "skipped",
            "reason": "no_feedback_pairs",
            "mode": "feedback",
            "feedback_jsonl_path": str(fb_path),
            "npz_stats": npz_stats,
            "num_graphs": 0,
        }

    from core_engine.ml.train.train_and_export import (
        _compute_edge_and_pair_stats,
        _export_single_file_onnx,
        _seam_loss_batched_fn,
    )

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    role_retrain_summary: Optional[Dict[str, Any]] = None
    if has_role_data:
        role_retrain_summary = _finetune_panel_role_from_examples(
            role_examples,
            prod_models_dir=prod_models_dir,
            output_models_dir=output_models_dir,
            base_role_checkpoint_path=base_role_checkpoint_path,
            device=device,
            epochs_int=epochs_int,
            lr=lr,
            seed=seed,
        )

    if not has_seam_data:
        out_role_only: Dict[str, Any] = {
            "status": role_retrain_summary["status"] if role_retrain_summary else "skipped",
            "mode": "feedback",
            "epochs": epochs_int,
            "device": str(device),
            "feedback_jsonl_path": str(fb_path),
            "npz_stats": npz_stats,
            "num_graphs": 0,
            "before_metrics": None,
            "after_metrics": None,
            "onnx_path": None,
            "checkpoint_path": None,
            "backup_onnx_path": None,
            "base_checkpoint_used": False,
            "production_protected": False,
            "onnx_check": None,
            "panel_role_retrain": role_retrain_summary,
        }
        return out_role_only

    ckpt_path = (
        Path(base_checkpoint_path)
        if base_checkpoint_path is not None
        else (prod_models_dir / "seam_gnn.pt")
    )
    has_base_ckpt = ckpt_path.is_file()

    if output_models_dir is not None:
        target_dir = Path(output_models_dir)
        target_onnx = target_dir / "seam_gnn.onnx"
        target_ckpt = target_dir / "seam_gnn.pt"
        production_protected = False
    elif has_base_ckpt:
        target_dir = prod_models_dir
        target_onnx = prod_models_dir / "seam_gnn.onnx"
        target_ckpt = prod_models_dir / "seam_gnn.pt"
        production_protected = False
    else:
        target_dir = prod_models_dir
        target_onnx = prod_models_dir / "seam_gnn_feedback.onnx"
        target_ckpt = prod_models_dir / "seam_gnn_feedback.pt"
        production_protected = True

    model, seam_cfg = _load_seam_model_from_checkpoint(
        ckpt_path if has_base_ckpt else None, device
    )
    if not has_base_ckpt:
        e_mean, e_std, p_mean, p_std = _compute_edge_and_pair_stats(graphs)
        model.set_normalization_stats(e_mean, e_std, p_mean, p_std)

    before_metrics = _evaluate_feedback_graphs(model, graphs, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    rng = random.Random(int(seed))
    batch_size = min(32, max(1, len(graphs)))

    for _epoch in range(epochs_int):
        model.train()
        shuffled = list(graphs)
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), batch_size):
            chunk = shuffled[start : start + batch_size]
            b = _collate_feedback_batch(chunk, device)
            _, log_plan, logits = model.forward_batched_with_plan(
                b["va"], b["vb"], b["mask_a"], b["mask_b"], b["len_a"], b["len_b"]
            )
            loss = _seam_loss_batched_fn(
                log_plan, logits, b["gt"], b["mask_a"], b["mask_b"], b["valid_pair"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

    after_metrics = _evaluate_feedback_graphs(model, graphs, device)

    # Non-regression check when fine-tuning an existing checkpoint
    if has_base_ckpt and (
        after_metrics["loss"] > before_metrics["loss"] * 1.25 + 0.05
        and after_metrics["f1"] < before_metrics["f1"] - 0.10
    ):
        res_skip: Dict[str, Any] = {
            "status": "skipped",
            "reason": "feedback_regression_detected",
            "mode": "feedback",
            "feedback_jsonl_path": str(fb_path),
            "npz_stats": npz_stats,
            "num_graphs": len(graphs),
            "before_metrics": before_metrics,
            "after_metrics": after_metrics,
            "production_protected": production_protected,
        }
        if role_retrain_summary is not None:
            res_skip["panel_role_retrain"] = role_retrain_summary
        return res_skip

    # Export to staging .tmp, verify ONNX + CPU ORT, backup existing .bak, atomic swap
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_onnx = Path(str(target_onnx) + ".tmp")
    tmp_ckpt = Path(str(target_ckpt) + ".tmp")
    try:
        _export_single_file_onnx(
            model,
            (torch.randn(6, 24), torch.randn(5, 24)),
            tmp_onnx,
            input_names=["edges_a", "edges_b"],
            output_names=["seam_probs"],
            dynamic_axes={
                "edges_a": {0: "Na"},
                "edges_b": {0: "Nb"},
                "seam_probs": {0: "Na", 1: "Nb"},
            },
            opset_version=17,
        )
        onnx_check = _validate_exported_onnx(tmp_onnx, graphs[0])
        backup_onnx = _atomic_swap_with_backup(tmp_onnx, target_onnx)

        seam_ckpt_payload = {
            "schema_version": "1.0.0",
            "model_type": "EdgeSeamGNN",
            "model_config": dict(seam_cfg),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "best_metrics": dict(after_metrics),
        }
        torch.save(seam_ckpt_payload, str(tmp_ckpt))
        _atomic_swap_with_backup(tmp_ckpt, target_ckpt)
    finally:
        if tmp_onnx.exists():
            tmp_onnx.unlink(missing_ok=True)
        if tmp_ckpt.exists():
            tmp_ckpt.unlink(missing_ok=True)

    result: Dict[str, Any] = {
        "status": "succeeded",
        "mode": "feedback",
        "epochs": epochs_int,
        "device": str(device),
        "feedback_jsonl_path": str(fb_path),
        "npz_stats": npz_stats,
        "num_graphs": len(graphs),
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "onnx_path": str(target_onnx),
        "checkpoint_path": str(target_ckpt),
        "backup_onnx_path": str(backup_onnx) if backup_onnx is not None else None,
        "base_checkpoint_used": has_base_ckpt,
        "production_protected": production_protected,
        "onnx_check": onnx_check,
    }
    if role_retrain_summary is not None:
        result["panel_role_retrain"] = role_retrain_summary
    return result


class RetrainJobManager:
    """Thread-safe single-flight manager for background or synchronous model retraining."""

    def __init__(
        self,
        *,
        feedback_jsonl_path: Union[str, Path] = DEFAULT_FEEDBACK_JSONL_PATH,
        models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
        output_models_dir: Optional[Union[str, Path]] = None,
        base_checkpoint_path: Optional[Union[str, Path]] = None,
        base_role_checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.feedback_jsonl_path = Path(feedback_jsonl_path)
        self.models_dir = Path(models_dir)
        self.output_models_dir = Path(output_models_dir) if output_models_dir is not None else None
        self.base_checkpoint_path = Path(base_checkpoint_path) if base_checkpoint_path is not None else None
        self.base_role_checkpoint_path = (
            Path(base_role_checkpoint_path)
            if base_role_checkpoint_path is not None
            else None
        )
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._latest_job_id: Optional[str] = None
        self._active_job_id: Optional[str] = None

    def start_job(
        self,
        *,
        mode: str = "feedback",
        epochs: int = 5,
        background: bool = True,
        lr: float = 5e-4,
        seed: int = 42,
    ) -> Dict[str, Any]:
        norm_mode = (mode or "feedback").strip().lower()
        if norm_mode not in VALID_RETRAIN_MODES:
            raise ValueError(
                f"Unknown retrain mode {mode!r}; expected one of {VALID_RETRAIN_MODES}"
            )
        epochs_int = int(epochs)
        if epochs_int < 1 or epochs_int > 200:
            raise ValueError(f"epochs must be in [1, 200], got {epochs_int}")

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.get("status") in ("queued", "running"):
                    raise RetrainInProgressError(
                        f"Retrain job {self._active_job_id} is already {active['status']}.",
                        job_id=self._active_job_id,
                    )

            job_id = uuid.uuid4().hex[:12]
            now = datetime.now(timezone.utc).isoformat()
            job: Dict[str, Any] = {
                "job_id": job_id,
                "status": "queued" if background else "running",
                "mode": norm_mode,
                "epochs": epochs_int,
                "background": bool(background),
                "created_at": now,
                "updated_at": now,
                "result": None,
                "error": None,
            }
            self._jobs[job_id] = job
            self._latest_job_id = job_id
            self._active_job_id = job_id
            snapshot = dict(job)

        def _run_job() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
            try:
                res = retrain_from_feedback(
                    feedback_jsonl_path=self.feedback_jsonl_path,
                    models_dir=self.models_dir,
                    output_models_dir=self.output_models_dir,
                    base_checkpoint_path=self.base_checkpoint_path,
                    base_role_checkpoint_path=self.base_role_checkpoint_path,
                    mode=norm_mode,
                    epochs=epochs_int,
                    lr=lr,
                    seed=seed,
                )
                with self._lock:
                    final_status = str(res.get("status", "succeeded"))
                    if final_status not in ("succeeded", "skipped", "failed"):
                        final_status = "succeeded"
                    self._jobs[job_id]["status"] = final_status
                    self._jobs[job_id]["result"] = res
                    self._jobs[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
                    if self._active_job_id == job_id:
                        self._active_job_id = None
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
                    self._jobs[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        if background:
            t = threading.Thread(target=_run_job, name=f"autosew-retrain-{job_id}", daemon=True)
            t.start()
            return snapshot

        _run_job()
        return self.get_job(job_id) or snapshot

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def get_latest_job(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._latest_job_id is None:
                return None
            job = self._jobs.get(self._latest_job_id)
            return dict(job) if job is not None else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs.values()]


__all__ = [
    "DEFAULT_FEEDBACK_JSONL_PATH",
    "DEFAULT_MODELS_DIR",
    "RetrainInProgressError",
    "RetrainJobManager",
    "VALID_RETRAIN_MODES",
    "reconstruct_panel_pair_graphs_from_records",
    "reconstruct_panel_role_examples_from_records",
    "retrain_from_feedback",
]
