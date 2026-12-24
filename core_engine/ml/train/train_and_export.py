"""
End-to-end Phase 4 GPU training, validation, and ONNX export script
(`core_engine.ml.train.train_and_export`).

Trains:
  1. `EdgeSeamGNN` -> `models/seam_gnn.onnx`
  2. `PanelRoleNet` -> `models/panel_role.onnx` + `models/panel_role_labels.json`
And logs full GPU/dataset/validation/latency metrics to `models/training_report.json`.

Usage:
    uv run python -m core_engine.ml.train.train_and_export
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core_engine.ml.features_24d import build_pair_feature_matrix
from core_engine.ml.neural_classifier import (
    CANONICAL_PANEL_ROLES,
    PANEL_ROLE_FEATURE_DIM,
    ROLE_TO_INDEX,
)
from core_engine.ml.train.gcd_loader import (
    DEFAULT_GCD_DATASET_PATH,
    ParsedGarmentSample,
    extract_sample_features,
    fetch_gcd_specs_jsonl,
    generate_parametric_garments,
    load_gcd_specs_jsonl,
)
from core_engine.ml.train.models_torch import EdgeSeamGNN, PanelRoleNet

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def _compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC without requiring scikit-learn."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(y_s, kind="mergesort")
    y_sorted = y_t[order]
    s_sorted = y_s[order]

    # Average ranks for ties
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    pred = (y_score >= threshold).astype(np.int64)
    yt = y_true.astype(np.int64)
    tp = int(np.sum((pred == 1) & (yt == 1)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _build_panel_pair_examples(
    samples: Sequence[ParsedGarmentSample],
    *,
    neg_pairs_per_garment: int = 4,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Construct `(edges_a, edges_b, gt_adj, is_self, source)` training/validation
    panel-pair instances from parsed garments.
    """
    rng = random.Random(seed)
    examples: List[Dict[str, Any]] = []

    for sample in samples:
        # Group ground-truth stitches by unordered panel pair
        pair_to_edges: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}
        for pa, ea, pb, eb in sample.stitches:
            if pa not in sample.edge_features or pb not in sample.edge_features:
                continue
            if pa <= pb:
                key = (pa, pb)
                pair_to_edges.setdefault(key, []).append((ea, eb))
            else:
                key = (pb, pa)
                pair_to_edges.setdefault(key, []).append((eb, ea))

        panel_ids = [
            p.panel_id
            for p in sample.assembly.panels
            if len(sample.edge_features.get(p.panel_id, ())) >= 2
        ]
        if not panel_ids:
            continue

        # Positive pairs (sharing >= 1 stitch)
        for (pa, pb), edge_pairs in pair_to_edges.items():
            fa = sample.edge_features.get(pa, [])
            fb = sample.edge_features.get(pb, [])
            if len(fa) < 2 or len(fb) < 2:
                continue
            va = np.stack([e.vector for e in fa], axis=0).astype(np.float32)
            vb = np.stack([e.vector for e in fb], axis=0).astype(np.float32)
            gt = np.zeros((len(fa), len(fb)), dtype=np.float32)
            is_self = pa == pb
            for ea, eb in edge_pairs:
                if 0 <= ea < len(fa) and 0 <= eb < len(fb):
                    if is_self and ea == eb:
                        continue
                    gt[ea, eb] = 1.0
                    if is_self:
                        gt[eb, ea] = 1.0
            if float(np.sum(gt)) <= 0.0:
                continue
            examples.append(
                {
                    "va": va,
                    "vb": vb,
                    "gt": gt,
                    "is_self": is_self,
                    "source": sample.source,
                    "garment_id": sample.garment_id,
                }
            )

        # Negative pairs from the same garment (sharing 0 stitches) to train dustbin
        neg_candidates: List[Tuple[str, str]] = []
        for i in range(len(panel_ids)):
            for j in range(i + 1, len(panel_ids)):
                pa, pb = panel_ids[i], panel_ids[j]
                key = (pa, pb) if pa <= pb else (pb, pa)
                if key not in pair_to_edges:
                    neg_candidates.append(key)
        if neg_candidates:
            rng.shuffle(neg_candidates)
            for pa, pb in neg_candidates[:neg_pairs_per_garment]:
                fa = sample.edge_features[pa]
                fb = sample.edge_features[pb]
                va = np.stack([e.vector for e in fa], axis=0).astype(np.float32)
                vb = np.stack([e.vector for e in fb], axis=0).astype(np.float32)
                gt = np.zeros((len(fa), len(fb)), dtype=np.float32)
                examples.append(
                    {
                        "va": va,
                        "vb": vb,
                        "gt": gt,
                        "is_self": False,
                        "source": sample.source,
                        "garment_id": sample.garment_id,
                    }
                )

    return examples


def _compute_edge_and_pair_stats(
    examples: Sequence[Dict[str, Any]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_chunks: List[np.ndarray] = []
    pair_chunks: List[np.ndarray] = []
    sample_cap = min(len(examples), 2500)
    step = max(1, len(examples) // max(1, sample_cap))

    for ex in examples[::step]:
        va = ex["va"]
        vb = ex["vb"]
        edge_chunks.append(va)
        edge_chunks.append(vb)
        # Re-use torch helper on CPU for exact consistency
        with torch.no_grad():
            from core_engine.ml.train.models_torch import compute_pair_features_torch

            pf = compute_pair_features_torch(
                torch.from_numpy(va), torch.from_numpy(vb)
            ).numpy()
            pair_chunks.append(pf.reshape(-1, pf.shape[-1]))

    all_edges = np.concatenate(edge_chunks, axis=0)
    all_pairs = np.concatenate(pair_chunks, axis=0)
    e_mean = torch.from_numpy(np.mean(all_edges, axis=0).astype(np.float32))
    e_std = torch.from_numpy(np.maximum(np.std(all_edges, axis=0), 1e-4).astype(np.float32))
    p_mean = torch.from_numpy(np.mean(all_pairs, axis=0).astype(np.float32))
    p_std = torch.from_numpy(np.maximum(np.std(all_pairs, axis=0), 1e-4).astype(np.float32))
    return e_mean, e_std, p_mean, p_std


def _collate_pair_batch(
    batch: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    la = max(ex["va"].shape[0] for ex in batch)
    lb = max(ex["vb"].shape[0] for ex in batch)

    va_pad = np.zeros((bsz, la, 24), dtype=np.float32)
    vb_pad = np.zeros((bsz, lb, 24), dtype=np.float32)
    gt_pad = np.zeros((bsz, la, lb), dtype=np.float32)
    mask_a = np.zeros((bsz, la), dtype=bool)
    mask_b = np.zeros((bsz, lb), dtype=bool)
    valid_pair = np.zeros((bsz, la, lb), dtype=bool)
    len_a = np.zeros((bsz,), dtype=np.int64)
    len_b = np.zeros((bsz,), dtype=np.int64)

    for b, ex in enumerate(batch):
        na = ex["va"].shape[0]
        nb = ex["vb"].shape[0]
        va_pad[b, :na] = ex["va"]
        vb_pad[b, :nb] = ex["vb"]
        gt_pad[b, :na, :nb] = ex["gt"]
        mask_a[b, :na] = True
        mask_b[b, :nb] = True
        valid_pair[b, :na, :nb] = True
        if ex["is_self"] and na == nb:
            for d in range(na):
                valid_pair[b, d, d] = False
        len_a[b] = na
        len_b[b] = nb

    return {
        "va": torch.from_numpy(va_pad).to(device, non_blocking=True),
        "vb": torch.from_numpy(vb_pad).to(device, non_blocking=True),
        "gt": torch.from_numpy(gt_pad).to(device, non_blocking=True),
        "mask_a": torch.from_numpy(mask_a).to(device, non_blocking=True),
        "mask_b": torch.from_numpy(mask_b).to(device, non_blocking=True),
        "valid_pair": torch.from_numpy(valid_pair).to(device, non_blocking=True),
        "len_a": torch.from_numpy(len_a).to(device, non_blocking=True),
        "len_b": torch.from_numpy(len_b).to(device, non_blocking=True),
    }


def _seam_loss_batched_fn(
    log_plan: torch.Tensor,
    logits: torch.Tensor,
    gt: torch.Tensor,
    mask_a: torch.Tensor,
    mask_b: torch.Tensor,
    valid_pair: torch.Tensor,
) -> torch.Tensor:
    """
    Batched AutoSew Eq. 5 Sinkhorn NLL loss supervising matched pairs AND
    unmatched dustbin routes, combined with calibrated pairwise BCE loss.
    """
    _, la, lb = gt.shape
    pos_mask = (gt > 0.5) & valid_pair
    row_has_match = pos_mask.any(dim=2)  # (B, La)
    col_has_match = pos_mask.any(dim=1)  # (B, Lb)
    unmatched_rows = mask_a & (~row_has_match)
    unmatched_cols = mask_b & (~col_has_match)

    nll_terms: List[torch.Tensor] = []
    if pos_mask.any():
        nll_terms.append(-2.5 * log_plan[:, :la, :lb][pos_mask].mean())
    if unmatched_rows.any():
        nll_terms.append(-log_plan[:, :la, lb][unmatched_rows].mean())
    if unmatched_cols.any():
        nll_terms.append(-log_plan[:, la, :lb][unmatched_cols].mean())

    ot_loss = sum(nll_terms) / max(1, len(nll_terms))

    valid_logits = logits[valid_pair]
    valid_gt = gt[valid_pair]
    pos_weight = torch.tensor(4.0, dtype=logits.dtype, device=logits.device)
    bce_loss = F.binary_cross_entropy_with_logits(
        valid_logits, valid_gt, pos_weight=pos_weight
    )
    return ot_loss + 0.5 * bce_loss


@torch.no_grad()
def _evaluate_seam_gnn(
    model: EdgeSeamGNN,
    val_examples: Sequence[Dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 128,
) -> Dict[str, Any]:
    model.eval()
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
    real_y: List[np.ndarray] = []
    real_p: List[np.ndarray] = []

    for start in range(0, len(val_examples), batch_size):
        chunk = val_examples[start : start + batch_size]
        b = _collate_pair_batch(chunk, device)
        probs, _, _ = model.forward_batched_with_plan(
            b["va"], b["vb"], b["mask_a"], b["mask_b"], b["len_a"], b["len_b"]
        )
        probs_np = probs.detach().cpu().numpy()
        valid_np = b["valid_pair"].detach().cpu().numpy()
        gt_np = b["gt"].detach().cpu().numpy()
        for i, ex in enumerate(chunk):
            m = valid_np[i]
            yv = gt_np[i][m].reshape(-1)
            pv = probs_np[i][m].reshape(-1)
            all_y.append(yv)
            all_p.append(pv)
            if ex["source"] == "garmentcodedata_v2":
                real_y.append(yv)
                real_p.append(pv)

    y_all = np.concatenate(all_y, axis=0)
    p_all = np.concatenate(all_p, axis=0)
    m05 = _binary_metrics(y_all, p_all, threshold=0.50)
    auc = _compute_roc_auc(y_all, p_all)

    best_f1 = m05["f1"]
    best_th = 0.50
    for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        m = _binary_metrics(y_all, p_all, threshold=th)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_th = th

    out: Dict[str, Any] = {
        "val_f1": round(m05["f1"], 5),
        "val_precision": round(m05["precision"], 5),
        "val_recall": round(m05["recall"], 5),
        "val_auc": round(auc, 5),
        "val_best_f1": round(best_f1, 5),
        "val_best_threshold": float(best_th),
        "val_edge_pairs_evaluated": int(len(y_all)),
        "val_positive_edges": int(np.sum(y_all > 0.5)),
    }
    if real_y:
        yr = np.concatenate(real_y, axis=0)
        pr = np.concatenate(real_p, axis=0)
        mr = _binary_metrics(yr, pr, threshold=0.50)
        out["val_real_gcd_only"] = {
            "f1": round(mr["f1"], 5),
            "precision": round(mr["precision"], 5),
            "recall": round(mr["recall"], 5),
            "auc": round(_compute_roc_auc(yr, pr), 5),
            "positive_edges": int(np.sum(yr > 0.5)),
        }
    return out


def train_edge_seam_gnn(
    train_samples: Sequence[ParsedGarmentSample],
    val_samples: Sequence[ParsedGarmentSample],
    device: torch.device,
    *,
    epochs: int = 24,
    max_train_pairs: int = 16000,
    max_val_pairs: int = 3500,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Tuple[EdgeSeamGNN, Dict[str, Any]]:
    t_start = time.perf_counter()
    train_examples = _build_panel_pair_examples(train_samples, neg_pairs_per_garment=3, seed=seed)
    val_examples = _build_panel_pair_examples(val_samples, neg_pairs_per_garment=3, seed=seed + 1)

    rng = random.Random(seed)
    rng.shuffle(train_examples)
    rng.shuffle(val_examples)
    if len(train_examples) > max_train_pairs:
        train_examples = train_examples[:max_train_pairs]
    if len(val_examples) > max_val_pairs:
        val_examples = val_examples[:max_val_pairs]

    e_mean, e_std, p_mean, p_std = _compute_edge_and_pair_stats(train_examples)

    model = EdgeSeamGNN(
        edge_in_dim=24,
        pair_in_dim=8,
        hidden_dim=128,
        num_gnn_layers=5,
        num_heads=4,
        dropout=0.10,
        sinkhorn_iters=25,
    ).to(device)
    model.set_normalization_stats(e_mean, e_std, p_mean, p_std)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    print(
        f"[EdgeSeamGNN] Training batched on {device} | train_pairs={len(train_examples)} "
        f"| val_pairs={len(val_examples)} | batch_size={batch_size} | epochs={epochs}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        rng.shuffle(train_examples)

        running_loss = 0.0
        num_batches = 0
        for start in range(0, len(train_examples), batch_size):
            chunk = train_examples[start : start + batch_size]
            b = _collate_pair_batch(chunk, device)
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
            running_loss += float(loss.item())
            num_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, num_batches)
        val_m = _evaluate_seam_gnn(model, val_examples, device, batch_size=batch_size)
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_f1": val_m["val_f1"],
            "val_precision": val_m["val_precision"],
            "val_recall": val_m["val_recall"],
            "val_auc": val_m["val_auc"],
            "dustbin_logit": round(float(model.dustbin_logit.item()), 4),
            "temp": round(float(torch.clamp(torch.exp(model.log_temp), 0.15, 4.0).item()), 4),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"  [EdgeSeamGNN] ep {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_F1={val_m['val_f1']:.4f} (P={val_m['val_precision']:.4f}, R={val_m['val_recall']:.4f}, "
            f"AUC={val_m['val_auc']:.4f}) | {ep_sec:.2f}s",
            flush=True,
        )

        if val_m["val_f1"] > best_f1:
            best_f1 = val_m["val_f1"]
            best_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    total_sec = time.perf_counter() - t_start
    return model, {
        "train_panel_pairs": len(train_examples),
        "val_panel_pairs": len(val_examples),
        "epochs": epochs,
        "training_seconds": round(total_sec, 2),
        "best_metrics": best_metrics,
        "final_dustbin_logit": round(float(model.dustbin_logit.item()), 4),
        "final_temperature": round(
            float(torch.clamp(torch.exp(model.log_temp), 0.15, 4.0).item()), 4
        ),
        "history": history,
    }


def _collect_panel_role_arrays(
    samples: Sequence[ParsedGarmentSample],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    is_real: List[bool] = []
    for sample in samples:
        if sample.panel_role_matrix is None or len(sample.panel_role_matrix) != len(sample.assembly.panels):
            continue
        for idx, panel in enumerate(sample.assembly.panels):
            role = sample.panel_roles.get(panel.panel_id, "other")
            lbl = ROLE_TO_INDEX.get(role, ROLE_TO_INDEX["other"])
            xs.append(sample.panel_role_matrix[idx])
            ys.append(lbl)
            is_real.append(sample.source == "garmentcodedata_v2")
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(is_real, dtype=bool),
    )


def train_panel_role_net(
    train_samples: Sequence[ParsedGarmentSample],
    val_samples: Sequence[ParsedGarmentSample],
    device: torch.device,
    *,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[PanelRoleNet, Dict[str, Any]]:
    t_start = time.perf_counter()
    x_tr, y_tr, _ = _collect_panel_role_arrays(train_samples)
    x_va, y_va, real_va = _collect_panel_role_arrays(val_samples)

    mean = torch.from_numpy(np.mean(x_tr, axis=0).astype(np.float32))
    std = torch.from_numpy(np.maximum(np.std(x_tr, axis=0), 1e-4).astype(np.float32))

    num_classes = len(CANONICAL_PANEL_ROLES)
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    # Inverse-sqrt class weights to prevent rare classes (cuffs/collars) from being drowned out
    weights = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    if np.sum(weights) > 0:
        weights = weights * (np.sum(counts > 0) / np.sum(weights))
    class_weights = torch.from_numpy(weights.astype(np.float32)).to(device)

    model = PanelRoleNet(
        in_dim=PANEL_ROLE_FEATURE_DIM,
        num_classes=num_classes,
        hidden_dim=192,
        num_blocks=3,
        dropout=0.15,
    ).to(device)
    model.set_normalization_stats(mean, std)

    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = torch.from_numpy(x_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.03)

    best_top1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    print(
        f"[PanelRoleNet] Training on {device} | train_panels={len(x_tr)} "
        f"| val_panels={len(x_va)} | classes={num_classes} | epochs={epochs}",
        flush=True,
    )

    n_train = len(x_tr)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        running_loss = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            logits = model.forward_logits(x_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = model(x_va_t)
            top1_pred = torch.argmax(va_probs, dim=-1)
            top1_acc = float((top1_pred == y_va_t).float().mean().item())
            k3 = min(3, num_classes)
            top3_idx = torch.topk(va_probs, k=k3, dim=-1).indices
            top3_acc = float(
                (top3_idx == y_va_t.unsqueeze(1)).any(dim=1).float().mean().item()
            )

        if epoch in (1, 10, 20, 30, 40, 50, epochs):
            print(
                f"  [PanelRoleNet] ep {epoch:02d}/{epochs} | loss={running_loss/max(1,steps):.4f} "
                f"| val_top1={top1_acc:.4f} | val_top3={top3_acc:.4f}",
                flush=True,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(1, steps), 5),
                "val_top1_acc": round(top1_acc, 5),
                "val_top3_acc": round(top3_acc, 5),
            }
        )

        if top1_acc > best_top1:
            best_top1 = top1_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            preds_np = top1_pred.detach().cpu().numpy()
            per_class: Dict[str, Dict[str, Any]] = {}
            f1s: List[float] = []
            for c_idx, cname in enumerate(CANONICAL_PANEL_ROLES):
                sup = int(np.sum(y_va == c_idx))
                if sup == 0:
                    continue
                tp = int(np.sum((preds_np == c_idx) & (y_va == c_idx)))
                fp = int(np.sum((preds_np == c_idx) & (y_va != c_idx)))
                fn = int(np.sum((preds_np != c_idx) & (y_va == c_idx)))
                p = tp / max(1, tp + fp)
                r = tp / max(1, tp + fn)
                f1_c = 2.0 * p * r / max(1e-12, p + r)
                f1s.append(f1_c)
                per_class[cname] = {
                    "support": sup,
                    "recall": round(r, 4),
                    "f1": round(f1_c, 4),
                }
            bm: Dict[str, Any] = {
                "val_top1_accuracy": round(top1_acc, 5),
                "val_top3_accuracy": round(top3_acc, 5),
                "val_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 5),
                "per_class": per_class,
            }
            if bool(np.any(real_va)):
                real_top1 = float(np.mean(preds_np[real_va] == y_va[real_va]))
                real_top3_np = top3_idx.detach().cpu().numpy()[real_va]
                real_top3 = float(np.mean(np.any(real_top3_np == y_va[real_va][:, None], axis=1)))
                bm["val_real_gcd_only"] = {
                    "panels": int(np.sum(real_va)),
                    "top1_accuracy": round(real_top1, 5),
                    "top3_accuracy": round(real_top3, 5),
                }
            best_metrics = bm

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    total_sec = time.perf_counter() - t_start
    return model, {
        "train_panels": int(len(x_tr)),
        "val_panels": int(len(x_va)),
        "epochs": epochs,
        "training_seconds": round(total_sec, 2),
        "best_metrics": best_metrics,
        "train_role_counts": {
            CANONICAL_PANEL_ROLES[i]: int(counts[i]) for i in range(num_classes)
        },
        "history": history[-10:],  # Keep concise last 10 epochs in JSON report
    }


def _export_single_file_onnx(
    model: nn.Module,
    dummy_inputs: Tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: Dict[str, Dict[int, str]],
    opset_version: int = 17,
) -> None:
    """Export PyTorch module to a self-contained single-file ONNX artifact."""
    import onnx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    inputs_cpu = tuple(t.to("cpu") for t in dummy_inputs)

    # Prefer legacy TorchScript exporter (`dynamo=False`) when available for clean
    # dynamic shape & single-file compatibility across onnxruntime versions.
    export_kwargs: Dict[str, Any] = {
        "input_names": list(input_names),
        "output_names": list(output_names),
        "dynamic_axes": dynamic_axes,
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(
            model_cpu,
            inputs_cpu,
            str(output_path),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            model_cpu,
            inputs_cpu,
            str(output_path),
            **export_kwargs,
        )

    # Ensure single self-contained ONNX file (inline any external data if created)
    ext_data = Path(str(output_path) + ".data")
    if ext_data.exists():
        proto = onnx.load(str(output_path), load_external_data=True)
        onnx.save_model(proto, str(output_path), save_as_external_data=False)
        ext_data.unlink(missing_ok=True)

    proto = onnx.load(str(output_path))
    onnx.checker.check_model(proto)


def _verify_and_benchmark_onnx(
    seam_model: EdgeSeamGNN,
    role_model: PanelRoleNet,
    seam_onnx_path: Path,
    role_onnx_path: Path,
) -> Dict[str, Any]:
    import onnxruntime as ort

    seam_cpu = seam_model.to("cpu").eval()
    role_cpu = role_model.to("cpu").eval()

    # 1. Verify EdgeSeamGNN ONNX parity & latency with varying dynamic sizes
    seam_sess = ort.InferenceSession(str(seam_onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    ea = rng.normal(size=(9, 24)).astype(np.float32)
    eb = rng.normal(size=(7, 24)).astype(np.float32)
    # Keep arc_length positive realistic
    ea[:, 0] = np.abs(ea[:, 0]) * 100.0 + 50.0
    eb[:, 0] = np.abs(eb[:, 0]) * 100.0 + 50.0
    with torch.no_grad():
        pt_seam = seam_cpu(torch.from_numpy(ea), torch.from_numpy(eb)).numpy()
    ort_seam = seam_sess.run(["seam_probs"], {"edges_a": ea, "edges_b": eb})[0]
    seam_max_diff = float(np.max(np.abs(pt_seam - ort_seam)))

    # Benchmark 20 runs on realistic (8, 8) panel pair
    for _ in range(3):
        seam_sess.run(["seam_probs"], {"edges_a": ea, "edges_b": eb})
    t0 = time.perf_counter()
    for _ in range(20):
        seam_sess.run(["seam_probs"], {"edges_a": ea, "edges_b": eb})
    seam_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    # 2. Verify PanelRoleNet ONNX parity & latency
    role_sess = ort.InferenceSession(str(role_onnx_path), providers=["CPUExecutionProvider"])
    pf = rng.normal(size=(6, PANEL_ROLE_FEATURE_DIM)).astype(np.float32)
    with torch.no_grad():
        pt_role = role_cpu(torch.from_numpy(pf)).numpy()
    ort_role = role_sess.run(["role_probs"], {"panel_features": pf})[0]
    role_max_diff = float(np.max(np.abs(pt_role - ort_role)))

    for _ in range(3):
        role_sess.run(["role_probs"], {"panel_features": pf})
    t0 = time.perf_counter()
    for _ in range(50):
        role_sess.run(["role_probs"], {"panel_features": pf})
    role_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0

    return {
        "seam_gnn_onnx": {
            "path": str(seam_onnx_path),
            "size_bytes": seam_onnx_path.stat().st_size,
            "size_kb": round(seam_onnx_path.stat().st_size / 1024.0, 2),
            "max_abs_diff_vs_pytorch": float(seam_max_diff),
            "cpu_latency_ms": round(seam_ms, 3),
            "output_min": round(float(np.min(ort_seam)), 6),
            "output_max": round(float(np.max(ort_seam)), 6),
        },
        "panel_role_onnx": {
            "path": str(role_onnx_path),
            "size_bytes": role_onnx_path.stat().st_size,
            "size_kb": round(role_onnx_path.stat().st_size / 1024.0, 2),
            "max_abs_diff_vs_pytorch": float(role_max_diff),
            "cpu_latency_ms": round(role_ms, 3),
            "output_min": round(float(np.min(ort_role)), 6),
            "output_max": round(float(np.max(ort_role)), 6),
        },
    }


def run_training_pipeline(
    *,
    dataset_path: Path = DEFAULT_GCD_DATASET_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    target_gcd_garments: int = 2000,
    parametric_garments: int = 400,
    seam_epochs: int = 18,
    role_epochs: int = 60,
    max_train_pairs: int = 9000,
    max_val_pairs: int = 2200,
    seed: int = 42,
    skip_fetch_if_exists: bool = True,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Verify CUDA sm_120 GPU
    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda:0" if cuda_ok else "cpu")
    gpu_info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda,
        "device": str(device),
    }
    if cuda_ok:
        torch.cuda.manual_seed_all(seed)
        props = torch.cuda.get_device_properties(0)
        gpu_info["gpu_name"] = props.name
        gpu_info["compute_capability"] = f"{props.major}.{props.minor}"
        gpu_info["vram_total_mb"] = round(props.total_memory / (1024.0 * 1024.0), 1)
        # Smoke matmul to prove sm_120 kernels work cleanly
        a = torch.randn(512, 512, device=device)
        b = torch.randn(512, 512, device=device)
        c = a @ b
        torch.cuda.synchronize()
        gpu_info["sm120_matmul_ok"] = bool(torch.isfinite(c).all().item())
        print(
            f"[GPU] {props.name} (sm_{props.major}{props.minor}, CUDA {torch.version.cuda}, "
            f"{gpu_info['vram_total_mb']} MB VRAM) | matmul_ok={gpu_info['sm120_matmul_ok']}",
            flush=True,
        )
    else:
        print("[GPU] WARNING: CUDA unavailable, running on CPU", flush=True)

    # 2. Load / acquire real GarmentCodeData v2 specs + parametric augmentation
    fetch_stats: Dict[str, Any] = {}
    if not (skip_fetch_if_exists and dataset_path.is_file() and dataset_path.stat().st_size > 10000):
        print(f"[Dataset] Streaming real GarmentCodeData v2 specs -> {dataset_path}", flush=True)
        fetch_stats = fetch_gcd_specs_jsonl(
            dataset_path,
            target_garments=target_gcd_garments,
            batch_indices=tuple(range(16)),
            verbose=True,
        )

    real_samples = load_gcd_specs_jsonl(dataset_path, max_samples=target_gcd_garments)
    # Keep garments that have at least 2 panels and >= 1 ground-truth stitch
    real_samples = [
        s for s in real_samples if len(s.assembly.panels) >= 2 and len(s.stitches) >= 1
    ]
    param_samples = generate_parametric_garments(count=parametric_garments, seed=seed)

    all_samples = real_samples + param_samples
    print(
        f"[Dataset] Loaded {len(real_samples)} real GarmentCodeData v2 garments + "
        f"{len(param_samples)} parametric CLO garments = {len(all_samples)} total. "
        f"Extracting 24-D edge & 48-D panel features...",
        flush=True,
    )
    t_feat = time.perf_counter()
    for idx, s in enumerate(all_samples, start=1):
        extract_sample_features(s)
        if idx % 500 == 0 or idx == len(all_samples):
            print(f"  [Features] {idx}/{len(all_samples)} garments extracted", flush=True)
    feat_sec = time.perf_counter() - t_feat

    # Garment-level stratified-by-source 85% / 15% train / val split
    rng = random.Random(seed)
    real_shuf = list(real_samples)
    param_shuf = list(param_samples)
    rng.shuffle(real_shuf)
    rng.shuffle(param_shuf)

    r_cut = int(round(0.85 * len(real_shuf)))
    p_cut = int(round(0.85 * len(param_shuf)))
    train_samples = real_shuf[:r_cut] + param_shuf[:p_cut]
    val_samples = real_shuf[r_cut:] + param_shuf[p_cut:]
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    total_panels = sum(len(s.assembly.panels) for s in all_samples)
    total_stitches = sum(len(s.stitches) for s in all_samples)
    cat_counts = Counter(s.assembly.metadata.garment_category for s in all_samples)

    # 3. Train EdgeSeamGNN & PanelRoleNet on RTX 5070 Ti
    seam_model, seam_stats = train_edge_seam_gnn(
        train_samples,
        val_samples,
        device,
        epochs=seam_epochs,
        max_train_pairs=max_train_pairs,
        max_val_pairs=max_val_pairs,
        seed=seed,
    )
    role_model, role_stats = train_panel_role_net(
        train_samples,
        val_samples,
        device,
        epochs=role_epochs,
        seed=seed,
    )

    # 4. Export ONNX models + labels JSON
    models_dir.mkdir(parents=True, exist_ok=True)
    seam_onnx_path = models_dir / "seam_gnn.onnx"
    role_onnx_path = models_dir / "panel_role.onnx"
    labels_path = models_dir / "panel_role_labels.json"
    report_path = models_dir / "training_report.json"

    _export_single_file_onnx(
        seam_model,
        (torch.randn(6, 24), torch.randn(5, 24)),
        seam_onnx_path,
        input_names=["edges_a", "edges_b"],
        output_names=["seam_probs"],
        dynamic_axes={
            "edges_a": {0: "Na"},
            "edges_b": {0: "Nb"},
            "seam_probs": {0: "Na", 1: "Nb"},
        },
        opset_version=17,
    )
    _export_single_file_onnx(
        role_model,
        (torch.randn(4, PANEL_ROLE_FEATURE_DIM),),
        role_onnx_path,
        input_names=["panel_features"],
        output_names=["role_probs"],
        dynamic_axes={
            "panel_features": {0: "num_panels"},
            "role_probs": {0: "num_panels"},
        },
        opset_version=17,
    )

    labels_payload = {
        "schema_version": "1.0.0",
        "feature_dim": PANEL_ROLE_FEATURE_DIM,
        "labels": list(CANONICAL_PANEL_ROLES),
    }
    labels_path.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    onnx_check = _verify_and_benchmark_onnx(
        seam_model, role_model, seam_onnx_path, role_onnx_path
    )

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "dataset": {
            "dataset_jsonl": str(dataset_path),
            "real_gcd_garments": len(real_samples),
            "synthetic_parametric_garments": len(param_samples),
            "total_garments": len(all_samples),
            "train_garments": len(train_samples),
            "val_garments": len(val_samples),
            "total_panels": total_panels,
            "total_ground_truth_stitches": total_stitches,
            "category_distribution": dict(cat_counts),
            "feature_extraction_seconds": round(feat_sec, 2),
            "fetch_stats": fetch_stats,
        },
        "edge_seam_gnn": seam_stats,
        "panel_role_net": role_stats,
        "onnx_exports": onnx_check,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Saved ONNX models & training report -> {report_path}", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="core_engine.ml.train.train_and_export",
        description="Train EdgeSeamGNN + PanelRoleNet on CUDA GPU and export ONNX weights.",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_GCD_DATASET_PATH))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--target-gcd", type=int, default=2000)
    parser.add_argument("--parametric", type=int, default=400)
    parser.add_argument("--seam-epochs", type=int, default=18)
    parser.add_argument("--role-epochs", type=int, default=60)
    parser.add_argument("--max-train-pairs", type=int, default=9000)
    parser.add_argument("--max-val-pairs", type=int, default=2200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refetch", action="store_true")
    args = parser.parse_args(argv)

    run_training_pipeline(
        dataset_path=Path(args.dataset),
        models_dir=Path(args.models_dir),
        target_gcd_garments=args.target_gcd,
        parametric_garments=args.parametric,
        seam_epochs=args.seam_epochs,
        role_epochs=args.role_epochs,
        max_train_pairs=args.max_train_pairs,
        max_val_pairs=args.max_val_pairs,
        seed=args.seed,
        skip_fetch_if_exists=not args.refetch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
