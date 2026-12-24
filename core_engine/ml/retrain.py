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
import torch

from core_engine.ml.features_24d import EdgeFeatureVector
from core_engine.ml.feedback_store import FeedbackRecord, FeedbackStore
from core_engine.ml.train.models_torch import EdgeSeamGNN
from core_engine.ml.train.train_and_export import (
    _binary_metrics,
    _collate_pair_batch,
    _compute_edge_and_pair_stats,
    _export_single_file_onnx,
    _seam_loss_batched_fn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR: Path = REPO_ROOT / "models"
DEFAULT_FEEDBACK_JSONL_PATH: Path = REPO_ROOT / "data" / "feedback" / "corrections.jsonl"
VALID_RETRAIN_MODES = ("feedback", "full")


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
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Collate feedback graphs while preserving explicit `valid_pair` supervision masks."""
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


@torch.no_grad()
def _evaluate_feedback_graphs(
    model: EdgeSeamGNN,
    graphs: Sequence[Dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []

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


def _atomic_swap_with_backup(tmp_path: Path, target_path: Path) -> Optional[Path]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Optional[Path] = None
    if target_path.exists():
        backup_path = Path(str(target_path) + ".bak")
        shutil.copy2(str(target_path), str(backup_path))
    os.replace(str(tmp_path), str(target_path))
    return backup_path


def retrain_from_feedback(
    *,
    feedback_jsonl_path: Union[str, Path] = DEFAULT_FEEDBACK_JSONL_PATH,
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
    output_models_dir: Optional[Union[str, Path]] = None,
    base_checkpoint_path: Optional[Union[str, Path]] = None,
    mode: str = "feedback",
    epochs: int = 5,
    lr: float = 5e-4,
    seed: int = 42,
    npz_export_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Fine-tune `EdgeSeamGNN` on active-learning `FeedbackStore` graphs (or run a
    full training pipeline when `mode="full"`).

    Safety guarantees:
    - Never overwrites production `models/seam_gnn.onnx` from a freshly initialized
      `EdgeSeamGNN` when no base `.pt` checkpoint exists; writes to
      `models/seam_gnn_feedback.onnx` unless `base_checkpoint_path` (or
      `models_dir/seam_gnn.pt`) exists or an explicit `output_models_dir` is passed.
    - Runs ONNX checker + CPU ORT dummy check + feedback non-regression check
      before `.bak` backup + atomic `os.replace(...)`.
    """
    norm_mode = (mode or "feedback").strip().lower()
    if norm_mode not in VALID_RETRAIN_MODES:
        raise ValueError(
            f"Unknown retrain mode {mode!r}; expected one of {VALID_RETRAIN_MODES}"
        )
    epochs_int = max(1, int(epochs))

    prod_models_dir = Path(models_dir)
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
    if npz_stats.get("total_pairs", 0) == 0 or not graphs:
        return {
            "status": "skipped",
            "reason": "no_feedback_pairs",
            "mode": "feedback",
            "feedback_jsonl_path": str(fb_path),
            "npz_stats": npz_stats,
            "num_graphs": 0,
        }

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

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = EdgeSeamGNN(
        edge_in_dim=24,
        pair_in_dim=8,
        hidden_dim=128,
        num_gnn_layers=5,
        num_heads=4,
        dropout=0.10,
        sinkhorn_iters=25,
    ).to(device)

    if has_base_ckpt:
        state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
    else:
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
        return {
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

        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(tmp_ckpt))
        _atomic_swap_with_backup(tmp_ckpt, target_ckpt)
    finally:
        if tmp_onnx.exists():
            tmp_onnx.unlink(missing_ok=True)
        if tmp_ckpt.exists():
            tmp_ckpt.unlink(missing_ok=True)

    return {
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


class RetrainJobManager:
    """Thread-safe single-flight manager for background or synchronous model retraining."""

    def __init__(
        self,
        *,
        feedback_jsonl_path: Union[str, Path] = DEFAULT_FEEDBACK_JSONL_PATH,
        models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
        output_models_dir: Optional[Union[str, Path]] = None,
        base_checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.feedback_jsonl_path = Path(feedback_jsonl_path)
        self.models_dir = Path(models_dir)
        self.output_models_dir = Path(output_models_dir) if output_models_dir is not None else None
        self.base_checkpoint_path = Path(base_checkpoint_path) if base_checkpoint_path is not None else None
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
    "retrain_from_feedback",
]
