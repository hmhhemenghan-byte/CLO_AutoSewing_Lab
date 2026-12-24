"""
Phase 4 PyTorch GPU Training & ONNX Export package (`core_engine.ml.train`).

Modules:
- `gcd_loader`: GarmentCodeData v2 `_specification.json` parser, HF Parquet
  streamer, parametric fallback generator, and dataset feature builder.
- `models_torch`: `EdgeSeamGNN` (AutoSew-inspired cyclic GraphSAGE + cross-attention
  + differentiable Sinkhorn OT with learnable dustbin) and `PanelRoleNet`.
- `train_and_export`: End-to-end CUDA (`sm_120`) training, validation reporting,
  and ONNX export & verification.
"""

__all__ = ["gcd_loader", "models_torch", "train_and_export"]
