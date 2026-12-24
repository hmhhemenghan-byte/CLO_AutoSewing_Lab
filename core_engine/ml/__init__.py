"""
Phase 3 Tier-2 ML feature extraction, active-learning feedback logging,
and ONNX-ready seam compatibility scoring (`core_engine.ml`).
"""

from .features_24d import (
    FEATURE_NAMES_24D,
    PAIR_FEATURE_NAMES,
    EdgeFeatureVector,
    build_pair_feature_matrix,
    extract_interval_features_24d,
)
from .feedback_store import FeedbackRecord, FeedbackStore
from .scorer import OnnxSeamScorer, SeamScorer, SinkhornGeometricScorer

__all__ = [
    "EdgeFeatureVector",
    "FEATURE_NAMES_24D",
    "PAIR_FEATURE_NAMES",
    "extract_interval_features_24d",
    "build_pair_feature_matrix",
    "SeamScorer",
    "SinkhornGeometricScorer",
    "OnnxSeamScorer",
    "FeedbackRecord",
    "FeedbackStore",
]
