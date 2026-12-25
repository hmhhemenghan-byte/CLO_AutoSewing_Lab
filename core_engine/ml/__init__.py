"""
Phase 3/4 ML feature extraction, active-learning feedback logging,
ONNX-ready seam compatibility scoring, and trained neural inference
(`core_engine.ml`).
"""

from .features_24d import (
    FEATURE_NAMES_24D,
    PAIR_FEATURE_NAMES,
    EdgeFeatureVector,
    build_pair_feature_matrix,
    extract_interval_features_24d,
)
from .feedback_store import FeedbackRecord, FeedbackStore
from .neural_classifier import (
    CANONICAL_PANEL_ROLES,
    DEFAULT_PANEL_ROLE_LABELS_PATH,
    DEFAULT_PANEL_ROLE_ONNX_PATH,
    PANEL_ROLE_FEATURE_DIM,
    PANEL_ROLE_FEATURE_NAMES,
    ROLE_TO_INDEX,
    NeuralPanelClassifier,
    extract_assembly_panel_role_features,
    extract_panel_role_features,
)
from .neural_matcher import (
    DEFAULT_DUSTBIN_ALPHA,
    DEFAULT_MULTI_EDGE_THRESHOLD,
    DEFAULT_PRIMARY_THRESHOLD,
    DEFAULT_SEAM_GNN_ONNX_PATH,
    Eq6DecodedEdge,
    NeuralSeamCandidate,
    NeuralSeamMatcher,
    calibrate_seam_confidence,
    load_default_seam_scorer,
    symmetrize_probability_matrix,
)
from .retrain import (
    DEFAULT_FEEDBACK_JSONL_PATH,
    DEFAULT_MODELS_DIR,
    RetrainInProgressError,
    RetrainJobManager,
    reconstruct_panel_pair_graphs_from_records,
    reconstruct_panel_role_examples_from_records,
    retrain_from_feedback,
)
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
    "CANONICAL_PANEL_ROLES",
    "ROLE_TO_INDEX",
    "DEFAULT_PANEL_ROLE_ONNX_PATH",
    "DEFAULT_PANEL_ROLE_LABELS_PATH",
    "PANEL_ROLE_FEATURE_DIM",
    "PANEL_ROLE_FEATURE_NAMES",
    "extract_panel_role_features",
    "extract_assembly_panel_role_features",
    "NeuralPanelClassifier",
    "DEFAULT_DUSTBIN_ALPHA",
    "DEFAULT_MULTI_EDGE_THRESHOLD",
    "DEFAULT_PRIMARY_THRESHOLD",
    "DEFAULT_SEAM_GNN_ONNX_PATH",
    "Eq6DecodedEdge",
    "NeuralSeamCandidate",
    "NeuralSeamMatcher",
    "calibrate_seam_confidence",
    "load_default_seam_scorer",
    "symmetrize_probability_matrix",
    "DEFAULT_FEEDBACK_JSONL_PATH",
    "DEFAULT_MODELS_DIR",
    "RetrainInProgressError",
    "RetrainJobManager",
    "reconstruct_panel_pair_graphs_from_records",
    "reconstruct_panel_role_examples_from_records",
    "retrain_from_feedback",
]
