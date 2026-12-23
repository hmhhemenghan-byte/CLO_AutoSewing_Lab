"""
2D geometry analysis and automatic sewing-point segmentation (Milestone 2).

Exports curve sampling, arc-length contour parameterization, anchor detection
(corners, curvature extrema, notches, internal & boundary V-darts), wrap-around
splitting, M:N DP interval alignment, and discrete pre-split IR construction.
"""

from .curves import (
    ContourParam,
    build_internal_shape_param,
    build_panel_contour,
    sample_curve_span,
    signed_area_np,
)
from .features import (
    ANCHOR_PRIORITY,
    ContourAnchor,
    DartFeature,
    detect_corners,
    detect_curvature_extrema,
    extract_dart_features,
    extract_panel_anchors,
    project_notches,
)
from .segmentation import (
    BoundaryInterval,
    build_presplit_ir,
    dp_match_intervals,
    segment_panel_boundaries,
    split_wraparound_pair,
)

__all__ = [
    "ANCHOR_PRIORITY",
    "BoundaryInterval",
    "ContourAnchor",
    "ContourParam",
    "DartFeature",
    "build_internal_shape_param",
    "build_panel_contour",
    "build_presplit_ir",
    "detect_corners",
    "detect_curvature_extrema",
    "dp_match_intervals",
    "extract_dart_features",
    "extract_panel_anchors",
    "project_notches",
    "sample_curve_span",
    "segment_panel_boundaries",
    "signed_area_np",
    "split_wraparound_pair",
]
