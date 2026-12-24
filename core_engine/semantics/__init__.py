"""
Semantic panel classification, 2D pattern sheet rendering, 110-point avatar
arrangement mapping, and multi-category seam matching (Milestone 3).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

from core_engine.ir import AssemblyContext, GarmentAssembly

from .arrangement_mapper import (
    ArrangementMapper,
    AvatarPointInfo,
    load_avatar_arrangement_points,
    load_role_priors,
)
from .classifier import GeometryRuleClassifier
from .seam_matcher import SeamMatcher
from .visualizer import (
    compute_confidence_triage,
    render_assembly_diagnostic,
)
from .vlm_interface import (
    MockVLMClassifier,
    PanelClassification,
    PanelClassifierBackend,
    render_pattern_sheet,
)
from .vlm_providers import (
    GeminiVLMClassifier,
    OllamaVLMClassifier,
    OpenAICompatibleVLMClassifier,
    create_vlm_classifier,
)


def apply_semantics_and_matching(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    *,
    classifier_backend: Optional[PanelClassifierBackend] = None,
    arrangement_list_path: Optional[Union[str, Path]] = None,
    roles_path: Optional[Union[str, Path]] = None,
    render_sheet: bool = False,
    overwrite_arrangements: bool = True,
    run_seam_matching: bool = True,
) -> Dict[str, Any]:
    """
    Run panel classification, avatar arrangement mapping, and seam matching
    in-place on `(assembly, context)`.
    """
    backend = classifier_backend if classifier_backend is not None else GeometryRuleClassifier()
    sheet = render_pattern_sheet(assembly, context) if render_sheet else None

    classifications = backend.classify_panels(assembly, context, sheet_image=sheet)
    confidences: Dict[str, float] = {}
    for panel in assembly.panels:
        cls = classifications.get(panel.panel_id)
        if cls is not None:
            panel.semantic_role = cls.semantic_role
            panel.side = cls.side
            confidences[panel.panel_id] = cls.confidence
            if (
                assembly.metadata.garment_category == "other"
                and cls.garment_category_hint in ("top", "bottom", "dress", "outerwear")
            ):
                assembly.metadata.garment_category = cls.garment_category_hint

    mapper = ArrangementMapper(
        arrangement_list_path=arrangement_list_path,
        roles_path=roles_path,
    )
    arrangements = mapper.map_assembly(
        assembly,
        context,
        confidences=confidences,
        overwrite_existing=overwrite_arrangements,
    )

    seam_intervals = (
        SeamMatcher().match_assembly(assembly, context)
        if run_seam_matching
        else list(context.seam_intervals)
    )

    return {
        "classifications": classifications,
        "arrangements": arrangements,
        "seam_intervals": seam_intervals,
        "sheet_image": sheet,
    }


__all__ = [
    "ArrangementMapper",
    "AvatarPointInfo",
    "GeminiVLMClassifier",
    "GeometryRuleClassifier",
    "MockVLMClassifier",
    "OllamaVLMClassifier",
    "OpenAICompatibleVLMClassifier",
    "PanelClassification",
    "PanelClassifierBackend",
    "SeamMatcher",
    "apply_semantics_and_matching",
    "compute_confidence_triage",
    "create_vlm_classifier",
    "load_avatar_arrangement_points",
    "load_role_priors",
    "render_assembly_diagnostic",
    "render_pattern_sheet",
]
