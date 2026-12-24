"""
End-to-end auto-sewing pipeline & CLI entrypoint.

Usage:
    python -m core_engine.pipeline --input <path> --output-dir <dir> \
        [--category auto|top|bottom|dress|outerwear] \
        [--vlm-provider rules|mock|openai|gemini|ollama|neural] [--mock-vlm] \
        [--seam-scorer rules|sinkhorn|onnx] [--neural] \
        [--no-diagnostic] [--no-auto-repair]
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from core_engine.adapters import CLO3DAdapter
from core_engine.ingest import ingest_pattern
from core_engine.ir import AssemblyContext, GarmentAssembly
from core_engine.ml import (
    DEFAULT_SEAM_GNN_ONNX_PATH,
    NeuralPanelClassifier,
    NeuralSeamMatcher,
    SinkhornGeometricScorer,
)
from core_engine.physics import (
    AvatarProxy,
    audit_assembly_physics,
    auto_repair_assembly,
)
from core_engine.semantics import (
    ArrangementMapper,
    GeometryRuleClassifier,
    MockVLMClassifier,
    PanelClassifierBackend,
    SeamMatcher,
    apply_semantics_and_matching,
    compute_confidence_triage,
    create_vlm_classifier,
    render_assembly_diagnostic,
)

VALID_VLM_PROVIDERS = ("rules", "mock", "openai", "gemini", "ollama", "neural")
VALID_SEAM_SCORERS = ("rules", "sinkhorn", "onnx")


@dataclass
class PipelineOutput:
    """Structured result of `run_auto_sewing_pipeline`."""

    assembly: GarmentAssembly
    context: AssemblyContext
    clo_pattern_json: Dict[str, Any]
    garment_assembly_dict: Dict[str, Any]
    report: Dict[str, Any]
    pattern_json_path: Optional[Path] = None
    assembly_json_path: Optional[Path] = None
    report_path: Optional[Path] = None
    diagnostic_png_path: Optional[Path] = None


def _normalize_category(category: str) -> str:
    norm = (category or "other").strip().lower()
    if norm in ("auto", ""):
        return "other"
    return norm


def _disambiguate_colliding_front_back_arrangements(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    *,
    arrangement_list_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    When pure-geometry classification assigns two symmetric panels (e.g. identical
    skirt_front and skirt_back pieces) to the exact same center front/back avatar
    anchor with ambiguous confidence (< 0.65) while the mirror anchor is unoccupied,
    disambiguate them onto complementary front/back anchors before seam matching.
    """
    mirror_pairs = (
        ("Leg_Skirt_Back", "Leg_Skirt_Front", "skirt_back", "skirt_front"),
        ("Body_Back_Center_3", "Body_Front_Center_3", "bodice_back", "bodice_front"),
    )
    used_anchors = {
        p.arrangement.target_point_name
        for p in assembly.panels
        if p.arrangement is not None
    }
    mapper = ArrangementMapper(arrangement_list_path=arrangement_list_path)

    for anc_a, anc_b, role_a, role_b in mirror_pairs:
        for src_anc, dst_anc, dst_role in ((anc_a, anc_b, role_b), (anc_b, anc_a, role_a)):
            if dst_anc in used_anchors:
                continue
            colliding = [
                p
                for p in assembly.panels
                if p.arrangement is not None
                and p.arrangement.target_point_name == src_anc
                and float(p.arrangement.confidence) < 0.65
                and not p.semantic_role.startswith("lining")
            ]
            if len(colliding) != 2:
                continue
            # Prefer moving the panel whose name/id hints at dst_role, else index 0
            hint_tok = "front" if "front" in dst_role else "back"
            mover = next(
                (p for p in colliding if hint_tok in p.name.lower() or hint_tok in p.panel_id.lower()),
                colliding[0],
            )
            mover.semantic_role = dst_role
            mover.side = "center"
            conf_keep = float(mover.arrangement.confidence) if mover.arrangement else 0.5
            mover.arrangement = None
            mapper.map_panel(
                mover,
                garment_category=assembly.metadata.garment_category,
                context=context,
                confidence=conf_keep,
            )
            used_anchors.add(dst_anc)


def run_auto_sewing_pipeline(
    input_path: Union[str, Path],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    garment_category: str = "other",
    classifier_backend: Optional[PanelClassifierBackend] = None,
    vlm_provider: Optional[str] = None,
    seam_scorer: str = "rules",
    arrangement_list_path: Optional[Union[str, Path]] = None,
    render_diagnostic: bool = True,
    auto_repair: bool = True,
) -> PipelineOutput:
    """
    Execute the complete 2D -> IR -> Geometry -> Semantics -> Physics Audit/Repair -> CLO PatternJSON pipeline.
    """
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Input pattern file not found: {src_path}")

    norm_seam_scorer = (seam_scorer or "rules").strip().lower()
    if norm_seam_scorer not in VALID_SEAM_SCORERS:
        raise ValueError(
            f"Unknown seam_scorer {seam_scorer!r}; expected one of: {', '.join(VALID_SEAM_SCORERS)}"
        )

    resolved_backend = classifier_backend
    effective_provider = (vlm_provider or "").strip().lower() or None
    if resolved_backend is None and effective_provider:
        resolved_backend = create_vlm_classifier(effective_provider)
    elif resolved_backend is not None and effective_provider is None:
        if isinstance(resolved_backend, NeuralPanelClassifier):
            effective_provider = "neural"
        elif isinstance(resolved_backend, MockVLMClassifier):
            effective_provider = "mock"
        elif isinstance(resolved_backend, GeometryRuleClassifier):
            effective_provider = "rules"
        else:
            effective_provider = type(resolved_backend).__name__
    elif effective_provider is None:
        effective_provider = "rules"

    norm_cat = _normalize_category(garment_category)
    ingest_res = ingest_pattern(src_path, garment_category=norm_cat)
    assembly = ingest_res.assembly
    context = ingest_res.context

    sem_res = apply_semantics_and_matching(
        assembly,
        context,
        classifier_backend=resolved_backend,
        arrangement_list_path=arrangement_list_path,
        run_seam_matching=(norm_seam_scorer == "rules"),
    )
    if norm_seam_scorer in ("onnx", "sinkhorn"):
        _disambiguate_colliding_front_back_arrangements(
            assembly,
            context,
            arrangement_list_path=arrangement_list_path,
        )

    seam_gnn_onnx_used = False
    seam_gnn_model_path: Optional[str] = None
    seam_scorer_latency_ms: Optional[float] = None
    neuro_symbolic_fusion = False
    if norm_seam_scorer == "onnx":
        neural_matcher = NeuralSeamMatcher(fallback_to_sinkhorn=True)
        SeamMatcher().match_assembly(
            assembly,
            context,
            clear_existing=True,
            neural_matcher=neural_matcher,
            seam_scorer_mode="onnx",
        )
        seam_gnn_onnx_used = bool(neural_matcher.using_onnx)
        seam_gnn_model_path = str(DEFAULT_SEAM_GNN_ONNX_PATH) if seam_gnn_onnx_used else None
        seam_scorer_latency_ms = round(float(neural_matcher.last_latency_ms), 3)
        neuro_symbolic_fusion = True
    elif norm_seam_scorer == "sinkhorn":
        sinkhorn_matcher = NeuralSeamMatcher(scorer=SinkhornGeometricScorer())
        SeamMatcher().match_assembly(
            assembly,
            context,
            clear_existing=True,
            neural_matcher=sinkhorn_matcher,
            seam_scorer_mode="sinkhorn",
        )
        seam_scorer_latency_ms = round(float(sinkhorn_matcher.last_latency_ms), 3)
        neuro_symbolic_fusion = True

    multi_edge_groups = len(
        {sp.group_key for sp in context.seam_intervals if sp.group_key}
    )

    panel_role_onnx_used = isinstance(resolved_backend, NeuralPanelClassifier) and bool(
        resolved_backend.using_onnx
    )
    panel_role_model_path = (
        str(resolved_backend.model_path)
        if (panel_role_onnx_used and isinstance(resolved_backend, NeuralPanelClassifier) and resolved_backend.model_path)
        else None
    )
    panel_role_latency_ms = (
        round(float(resolved_backend.last_latency_ms), 3)
        if (panel_role_onnx_used and isinstance(resolved_backend, NeuralPanelClassifier))
        else None
    )
    neural_models_used: Dict[str, Any] = {
        "panel_classifier_provider": effective_provider,
        "panel_role_onnx_used": panel_role_onnx_used,
        "panel_role_model_path": panel_role_model_path,
        "panel_role_latency_ms": panel_role_latency_ms,
        "seam_scorer": norm_seam_scorer,
        "seam_gnn_onnx_used": seam_gnn_onnx_used,
        "seam_gnn_model_path": seam_gnn_model_path,
        "seam_scorer_latency_ms": seam_scorer_latency_ms,
        "neuro_symbolic_fusion": neuro_symbolic_fusion,
        "multi_edge_groups": multi_edge_groups,
    }

    avatar_proxy = AvatarProxy(arrangement_list_path=arrangement_list_path)
    if auto_repair:
        before_audit, after_audit = auto_repair_assembly(
            assembly,
            context,
            proxy=avatar_proxy,
        )
    else:
        before_audit = audit_assembly_physics(
            assembly,
            context,
            proxy=avatar_proxy,
        )
        after_audit = before_audit

    physics_audit: Dict[str, Any] = {
        "enabled": bool(auto_repair),
        "before_score": round(float(before_audit.score), 4),
        "after_score": round(float(after_audit.score), 4),
        "passed": bool(after_audit.passed),
        "repairs_applied": list(after_audit.repairs_applied),
        "remaining_issues": [issue.to_dict() for issue in after_audit.issues],
    }

    triage = compute_confidence_triage(assembly, context)

    adapter = CLO3DAdapter()
    clo_json, assembly_dict = adapter.emit(assembly, context)

    stem = src_path.stem
    pattern_json_path: Optional[Path] = None
    assembly_json_path: Optional[Path] = None
    report_path: Optional[Path] = None
    diagnostic_png_path: Optional[Path] = None

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pattern_json_path = out_dir / f"{stem}_autosew_pattern.json"
        assembly_json_path = out_dir / f"{stem}_garment_assembly.json"
        report_path = out_dir / f"{stem}_report.json"

        adapter.write(
            assembly,
            context,
            pattern_json_path=pattern_json_path,
            assembly_json_path=assembly_json_path,
        )

        if render_diagnostic:
            diagnostic_png_path = out_dir / f"{stem}_diagnostic.png"
            render_assembly_diagnostic(
                assembly,
                context,
                output_path=diagnostic_png_path,
            )

    arranged_count = sum(1 for p in assembly.panels if p.arrangement is not None)
    panel_summaries: List[Dict[str, Any]] = [
        {
            "panel_id": p.panel_id,
            "name": p.name,
            "semantic_role": p.semantic_role,
            "side": p.side,
            "arrangement_point": p.arrangement.target_point_name if p.arrangement else None,
            "arrangement_confidence": p.arrangement.confidence if p.arrangement else 0.0,
            "superimpose_side": context.panel_superimpose.get(p.panel_id, "None"),
        }
        for p in assembly.panels
    ]

    report: Dict[str, Any] = {
        "input_path": str(src_path),
        "source_format": assembly.metadata.source_format,
        "garment_category": assembly.metadata.garment_category,
        "lossless_mode": context.raw_clo_pattern_json is not None,
        "panel_count": len(assembly.panels),
        "seam_count": len(assembly.seams),
        "seam_interval_count": len(context.seam_intervals),
        "seam_group_count": len(clo_json.get("SeamLinePairGroupList") or []),
        "arrangement_count": arranged_count,
        "confidence_triage": triage,
        "physics_audit": physics_audit,
        "neural_models_used": neural_models_used,
        "panel_summaries": panel_summaries,
        "warnings": list(context.source_metadata.get("warnings") or []),
        "pattern_json_path": str(pattern_json_path) if pattern_json_path is not None else None,
        "assembly_json_path": str(assembly_json_path) if assembly_json_path is not None else None,
        "report_path": str(report_path) if report_path is not None else None,
        "diagnostic_png_path": str(diagnostic_png_path) if diagnostic_png_path is not None else None,
        "classification_count": len(sem_res.get("classifications") or {}),
    }

    if report_path is not None:
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return PipelineOutput(
        assembly=assembly,
        context=context,
        clo_pattern_json=clo_json,
        garment_assembly_dict=assembly_dict,
        report=report,
        pattern_json_path=pattern_json_path,
        assembly_json_path=assembly_json_path,
        report_path=report_path,
        diagnostic_png_path=diagnostic_png_path,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="core_engine.pipeline",
        description="Run the CLO_AutoSewing_Lab 2D-to-3D auto-sewing pipeline.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input 2D pattern file (.json, .dxf, .svg, .pdf, or .ai).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for *_autosew_pattern.json, *_garment_assembly.json, *_report.json, and *_diagnostic.png.",
    )
    parser.add_argument(
        "--category",
        default="auto",
        choices=("auto", "top", "bottom", "dress", "outerwear", "other"),
        help="Garment category hint (default: auto).",
    )
    parser.add_argument(
        "--vlm-provider",
        default=None,
        choices=VALID_VLM_PROVIDERS,
        help="Panel semantic classifier backend (default: rules).",
    )
    parser.add_argument(
        "--seam-scorer",
        default=None,
        choices=VALID_SEAM_SCORERS,
        help="Seam matching backend: 'rules' (default), 'sinkhorn', or 'onnx' (EdgeSeamGNN).",
    )
    parser.add_argument(
        "--neural",
        action="store_true",
        help="Enable local Phase 4 neural inference (panel_role.onnx + seam_gnn.onnx + 3D physics auto-repair).",
    )
    parser.add_argument(
        "--mock-vlm",
        action="store_true",
        help="Use offline MockVLMClassifier backed by GeometryRuleClassifier (overrides default if --vlm-provider unset).",
    )
    parser.add_argument(
        "--no-diagnostic",
        action="store_true",
        help="Disable rendering of *_diagnostic.png overlay sheet.",
    )
    parser.add_argument(
        "--no-auto-repair",
        action="store_true",
        help="Disable pre-drape 3D physics auto-repair before emitting CLO PatternJSON (audit still runs).",
    )
    parser.add_argument(
        "--arrangement-list",
        default=None,
        help="Optional override path to arrangement_list.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    out_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    backend: Optional[PanelClassifierBackend] = None
    vlm_provider: Optional[str] = args.vlm_provider
    seam_scorer: str = args.seam_scorer if args.seam_scorer is not None else "rules"
    if args.neural:
        if vlm_provider is None:
            vlm_provider = "neural"
        if args.seam_scorer is None:
            seam_scorer = "onnx"
    if vlm_provider is None and args.mock_vlm:
        backend = MockVLMClassifier(fallback_backend=GeometryRuleClassifier())

    result = run_auto_sewing_pipeline(
        input_path,
        output_dir=out_dir,
        garment_category=args.category,
        classifier_backend=backend,
        vlm_provider=vlm_provider,
        seam_scorer=seam_scorer,
        arrangement_list_path=args.arrangement_list,
        render_diagnostic=not args.no_diagnostic,
        auto_repair=not args.no_auto_repair,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "pattern_json_path": str(result.pattern_json_path),
                "assembly_json_path": str(result.assembly_json_path),
                "report_path": str(result.report_path),
                "diagnostic_png_path": str(result.diagnostic_png_path) if result.diagnostic_png_path else None,
                "panel_count": result.report["panel_count"],
                "seam_group_count": result.report["seam_group_count"],
                "confidence_triage": result.report["confidence_triage"],
                "neural_models_used": result.report["neural_models_used"],
                "physics_audit": {
                    "enabled": result.report["physics_audit"]["enabled"],
                    "before_score": result.report["physics_audit"]["before_score"],
                    "after_score": result.report["physics_audit"]["after_score"],
                    "passed": result.report["physics_audit"]["passed"],
                    "repairs_applied_count": len(result.report["physics_audit"]["repairs_applied"]),
                },
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
