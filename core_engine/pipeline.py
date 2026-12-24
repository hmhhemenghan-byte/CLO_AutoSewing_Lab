"""
End-to-end auto-sewing pipeline & CLI entrypoint.

Usage:
    python -m core_engine.pipeline --input <path> --output-dir <dir> \
        [--category auto|top|bottom|dress|outerwear] \
        [--vlm-provider rules|mock|openai|gemini] [--mock-vlm] \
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
from core_engine.physics import (
    AvatarProxy,
    audit_assembly_physics,
    auto_repair_assembly,
)
from core_engine.semantics import (
    GeometryRuleClassifier,
    MockVLMClassifier,
    PanelClassifierBackend,
    apply_semantics_and_matching,
    compute_confidence_triage,
    create_vlm_classifier,
    render_assembly_diagnostic,
)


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


def run_auto_sewing_pipeline(
    input_path: Union[str, Path],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    garment_category: str = "other",
    classifier_backend: Optional[PanelClassifierBackend] = None,
    vlm_provider: Optional[str] = None,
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

    resolved_backend = classifier_backend
    if resolved_backend is None and vlm_provider:
        resolved_backend = create_vlm_classifier(vlm_provider)

    norm_cat = _normalize_category(garment_category)
    ingest_res = ingest_pattern(src_path, garment_category=norm_cat)
    assembly = ingest_res.assembly
    context = ingest_res.context

    sem_res = apply_semantics_and_matching(
        assembly,
        context,
        classifier_backend=resolved_backend,
        arrangement_list_path=arrangement_list_path,
    )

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
        choices=("rules", "mock", "openai", "gemini"),
        help="Panel semantic classifier backend (default: rules).",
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
    if vlm_provider is None and args.mock_vlm:
        backend = MockVLMClassifier(fallback_backend=GeometryRuleClassifier())

    result = run_auto_sewing_pipeline(
        input_path,
        output_dir=out_dir,
        garment_category=args.category,
        classifier_backend=backend,
        vlm_provider=vlm_provider,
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
