"""
End-to-end auto-sewing pipeline & CLI entrypoint.

Usage:
    python -m core_engine.pipeline --input <path> --output-dir <dir> \
        [--category auto|top|bottom|dress|outerwear] [--mock-vlm]
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

from core_engine.adapters import CLO3DAdapter
from core_engine.ingest import ingest_pattern
from core_engine.ir import AssemblyContext, GarmentAssembly
from core_engine.semantics import (
    GeometryRuleClassifier,
    MockVLMClassifier,
    PanelClassifierBackend,
    apply_semantics_and_matching,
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
    arrangement_list_path: Optional[Union[str, Path]] = None,
) -> PipelineOutput:
    """
    Execute the complete 2D -> IR -> Geometry -> Semantics -> CLO PatternJSON pipeline.
    """
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Input pattern file not found: {src_path}")

    norm_cat = _normalize_category(garment_category)
    ingest_res = ingest_pattern(src_path, garment_category=norm_cat)
    assembly = ingest_res.assembly
    context = ingest_res.context

    sem_res = apply_semantics_and_matching(
        assembly,
        context,
        classifier_backend=classifier_backend,
        arrangement_list_path=arrangement_list_path,
    )

    adapter = CLO3DAdapter()
    clo_json, assembly_dict = adapter.emit(assembly, context)

    stem = src_path.stem
    pattern_json_path: Optional[Path] = None
    assembly_json_path: Optional[Path] = None
    report_path: Optional[Path] = None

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

    arranged_count = sum(1 for p in assembly.panels if p.arrangement is not None)
    panel_summaries: List[Dict[str, Any]] = [
        {
            "panel_id": p.panel_id,
            "name": p.name,
            "semantic_role": p.semantic_role,
            "side": p.side,
            "arrangement_point": p.arrangement.target_point_name if p.arrangement else None,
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
        "panel_summaries": panel_summaries,
        "warnings": list(context.source_metadata.get("warnings") or []),
        "pattern_json_path": str(pattern_json_path) if pattern_json_path is not None else None,
        "assembly_json_path": str(assembly_json_path) if assembly_json_path is not None else None,
        "report_path": str(report_path) if report_path is not None else None,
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
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="core_engine.pipeline",
        description="Run the CLO_AutoSewing_Lab 2D-to-3D auto-sewing pipeline.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input 2D pattern file (.json, .dxf, or .svg).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for *_autosew_pattern.json, *_garment_assembly.json, and *_report.json.",
    )
    parser.add_argument(
        "--category",
        default="auto",
        choices=("auto", "top", "bottom", "dress", "outerwear", "other"),
        help="Garment category hint (default: auto).",
    )
    parser.add_argument(
        "--mock-vlm",
        action="store_true",
        help="Use offline MockVLMClassifier backed by GeometryRuleClassifier.",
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
    if args.mock_vlm:
        backend = MockVLMClassifier(fallback_backend=GeometryRuleClassifier())

    result = run_auto_sewing_pipeline(
        input_path,
        output_dir=out_dir,
        garment_category=args.category,
        classifier_backend=backend,
        arrangement_list_path=args.arrangement_list,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "pattern_json_path": str(result.pattern_json_path),
                "assembly_json_path": str(result.assembly_json_path),
                "report_path": str(result.report_path),
                "panel_count": result.report["panel_count"],
                "seam_group_count": result.report["seam_group_count"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
