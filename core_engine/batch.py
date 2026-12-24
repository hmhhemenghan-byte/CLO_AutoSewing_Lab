"""
Batch processing CLI for running `core_engine.pipeline` over a folder of patterns.

Usage:
    python -m core_engine.batch --input-dir <dir> --output-dir <dir> \
        [--category auto|top|bottom|dress|outerwear|other] \
        [--vlm-provider rules|mock|openai|gemini|ollama|neural] \
        [--seam-scorer rules|sinkhorn|onnx] [--neural] [--recursive] [--no-diagnostic] [--no-auto-repair]
"""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from core_engine.pipeline import (
    VALID_SEAM_SCORERS,
    VALID_VLM_PROVIDERS,
    run_auto_sewing_pipeline,
)

SUPPORTED_EXTENSIONS = (".json", ".dxf", ".svg", ".pdf", ".ai")
SKIP_SUFFIXES = (
    "_report.json",
    "_garment_assembly.json",
    "_autosew_pattern.json",
    "batch_summary.json",
)


def _should_skip_file(path: Path) -> bool:
    name_lower = path.name.lower()
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return True
    return any(name_lower.endswith(suf) for suf in SKIP_SUFFIXES)


def _render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# CLO Auto-Sewing Batch Summary",
        "",
        f"- **Timestamp**: {summary['timestamp']}",
        f"- **Input dir**: `{summary['input_dir']}`",
        f"- **Output dir**: `{summary['output_dir']}`",
        f"- **Category**: `{summary['garment_category']}`",
        f"- **VLM provider**: `{summary['vlm_provider']}`",
        f"- **Total**: {summary['total_files']}  |  **OK**: {summary['succeeded']}  |  **Failed**: {summary['failed']}  |  **Needs Review**: {summary['needs_manual_review_count']}",
        "",
        "| File | Status | Panels | Seams | Panels H/M/L | Seams H/M/L | Review | Error |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for item in summary["results"]:
        if item["status"] == "ok":
            pt = item["confidence_triage"]["panels"]
            st = item["confidence_triage"]["seams"]
            rev = "YES" if item["confidence_triage"]["needs_manual_review"] else "no"
            lines.append(
                f"| `{item['relative_path']}` | ok | {item['panel_count']} | {item['seam_group_count']} "
                f"| {pt['high']}/{pt['medium']}/{pt['low']} | {st['high']}/{st['medium']}/{st['low']} "
                f"| {rev} | - |"
            )
        else:
            err = str(item.get("error") or "").replace("|", "/").replace("\n", " ")[:120]
            lines.append(
                f"| `{item['relative_path']}` | error | - | - | - | - | YES | {err} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_batch_pipeline(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    garment_category: str = "auto",
    vlm_provider: str = "rules",
    seam_scorer: str = "rules",
    recursive: bool = False,
    render_diagnostic: bool = True,
    auto_repair: bool = True,
    arrangement_list_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run auto-sewing pipeline on every supported file in `input_dir` with error isolation."""
    in_root = Path(input_dir).resolve()
    out_root = Path(output_dir).resolve()
    if not in_root.is_dir():
        raise FileNotFoundError(f"Batch input directory not found: {in_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    iterator = in_root.rglob("*") if recursive else in_root.iterdir()
    candidates = sorted(
        p for p in iterator if p.is_file() and not _should_skip_file(p)
    )

    results: List[Dict[str, Any]] = []
    succeeded = 0
    failed = 0
    review_count = 0

    for src in candidates:
        rel = str(src.relative_to(in_root))
        stem_dir = out_root / src.stem
        # Disambiguate collisions when recursive=True has identical stems
        if stem_dir.exists() and (src.parent != in_root):
            safe_rel = str(src.relative_to(in_root).with_suffix("")).replace("\\", "__").replace("/", "__")
            stem_dir = out_root / safe_rel

        try:
            out = run_auto_sewing_pipeline(
                src,
                output_dir=stem_dir,
                garment_category=garment_category,
                vlm_provider=vlm_provider,
                seam_scorer=seam_scorer,
                arrangement_list_path=arrangement_list_path,
                render_diagnostic=render_diagnostic,
                auto_repair=bool(auto_repair),
            )
            triage = out.report["confidence_triage"]
            if triage.get("needs_manual_review"):
                review_count += 1
            succeeded += 1
            results.append(
                {
                    "input_path": str(src),
                    "relative_path": rel,
                    "status": "ok",
                    "panel_count": out.report["panel_count"],
                    "seam_group_count": out.report["seam_group_count"],
                    "confidence_triage": triage,
                    "pattern_json_path": out.report["pattern_json_path"],
                    "report_path": out.report["report_path"],
                    "diagnostic_png_path": out.report["diagnostic_png_path"],
                    "error": None,
                }
            )
        except Exception as exc:
            failed += 1
            results.append(
                {
                    "input_path": str(src),
                    "relative_path": rel,
                    "status": "error",
                    "panel_count": 0,
                    "seam_group_count": 0,
                    "confidence_triage": None,
                    "pattern_json_path": None,
                    "report_path": None,
                    "diagnostic_png_path": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    summary: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_dir": str(in_root),
        "output_dir": str(out_root),
        "garment_category": garment_category,
        "vlm_provider": vlm_provider,
        "seam_scorer": seam_scorer,
        "auto_repair": bool(auto_repair),
        "recursive": bool(recursive),
        "total_files": len(candidates),
        "succeeded": succeeded,
        "failed": failed,
        "needs_manual_review_count": review_count,
        "results": results,
    }

    json_path = out_root / "batch_summary.json"
    md_path = out_root / "batch_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_summary(summary), encoding="utf-8")

    summary["summary_json_path"] = str(json_path)
    summary["summary_md_path"] = str(md_path)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="core_engine.batch",
        description="Batch-run CLO_AutoSewing_Lab over a directory of 2D patterns.",
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing .json/.dxf/.svg/.pdf/.ai files.")
    parser.add_argument("--output-dir", required=True, help="Output directory for per-garment results and summaries.")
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
        help="Panel classifier backend (default: rules).",
    )
    parser.add_argument(
        "--seam-scorer",
        default=None,
        choices=VALID_SEAM_SCORERS,
        help="Seam matching backend: 'rules' (default), 'sinkhorn', or 'onnx'.",
    )
    parser.add_argument(
        "--neural",
        action="store_true",
        help="Enable local Phase 4 neural inference (panel_role.onnx + seam_gnn.onnx).",
    )
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories.")
    parser.add_argument("--no-diagnostic", action="store_true", help="Skip rendering *_diagnostic.png overlays.")
    parser.add_argument(
        "--no-auto-repair",
        action="store_true",
        help="Disable pre-drape 3D physics auto-repair before emitting CLO PatternJSON.",
    )
    parser.add_argument("--arrangement-list", default=None, help="Optional override path to arrangement_list.json.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    vlm_provider = args.vlm_provider if args.vlm_provider is not None else ("neural" if args.neural else "rules")
    seam_scorer = args.seam_scorer if args.seam_scorer is not None else ("onnx" if args.neural else "rules")
    summary = run_batch_pipeline(
        args.input_dir,
        args.output_dir,
        garment_category=args.category,
        vlm_provider=vlm_provider,
        seam_scorer=seam_scorer,
        recursive=args.recursive,
        render_diagnostic=not args.no_diagnostic,
        auto_repair=not args.no_auto_repair,
        arrangement_list_path=args.arrangement_list,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "total_files": summary["total_files"],
                "succeeded": summary["succeeded"],
                "failed": summary["failed"],
                "needs_manual_review_count": summary["needs_manual_review_count"],
                "summary_json_path": summary["summary_json_path"],
                "summary_md_path": summary["summary_md_path"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
