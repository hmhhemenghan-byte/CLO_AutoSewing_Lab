"""
Multi-format 2D pattern ingestion adapters (`PatternIngestor` implementations).

Supports:
  - `CLOPatternJSONIngestor`: CLO `ExportPatternJSON` files and dicts
  - `AamaDxfIngestor`: AAMA / ASTM DXF files (`ezdxf`)
  - `VectorPatternIngestor`: Vector patterns via pluggable `VectorPatternBackend`
    (with built-in `SvgPathBackend`)
"""

from pathlib import Path
from typing import Any, List, Mapping, Optional, Union

from .base import IngestResult, PatternIngestor
from .clo_pattern_json import CLOPatternJSONIngestor
from .dxf_aama import AamaDxfIngestor
from .pdf_ai_backend import PdfAiVectorBackend
from .vector_pdf_ai import (
    SvgPathBackend,
    VectorPathPrimitive,
    VectorPatternBackend,
    VectorPatternIngestor,
    VectorShapeGroup,
)


def ingest_pattern(
    source: Union[str, Path, Mapping[str, Any]],
    *,
    garment_category: str = "other",
    vector_backend: Optional[VectorPatternBackend] = None,
) -> IngestResult:
    """Auto-detect format and ingest a 2D pattern source into `(GarmentAssembly, AssemblyContext)`."""
    resolved_vec_backend = vector_backend
    if (
        resolved_vec_backend is None
        and not isinstance(source, Mapping)
        and Path(source).suffix.lower() in (".pdf", ".ai")
    ):
        resolved_vec_backend = PdfAiVectorBackend()

    ingestors: List[PatternIngestor] = [
        CLOPatternJSONIngestor(),
        AamaDxfIngestor(),
        VectorPatternIngestor(backend=resolved_vec_backend),
    ]
    for ing in ingestors:
        if ing.can_handle(source):
            return ing.ingest(source, garment_category=garment_category)
    raise ValueError(f"Unsupported pattern input format: {source!r}")


__all__ = [
    "AamaDxfIngestor",
    "CLOPatternJSONIngestor",
    "IngestResult",
    "PatternIngestor",
    "PdfAiVectorBackend",
    "SvgPathBackend",
    "VectorPathPrimitive",
    "VectorPatternBackend",
    "VectorPatternIngestor",
    "VectorShapeGroup",
    "ingest_pattern",
]