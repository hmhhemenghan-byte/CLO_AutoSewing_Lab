"""
Additive companion IR structures for exact curve spans, internal shapes,
normalized [0.0, 1.0] seam intervals, FoldData, and lossless CLO metadata.

These structures extend `core_engine.ir.models` without breaking
`garment_assembly.schema.json` (schema_version 1.0.0).
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

VALID_CURVE_KINDS = ("straight", "bezier", "spline", "polyline")
VALID_INTERNAL_SHAPE_KINDS = (
    "dart",
    "internal_line",
    "drill_hole",
    "pocket_placement",
    "unknown",
)


@dataclass
class CurveSpan:
    """Exact geometry for a boundary or internal edge segment."""

    segment_index: int
    kind: str  # "straight" | "bezier" | "spline" | "polyline"
    points: List[Tuple[float, float]]
    raw_handles: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = [(float(x), float(y)) for x, y in self.points]
        self.validate()

    def validate(self, path: str = "curve_span") -> None:
        if self.segment_index < 0:
            raise ValueError(f"{path}.segment_index must be >= 0, got {self.segment_index}")
        if self.kind not in VALID_CURVE_KINDS:
            raise ValueError(
                f"{path}.kind must be one of {VALID_CURVE_KINDS}, got {self.kind!r}"
            )
        for i, (x, y) in enumerate(self.points):
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{path}.points[{i}] must have finite coordinates")


@dataclass
class InternalShape2D:
    """Internal line, dart, or cutout extracted from DXF Layer 8/13 or PatternJSON InternalLineList."""

    shape_index: int
    shape_id: str
    kind: str  # "dart" | "internal_line" | "drill_hole" | "pocket_placement" | "unknown"
    points: List[Tuple[float, float]]
    is_closed: bool = False
    vertex_types: List[int] = field(default_factory=list)
    arc_length_mm: float = 0.0

    def __post_init__(self) -> None:
        self.points = [(float(x), float(y)) for x, y in self.points]
        self.arc_length_mm = float(self.arc_length_mm)
        self.validate()

    def validate(self, path: str = "internal_shape") -> None:
        if self.shape_index < 0:
            raise ValueError(f"{path}.shape_index must be >= 0, got {self.shape_index}")
        if not self.shape_id:
            raise ValueError(f"{path}.shape_id must be non-empty")
        if self.kind not in VALID_INTERNAL_SHAPE_KINDS:
            raise ValueError(
                f"{path}.kind must be one of {VALID_INTERNAL_SHAPE_KINDS}, got {self.kind!r}"
            )
        if self.arc_length_mm < 0.0 or not math.isfinite(self.arc_length_mm):
            raise ValueError(f"{path}.arc_length_mm must be finite and >= 0")
        for i, (x, y) in enumerate(self.points):
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{path}.points[{i}] must have finite coordinates")


@dataclass
class NormalizedInterval:
    """Normalized [0.0, 1.0] perimeter or internal-line seam interval matching CLO LengthParam."""

    panel_id: str
    start_param: float
    end_param: float
    direction: bool = True
    shape_id: Optional[str] = None
    is_internal: bool = False
    inner_shape_index: Optional[int] = None

    def __post_init__(self) -> None:
        self.start_param = float(self.start_param)
        self.end_param = float(self.end_param)
        self.validate()

    def validate(self, path: str = "normalized_interval") -> None:
        if not self.panel_id:
            raise ValueError(f"{path}.panel_id must be non-empty")
        if not (math.isfinite(self.start_param) and 0.0 <= self.start_param <= 1.0):
            raise ValueError(
                f"{path}.start_param must be in [0.0, 1.0], got {self.start_param}"
            )
        if not (math.isfinite(self.end_param) and 0.0 <= self.end_param <= 1.0):
            raise ValueError(
                f"{path}.end_param must be in [0.0, 1.0], got {self.end_param}"
            )
        if self.direction and self.start_param > self.end_param:
            raise ValueError(
                f"{path} with direction=True requires start_param <= end_param "
                f"({self.start_param} > {self.end_param})"
            )
        if not self.direction and self.start_param < self.end_param:
            raise ValueError(
                f"{path} with direction=False requires start_param >= end_param "
                f"({self.start_param} < {self.end_param})"
            )
        if self.inner_shape_index is not None and self.inner_shape_index < 0:
            raise ValueError(f"{path}.inner_shape_index must be >= 0")


@dataclass
class FoldSpec:
    """CLO FoldData & turn flag for a seam pair group."""

    angle: int = 180
    strength: int = 5
    is_turned: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, path: str = "fold_spec") -> None:
        if not (0 <= self.angle <= 360):
            raise ValueError(f"{path}.angle must be in [0, 360], got {self.angle}")
        if not (1 <= self.strength <= 10):
            raise ValueError(f"{path}.strength must be in [1, 10], got {self.strength}")


@dataclass
class SeamIntervalPair:
    """Extended seam contract binding GarmentAssembly seam_id to exact normalized intervals & FoldData."""

    seam_id: str
    first: NormalizedInterval
    second: NormalizedInterval
    fold: FoldSpec = field(default_factory=FoldSpec)
    name: Optional[str] = None
    group_key: Optional[str] = None
    confidence: float = 1.0
    evidence: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.confidence = float(self.confidence)
        self.validate()

    def validate(self, path: str = "seam_interval_pair") -> None:
        if not self.seam_id:
            raise ValueError(f"{path}.seam_id must be non-empty")
        self.first.validate(f"{path}.first")
        self.second.validate(f"{path}.second")
        self.fold.validate(f"{path}.fold")
        if not (math.isfinite(self.confidence) and 0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"{path}.confidence must be in [0.0, 1.0], got {self.confidence}"
            )


@dataclass
class AssemblyContext:
    """Companion state carried alongside GarmentAssembly without mutating schema v1.0.0."""

    panel_curves: Dict[str, List[CurveSpan]] = field(default_factory=dict)
    panel_internal_shapes: Dict[str, List[InternalShape2D]] = field(default_factory=dict)
    panel_clo_ids: Dict[str, str] = field(default_factory=dict)
    panel_superimpose: Dict[str, str] = field(default_factory=dict)
    seam_intervals: List[SeamIntervalPair] = field(default_factory=list)
    raw_clo_pattern_json: Optional[Dict[str, Any]] = None
    source_metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for panel_id, spans in self.panel_curves.items():
            for i, span in enumerate(spans):
                span.validate(f"panel_curves[{panel_id!r}][{i}]")
        for panel_id, shapes in self.panel_internal_shapes.items():
            for i, shape in enumerate(shapes):
                shape.validate(f"panel_internal_shapes[{panel_id!r}][{i}]")
        for i, pair in enumerate(self.seam_intervals):
            pair.validate(f"seam_intervals[{i}]")
