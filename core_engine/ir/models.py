"""
Canonical intermediate representation (IR) for 2D patterns, predicted sewing
split points, 3D arrangement anchors, and seam pairs.

Mirrors `docs/schemas/garment_assembly.schema.json` (schema_version 1.0.0)
with strict runtime validation and zero third-party dependencies.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

SCHEMA_VERSION = "1.0.0"

VALID_SOURCE_FORMATS = ("dxf", "clo_scene", "ai_pdf")
VALID_GARMENT_CATEGORIES = ("top", "bottom", "dress", "outerwear", "other")
VALID_UNITS = ("mm", "cm")
VALID_VERTEX_TYPES = (0, 2, 3)  # 0=Straight, 2=Spline, 3=Bezier
VALID_SIDES = ("left", "right", "center", "unknown")
VALID_SHAPE_STYLES = ("Flat", "Curved")
VALID_SEAM_TYPES = ("outline_outline", "outline_inner", "inner_inner")


def _require_mapping(obj: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError("{} must be an object/dict, got {}".format(path, type(obj).__name__))
    return obj


def _require_str(
    data: Mapping[str, Any],
    key: str,
    path: str,
    allowed: Optional[tuple] = None,
    non_empty: bool = False,
) -> str:
    if key not in data or not isinstance(data[key], str):
        raise ValueError("{}.{} must be a string".format(path, key))
    val = data[key]
    if non_empty and not val:
        raise ValueError("{}.{} must be non-empty".format(path, key))
    if allowed is not None and val not in allowed:
        raise ValueError("{}.{} must be one of {}, got {!r}".format(path, key, allowed, val))
    return val


def _require_number(
    data: Mapping[str, Any],
    key: str,
    path: str,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    if key not in data or isinstance(data[key], bool) or not isinstance(data[key], (int, float)):
        raise ValueError("{}.{} must be a number".format(path, key))
    val = float(data[key])
    if min_val is not None and val < min_val:
        raise ValueError("{}.{} must be >= {}, got {}".format(path, key, min_val, val))
    if max_val is not None and val > max_val:
        raise ValueError("{}.{} must be <= {}, got {}".format(path, key, max_val, val))
    return val


def _require_int(
    data: Mapping[str, Any],
    key: str,
    path: str,
    min_val: Optional[int] = None,
    allowed: Optional[tuple] = None,
) -> int:
    if key not in data or isinstance(data[key], bool) or not isinstance(data[key], int):
        raise ValueError("{}.{} must be an integer".format(path, key))
    val = data[key]
    if min_val is not None and val < min_val:
        raise ValueError("{}.{} must be >= {}, got {}".format(path, key, min_val, val))
    if allowed is not None and val not in allowed:
        raise ValueError("{}.{} must be one of {}, got {!r}".format(path, key, allowed, val))
    return val


def _require_bool(data: Mapping[str, Any], key: str, path: str) -> bool:
    if key not in data or not isinstance(data[key], bool):
        raise ValueError("{}.{} must be a boolean".format(path, key))
    return data[key]


def _optional_int(
    data: Mapping[str, Any],
    key: str,
    path: str,
    min_val: Optional[int] = None,
) -> Optional[int]:
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError("{}.{} must be an integer or null".format(path, key))
    if min_val is not None and val < min_val:
        raise ValueError("{}.{} must be >= {}, got {}".format(path, key, min_val, val))
    return val


@dataclass
class Vertex2D:
    x: float
    y: float
    vertex_type: int = 0
    is_sewing_split_point: bool = False

    def validate(self, path: str = "vertex") -> None:
        if self.vertex_type not in VALID_VERTEX_TYPES:
            raise ValueError(
                "{}.vertex_type must be in {}, got {}".format(path, VALID_VERTEX_TYPES, self.vertex_type)
            )

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "x": float(self.x),
            "y": float(self.y),
            "vertex_type": int(self.vertex_type),
            "is_sewing_split_point": bool(self.is_sewing_split_point),
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "vertex") -> "Vertex2D":
        data = _require_mapping(raw, path)
        return cls(
            x=_require_number(data, "x", path),
            y=_require_number(data, "y", path),
            vertex_type=_require_int(data, "vertex_type", path, allowed=VALID_VERTEX_TYPES),
            is_sewing_split_point=_require_bool(data, "is_sewing_split_point", path),
        )


@dataclass
class Notch2D:
    x: float
    y: float
    segment_index: Optional[int] = None
    arc_ratio: Optional[float] = None
    notch_type: Optional[str] = None

    def validate(self, path: str = "notch") -> None:
        if self.segment_index is not None and self.segment_index < 0:
            raise ValueError("{}.segment_index must be >= 0".format(path))
        if self.arc_ratio is not None and not (0.0 <= self.arc_ratio <= 1.0):
            raise ValueError("{}.arc_ratio must be in [0, 1]".format(path))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "x": float(self.x),
            "y": float(self.y),
            "segment_index": self.segment_index,
            "arc_ratio": self.arc_ratio,
            "notch_type": self.notch_type,
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "notch") -> "Notch2D":
        data = _require_mapping(raw, path)
        arc_ratio = data.get("arc_ratio")
        if arc_ratio is not None:
            if isinstance(arc_ratio, bool) or not isinstance(arc_ratio, (int, float)):
                raise ValueError("{}.arc_ratio must be a number or null".format(path))
            arc_ratio = float(arc_ratio)
            if not (0.0 <= arc_ratio <= 1.0):
                raise ValueError("{}.arc_ratio must be in [0, 1]".format(path))
        notch_type = data.get("notch_type")
        if notch_type is not None and not isinstance(notch_type, str):
            raise ValueError("{}.notch_type must be a string or null".format(path))
        return cls(
            x=_require_number(data, "x", path),
            y=_require_number(data, "y", path),
            segment_index=_optional_int(data, "segment_index", path, min_val=0),
            arc_ratio=arc_ratio,
            notch_type=notch_type,
        )


@dataclass
class Grainline2D:
    start_x: float
    start_y: float
    end_x: float
    end_y: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_x": float(self.start_x),
            "start_y": float(self.start_y),
            "end_x": float(self.end_x),
            "end_y": float(self.end_y),
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "grainline") -> "Grainline2D":
        data = _require_mapping(raw, path)
        return cls(
            start_x=_require_number(data, "start_x", path),
            start_y=_require_number(data, "start_y", path),
            end_x=_require_number(data, "end_x", path),
            end_y=_require_number(data, "end_y", path),
        )


@dataclass
class EdgeSegment:
    segment_index: int
    start_vertex: int
    end_vertex: int
    arc_length_mm: float
    is_internal: bool = False
    inner_shape_index: Optional[int] = None

    def validate(self, path: str = "segment") -> None:
        if self.segment_index < 0 or self.start_vertex < 0 or self.end_vertex < 0:
            raise ValueError("{} indices must be >= 0".format(path))
        if self.arc_length_mm < 0.0:
            raise ValueError("{}.arc_length_mm must be >= 0".format(path))
        if self.inner_shape_index is not None and self.inner_shape_index < 0:
            raise ValueError("{}.inner_shape_index must be >= 0".format(path))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "segment_index": int(self.segment_index),
            "start_vertex": int(self.start_vertex),
            "end_vertex": int(self.end_vertex),
            "arc_length_mm": float(self.arc_length_mm),
            "is_internal": bool(self.is_internal),
            "inner_shape_index": self.inner_shape_index,
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "segment") -> "EdgeSegment":
        data = _require_mapping(raw, path)
        return cls(
            segment_index=_require_int(data, "segment_index", path, min_val=0),
            start_vertex=_require_int(data, "start_vertex", path, min_val=0),
            end_vertex=_require_int(data, "end_vertex", path, min_val=0),
            arc_length_mm=_require_number(data, "arc_length_mm", path, min_val=0.0),
            is_internal=_require_bool(data, "is_internal", path),
            inner_shape_index=_optional_int(data, "inner_shape_index", path, min_val=0),
        )


@dataclass
class ArrangementSpec:
    target_point_name: str
    shape_style: str = "Curved"
    position_x: int = 0
    position_y: int = 50
    offset: int = 0
    orientation_deg: int = 0
    confidence: float = 1.0

    def validate(self, path: str = "arrangement") -> None:
        if not self.target_point_name:
            raise ValueError("{}.target_point_name must be non-empty".format(path))
        if self.shape_style not in VALID_SHAPE_STYLES:
            raise ValueError("{}.shape_style must be in {}".format(path, VALID_SHAPE_STYLES))
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("{}.confidence must be in [0, 1]".format(path))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "target_point_name": self.target_point_name,
            "shape_style": self.shape_style,
            "position_x": int(self.position_x),
            "position_y": int(self.position_y),
            "offset": int(self.offset),
            "orientation_deg": int(self.orientation_deg),
            "confidence": float(self.confidence),
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "arrangement") -> "ArrangementSpec":
        data = _require_mapping(raw, path)
        return cls(
            target_point_name=_require_str(data, "target_point_name", path, non_empty=True),
            shape_style=_require_str(data, "shape_style", path, allowed=VALID_SHAPE_STYLES),
            position_x=_require_int(data, "position_x", path),
            position_y=_require_int(data, "position_y", path),
            offset=_require_int(data, "offset", path),
            orientation_deg=_require_int(data, "orientation_deg", path),
            confidence=_require_number(data, "confidence", path, min_val=0.0, max_val=1.0),
        )


@dataclass
class PanelIR:
    panel_id: str
    name: str
    semantic_role: str = "unknown"
    side: str = "unknown"
    vertices: List[Vertex2D] = field(default_factory=list)
    segments: List[EdgeSegment] = field(default_factory=list)
    notches: List[Notch2D] = field(default_factory=list)
    grainline: Optional[Grainline2D] = None
    arrangement: Optional[ArrangementSpec] = None

    def validate(self, path: str = "panel") -> None:
        if not self.panel_id:
            raise ValueError("{}.panel_id must be non-empty".format(path))
        if self.side not in VALID_SIDES:
            raise ValueError("{}.side must be in {}".format(path, VALID_SIDES))
        for i, v in enumerate(self.vertices):
            v.validate("{}.vertices[{}]".format(path, i))
        for i, seg in enumerate(self.segments):
            seg.validate("{}.segments[{}]".format(path, i))
        for i, n in enumerate(self.notches):
            n.validate("{}.notches[{}]".format(path, i))
        if self.arrangement is not None:
            self.arrangement.validate("{}.arrangement".format(path))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "panel_id": self.panel_id,
            "name": self.name,
            "semantic_role": self.semantic_role,
            "side": self.side,
            "vertices": [v.to_dict() for v in self.vertices],
            "segments": [s.to_dict() for s in self.segments],
            "notches": [n.to_dict() for n in self.notches],
            "grainline": self.grainline.to_dict() if self.grainline is not None else None,
            "arrangement": self.arrangement.to_dict() if self.arrangement is not None else None,
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "panel") -> "PanelIR":
        data = _require_mapping(raw, path)
        for list_key in ("vertices", "segments", "notches"):
            if list_key not in data or not isinstance(data[list_key], list):
                raise ValueError("{}.{} must be a list".format(path, list_key))
        grainline_raw = data.get("grainline")
        arr_raw = data.get("arrangement")
        return cls(
            panel_id=_require_str(data, "panel_id", path, non_empty=True),
            name=_require_str(data, "name", path),
            semantic_role=_require_str(data, "semantic_role", path),
            side=_require_str(data, "side", path, allowed=VALID_SIDES),
            vertices=[Vertex2D.from_dict(v, "{}.vertices[{}]".format(path, i)) for i, v in enumerate(data["vertices"])],
            segments=[EdgeSegment.from_dict(s, "{}.segments[{}]".format(path, i)) for i, s in enumerate(data["segments"])],
            notches=[Notch2D.from_dict(n, "{}.notches[{}]".format(path, i)) for i, n in enumerate(data["notches"])],
            grainline=Grainline2D.from_dict(grainline_raw, "{}.grainline".format(path)) if grainline_raw is not None else None,
            arrangement=ArrangementSpec.from_dict(arr_raw, "{}.arrangement".format(path)) if arr_raw is not None else None,
        )


@dataclass
class SeamPair:
    seam_id: str
    panel_a: str
    segment_a: int
    panel_b: str
    segment_b: int
    direction_a: bool = True
    direction_b: bool = False
    inner_shape_a: Optional[int] = None
    inner_shape_b: Optional[int] = None
    seam_type: str = "outline_outline"
    confidence: float = 1.0
    evidence: List[str] = field(default_factory=list)

    def validate(self, path: str = "seam") -> None:
        if not self.seam_id or not self.panel_a or not self.panel_b:
            raise ValueError("{} identifiers must be non-empty".format(path))
        if self.segment_a < 0 or self.segment_b < 0:
            raise ValueError("{} segment indices must be >= 0".format(path))
        if self.seam_type not in VALID_SEAM_TYPES:
            raise ValueError("{}.seam_type must be in {}".format(path, VALID_SEAM_TYPES))
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("{}.confidence must be in [0, 1]".format(path))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "seam_id": self.seam_id,
            "panel_a": self.panel_a,
            "segment_a": int(self.segment_a),
            "inner_shape_a": self.inner_shape_a,
            "panel_b": self.panel_b,
            "segment_b": int(self.segment_b),
            "inner_shape_b": self.inner_shape_b,
            "direction_a": bool(self.direction_a),
            "direction_b": bool(self.direction_b),
            "seam_type": self.seam_type,
            "confidence": float(self.confidence),
            "evidence": list(self.evidence),
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "seam") -> "SeamPair":
        data = _require_mapping(raw, path)
        ev = data.get("evidence")
        if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
            raise ValueError("{}.evidence must be a list of strings".format(path))
        return cls(
            seam_id=_require_str(data, "seam_id", path, non_empty=True),
            panel_a=_require_str(data, "panel_a", path, non_empty=True),
            segment_a=_require_int(data, "segment_a", path, min_val=0),
            inner_shape_a=_optional_int(data, "inner_shape_a", path, min_val=0),
            panel_b=_require_str(data, "panel_b", path, non_empty=True),
            segment_b=_require_int(data, "segment_b", path, min_val=0),
            inner_shape_b=_optional_int(data, "inner_shape_b", path, min_val=0),
            direction_a=_require_bool(data, "direction_a", path),
            direction_b=_require_bool(data, "direction_b", path),
            seam_type=_require_str(data, "seam_type", path, allowed=VALID_SEAM_TYPES),
            confidence=_require_number(data, "confidence", path, min_val=0.0, max_val=1.0),
            evidence=list(ev),
        )


@dataclass
class AssemblyMetadata:
    source_format: str
    garment_category: str = "other"
    units: str = "mm"
    source_path: Optional[str] = None
    notes: Optional[str] = None

    def validate(self, path: str = "metadata") -> None:
        if self.source_format not in VALID_SOURCE_FORMATS:
            raise ValueError("{}.source_format must be in {}".format(path, VALID_SOURCE_FORMATS))
        if self.garment_category not in VALID_GARMENT_CATEGORIES:
            raise ValueError("{}.garment_category must be in {}".format(path, VALID_GARMENT_CATEGORIES))
        if self.units not in VALID_UNITS:
            raise ValueError("{}.units must be in {}".format(path, VALID_UNITS))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "source_format": self.source_format,
            "source_path": self.source_path,
            "garment_category": self.garment_category,
            "units": self.units,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Any, path: str = "metadata") -> "AssemblyMetadata":
        data = _require_mapping(raw, path)
        source_path = data.get("source_path")
        if source_path is not None and not isinstance(source_path, str):
            raise ValueError("{}.source_path must be a string or null".format(path))
        notes = data.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise ValueError("{}.notes must be a string or null".format(path))
        return cls(
            source_format=_require_str(data, "source_format", path, allowed=VALID_SOURCE_FORMATS),
            garment_category=_require_str(data, "garment_category", path, allowed=VALID_GARMENT_CATEGORIES),
            units=_require_str(data, "units", path, allowed=VALID_UNITS),
            source_path=source_path,
            notes=notes,
        )


@dataclass
class GarmentAssembly:
    metadata: AssemblyMetadata
    panels: List[PanelIR] = field(default_factory=list)
    seams: List[SeamPair] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                "Unsupported schema_version: {!r} (expected {!r})".format(
                    self.schema_version, SCHEMA_VERSION
                )
            )
        self.metadata.validate("metadata")
        panel_ids = set()
        for i, panel in enumerate(self.panels):
            panel.validate("panels[{}]".format(i))
            if panel.panel_id in panel_ids:
                raise ValueError("Duplicate panel_id: {!r}".format(panel.panel_id))
            panel_ids.add(panel.panel_id)
        for i, seam in enumerate(self.seams):
            seam.validate("seams[{}]".format(i))
            if seam.panel_a not in panel_ids:
                raise ValueError("seams[{}].panel_a references unknown panel_id {!r}".format(i, seam.panel_a))
            if seam.panel_b not in panel_ids:
                raise ValueError("seams[{}].panel_b references unknown panel_id {!r}".format(i, seam.panel_b))

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata.to_dict(),
            "panels": [p.to_dict() for p in self.panels],
            "seams": [s.to_dict() for s in self.seams],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "GarmentAssembly":
        data = _require_mapping(raw, "root")
        version = _require_str(data, "schema_version", "root")
        if version != SCHEMA_VERSION:
            raise ValueError("Unsupported schema_version: {!r}".format(version))
        if "panels" not in data or not isinstance(data["panels"], list):
            raise ValueError("root.panels must be a list")
        if "seams" not in data or not isinstance(data["seams"], list):
            raise ValueError("root.seams must be a list")
        assembly = cls(
            schema_version=version,
            metadata=AssemblyMetadata.from_dict(data.get("metadata"), "metadata"),
            panels=[PanelIR.from_dict(p, "panels[{}]".format(i)) for i, p in enumerate(data["panels"])],
            seams=[SeamPair.from_dict(s, "seams[{}]".format(i)) for i, s in enumerate(data["seams"])],
        )
        assembly.validate()
        return assembly
