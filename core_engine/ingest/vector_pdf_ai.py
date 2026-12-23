"""
Vector pattern ingestor contract (`VectorPatternBackend` ABC + `VectorPatternIngestor`)
with a built-in pure-stdlib `SvgPathBackend` supporting SVG `<path>`, `<polygon>`,
`<polyline>`, `<rect>`, `<line>`, `<circle>`, and `<text>` elements.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

from core_engine.ir import (
    AssemblyContext,
    AssemblyMetadata,
    CurveSpan,
    EdgeSegment,
    GarmentAssembly,
    Grainline2D,
    InternalShape2D,
    Notch2D,
    PanelIR,
    Vertex2D,
)

from .base import (
    IngestResult,
    PatternIngestor,
    Point2D,
    classify_internal_shape_kind,
    dist_2d,
    project_point_to_outer_segments,
    sanitize_panel_id,
    signed_polygon_area,
    span_arc_length,
)

_SVG_CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)")


@dataclass
class VectorPathPrimitive:
    """Single geometric vector primitive in a pattern shape group."""

    kind: str  # "line" | "cubic_bezier" | "quad_bezier" | "arc"
    points: List[Point2D]
    layer_hint: str = "outline"
    closed: bool = False


@dataclass
class VectorShapeGroup:
    """Grouped vector primitives representing a single pattern piece."""

    name: str
    primitives: List[VectorPathPrimitive] = field(default_factory=list)
    text_labels: List[str] = field(default_factory=list)
    notches: List[Point2D] = field(default_factory=list)


class VectorPatternBackend(ABC):
    """Pluggable backend interface for PDF / AI / SVG vector extraction."""

    @abstractmethod
    def extract_shapes(self, source_path: Path) -> List[VectorShapeGroup]:
        """Extract grouped vector shapes from `source_path`."""


def _svg_arc_to_points(
    p0: Point2D,
    rx: float,
    ry: float,
    x_axis_rotation_deg: float,
    large_arc_flag: int,
    sweep_flag: int,
    p1: Point2D,
    steps: int = 16,
) -> List[Point2D]:
    """Sample an SVG elliptical arc from `p0` to `p1` (returns `[p0, ..., p1]`)."""
    if dist_2d(p0, p1) <= 1e-7 or rx <= 1e-7 or ry <= 1e-7:
        return [p0, p1]
    rx = abs(rx)
    ry = abs(ry)
    phi = math.radians(x_axis_rotation_deg)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    dx2 = 0.5 * (p0[0] - p1[0])
    dy2 = 0.5 * (p0[1] - p1[1])
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    rx2 = rx * rx
    ry2 = ry * ry
    x1p2 = x1p * x1p
    y1p2 = y1p * y1p
    denom = rx2 * y1p2 + ry2 * x1p2
    if denom <= 1e-12:
        return [p0, p1]

    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    coef = math.sqrt(num / denom)
    if large_arc_flag == sweep_flag:
        coef = -coef
    cxp = coef * (rx * y1p) / ry
    cyp = coef * (-ry * x1p) / rx

    cx = cos_p * cxp - sin_p * cyp + 0.5 * (p0[0] + p1[0])
    cy = sin_p * cxp + cos_p * cyp + 0.5 * (p0[1] + p1[1])

    def _vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        det = ux * vy - uy * vx
        return math.atan2(det, dot)

    ux = (x1p - cxp) / rx
    uy = (y1p - cyp) / ry
    vx = (-x1p - cxp) / rx
    vy = (-y1p - cyp) / ry
    theta1 = _vec_angle(1.0, 0.0, ux, uy)
    dtheta = _vec_angle(ux, uy, vx, vy)
    if sweep_flag == 0 and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep_flag == 1 and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    pts: List[Point2D] = [p0]
    for i in range(1, steps):
        ang = theta1 + dtheta * (i / steps)
        ex = rx * math.cos(ang)
        ey = ry * math.sin(ang)
        x = cos_p * ex - sin_p * ey + cx
        y = sin_p * ex + cos_p * ey + cy
        pts.append((x, y))
    pts.append(p1)
    return pts


def _parse_svg_path_d(
    d: str,
    layer_hint: str = "outline",
    scale: float = 1.0,
) -> List[List[VectorPathPrimitive]]:
    """Parse an SVG `d` string into subpaths of `VectorPathPrimitive`s."""
    tokens: List[Union[str, float]] = []
    for m in _SVG_CMD_RE.finditer(d or ""):
        cmd, num = m.groups()
        if cmd is not None:
            tokens.append(cmd)
        elif num is not None:
            tokens.append(float(num))

    subpaths: List[List[VectorPathPrimitive]] = []
    current_prims: List[VectorPathPrimitive] = []

    idx = 0
    cmd = ""
    cur: Point2D = (0.0, 0.0)
    sub_start: Point2D = (0.0, 0.0)
    last_cubic_ctrl: Optional[Point2D] = None
    last_quad_ctrl: Optional[Point2D] = None

    def _has_num() -> bool:
        return idx < len(tokens) and isinstance(tokens[idx], float)

    def _next_num() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val * scale

    def _next_flag() -> int:
        nonlocal idx
        val = int(round(float(tokens[idx])))
        idx += 1
        return 1 if val != 0 else 0

    while idx < len(tokens):
        tok = tokens[idx]
        if isinstance(tok, str):
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                if current_prims or dist_2d(cur, sub_start) > 1e-6:
                    if dist_2d(cur, sub_start) > 1e-5:
                        current_prims.append(
                            VectorPathPrimitive("line", [cur, sub_start], layer_hint=layer_hint, closed=True)
                        )
                    for p in current_prims:
                        p.closed = True
                    subpaths.append(current_prims)
                    current_prims = []
                cur = sub_start
                last_cubic_ctrl = None
                last_quad_ctrl = None
            continue

        if not cmd:
            break

        if cmd in ("M", "m"):
            x = _next_num()
            y = _next_num()
            if cmd == "m":
                x += cur[0]
                y += cur[1]
            if current_prims:
                subpaths.append(current_prims)
                current_prims = []
            cur = (x, y)
            sub_start = cur
            last_cubic_ctrl = None
            last_quad_ctrl = None
            # Subsequent coordinate pairs after M/m are treated as L/l
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x = _next_num()
            y = _next_num()
            if cmd == "l":
                x += cur[0]
                y += cur[1]
            nxt = (x, y)
            if dist_2d(cur, nxt) > 1e-6:
                current_prims.append(VectorPathPrimitive("line", [cur, nxt], layer_hint=layer_hint))
            cur = nxt
            last_cubic_ctrl = None
            last_quad_ctrl = None
        elif cmd in ("H", "h"):
            x = _next_num()
            if cmd == "h":
                x += cur[0]
            nxt = (x, cur[1])
            if dist_2d(cur, nxt) > 1e-6:
                current_prims.append(VectorPathPrimitive("line", [cur, nxt], layer_hint=layer_hint))
            cur = nxt
            last_cubic_ctrl = None
            last_quad_ctrl = None
        elif cmd in ("V", "v"):
            y = _next_num()
            if cmd == "v":
                y += cur[1]
            nxt = (cur[0], y)
            if dist_2d(cur, nxt) > 1e-6:
                current_prims.append(VectorPathPrimitive("line", [cur, nxt], layer_hint=layer_hint))
            cur = nxt
            last_cubic_ctrl = None
            last_quad_ctrl = None
        elif cmd in ("C", "c"):
            x1, y1 = _next_num(), _next_num()
            x2, y2 = _next_num(), _next_num()
            x3, y3 = _next_num(), _next_num()
            if cmd == "c":
                x1 += cur[0]
                y1 += cur[1]
                x2 += cur[0]
                y2 += cur[1]
                x3 += cur[0]
                y3 += cur[1]
            c1, c2, end = (x1, y1), (x2, y2), (x3, y3)
            current_prims.append(
                VectorPathPrimitive("cubic_bezier", [cur, c1, c2, end], layer_hint=layer_hint)
            )
            last_cubic_ctrl = c2
            last_quad_ctrl = None
            cur = end
        elif cmd in ("S", "s"):
            c1 = (
                (2.0 * cur[0] - last_cubic_ctrl[0], 2.0 * cur[1] - last_cubic_ctrl[1])
                if last_cubic_ctrl is not None
                else cur
            )
            x2, y2 = _next_num(), _next_num()
            x3, y3 = _next_num(), _next_num()
            if cmd == "s":
                x2 += cur[0]
                y2 += cur[1]
                x3 += cur[0]
                y3 += cur[1]
            c2, end = (x2, y2), (x3, y3)
            current_prims.append(
                VectorPathPrimitive("cubic_bezier", [cur, c1, c2, end], layer_hint=layer_hint)
            )
            last_cubic_ctrl = c2
            last_quad_ctrl = None
            cur = end
        elif cmd in ("Q", "q"):
            x1, y1 = _next_num(), _next_num()
            x2, y2 = _next_num(), _next_num()
            if cmd == "q":
                x1 += cur[0]
                y1 += cur[1]
                x2 += cur[0]
                y2 += cur[1]
            c1, end = (x1, y1), (x2, y2)
            current_prims.append(
                VectorPathPrimitive("quad_bezier", [cur, c1, end], layer_hint=layer_hint)
            )
            last_quad_ctrl = c1
            last_cubic_ctrl = None
            cur = end
        elif cmd in ("T", "t"):
            c1 = (
                (2.0 * cur[0] - last_quad_ctrl[0], 2.0 * cur[1] - last_quad_ctrl[1])
                if last_quad_ctrl is not None
                else cur
            )
            x2, y2 = _next_num(), _next_num()
            if cmd == "t":
                x2 += cur[0]
                y2 += cur[1]
            end = (x2, y2)
            current_prims.append(
                VectorPathPrimitive("quad_bezier", [cur, c1, end], layer_hint=layer_hint)
            )
            last_quad_ctrl = c1
            last_cubic_ctrl = None
            cur = end
        elif cmd in ("A", "a"):
            rx = _next_num()
            ry = _next_num()
            x_rot = float(tokens[idx])
            idx += 1
            large_arc = _next_flag()
            sweep = _next_flag()
            x, y = _next_num(), _next_num()
            if cmd == "a":
                x += cur[0]
                y += cur[1]
            end = (x, y)
            arc_pts = _svg_arc_to_points(cur, rx, ry, x_rot, large_arc, sweep, end)
            current_prims.append(VectorPathPrimitive("arc", arc_pts, layer_hint=layer_hint))
            cur = end
            last_cubic_ctrl = None
            last_quad_ctrl = None
        else:
            # Unknown command, advance safely if needed
            if not _has_num():
                idx += 1
            else:
                _next_num()

    if current_prims:
        subpaths.append(current_prims)
    return subpaths


def _parse_points_attr(raw: str, scale: float = 1.0) -> List[Point2D]:
    nums = [float(m.group(0)) * scale for m in re.finditer(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", raw or "")]
    pts: List[Point2D] = []
    for i in range(0, len(nums) - 1, 2):
        pts.append((nums[i], nums[i + 1]))
    return pts


def _local_tag(elem: ET.Element) -> str:
    tag = elem.tag
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _infer_layer_hint(elem: ET.Element) -> str:
    hint_text = " ".join(
        str(elem.attrib.get(k) or "")
        for k in ("data-layer", "class", "id", "inkscape:label")
    ).lower()
    if "notch" in hint_text:
        return "notch"
    if "grain" in hint_text:
        return "grainline"
    if "drill" in hint_text or "hole" in hint_text:
        return "drill_hole"
    if "dart" in hint_text:
        return "dart"
    if "internal" in hint_text or "pocket" in hint_text or "fold" in hint_text:
        return "internal"
    return "outline"


class SvgPathBackend(VectorPatternBackend):
    """Pure-stdlib SVG vector backend supporting `<path>`, `<polygon>`, `<polyline>`, `<rect>`, `<line>`, `<circle>`."""

    def extract_shapes(self, source_path: Path) -> List[VectorShapeGroup]:
        tree = ET.parse(str(source_path))
        root = tree.getroot()
        scale = self._detect_scale(root)

        groups: List[VectorShapeGroup] = []
        top_groups = [child for child in root if _local_tag(child) == "g"]
        if top_groups:
            for idx, g in enumerate(top_groups):
                name = (
                    g.attrib.get("data-name")
                    or g.attrib.get("id")
                    or f"Panel_{idx + 1}"
                )
                grp = VectorShapeGroup(name=name)
                self._collect_elements(g, grp, scale)
                if grp.primitives or grp.notches:
                    groups.append(grp)
        else:
            # Flat SVG: partition each outline shape into its own group or attach internals
            flat_grp = VectorShapeGroup(name=root.attrib.get("id") or "Panel_1")
            self._collect_elements(root, flat_grp, scale)
            outline_subs = self._split_outline_subgroups(flat_grp)
            groups.extend(outline_subs)

        return groups

    @staticmethod
    def _detect_scale(root: ET.Element) -> float:
        width_raw = root.attrib.get("width", "")
        vb_raw = root.attrib.get("viewBox", "")
        m_w = re.match(r"^\s*([-+]?(?:\d*\.\d+|\d+))\s*(mm|cm|in)?\s*$", width_raw, re.IGNORECASE)
        if m_w and vb_raw:
            phys_val = float(m_w.group(1))
            unit = (m_w.group(2) or "").lower()
            vb_nums = [float(x) for x in re.split(r"[\s,]+", vb_raw.strip()) if x]
            if len(vb_nums) == 4 and vb_nums[2] > 0.0 and unit in ("mm", "cm", "in"):
                mult = {"mm": 1.0, "cm": 10.0, "in": 25.4}[unit]
                return (phys_val * mult) / vb_nums[2]
        return 1.0

    def _collect_elements(
        self,
        parent: ET.Element,
        grp: VectorShapeGroup,
        scale: float,
    ) -> None:
        for elem in parent:
            tag = _local_tag(elem)
            if tag == "g":
                self._collect_elements(elem, grp, scale)
                continue
            hint = _infer_layer_hint(elem)
            if tag == "text":
                txt = "".join(elem.itertext()).strip()
                if txt:
                    grp.text_labels.append(txt)
                    if grp.name.startswith("Panel_"):
                        grp.name = txt
            elif tag == "path":
                subpaths = _parse_svg_path_d(elem.attrib.get("d", ""), layer_hint=hint, scale=scale)
                for sp in subpaths:
                    if hint == "notch" and sp:
                        grp.notches.append(sp[0].points[0])
                    else:
                        grp.primitives.extend(sp)
            elif tag in ("polygon", "polyline"):
                pts = _parse_points_attr(elem.attrib.get("points", ""), scale=scale)
                is_closed = tag == "polygon" or (len(pts) >= 3 and dist_2d(pts[0], pts[-1]) <= 1e-4)
                if hint == "notch" and pts:
                    grp.notches.append(pts[0])
                elif len(pts) >= 2:
                    n = len(pts) if is_closed else len(pts) - 1
                    for i in range(n):
                        p0 = pts[i]
                        p1 = pts[(i + 1) % len(pts)]
                        if dist_2d(p0, p1) > 1e-6:
                            grp.primitives.append(
                                VectorPathPrimitive("line", [p0, p1], layer_hint=hint, closed=is_closed)
                            )
            elif tag == "line":
                x1 = float(elem.attrib.get("x1", 0.0)) * scale
                y1 = float(elem.attrib.get("y1", 0.0)) * scale
                x2 = float(elem.attrib.get("x2", 0.0)) * scale
                y2 = float(elem.attrib.get("y2", 0.0)) * scale
                if hint == "notch":
                    grp.notches.append((x1, y1))
                elif dist_2d((x1, y1), (x2, y2)) > 1e-6:
                    grp.primitives.append(
                        VectorPathPrimitive("line", [(x1, y1), (x2, y2)], layer_hint=hint, closed=False)
                    )
            elif tag == "rect":
                x = float(elem.attrib.get("x", 0.0)) * scale
                y = float(elem.attrib.get("y", 0.0)) * scale
                w = float(elem.attrib.get("width", 0.0)) * scale
                h = float(elem.attrib.get("height", 0.0)) * scale
                if w > 0.0 and h > 0.0:
                    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                    for i in range(4):
                        grp.primitives.append(
                            VectorPathPrimitive(
                                "line", [corners[i], corners[(i + 1) % 4]], layer_hint=hint, closed=True
                            )
                        )
            elif tag == "circle":
                cx = float(elem.attrib.get("cx", 0.0)) * scale
                cy = float(elem.attrib.get("cy", 0.0)) * scale
                if hint == "notch":
                    grp.notches.append((cx, cy))
                else:
                    r = float(elem.attrib.get("r", 0.0)) * scale
                    if r > 0.0:
                        k = 0.5522847498 * r
                        p0 = (cx + r, cy)
                        p1 = (cx, cy + r)
                        p2 = (cx - r, cy)
                        p3 = (cx, cy - r)
                        grp.primitives.extend(
                            [
                                VectorPathPrimitive("cubic_bezier", [p0, (cx + r, cy + k), (cx + k, cy + r), p1], layer_hint="drill_hole" if hint == "outline" else hint, closed=True),
                                VectorPathPrimitive("cubic_bezier", [p1, (cx - k, cy + r), (cx - r, cy + k), p2], layer_hint="drill_hole" if hint == "outline" else hint, closed=True),
                                VectorPathPrimitive("cubic_bezier", [p2, (cx - r, cy - k), (cx - k, cy - r), p3], layer_hint="drill_hole" if hint == "outline" else hint, closed=True),
                                VectorPathPrimitive("cubic_bezier", [p3, (cx + k, cy - r), (cx + r, cy - k), p0], layer_hint="drill_hole" if hint == "outline" else hint, closed=True),
                            ]
                        )

    @staticmethod
    def _split_outline_subgroups(flat: VectorShapeGroup) -> List[VectorShapeGroup]:
        # Split into separate panels whenever a new closed outline loop finishes
        outlines: List[List[VectorPathPrimitive]] = []
        extras: List[VectorPathPrimitive] = []
        cur_loop: List[VectorPathPrimitive] = []
        loop_start: Optional[Point2D] = None

        for prim in flat.primitives:
            if prim.layer_hint != "outline":
                extras.append(prim)
                continue
            if not cur_loop:
                loop_start = prim.points[0]
            cur_loop.append(prim)
            if prim.closed and loop_start is not None and dist_2d(prim.points[-1], loop_start) <= 1e-3:
                outlines.append(cur_loop)
                cur_loop = []
                loop_start = None
        if cur_loop:
            outlines.append(cur_loop)

        if len(outlines) <= 1:
            return [flat] if (flat.primitives or flat.notches) else []

        groups: List[VectorShapeGroup] = []
        for idx, loop in enumerate(outlines):
            groups.append(VectorShapeGroup(name=f"Panel_{idx + 1}", primitives=loop))
        # Assign extras and notches to nearest outline centroid
        centroids = []
        for loop in outlines:
            xs = [p[0] for pr in loop for p in pr.points]
            ys = [p[1] for pr in loop for p in pr.points]
            centroids.append((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))))
        for ex in extras:
            pt = ex.points[0]
            best_i = min(range(len(centroids)), key=lambda i: dist_2d(pt, centroids[i]))
            groups[best_i].primitives.append(ex)
        for n_pt in flat.notches:
            best_i = min(range(len(centroids)), key=lambda i: dist_2d(n_pt, centroids[i]))
            groups[best_i].notches.append(n_pt)
        return groups


class VectorPatternIngestor(PatternIngestor):
    """Ingestor for vector pattern files (SVG built-in; PDF/AI via pluggable VectorPatternBackend)."""

    format_name = "ai_pdf"

    def __init__(self, backend: Optional[VectorPatternBackend] = None) -> None:
        self._custom_backend = backend
        self.backend: VectorPatternBackend = backend or SvgPathBackend()

    def can_handle(self, source: Union[str, Path, Mapping[str, Any]]) -> bool:
        if isinstance(source, Mapping):
            return False
        suffix = Path(source).suffix.lower()
        if self._custom_backend is not None:
            return suffix in (".svg", ".pdf", ".ai")
        return suffix == ".svg"

    def ingest(
        self,
        source: Union[str, Path, Mapping[str, Any]],
        *,
        garment_category: str = "other",
    ) -> IngestResult:
        if isinstance(source, Mapping):
            raise ValueError("VectorPatternIngestor requires a file path, not a dict")
        path = Path(source)
        if path.suffix.lower() in (".pdf", ".ai") and self._custom_backend is None:
            raise ValueError(
                f"Reading {path.suffix} requires supplying a PDF/AI VectorPatternBackend"
            )

        groups = self.backend.extract_shapes(path)
        warnings: List[str] = []
        panels: List[PanelIR] = []
        context = AssemblyContext(source_metadata={"warnings": warnings})
        used_ids = set()

        for idx, grp in enumerate(groups):
            panel_ir, spans, internal_shapes = self._build_panel(
                idx=idx,
                grp=grp,
                used_ids=used_ids,
                warnings=warnings,
            )
            if panel_ir is None:
                continue
            panels.append(panel_ir)
            context.panel_curves[panel_ir.panel_id] = spans
            if internal_shapes:
                context.panel_internal_shapes[panel_ir.panel_id] = internal_shapes

        assembly = GarmentAssembly(
            metadata=AssemblyMetadata(
                source_format="ai_pdf",
                source_path=str(path),
                garment_category=garment_category,
                units="mm",
                notes=f"Ingested {len(panels)} panels from vector source",
            ),
            panels=panels,
            seams=[],
        )
        assembly.validate()
        context.validate()
        return IngestResult(assembly=assembly, context=context)

    def _build_panel(
        self,
        *,
        idx: int,
        grp: VectorShapeGroup,
        used_ids: set,
        warnings: List[str],
    ) -> Tuple[Optional[PanelIR], List[CurveSpan], List[InternalShape2D]]:
        outline_prims = [p for p in grp.primitives if p.layer_hint == "outline"]
        internal_prims = [
            p for p in grp.primitives if p.layer_hint in ("internal", "dart", "drill_hole", "pocket_placement")
        ]
        grain_prims = [p for p in grp.primitives if p.layer_hint == "grainline"]

        if not outline_prims:
            warnings.append(f"Vector group {grp.name!r} has no outline primitives; skipped")
            return None, [], []

        is_closed = any(p.closed for p in outline_prims) or (
            len(outline_prims) >= 2 and dist_2d(outline_prims[0].points[0], outline_prims[-1].points[-1]) <= 0.5
        )
        # Normalize outer contour winding to CCW
        poly_pts = [pt for p in outline_prims for pt in (p.points[:-1] if len(p.points) > 1 else p.points)]
        if is_closed and len(poly_pts) >= 3 and signed_polygon_area(poly_pts) < 0.0:
            outline_prims = [
                VectorPathPrimitive(
                    kind=p.kind,
                    points=list(reversed(p.points)),
                    layer_hint=p.layer_hint,
                    closed=p.closed,
                )
                for p in reversed(outline_prims)
            ]

        vertices: List[Vertex2D] = []
        segments: List[EdgeSegment] = []
        spans: List[CurveSpan] = []

        for p_i, prim in enumerate(outline_prims):
            if len(prim.points) < 2:
                continue
            vtype = 0 if prim.kind == "line" else 3
            span_kind = "straight" if prim.kind == "line" else "bezier"

            if not vertices or dist_2d((vertices[-1].x, vertices[-1].y), prim.points[0]) > 1e-4:
                start_v_idx = len(vertices)
                vertices.append(Vertex2D(x=prim.points[0][0], y=prim.points[0][1], vertex_type=vtype))
            else:
                start_v_idx = len(vertices) - 1
                if vtype > vertices[start_v_idx].vertex_type:
                    vertices[start_v_idx].vertex_type = vtype

            is_last = p_i == len(outline_prims) - 1
            if is_closed and is_last and dist_2d(
                (vertices[0].x, vertices[0].y), prim.points[-1]
            ) <= 1e-4:
                end_v_idx = 0
                if vtype > vertices[0].vertex_type:
                    vertices[0].vertex_type = vtype
            else:
                end_v_idx = len(vertices)
                vertices.append(Vertex2D(x=prim.points[-1][0], y=prim.points[-1][1], vertex_type=vtype))

            seg_idx = len(segments)
            arc_len = span_arc_length(span_kind, prim.points)
            segments.append(
                EdgeSegment(
                    segment_index=seg_idx,
                    start_vertex=start_v_idx,
                    end_vertex=end_v_idx,
                    arc_length_mm=arc_len,
                    is_internal=False,
                    inner_shape_index=None,
                )
            )
            spans.append(
                CurveSpan(
                    segment_index=seg_idx,
                    kind=span_kind,
                    points=list(prim.points),
                )
            )

        base_id = sanitize_panel_id(grp.name, f"panel_{idx}")
        panel_id = base_id
        suffix = 1
        while panel_id in used_ids:
            panel_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(panel_id)

        # Group connected internal primitives into InternalShape2D + internal EdgeSegments
        internal_shapes: List[InternalShape2D] = []
        grouped_internal = self._group_internal_primitives(internal_prims)
        for s_idx, sub in enumerate(grouped_internal):
            shape_id = f"{panel_id}_int_{s_idx}"
            base_v_idx = len(vertices)
            shape_pts: List[Point2D] = []
            shape_vtypes: List[int] = []
            total_len = 0.0
            sub_closed = any(p.closed for p in sub) or (
                len(sub) >= 2 and dist_2d(sub[0].points[0], sub[-1].points[-1]) <= 1e-4
            )
            for p_i, prim in enumerate(sub):
                if len(prim.points) < 2:
                    continue
                vtype = 0 if prim.kind == "line" else 3
                span_kind = "straight" if prim.kind == "line" else "bezier"
                if p_i == 0 or dist_2d((vertices[-1].x, vertices[-1].y), prim.points[0]) > 1e-4:
                    start_v_idx = len(vertices)
                    vertices.append(Vertex2D(x=prim.points[0][0], y=prim.points[0][1], vertex_type=vtype))
                    shape_pts.append(prim.points[0])
                    shape_vtypes.append(vtype)
                else:
                    start_v_idx = len(vertices) - 1

                if sub_closed and p_i == len(sub) - 1 and dist_2d(
                    (vertices[base_v_idx].x, vertices[base_v_idx].y), prim.points[-1]
                ) <= 1e-4:
                    end_v_idx = base_v_idx
                else:
                    end_v_idx = len(vertices)
                    vertices.append(Vertex2D(x=prim.points[-1][0], y=prim.points[-1][1], vertex_type=vtype))
                    shape_pts.append(prim.points[-1])
                    shape_vtypes.append(vtype)

                seg_len = span_arc_length(span_kind, prim.points)
                total_len += seg_len
                seg_idx = len(segments)
                segments.append(
                    EdgeSegment(
                        segment_index=seg_idx,
                        start_vertex=start_v_idx,
                        end_vertex=end_v_idx,
                        arc_length_mm=seg_len,
                        is_internal=True,
                        inner_shape_index=s_idx,
                    )
                )
                spans.append(CurveSpan(segment_index=seg_idx, kind=span_kind, points=list(prim.points)))

            hint = sub[0].layer_hint
            shape_kind = classify_internal_shape_kind(shape_pts, is_closed=sub_closed, hint=hint)
            internal_shapes.append(
                InternalShape2D(
                    shape_index=s_idx,
                    shape_id=shape_id,
                    kind=shape_kind,
                    points=shape_pts,
                    is_closed=sub_closed,
                    vertex_types=shape_vtypes,
                    arc_length_mm=total_len,
                )
            )

        # Notches
        outer_segments = [s for s in segments if not s.is_internal]
        spans_by_seg = {sp.segment_index: sp for sp in spans}
        vertices_xy = [(v.x, v.y) for v in vertices]
        notches: List[Notch2D] = []
        for nx, ny in grp.notches:
            seg_i, ratio, _ = project_point_to_outer_segments(
                nx, ny, outer_segments, spans_by_seg, vertices_xy
            )
            notches.append(
                Notch2D(x=nx, y=ny, segment_index=seg_i, arc_ratio=ratio, notch_type="slit")
            )

        # Grainline
        grainline: Optional[Grainline2D] = None
        if grain_prims and len(grain_prims[0].points) >= 2:
            p0 = grain_prims[0].points[0]
            p1 = grain_prims[0].points[-1]
            grainline = Grainline2D(start_x=p0[0], start_y=p0[1], end_x=p1[0], end_y=p1[1])

        panel_ir = PanelIR(
            panel_id=panel_id,
            name=grp.name,
            semantic_role="unknown",
            side="unknown",
            vertices=vertices,
            segments=segments,
            notches=notches,
            grainline=grainline,
            arrangement=None,
        )
        return panel_ir, spans, internal_shapes

    @staticmethod
    def _group_internal_primitives(
        prims: Sequence[VectorPathPrimitive],
    ) -> List[List[VectorPathPrimitive]]:
        if not prims:
            return []
        groups: List[List[VectorPathPrimitive]] = []
        current: List[VectorPathPrimitive] = []
        for prim in prims:
            if not current:
                current.append(prim)
            elif dist_2d(current[-1].points[-1], prim.points[0]) <= 0.5 and prim.layer_hint == current[-1].layer_hint:
                current.append(prim)
            else:
                groups.append(current)
                current = [prim]
        if current:
            groups.append(current)
        return groups
