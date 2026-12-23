"""
VLM interface, 2D pattern sheet renderer, and deterministic offline mock backend
for panel semantic classification (Milestone 3).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

from core_engine.geometry.curves import sample_curve_span
from core_engine.ir import (
    VALID_GARMENT_CATEGORIES,
    VALID_SIDES,
    AssemblyContext,
    CurveSpan,
    GarmentAssembly,
    PanelIR,
)


@dataclass
class PanelClassification:
    """Semantic classification result for a single 2D pattern panel."""

    panel_id: str
    semantic_role: str
    side: str = "unknown"
    confidence: float = 1.0
    garment_category_hint: Optional[str] = None
    rationale: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.panel_id:
            raise ValueError("PanelClassification.panel_id must be non-empty")
        if not self.semantic_role:
            raise ValueError("PanelClassification.semantic_role must be non-empty")
        if self.side not in VALID_SIDES:
            raise ValueError(
                f"PanelClassification.side must be one of {VALID_SIDES}, got {self.side!r}"
            )
        self.confidence = float(self.confidence)
        if not (math.isfinite(self.confidence) and 0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"PanelClassification.confidence must be in [0.0, 1.0], got {self.confidence}"
            )
        if (
            self.garment_category_hint is not None
            and self.garment_category_hint not in VALID_GARMENT_CATEGORIES
        ):
            raise ValueError(
                f"PanelClassification.garment_category_hint must be in "
                f"{VALID_GARMENT_CATEGORIES}, got {self.garment_category_hint!r}"
            )


def _panel_outline_points(
    panel: PanelIR, context: Optional[AssemblyContext]
) -> List[Tuple[float, float]]:
    """Collect dense 2D outer contour points in mm for rendering."""
    outer_segs = [s for s in panel.segments if not s.is_internal]
    spans_by_seg: Dict[int, CurveSpan] = {}
    if context is not None and panel.panel_id in context.panel_curves:
        for sp in context.panel_curves[panel.panel_id]:
            spans_by_seg[sp.segment_index] = sp

    pts: List[Tuple[float, float]] = []
    if outer_segs:
        for seg in outer_segs:
            sp = spans_by_seg.get(seg.segment_index)
            if sp is not None:
                sampled = sample_curve_span(sp, samples_per_span=16)
                for p in sampled:
                    pts.append((float(p[0]), float(p[1])))
            elif 0 <= seg.start_vertex < len(panel.vertices) and 0 <= seg.end_vertex < len(panel.vertices):
                v0 = panel.vertices[seg.start_vertex]
                v1 = panel.vertices[seg.end_vertex]
                pts.append((float(v0.x), float(v0.y)))
                pts.append((float(v1.x), float(v1.y)))
    elif panel.vertices:
        pts = [(float(v.x), float(v.y)) for v in panel.vertices]
    return pts


def _panel_internal_polylines(
    panel: PanelIR, context: Optional[AssemblyContext]
) -> List[Tuple[str, List[Tuple[float, float]], bool]]:
    """Collect internal shapes/lines `(kind, points, is_closed)` for rendering."""
    out: List[Tuple[str, List[Tuple[float, float]], bool]] = []
    if context is not None and panel.panel_id in context.panel_internal_shapes:
        for shape in context.panel_internal_shapes[panel.panel_id]:
            if len(shape.points) >= 1:
                out.append((shape.kind, list(shape.points), shape.is_closed))
        return out

    internal_segs = [s for s in panel.segments if s.is_internal]
    grouped: Dict[int, List[Tuple[float, float]]] = {}
    for seg in internal_segs:
        key = seg.inner_shape_index if seg.inner_shape_index is not None else -1
        if 0 <= seg.start_vertex < len(panel.vertices) and 0 <= seg.end_vertex < len(panel.vertices):
            v0 = panel.vertices[seg.start_vertex]
            v1 = panel.vertices[seg.end_vertex]
            bucket = grouped.setdefault(key, [])
            if not bucket:
                bucket.append((float(v0.x), float(v0.y)))
            bucket.append((float(v1.x), float(v1.y)))
    for pts in grouped.values():
        out.append(("internal_line", pts, False))
    return out


def render_pattern_sheet(
    assembly: GarmentAssembly,
    context: Optional[AssemblyContext] = None,
    width: int = 1024,
    height: int = 1024,
) -> Image.Image:
    """
    Render a numbered 2D pattern sheet showing outer outlines (honoring curves),
    internal lines/darts, grainlines, notches, and panel IDs/names using Pillow.
    """
    w = max(128, int(width))
    h = max(128, int(height))
    img = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    panels = assembly.panels
    if not panels:
        draw.text((20, 20), "Empty GarmentAssembly (0 panels)", fill=(60, 60, 70), font=font)
        return img

    n = len(panels)
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))

    header_h = 36
    margin = 12
    cell_w = (w - margin * (cols + 1)) / float(cols)
    cell_h = (h - header_h - margin * (rows + 1)) / float(rows)

    header_text = (
        f"Pattern Sheet | panels={n} | category={assembly.metadata.garment_category} "
        f"| source={assembly.metadata.source_format}"
    )
    draw.rectangle([(0, 0), (w, header_h - 4)], fill=(235, 240, 248))
    draw.text((12, 10), header_text, fill=(25, 35, 55), font=font)

    for idx, panel in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = margin + c * (cell_w + margin)
        y0 = header_h + margin + r * (cell_h + margin)
        x1 = x0 + cell_w
        y1 = y0 + cell_h

        # Cell border and label banner
        draw.rectangle([(x0, y0), (x1, y1)], fill=(255, 255, 255), outline=(205, 212, 224), width=1)
        role_tag = f" ({panel.semantic_role})" if panel.semantic_role != "unknown" else ""
        label = f"[{idx}] {panel.panel_id}: {panel.name}{role_tag}"
        draw.text((x0 + 6, y0 + 5), label[:48], fill=(20, 30, 50), font=font)

        outline_pts = _panel_outline_points(panel, context)
        if len(outline_pts) < 2:
            draw.text((x0 + 10, y0 + 26), "(no outline geometry)", fill=(160, 80, 80), font=font)
            continue

        internal_items = _panel_internal_polylines(panel, context)
        all_x = [p[0] for p in outline_pts]
        all_y = [p[1] for p in outline_pts]
        for _, ipts, _ in internal_items:
            all_x.extend(p[0] for p in ipts)
            all_y.extend(p[1] for p in ipts)
        if panel.grainline is not None:
            all_x.extend([panel.grainline.start_x, panel.grainline.end_x])
            all_y.extend([panel.grainline.start_y, panel.grainline.end_y])
        for notch in panel.notches:
            all_x.append(notch.x)
            all_y.append(notch.y)

        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        span_x = max(1e-3, max_x - min_x)
        span_y = max(1e-3, max_y - min_y)

        pad_x = 14.0
        pad_top = 24.0
        pad_bot = 12.0
        avail_w = max(10.0, cell_w - 2.0 * pad_x)
        avail_h = max(10.0, cell_h - pad_top - pad_bot)
        scale = min(avail_w / span_x, avail_h / span_y)

        draw_w = span_x * scale
        draw_h = span_y * scale
        off_x = x0 + pad_x + 0.5 * (avail_w - draw_w)
        off_y = y0 + pad_top + 0.5 * (avail_h - draw_h)

        def _to_px(px_mm: float, py_mm: float) -> Tuple[float, float]:
            # Flip Y so +Y in CAD coordinates points upward on sheet
            sx = off_x + (px_mm - min_x) * scale
            sy = off_y + (max_y - py_mm) * scale
            return (sx, sy)

        poly_px = [_to_px(px, py) for px, py in outline_pts]
        if len(poly_px) >= 3:
            draw.polygon(poly_px, fill=(238, 245, 255), outline=(30, 64, 145))
            draw.line(poly_px + [poly_px[0]], fill=(30, 64, 145), width=2)
        else:
            draw.line(poly_px, fill=(30, 64, 145), width=2)

        # Internal lines / darts / drill holes
        for kind, ipts, is_closed in internal_items:
            if len(ipts) == 1:
                cx, cy = _to_px(ipts[0][0], ipts[0][1])
                draw.ellipse([(cx - 3, cy - 3), (cx + 3, cy + 3)], outline=(190, 60, 60), width=1)
            else:
                ipx = [_to_px(px, py) for px, py in ipts]
                if is_closed:
                    ipx = ipx + [ipx[0]]
                color = (200, 65, 50) if kind == "dart" else (110, 120, 140)
                draw.line(ipx, fill=color, width=1)

        # Grainline
        if panel.grainline is not None:
            g0 = _to_px(panel.grainline.start_x, panel.grainline.start_y)
            g1 = _to_px(panel.grainline.end_x, panel.grainline.end_y)
            draw.line([g0, g1], fill=(35, 130, 75), width=1)
            # Arrowhead at g1
            dx = g1[0] - g0[0]
            dy = g1[1] - g0[1]
            glen = math.hypot(dx, dy)
            if glen > 4.0:
                ux, uy = dx / glen, dy / glen
                ah = 5.0
                left_pt = (g1[0] - ah * ux + 0.5 * ah * uy, g1[1] - ah * uy - 0.5 * ah * ux)
                right_pt = (g1[0] - ah * ux - 0.5 * ah * uy, g1[1] - ah * uy + 0.5 * ah * ux)
                draw.line([g1, left_pt], fill=(35, 130, 75), width=1)
                draw.line([g1, right_pt], fill=(35, 130, 75), width=1)

        # Notches
        for notch in panel.notches:
            nx, ny = _to_px(notch.x, notch.y)
            draw.ellipse([(nx - 3, ny - 3), (nx + 3, ny + 3)], fill=(225, 120, 20), outline=(140, 60, 0))

    return img


class PanelClassifierBackend(ABC):
    """Abstract interface for geometry-rule, mock-VLM, or live VLM panel classifiers."""

    @abstractmethod
    def classify_panels(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        sheet_image: Optional[Any] = None,
    ) -> Dict[str, PanelClassification]:
        """Return `{panel_id: PanelClassification}` for all panels in `assembly`."""


def _coerce_classification(
    panel_id: str,
    spec: Union[PanelClassification, Tuple[Any, ...], Mapping[str, Any], str],
) -> PanelClassification:
    if isinstance(spec, PanelClassification):
        return spec
    if isinstance(spec, str):
        return PanelClassification(
            panel_id=panel_id,
            semantic_role=spec,
            side="unknown",
            confidence=0.95,
            rationale=["mock_vlm_string_override"],
        )
    if isinstance(spec, tuple):
        role = str(spec[0])
        side = str(spec[1]) if len(spec) > 1 else "unknown"
        conf = float(spec[2]) if len(spec) > 2 else 0.95
        hint = str(spec[3]) if len(spec) > 3 and spec[3] is not None else None
        return PanelClassification(
            panel_id=panel_id,
            semantic_role=role,
            side=side,
            confidence=conf,
            garment_category_hint=hint,
            rationale=["mock_vlm_tuple_override"],
        )
    if isinstance(spec, Mapping):
        return PanelClassification(
            panel_id=panel_id,
            semantic_role=str(spec.get("semantic_role", "unknown")),
            side=str(spec.get("side", "unknown")),
            confidence=float(spec.get("confidence", 0.95)),
            garment_category_hint=spec.get("garment_category_hint"),
            rationale=list(spec.get("rationale", ["mock_vlm_dict_override"])),
        )
    raise TypeError(f"Unsupported MockVLMClassifier override value: {type(spec).__name__}")


class MockVLMClassifier(PanelClassifierBackend):
    """
    Deterministic offline VLM mock backend (zero API keys, zero network calls).

    Supports:
    - `overrides`: dict keyed by `panel_id` or `panel.name` mapping to
      `PanelClassification`, `(role, side[, conf[, category_hint]])`, dict, or role str.
    - `response_fn`: callable `(sheet_image, assembly) -> Dict[str, PanelClassification]`.
    - `fallback_backend`: optional `PanelClassifierBackend` for panels not covered by
      `overrides` / `response_fn`.
    """

    def __init__(
        self,
        overrides: Optional[
            Mapping[str, Union[PanelClassification, Tuple[Any, ...], Mapping[str, Any], str]]
        ] = None,
        response_fn: Optional[
            Callable[[Optional[Any], GarmentAssembly], Mapping[str, Any]]
        ] = None,
        fallback_backend: Optional[PanelClassifierBackend] = None,
        auto_render_sheet: bool = True,
    ) -> None:
        self.overrides = dict(overrides) if overrides is not None else {}
        self.response_fn = response_fn
        self.fallback_backend = fallback_backend
        self.auto_render_sheet = auto_render_sheet
        self.last_sheet_image: Optional[Image.Image] = None

    def classify_panels(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        sheet_image: Optional[Any] = None,
    ) -> Dict[str, PanelClassification]:
        sheet = sheet_image
        if sheet is None and self.auto_render_sheet:
            sheet = render_pattern_sheet(assembly, context)
        self.last_sheet_image = sheet

        results: Dict[str, PanelClassification] = {}
        if self.response_fn is not None:
            raw_map = self.response_fn(sheet, assembly)
            for pid, spec in raw_map.items():
                results[pid] = _coerce_classification(pid, spec)

        fallback_results: Optional[Dict[str, PanelClassification]] = None

        for panel in assembly.panels:
            if panel.panel_id in results:
                continue
            if panel.panel_id in self.overrides:
                results[panel.panel_id] = _coerce_classification(
                    panel.panel_id, self.overrides[panel.panel_id]
                )
            elif panel.name in self.overrides:
                results[panel.panel_id] = _coerce_classification(
                    panel.panel_id, self.overrides[panel.name]
                )
            else:
                if self.fallback_backend is not None:
                    if fallback_results is None:
                        fallback_results = self.fallback_backend.classify_panels(
                            assembly, context, sheet_image=sheet
                        )
                    if panel.panel_id in fallback_results:
                        results[panel.panel_id] = fallback_results[panel.panel_id]
                        continue
                results[panel.panel_id] = PanelClassification(
                    panel_id=panel.panel_id,
                    semantic_role=panel.semantic_role if panel.semantic_role != "unknown" else "unknown",
                    side=panel.side,
                    confidence=0.5,
                    rationale=["mock_vlm_default"],
                )

        return results
