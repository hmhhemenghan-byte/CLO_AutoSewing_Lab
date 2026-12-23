"""
Confidence triage and 2D diagnostic overlay PNG renderer for auto-sewing outputs.

Renders a human-inspectable sheet showing:
  - Top summary bar (panels, seams, garment category, HIGH / MED / LOW triage counts)
  - Panel outlines (curves honored), internal lines/darts, grainlines, notches
  - Color-coded seam intervals (`[fStart, fEnd]`) tagged `S1`, `S2`, ...
  - Predicted role, side, arrangement point, and confidence badge per panel
  - Seam legend table on the right listing pair endpoints, fold angle, tier, and evidence
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

from core_engine.geometry.curves import build_panel_contour, sample_curve_span
from core_engine.ir import (
    AssemblyContext,
    CurveSpan,
    GarmentAssembly,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
)

# High-contrast, distinct palette for seam pairs
_SEAM_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (220, 53, 69),
    (13, 110, 253),
    (25, 135, 84),
    (253, 126, 20),
    (111, 66, 193),
    (214, 51, 132),
    (32, 201, 151),
    (102, 16, 242),
    (13, 202, 240),
    (176, 122, 20),
)

_TIER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "high": (25, 135, 84),
    "medium": (217, 130, 15),
    "low": (210, 45, 55),
}


def _confidence_tier(conf: float, high_threshold: float, medium_threshold: float) -> str:
    if conf >= high_threshold:
        return "high"
    if conf >= medium_threshold:
        return "medium"
    return "low"


def compute_confidence_triage(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    *,
    high_threshold: float = 0.8,
    medium_threshold: float = 0.6,
) -> Dict[str, Any]:
    """
    Classify panels and seams into HIGH / MEDIUM / LOW confidence triage buckets.
    """
    panel_buckets: Dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    low_panel_ids: List[str] = []
    medium_panel_ids: List[str] = []

    for panel in assembly.panels:
        conf = float(panel.arrangement.confidence) if panel.arrangement is not None else 0.0
        tier = _confidence_tier(conf, high_threshold, medium_threshold)
        panel_buckets[tier] += 1
        if tier == "low":
            low_panel_ids.append(panel.panel_id)
        elif tier == "medium":
            medium_panel_ids.append(panel.panel_id)

    seam_buckets: Dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    low_seam_ids: List[str] = []
    medium_seam_ids: List[str] = []

    if context.seam_intervals:
        seam_items = [(sp.seam_id, float(sp.confidence)) for sp in context.seam_intervals]
    else:
        seam_items = [(s.seam_id, float(s.confidence)) for s in assembly.seams]

    for sid, conf in seam_items:
        tier = _confidence_tier(conf, high_threshold, medium_threshold)
        seam_buckets[tier] += 1
        if tier == "low":
            low_seam_ids.append(sid)
        elif tier == "medium":
            medium_seam_ids.append(sid)

    needs_review = bool(
        low_panel_ids
        or low_seam_ids
        or panel_buckets["medium"] > 0
        or seam_buckets["medium"] > 0
    )
    return {
        "thresholds": {
            "high": float(high_threshold),
            "medium": float(medium_threshold),
        },
        "panels": panel_buckets,
        "seams": seam_buckets,
        "low_confidence_panel_ids": low_panel_ids,
        "medium_confidence_panel_ids": medium_panel_ids,
        "low_confidence_seam_ids": low_seam_ids,
        "medium_confidence_seam_ids": medium_seam_ids,
        "needs_manual_review": needs_review,
    }


def _panel_outline_points(
    panel: PanelIR, context: AssemblyContext
) -> List[Tuple[float, float]]:
    outer_segs = [s for s in panel.segments if not s.is_internal]
    spans_by_seg: Dict[int, CurveSpan] = {
        sp.segment_index: sp for sp in context.panel_curves.get(panel.panel_id, [])
    }
    pts: List[Tuple[float, float]] = []
    if outer_segs:
        for seg in outer_segs:
            sp = spans_by_seg.get(seg.segment_index)
            if sp is not None:
                sampled = sample_curve_span(sp, samples_per_span=20)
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


def _interval_points_mm(
    interval: NormalizedInterval,
    contour: Any,
    num_samples: int = 24,
) -> List[Tuple[float, float]]:
    if contour is None or getattr(contour, "total_length_mm", 0.0) <= 1e-6:
        return []
    lo = min(interval.start_param, interval.end_param)
    hi = max(interval.start_param, interval.end_param)
    if hi - lo <= 1e-6:
        pt = contour.param_to_point(lo)
        return [(float(pt[0]), float(pt[1]))]
    arr = contour.sample_interval(lo, hi, num_samples=num_samples, wrap=False)
    return [(float(p[0]), float(p[1])) for p in arr]


def _interval_label(interval: NormalizedInterval) -> str:
    tag = "int" if interval.is_internal else "out"
    lo = min(interval.start_param, interval.end_param)
    hi = max(interval.start_param, interval.end_param)
    d = "+" if interval.direction else "-"
    return f"{interval.panel_id}[{tag}:{lo:.2f}-{hi:.2f}{d}]"


def render_assembly_diagnostic(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    output_path: Optional[Union[str, Path]] = None,
    *,
    width: int = 1600,
    height: int = 1200,
    high_threshold: float = 0.8,
    medium_threshold: float = 0.6,
) -> Image.Image:
    """
    Render a diagnostic overlay PNG of predicted panel roles, arrangement points,
    confidence triage badges, and color-coded seam intervals (`[fStart, fEnd]`).
    """
    w = max(640, int(width))
    h = max(480, int(height))
    img = Image.new("RGB", (w, h), (247, 249, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    triage = compute_confidence_triage(
        assembly,
        context,
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
    )

    # Top header banner
    header_h = 46
    draw.rectangle([(0, 0), (w, header_h)], fill=(24, 34, 52))
    review_text = "REVIEW NEEDED" if triage["needs_manual_review"] else "ALL HIGH"
    p_t = triage["panels"]
    s_t = triage["seams"]
    header_line = (
        f"CLO Auto-Sewing Diagnostic  |  cat={assembly.metadata.garment_category}  "
        f"|  panels={len(assembly.panels)} (H:{p_t['high']} M:{p_t['medium']} L:{p_t['low']})  "
        f"|  seams={len(context.seam_intervals) or len(assembly.seams)} "
        f"(H:{s_t['high']} M:{s_t['medium']} L:{s_t['low']})  |  {review_text}"
    )
    draw.text((16, 16), header_line, fill=(242, 246, 252), font=font)

    # Layout: left grid for panels, right column for seam legend
    legend_w = min(460, max(300, int(w * 0.30)))
    grid_x0 = 12
    grid_y0 = header_h + 12
    grid_w = w - legend_w - 24
    grid_h = h - header_h - 24

    leg_x0 = grid_x0 + grid_w + 12
    leg_y0 = grid_y0
    leg_x1 = w - 12
    leg_y1 = h - 12

    # Build contours & seam interval lookup per panel
    contours: Dict[str, Any] = {}
    seams_by_panel: Dict[str, List[Tuple[int, SeamIntervalPair, NormalizedInterval, Tuple[int, int, int]]]] = {}
    for p in assembly.panels:
        seams_by_panel[p.panel_id] = []
        outer_segs = [s for s in p.segments if not s.is_internal]
        if outer_segs:
            try:
                contours[p.panel_id] = build_panel_contour(
                    p, context.panel_curves.get(p.panel_id)
                )
            except Exception:
                contours[p.panel_id] = None
        else:
            contours[p.panel_id] = None

    for s_idx, sp in enumerate(context.seam_intervals):
        color = _SEAM_PALETTE[s_idx % len(_SEAM_PALETTE)]
        if sp.first.panel_id in seams_by_panel and not sp.first.is_internal:
            seams_by_panel[sp.first.panel_id].append((s_idx, sp, sp.first, color))
        if sp.second.panel_id in seams_by_panel and not sp.second.is_internal:
            seams_by_panel[sp.second.panel_id].append((s_idx, sp, sp.second, color))

    # Draw panel grid
    panels = assembly.panels
    if not panels:
        draw.text((grid_x0 + 20, grid_y0 + 20), "No panels in assembly", fill=(80, 90, 105), font=font)
    else:
        n = len(panels)
        cols = max(1, math.ceil(math.sqrt(n)))
        rows = max(1, math.ceil(n / cols))
        gap = 10
        cell_w = (grid_w - gap * (cols - 1)) / float(cols)
        cell_h = (grid_h - gap * (rows - 1)) / float(rows)

        for idx, panel in enumerate(panels):
            r = idx // cols
            c = idx % cols
            cx0 = grid_x0 + c * (cell_w + gap)
            cy0 = grid_y0 + r * (cell_h + gap)
            cx1 = cx0 + cell_w
            cy1 = cy0 + cell_h

            conf = float(panel.arrangement.confidence) if panel.arrangement is not None else 0.0
            tier = _confidence_tier(conf, high_threshold, medium_threshold)
            tier_rgb = _TIER_COLORS[tier]

            draw.rectangle([(cx0, cy0), (cx1, cy1)], fill=(255, 255, 255), outline=(200, 208, 222), width=1)
            # Top banner per cell with confidence badge
            draw.rectangle([(cx0, cy0), (cx1, cy0 + 36)], fill=(241, 245, 250))
            badge_x0 = cx1 - 68
            draw.rectangle([(badge_x0, cy0 + 5), (cx1 - 6, cy0 + 21)], fill=tier_rgb)
            draw.text((badge_x0 + 5, cy0 + 7), f"{tier.upper()} {conf:.2f}"[:10], fill=(255, 255, 255), font=font)

            line1 = f"[{idx}] {panel.name} ({panel.semantic_role}/{panel.side})"
            arr_name = panel.arrangement.target_point_name if panel.arrangement is not None else "UNASSIGNED"
            sup_side = context.panel_superimpose.get(panel.panel_id, "None")
            sup_tag = f" [{sup_side}]" if sup_side != "None" else ""
            line2 = f"arr: {arr_name}{sup_tag}"
            draw.text((cx0 + 6, cy0 + 4), line1[:42], fill=(20, 30, 48), font=font)
            draw.text((cx0 + 6, cy0 + 19), line2[:48], fill=(65, 80, 105), font=font)

            outline_pts = _panel_outline_points(panel, context)
            if len(outline_pts) < 2:
                draw.text((cx0 + 12, cy0 + 46), "(no outline geometry)", fill=(160, 70, 70), font=font)
                continue

            internal_shapes = context.panel_internal_shapes.get(panel.panel_id) or []
            all_x = [p[0] for p in outline_pts]
            all_y = [p[1] for p in outline_pts]
            for sh in internal_shapes:
                all_x.extend(p[0] for p in sh.points)
                all_y.extend(p[1] for p in sh.points)
            if panel.grainline is not None:
                all_x.extend([panel.grainline.start_x, panel.grainline.end_x])
                all_y.extend([panel.grainline.start_y, panel.grainline.end_y])
            for nt in panel.notches:
                all_x.append(nt.x)
                all_y.append(nt.y)

            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
            span_x = max(1e-3, max_x - min_x)
            span_y = max(1e-3, max_y - min_y)

            pad_x = 18.0
            pad_top = 46.0
            pad_bot = 16.0
            avail_w = max(10.0, cell_w - 2.0 * pad_x)
            avail_h = max(10.0, cell_h - pad_top - pad_bot)
            scale = min(avail_w / span_x, avail_h / span_y)
            off_x = cx0 + pad_x + 0.5 * (avail_w - span_x * scale)
            off_y = cy0 + pad_top + 0.5 * (avail_h - span_y * scale)

            def _to_px(px_mm: float, py_mm: float) -> Tuple[float, float]:
                return (off_x + (px_mm - min_x) * scale, off_y + (max_y - py_mm) * scale)

            poly_px = [_to_px(px, py) for px, py in outline_pts]
            if len(poly_px) >= 3:
                draw.polygon(poly_px, fill=(242, 246, 252), outline=(120, 134, 155))
                draw.line(poly_px + [poly_px[0]], fill=(95, 110, 135), width=2)
            else:
                draw.line(poly_px, fill=(95, 110, 135), width=2)

            # Internal lines & darts
            for sh in internal_shapes:
                if len(sh.points) == 1:
                    px, py = _to_px(sh.points[0][0], sh.points[0][1])
                    draw.ellipse([(px - 3, py - 3), (px + 3, py + 3)], outline=(180, 60, 60), width=1)
                elif len(sh.points) >= 2:
                    ipx = [_to_px(px, py) for px, py in sh.points]
                    if sh.is_closed:
                        ipx.append(ipx[0])
                    col = (200, 60, 50) if sh.kind == "dart" else (120, 130, 148)
                    draw.line(ipx, fill=col, width=1)

            # Grainline
            if panel.grainline is not None:
                g0 = _to_px(panel.grainline.start_x, panel.grainline.start_y)
                g1 = _to_px(panel.grainline.end_x, panel.grainline.end_y)
                draw.line([g0, g1], fill=(35, 130, 75), width=1)

            # Overlay color-coded seam intervals
            contour = contours.get(panel.panel_id)
            for s_idx, _sp, interval, color in seams_by_panel.get(panel.panel_id, []):
                ipts = _interval_points_mm(interval, contour, num_samples=20)
                if len(ipts) >= 2:
                    spx = [_to_px(px, py) for px, py in ipts]
                    draw.line(spx, fill=color, width=4)
                    mid_px = spx[len(spx) // 2]
                    tag = f"S{s_idx + 1}"
                    draw.rectangle(
                        [(mid_px[0] - 9, mid_px[1] - 7), (mid_px[0] + 13, mid_px[1] + 7)],
                        fill=color,
                    )
                    draw.text((mid_px[0] - 7, mid_px[1] - 6), tag, fill=(255, 255, 255), font=font)

            # Notches drawn on top
            for nt in panel.notches:
                nx, ny = _to_px(nt.x, nt.y)
                draw.ellipse([(nx - 3, ny - 3), (nx + 3, ny + 3)], fill=(245, 158, 11), outline=(120, 53, 15))

    # Draw right-hand seam legend table
    draw.rectangle([(leg_x0, leg_y0), (leg_x1, leg_y1)], fill=(255, 255, 255), outline=(200, 208, 222), width=1)
    draw.rectangle([(leg_x0, leg_y0), (leg_x1, leg_y0 + 30)], fill=(235, 240, 248))
    draw.text((leg_x0 + 10, leg_y0 + 9), "SEAM PAIRS & CONFIDENCE LEGEND", fill=(24, 34, 52), font=font)

    y_cur = leg_y0 + 40
    row_h = 34
    if not context.seam_intervals:
        draw.text((leg_x0 + 10, y_cur), "(no seam intervals computed)", fill=(110, 120, 135), font=font)
    else:
        max_rows = max(1, int((leg_y1 - y_cur - 8) // row_h))
        for s_idx, sp in enumerate(context.seam_intervals[:max_rows]):
            color = _SEAM_PALETTE[s_idx % len(_SEAM_PALETTE)]
            tier = _confidence_tier(sp.confidence, high_threshold, medium_threshold)
            tier_rgb = _TIER_COLORS[tier]

            draw.rectangle([(leg_x0 + 8, y_cur + 2), (leg_x0 + 32, y_cur + 18)], fill=color)
            draw.text((leg_x0 + 11, y_cur + 4), f"S{s_idx + 1}", fill=(255, 255, 255), font=font)

            hdr = f"{(sp.name or sp.seam_id)[:28]}  fold={sp.fold.angle}deg"
            draw.text((leg_x0 + 38, y_cur + 1), hdr, fill=(25, 35, 55), font=font)
            draw.text((leg_x1 - 74, y_cur + 1), f"{tier.upper()} {sp.confidence:.2f}", fill=tier_rgb, font=font)

            pair_txt = f"{_interval_label(sp.first)} <-> {_interval_label(sp.second)}"
            draw.text((leg_x0 + 38, y_cur + 16), pair_txt[:56], fill=(80, 92, 112), font=font)
            draw.line([(leg_x0 + 8, y_cur + row_h - 3), (leg_x1 - 8, y_cur + row_h - 3)], fill=(235, 240, 246), width=1)
            y_cur += row_h

        if len(context.seam_intervals) > max_rows:
            rem = len(context.seam_intervals) - max_rows
            draw.text((leg_x0 + 10, leg_y1 - 18), f"... +{rem} more seam(s) (see *_report.json)", fill=(95, 105, 120), font=font)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(out_p), format="PNG")

    return img
