"""
In-memory + disk-backed session manager for the Phase 3 Local Interactive
Visual Inspector & Human-in-the-Loop Garment Editor.

Bridges `core_engine.pipeline.run_auto_sewing_pipeline`, `CLO3DAdapter`,
110-point CLO avatar arrangement validation, and 2D SVG geometry sampling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

if TYPE_CHECKING:
    from core_engine.ml.feedback_store import FeedbackRecord, FeedbackStore

from core_engine.adapters import CLO3DAdapter
from core_engine.config import (
    VALID_MODES,
    VALID_SEAM_SCORERS,
    VALID_VLM_PROVIDERS,
    AutosewConfig,
    MUTABLE_WEB_CONFIG_KEYS,
    apply_config_updates,
    get_repo_root,
    load_config,
    ollama_env_context,
    resolve_config_path,
    resolve_feedback_path,
    resolve_mode_settings,
    save_config,
)
from core_engine.geometry.curves import build_panel_contour, sample_curve_span
from core_engine.ir import (
    VALID_GARMENT_CATEGORIES,
    VALID_SHAPE_STYLES,
    VALID_SIDES,
    ArrangementSpec,
    AssemblyContext,
    CurveSpan,
    FoldSpec,
    GarmentAssembly,
    InternalShape2D,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
)
from core_engine.physics import AvatarProxy, audit_assembly_physics, auto_repair_assembly
from core_engine.semantics import (
    AvatarPointInfo,
    compute_confidence_triage,
    load_avatar_arrangement_points,
    load_role_priors,
)

ALLOWED_PATTERN_EXTENSIONS: Tuple[str, ...] = (".json", ".dxf", ".svg", ".pdf", ".ai")
ALLOWED_CATEGORIES: Tuple[str, ...] = ("auto",) + VALID_GARMENT_CATEGORIES
ALLOWED_VLM_PROVIDERS: Tuple[str, ...] = VALID_VLM_PROVIDERS
ALLOWED_SEAM_SCORERS: Tuple[str, ...] = VALID_SEAM_SCORERS
ALLOWED_MODES: Tuple[str, ...] = VALID_MODES
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MiB
CLO_READONLY_INSTALL_DIR: Path = Path(r"H:\Program Files\CLO Standalone OnlineAuth")
BRIDGE_HEARTBEAT_TTL_SEC: float = 10.0

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

# Distinct high-contrast hex palette matching visualizer.py seam accents
_SEAM_PALETTE_HEX: Tuple[str, ...] = (
    "#ef4444",
    "#3b82f6",
    "#22c55e",
    "#f97316",
    "#a855f7",
    "#ec4899",
    "#14b8a6",
    "#6366f1",
    "#06b6d4",
    "#eab308",
)


class SessionNotFoundError(KeyError):
    """Raised when a requested session_id does not exist."""


class PanelNotFoundError(KeyError):
    """Raised when a requested panel_id does not exist in a session."""


class SeamNotFoundError(KeyError):
    """Raised when a requested seam_id does not exist in a session."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "").name.strip()
    if not base or base in (".", ".."):
        raise ValueError("Filename must be non-empty")
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        raise ValueError("Filename contains no valid characters")
    suffix = Path(base).suffix.lower()
    if suffix not in ALLOWED_PATTERN_EXTENSIONS:
        raise ValueError(
            f"Unsupported pattern file extension {suffix!r}; allowed: {ALLOWED_PATTERN_EXTENSIONS}"
        )
    if not cleaned.lower().endswith(suffix):
        cleaned = f"{cleaned}{suffix}"
    return cleaned


def _safe_export_stem(source_name: str) -> str:
    stem = Path(source_name or "garment").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "garment"


def _confidence_tier(conf: float, high: float = 0.8, med: float = 0.6) -> str:
    if conf >= high:
        return "high"
    if conf >= med:
        return "medium"
    return "low"


def _validate_int_param(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _validate_param_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {fval}")
    return fval


def _assert_outside_clo_install(path: Union[str, Path], field_name: str) -> Path:
    raw = str(path or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"{field_name} must be a non-empty valid path")
    resolved = Path(raw).expanduser().resolve()
    clo_root = CLO_READONLY_INSTALL_DIR.resolve()
    norm_target = os.path.normcase(os.path.abspath(str(resolved)))
    norm_clo = os.path.normcase(os.path.abspath(str(clo_root)))
    try:
        common = os.path.commonpath([norm_target, norm_clo])
    except ValueError:
        common = ""
    if common == norm_clo:
        raise ValueError(
            f"{field_name} must not point inside read-only CLO installation directory ({CLO_READONLY_INSTALL_DIR})"
        )
    return resolved


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(str(tmp_path), str(target_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _resolve_segment_for_interval(
    panel: PanelIR,
    context: AssemblyContext,
    start_param: float,
    end_param: float,
    *,
    fallback_segment: int = 0,
) -> int:
    outer_segs = [s for s in panel.segments if not s.is_internal]
    if not outer_segs:
        return fallback_segment
    try:
        contour = build_panel_contour(panel, context.panel_curves.get(panel.panel_id))
    except Exception:
        return fallback_segment

    ranges = getattr(contour, "segment_param_ranges", None) or {}
    if not ranges:
        return fallback_segment

    lo = min(start_param, end_param)
    hi = max(start_param, end_param)
    best_seg: Optional[int] = None
    best_overlap = -1.0

    for seg_idx, (s0, s1) in ranges.items():
        seg_lo = min(float(s0), float(s1))
        seg_hi = max(float(s0), float(s1))
        overlap = max(0.0, min(hi, seg_hi) - max(lo, seg_lo))
        if overlap > best_overlap:
            best_overlap = overlap
            best_seg = int(seg_idx)

    if best_seg is not None and best_overlap > 1e-9:
        return best_seg

    # Fallback: midpoint lookup when interval span has zero overlap
    mid = 0.5 * (lo + hi)
    best_dist = float("inf")
    for seg_idx, (s0, s1) in ranges.items():
        seg_lo = min(float(s0), float(s1))
        seg_hi = max(float(s0), float(s1))
        if seg_lo - 1e-9 <= mid <= seg_hi + 1e-9:
            return int(seg_idx)
        dist = min(abs(mid - seg_lo), abs(mid - seg_hi))
        if dist < best_dist:
            best_dist = dist
            best_seg = int(seg_idx)

    return best_seg if best_seg is not None else fallback_segment


def _parse_endpoint_interval_update(
    raw: Any,
    side_label: str,
    *,
    current_direction: Optional[bool] = None,
    require_nonzero_span: bool = False,
) -> Tuple[float, float, bool]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{side_label} must be a JSON object")
    allowed = {"start_param", "end_param", "direction"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(f"Unsupported {side_label} fields: {sorted(unknown)}")
    if "start_param" not in raw or "end_param" not in raw:
        raise ValueError(f"{side_label} requires start_param and end_param")

    start_p = _validate_param_float(raw["start_param"], f"{side_label}.start_param")
    end_p = _validate_param_float(raw["end_param"], f"{side_label}.end_param")

    if require_nonzero_span and abs(end_p - start_p) <= 1e-4:
        raise ValueError(f"{side_label} must have a non-zero span (|end_param - start_param| > 1e-4)")

    if "direction" in raw and raw["direction"] is not None:
        if not isinstance(raw["direction"], bool):
            raise ValueError(f"{side_label}.direction must be a boolean")
        direction = bool(raw["direction"])
    else:
        if abs(end_p - start_p) <= 1e-9 and current_direction is not None:
            direction = current_direction
        else:
            direction = start_p <= end_p

    if direction and start_p > end_p:
        raise ValueError(
            f"{side_label} with direction=True requires start_param <= end_param ({start_p} > {end_p})"
        )
    if not direction and start_p < end_p:
        raise ValueError(
            f"{side_label} with direction=False requires start_param >= end_param ({start_p} < {end_p})"
        )
    return start_p, end_p, direction


def _panel_outline_points(
    panel: PanelIR,
    context: AssemblyContext,
    samples_per_span: int = 20,
) -> List[List[float]]:
    outer_segs = sorted(
        (s for s in panel.segments if not s.is_internal),
        key=lambda s: s.segment_index,
    )
    spans_by_seg: Dict[int, CurveSpan] = {
        sp.segment_index: sp for sp in context.panel_curves.get(panel.panel_id, [])
    }
    pts: List[List[float]] = []
    if outer_segs:
        for seg in outer_segs:
            sp = spans_by_seg.get(seg.segment_index)
            if sp is not None and len(sp.points) >= 2:
                sampled = sample_curve_span(sp, samples_per_span=samples_per_span)
                for p in sampled:
                    px, py = round(float(p[0]), 3), round(float(p[1]), 3)
                    if not pts or abs(pts[-1][0] - px) > 1e-4 or abs(pts[-1][1] - py) > 1e-4:
                        pts.append([px, py])
            elif 0 <= seg.start_vertex < len(panel.vertices) and 0 <= seg.end_vertex < len(panel.vertices):
                v0 = panel.vertices[seg.start_vertex]
                v1 = panel.vertices[seg.end_vertex]
                for vx, vy in ((v0.x, v0.y), (v1.x, v1.y)):
                    px, py = round(float(vx), 3), round(float(vy), 3)
                    if not pts or abs(pts[-1][0] - px) > 1e-4 or abs(pts[-1][1] - py) > 1e-4:
                        pts.append([px, py])
    elif panel.vertices:
        pts = [[round(float(v.x), 3), round(float(v.y), 3)] for v in panel.vertices]
    return pts


def _sample_polyline_interval(
    points: Sequence[Tuple[float, float]],
    is_closed: bool,
    start_param: float,
    end_param: float,
    num_samples: int = 20,
) -> List[List[float]]:
    if not points:
        return []
    if len(points) == 1:
        return [[round(float(points[0][0]), 3), round(float(points[0][1]), 3)]]

    poly = list(points)
    if is_closed and len(poly) >= 3:
        if math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) > 1e-4:
            poly.append(poly[0])

    cum = [0.0]
    for i in range(1, len(poly)):
        d = math.hypot(poly[i][0] - poly[i - 1][0], poly[i][1] - poly[i - 1][1])
        cum.append(cum[-1] + d)
    total = cum[-1]
    if total <= 1e-6:
        return [[round(float(poly[0][0]), 3), round(float(poly[0][1]), 3)]]

    def _at_t(t_val: float) -> List[float]:
        target = max(0.0, min(1.0, t_val)) * total
        for idx in range(1, len(cum)):
            if cum[idx] >= target - 1e-9:
                seg_len = cum[idx] - cum[idx - 1]
                ratio = 0.0 if seg_len <= 1e-9 else (target - cum[idx - 1]) / seg_len
                ratio = max(0.0, min(1.0, ratio))
                x = poly[idx - 1][0] + ratio * (poly[idx][0] - poly[idx - 1][0])
                y = poly[idx - 1][1] + ratio * (poly[idx][1] - poly[idx - 1][1])
                return [round(float(x), 3), round(float(y), 3)]
        return [round(float(poly[-1][0]), 3), round(float(poly[-1][1]), 3)]

    steps = max(2, int(num_samples))
    out: List[List[float]] = []
    for i in range(steps):
        frac = i / float(steps - 1)
        t_val = start_param + frac * (end_param - start_param)
        out.append(_at_t(t_val))
    return out


def _sample_interval_points(
    interval: NormalizedInterval,
    contour: Any,
    internal_shapes: Sequence[InternalShape2D],
    num_samples: int = 24,
) -> List[List[float]]:
    if interval.is_internal:
        target_shape: Optional[InternalShape2D] = None
        for sh in internal_shapes:
            if interval.shape_id and sh.shape_id == interval.shape_id:
                target_shape = sh
                break
        if target_shape is None and interval.inner_shape_index is not None:
            for sh in internal_shapes:
                if sh.shape_index == interval.inner_shape_index:
                    target_shape = sh
                    break
            if target_shape is None and 0 <= interval.inner_shape_index < len(internal_shapes):
                target_shape = internal_shapes[interval.inner_shape_index]
        if target_shape is None:
            return []
        return _sample_polyline_interval(
            target_shape.points,
            target_shape.is_closed,
            interval.start_param,
            interval.end_param,
            num_samples=num_samples,
        )

    if contour is None or getattr(contour, "total_length_mm", 0.0) <= 1e-6:
        return []

    lo = min(interval.start_param, interval.end_param)
    hi = max(interval.start_param, interval.end_param)
    if hi - lo <= 1e-6:
        pt = contour.param_to_point(lo)
        return [[round(float(pt[0]), 3), round(float(pt[1]), 3)]]

    arr = contour.sample_interval(lo, hi, num_samples=num_samples, wrap=False)
    pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in arr]
    # Respect sewing direction so arrows on the SVG canvas show true start -> end flow
    if not interval.direction:
        pts.reverse()
    return pts


def _compute_panel_bounds(
    outline: Sequence[Sequence[float]],
    internal_shapes: Sequence[InternalShape2D],
    panel: PanelIR,
) -> Dict[str, float]:
    xs: List[float] = [float(p[0]) for p in outline]
    ys: List[float] = [float(p[1]) for p in outline]
    for sh in internal_shapes:
        xs.extend(float(p[0]) for p in sh.points)
        ys.extend(float(p[1]) for p in sh.points)
    for nt in panel.notches:
        xs.append(float(nt.x))
        ys.append(float(nt.y))
    if panel.grainline is not None:
        xs.extend([float(panel.grainline.start_x), float(panel.grainline.end_x)])
        ys.extend([float(panel.grainline.start_y), float(panel.grainline.end_y)])
    if not xs or not ys:
        return {"min_x": 0.0, "min_y": 0.0, "max_x": 100.0, "max_y": 100.0, "width": 100.0, "height": 100.0}
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return {
        "min_x": round(min_x, 3),
        "min_y": round(min_y, 3),
        "max_x": round(max_x, 3),
        "max_y": round(max_y, 3),
        "width": round(max(1.0, max_x - min_x), 3),
        "height": round(max(1.0, max_y - min_y), 3),
    }


def _compute_packed_offsets(
    panel_bounds: Sequence[Dict[str, float]],
    gap_mm: float = 80.0,
) -> List[List[float]]:
    """
    Compute non-overlapping grid offsets `(dx, dy)` in mm for every panel so that
    patterns with overlapping local origins (e.g., CLO PatternJSON pieces centered
    at (0,0)) always render cleanly side-by-side in the SVG canvas.
    """
    n = len(panel_bounds)
    if n == 0:
        return []
    cols = max(1, math.ceil(math.sqrt(n)))
    max_w = max(b["width"] for b in panel_bounds)
    max_h = max(b["height"] for b in panel_bounds)
    cell_w = max_w + gap_mm
    cell_h = max_h + gap_mm

    offsets: List[List[float]] = []
    for idx, b in enumerate(panel_bounds):
        row = idx // cols
        col = idx % cols
        # Place panel centered horizontally & vertically in its grid cell (Y-up space)
        cell_x = col * cell_w
        cell_y = -row * cell_h
        dx = cell_x + 0.5 * (max_w - b["width"]) - b["min_x"]
        dy = cell_y + 0.5 * (max_h - b["height"]) - b["min_y"]
        offsets.append([round(dx, 3), round(dy, 3)])
    return offsets


def _bounds_overlap(panel_bounds: Sequence[Dict[str, float]]) -> bool:
    for i in range(len(panel_bounds)):
        a = panel_bounds[i]
        for j in range(i + 1, len(panel_bounds)):
            b = panel_bounds[j]
            if (
                a["min_x"] < b["max_x"] - 1e-3
                and a["max_x"] > b["min_x"] + 1e-3
                and a["min_y"] < b["max_y"] - 1e-3
                and a["max_y"] > b["min_y"] + 1e-3
            ):
                return True
    return False


def _build_interactive_view(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    report: Mapping[str, Any],
    available_roles: Sequence[str],
) -> Dict[str, Any]:
    """Compute sampled 2D SVG polylines, seam interval paths, and panel/seam view data."""
    contours: Dict[str, Any] = {}
    panels_view: List[Dict[str, Any]] = []
    raw_bounds_list: List[Dict[str, float]] = []

    for panel in assembly.panels:
        outer_segs = [s for s in panel.segments if not s.is_internal]
        if outer_segs:
            try:
                contours[panel.panel_id] = build_panel_contour(
                    panel, context.panel_curves.get(panel.panel_id)
                )
            except Exception:
                contours[panel.panel_id] = None
        else:
            contours[panel.panel_id] = None

        outline = _panel_outline_points(panel, context, samples_per_span=20)
        internal_shapes = context.panel_internal_shapes.get(panel.panel_id) or []
        bounds = _compute_panel_bounds(outline, internal_shapes, panel)
        raw_bounds_list.append(bounds)

        arr = panel.arrangement
        arr_dict: Optional[Dict[str, Any]] = None
        conf = 0.0
        if arr is not None:
            conf = float(arr.confidence)
            arr_dict = {
                "target_point_name": arr.target_point_name,
                "shape_style": arr.shape_style,
                "position_x": int(arr.position_x),
                "position_y": int(arr.position_y),
                "offset": int(arr.offset),
                "orientation_deg": int(arr.orientation_deg),
                "confidence": round(conf, 4),
                "tier": _confidence_tier(conf),
            }

        panels_view.append(
            {
                "panel_id": panel.panel_id,
                "clo_id": context.panel_clo_ids.get(panel.panel_id, panel.panel_id),
                "name": panel.name or panel.panel_id,
                "semantic_role": panel.semantic_role,
                "side": panel.side,
                "superimpose_side": context.panel_superimpose.get(panel.panel_id, "None"),
                "arrangement": arr_dict,
                "confidence": round(conf, 4),
                "tier": _confidence_tier(conf),
                "bounds": bounds,
                "outline": outline,
                "notches": [
                    {
                        "x": round(float(n.x), 3),
                        "y": round(float(n.y), 3),
                        "segment_index": n.segment_index,
                        "arc_ratio": round(float(n.arc_ratio), 4) if n.arc_ratio is not None else None,
                        "notch_type": n.notch_type or "Slit",
                    }
                    for n in panel.notches
                ],
                "grainline": (
                    {
                        "start_x": round(float(panel.grainline.start_x), 3),
                        "start_y": round(float(panel.grainline.start_y), 3),
                        "end_x": round(float(panel.grainline.end_x), 3),
                        "end_y": round(float(panel.grainline.end_y), 3),
                    }
                    if panel.grainline is not None
                    else None
                ),
                "internal_shapes": [
                    {
                        "shape_index": int(sh.shape_index),
                        "shape_id": sh.shape_id,
                        "kind": sh.kind,
                        "is_closed": bool(sh.is_closed),
                        "points": [[round(float(px), 3), round(float(py), 3)] for px, py in sh.points],
                    }
                    for sh in internal_shapes
                ],
                "segment_count": len(panel.segments),
                "vertex_count": len(panel.vertices),
            }
        )

    packed_offsets = _compute_packed_offsets(raw_bounds_list)
    has_native_overlap = _bounds_overlap(raw_bounds_list)
    for idx, pv in enumerate(panels_view):
        pv["packed_offset"] = packed_offsets[idx] if idx < len(packed_offsets) else [0.0, 0.0]
        pv["native_offset"] = [0.0, 0.0]

    def _endpoint_payload(iv: NormalizedInterval) -> Dict[str, Any]:
        pts = _sample_interval_points(
            iv,
            contours.get(iv.panel_id),
            context.panel_internal_shapes.get(iv.panel_id) or [],
            num_samples=24,
        )
        midpoint = pts[len(pts) // 2] if pts else None
        return {
            "panel_id": iv.panel_id,
            "start_param": round(float(iv.start_param), 6),
            "end_param": round(float(iv.end_param), 6),
            "direction": bool(iv.direction),
            "shape_id": iv.shape_id,
            "is_internal": bool(iv.is_internal),
            "inner_shape_index": iv.inner_shape_index,
            "points": pts,
            "midpoint": midpoint,
        }

    seams_view: List[Dict[str, Any]] = []
    for s_idx, sp in enumerate(context.seam_intervals):
        color = _SEAM_PALETTE_HEX[s_idx % len(_SEAM_PALETTE_HEX)]
        conf = float(sp.confidence)
        seams_view.append(
            {
                "index": s_idx + 1,
                "tag": f"S{s_idx + 1}",
                "seam_id": sp.seam_id,
                "name": sp.name or sp.seam_id,
                "group_key": sp.group_key,
                "color": color,
                "confidence": round(conf, 4),
                "tier": _confidence_tier(conf),
                "evidence": list(sp.evidence),
                "fold": {
                    "angle": int(sp.fold.angle),
                    "strength": int(sp.fold.strength),
                    "is_turned": bool(sp.fold.is_turned),
                },
                "first": _endpoint_payload(sp.first),
                "second": _endpoint_payload(sp.second),
            }
        )

    return {
        "has_native_overlap": has_native_overlap,
        "default_layout": "packed" if has_native_overlap else "native",
        "panels": panels_view,
        "seams": seams_view,
        "triage": report.get("confidence_triage", {}),
        "available_roles": list(available_roles),
        "valid_sides": list(VALID_SIDES),
        "valid_shape_styles": list(VALID_SHAPE_STYLES),
        "valid_categories": list(ALLOWED_CATEGORIES),
    }


@dataclass
class WorkbenchSession:
    """Active human-in-the-loop garment inspection & editing session."""

    session_id: str
    source_name: str
    source_path: str
    category: str
    vlm_provider: str
    assembly: GarmentAssembly
    context: AssemblyContext
    clo_json: Dict[str, Any]
    garment_assembly_dict: Dict[str, Any]
    report: Dict[str, Any]
    view: Dict[str, Any]
    seam_scorer: str = "rules"
    neural: bool = False
    auto_repair: bool = True
    mode: str = "rules"
    feedback_count: int = 0
    initial_assembly: Optional[GarmentAssembly] = None
    initial_context: Optional[AssemblyContext] = None
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    revision: int = 1
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_payload(self) -> Dict[str, Any]:
        """Return full JSON-serializable state for REST API responses."""
        return {
            "session_id": self.session_id,
            "source_name": self.source_name,
            "export_filename": f"{_safe_export_stem(self.source_name)}_autosew_pattern.json",
            "category": self.assembly.metadata.garment_category,
            "requested_category": self.category,
            "mode": self.mode,
            "vlm_provider": self.vlm_provider,
            "seam_scorer": self.seam_scorer,
            "neural": bool(self.neural),
            "auto_repair": bool(self.auto_repair),
            "neural_models_used": dict(self.report.get("neural_models_used") or {}),
            "feedback_count": int(self.feedback_count),
            "lossless_mode": self.context.raw_clo_pattern_json is not None,
            "source_format": self.assembly.metadata.source_format,
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "summary": {
                "panel_count": len(self.assembly.panels),
                "seam_count": len(self.assembly.seams),
                "seam_interval_count": len(self.context.seam_intervals),
                "seam_group_count": len(self.clo_json.get("SeamLinePairGroupList") or []),
                "arrangement_count": sum(1 for p in self.assembly.panels if p.arrangement is not None),
                "warnings": list(self.report.get("warnings") or []),
            },
            "triage": self.report.get("confidence_triage", {}),
            "physics_audit": self.report.get("physics_audit", {}),
            "view": self.view,
            "history_count": len(self.history),
        }


def _resolve_repo_relative_path(raw_path: Union[str, Path], repo_root: Path) -> Path:
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        return (repo_root / p).resolve()
    return p.resolve()


class SessionStore:
    """
    Thread-safe in-memory + disk-backed session store for Phase 3/5 web workbench.
    """

    def __init__(
        self,
        storage_dir: Optional[Union[str, Path]] = None,
        arrangement_list_path: Optional[Union[str, Path]] = None,
        feedback_store: Optional[FeedbackStore] = None,
        feedback_jsonl_path: Optional[Union[str, Path]] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, WorkbenchSession] = {}
        self._repo_root: Path = get_repo_root()
        self.arrangement_list_path: Optional[Path] = (
            _resolve_repo_relative_path(arrangement_list_path, self._repo_root)
            if arrangement_list_path is not None
            else None
        )
        self.storage_dir: Path = (
            Path(storage_dir).resolve()
            if storage_dir is not None
            else Path(tempfile.gettempdir()) / "clo_autosew_web_ui_sessions"
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._custom_storage_dir: bool = storage_dir is not None

        if config_path is not None:
            resolved_cfg = _resolve_repo_relative_path(config_path, self._repo_root)
            self.config_path: Path = resolve_config_path(resolved_cfg, repo_root=self._repo_root)
            self._explicit_config_path: bool = True
        else:
            self.config_path = resolve_config_path(None, repo_root=self._repo_root)
            self._explicit_config_path = False

        if feedback_store is not None:
            self._feedback_store: Optional[FeedbackStore] = feedback_store
            self.feedback_jsonl_path: Path = Path(feedback_store.jsonl_path)
        elif feedback_jsonl_path is not None:
            fb_p = _resolve_repo_relative_path(feedback_jsonl_path, self._repo_root)
            self.feedback_jsonl_path = fb_p
            self._feedback_store = None
        elif self._custom_storage_dir:
            fb_p = (self.storage_dir / "feedback" / "corrections.jsonl").resolve()
            self.feedback_jsonl_path = fb_p
            self._feedback_store = None
        else:
            fb_p = resolve_feedback_path(self.config_path, repo_root=self._repo_root)
            self.feedback_jsonl_path = fb_p
            self._feedback_store = None

        self._avatar_points: Dict[str, AvatarPointInfo] = load_avatar_arrangement_points(
            self.arrangement_list_path
        )
        self._avatar_proxy = AvatarProxy(arrangement_list_path=self.arrangement_list_path)
        role_priors = load_role_priors()
        roles = sorted(set(role_priors.keys()) | {"unknown"})
        self._available_roles: Tuple[str, ...] = tuple(roles)
        self._adapter = CLO3DAdapter()

    @property
    def feedback_store(self) -> Optional[FeedbackStore]:
        if self._feedback_store is None:
            from core_engine.ml.feedback_store import FeedbackStore as _FeedbackStore

            self._feedback_store = _FeedbackStore(self.feedback_jsonl_path)
        return self._feedback_store

    def get_feedback_count(self) -> int:
        """Return total number of records currently stored in `self.feedback_store`."""
        if not self.feedback_jsonl_path.is_file():
            return 0
        store = self.feedback_store
        if store is None or not store.jsonl_path.is_file():
            return 0
        return len(store.load_records())

    def _effective_config_read_path(self) -> Path:
        if not self._explicit_config_path and self._custom_storage_dir:
            local_cfg = self.storage_dir / "autosew_config.json"
            if local_cfg.is_file():
                return local_cfg
        return self.config_path

    def _effective_config_write_path(self) -> Path:
        if not self._explicit_config_path and self._custom_storage_dir:
            return self.storage_dir / "autosew_config.json"
        return self.config_path

    def get_config(self) -> AutosewConfig:
        """Read and validate the active `AutosewConfig`."""
        with self._lock:
            return load_config(self._effective_config_read_path(), repo_root=self._repo_root)

    def save_config_updates(self, updates: Mapping[str, Any]) -> AutosewConfig:
        """Validate, mode-sync, and atomically persist web UI config updates."""
        with self._lock:
            current = load_config(self._effective_config_read_path(), repo_root=self._repo_root)
            updated = apply_config_updates(
                current,
                updates,
                allowed_keys=set(MUTABLE_WEB_CONFIG_KEYS),
            )
            save_config(
                updated,
                config_path=self._effective_config_write_path(),
                repo_root=self._repo_root,
            )
            return updated

    def get_arrangement_points(self) -> List[Dict[str, Any]]:
        """Return metadata for all 110 verified CLO avatar arrangement points."""
        return [
            {
                "name": pt.name,
                "offset_x": int(pt.offset_x),
                "offset_y": int(pt.offset_y),
                "offset_z": int(pt.offset_z),
                "orientation_deg": int(pt.orientation_deg),
                "shape_style": pt.shape_style,
            }
            for pt in self._avatar_points.values()
        ]

    def get_arrangement_point_names(self) -> List[str]:
        """Return ordered list of all 110 CLO avatar arrangement point names."""
        return list(self._avatar_points.keys())

    def get_available_roles(self) -> List[str]:
        return list(self._available_roles)

    def _validate_session_id(self, session_id: str) -> str:
        if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
            raise SessionNotFoundError(f"Unknown session_id: {session_id!r}")
        return session_id

    def _session_dir(self, session_id: str) -> Path:
        return self.storage_dir / session_id

    def _persist_session(self, session: WorkbenchSession) -> None:
        sdir = self._session_dir(session.session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "session_id": session.session_id,
            "source_name": session.source_name,
            "source_path": session.source_path,
            "category": session.category,
            "mode": session.mode,
            "vlm_provider": session.vlm_provider,
            "seam_scorer": session.seam_scorer,
            "neural": session.neural,
            "auto_repair": session.auto_repair,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "revision": session.revision,
            "history": session.history,
        }
        (sdir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (sdir / "pattern.json").write_text(
            json.dumps(session.clo_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (sdir / "assembly.json").write_text(
            json.dumps(session.garment_assembly_dict, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (sdir / "report.json").write_text(
            json.dumps(session.report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _refresh_report_and_view(self, session: WorkbenchSession) -> None:
        assembly = session.assembly
        context = session.context
        clo_json, assembly_dict = self._adapter.emit(assembly, context)
        triage = compute_confidence_triage(assembly, context)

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

        session.clo_json = clo_json
        session.garment_assembly_dict = assembly_dict
        session.report["panel_count"] = len(assembly.panels)
        session.report["seam_count"] = len(assembly.seams)
        session.report["seam_interval_count"] = len(context.seam_intervals)
        session.report["seam_group_count"] = len(clo_json.get("SeamLinePairGroupList") or [])
        session.report["arrangement_count"] = sum(
            1 for p in assembly.panels if p.arrangement is not None
        )
        session.report["confidence_triage"] = triage
        live_audit = audit_assembly_physics(
            assembly, context, proxy=self._avatar_proxy
        )
        prev_audit = session.report.get("physics_audit") or {}
        session.report["physics_audit"] = {
            "enabled": bool(prev_audit.get("enabled", True)),
            "before_score": float(prev_audit.get("before_score", live_audit.score)),
            "after_score": round(float(live_audit.score), 4),
            "passed": bool(live_audit.passed),
            "repairs_applied": list(prev_audit.get("repairs_applied") or []),
            "remaining_issues": [issue.to_dict() for issue in live_audit.issues],
        }
        session.report["panel_summaries"] = panel_summaries
        session.view = _build_interactive_view(
            assembly, context, session.report, self._available_roles
        )
        session.updated_at = _utc_now_iso()
        session.revision += 1

    def _validate_pipeline_options(
        self,
        category: str,
        vlm_provider: Optional[str] = None,
        *,
        seam_scorer: Optional[str] = None,
        neural: Optional[bool] = None,
        auto_repair: Optional[bool] = True,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(category, str):
            raise ValueError("category must be a string")
        cat = (category or "auto").strip().lower()
        if cat not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Invalid category {category!r}; allowed: {ALLOWED_CATEGORIES}"
            )
        if auto_repair is None:
            resolved_repair = True
        elif isinstance(auto_repair, bool):
            resolved_repair = auto_repair
        else:
            raise ValueError(f"auto_repair must be a boolean, got {type(auto_repair).__name__}")

        resolved_mode_opts = resolve_mode_settings(
            mode=mode,
            vlm_provider=vlm_provider,
            seam_scorer=seam_scorer,
            neural=neural,
        )
        return {
            "category": cat,
            "mode": resolved_mode_opts["mode"],
            "vlm_provider": resolved_mode_opts["vlm_provider"],
            "seam_scorer": resolved_mode_opts["seam_scorer"],
            "neural": bool(resolved_mode_opts["neural"]),
            "auto_repair": resolved_repair,
        }

    def create_from_file(
        self,
        file_path: Union[str, Path],
        category: str = "auto",
        vlm_provider: Optional[str] = None,
        *,
        seam_scorer: Optional[str] = None,
        neural: Optional[bool] = None,
        auto_repair: Optional[bool] = True,
        mode: Optional[str] = None,
        source_name: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> WorkbenchSession:
        """
        Run the auto-sewing pipeline on a pattern file and create a cached session.
        """
        if not file_path or "\x00" in str(file_path):
            raise ValueError("file_path must be a valid non-empty file path")
        src = Path(file_path)
        if not src.exists() or not src.is_file():
            raise ValueError(f"Pattern file does not exist or is not a file: {src.name}")
        if src.suffix.lower() not in ALLOWED_PATTERN_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension {src.suffix!r}; allowed: {ALLOWED_PATTERN_EXTENSIONS}"
            )
        file_size = src.stat().st_size
        if file_size <= 0:
            raise ValueError("Pattern file is empty")
        if file_size > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Pattern file exceeds maximum size limit ({MAX_UPLOAD_BYTES} bytes)"
            )

        opts = self._validate_pipeline_options(
            category,
            vlm_provider,
            seam_scorer=seam_scorer,
            neural=neural,
            auto_repair=auto_repair,
            mode=mode,
        )
        sid = session_id or uuid.uuid4().hex[:12]
        self._validate_session_id(sid)

        cfg = self.get_config()
        from core_engine.pipeline import run_auto_sewing_pipeline

        with ollama_env_context(cfg, enabled=(opts["vlm_provider"] == "ollama")):
            pipe = run_auto_sewing_pipeline(
                src,
                output_dir=None,
                garment_category=opts["category"],
                vlm_provider=opts["vlm_provider"],
                seam_scorer=opts["seam_scorer"],
                arrangement_list_path=self.arrangement_list_path,
                render_diagnostic=False,
                auto_repair=opts["auto_repair"],
            )

        view = _build_interactive_view(
            pipe.assembly, pipe.context, pipe.report, self._available_roles
        )
        session = WorkbenchSession(
            session_id=sid,
            source_name=source_name or src.name,
            source_path=str(src.resolve()),
            category=opts["category"],
            mode=opts["mode"],
            vlm_provider=opts["vlm_provider"],
            seam_scorer=opts["seam_scorer"],
            neural=opts["neural"],
            auto_repair=opts["auto_repair"],
            feedback_count=self.get_feedback_count(),
            assembly=pipe.assembly,
            context=pipe.context,
            clo_json=pipe.clo_pattern_json,
            garment_assembly_dict=pipe.garment_assembly_dict,
            report=pipe.report,
            view=view,
            initial_assembly=copy.deepcopy(pipe.assembly),
            initial_context=copy.deepcopy(pipe.context),
        )

        with self._lock:
            self._sessions[sid] = session
            self._persist_session(session)
        return session

    def create_from_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        category: str = "auto",
        vlm_provider: Optional[str] = None,
        *,
        seam_scorer: Optional[str] = None,
        neural: Optional[bool] = None,
        auto_repair: Optional[bool] = True,
        mode: Optional[str] = None,
    ) -> WorkbenchSession:
        """
        Save uploaded pattern bytes safely into the session workspace and run pipeline.
        """
        safe_name = _sanitize_filename(filename)
        if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
            raise ValueError("Uploaded file payload must be non-empty")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded file exceeds maximum size limit ({MAX_UPLOAD_BYTES} bytes)"
            )

        self._validate_pipeline_options(
            category,
            vlm_provider,
            seam_scorer=seam_scorer,
            neural=neural,
            auto_repair=auto_repair,
            mode=mode,
        )
        sid = uuid.uuid4().hex[:12]
        upload_dir = self._session_dir(sid) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / safe_name
        dest.write_bytes(bytes(raw_bytes))

        try:
            return self.create_from_file(
                dest,
                category=category,
                vlm_provider=vlm_provider,
                seam_scorer=seam_scorer,
                neural=neural,
                auto_repair=auto_repair,
                mode=mode,
                source_name=safe_name,
                session_id=sid,
            )
        except Exception:
            # Clean up failed upload artifact if pipeline failed
            try:
                if dest.exists():
                    dest.unlink()
            except OSError:
                pass
            raise

    def get_session(self, session_id: str) -> WorkbenchSession:
        sid = self._validate_session_id(session_id)
        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")
            session.feedback_count = self.get_feedback_count()
            return session

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "session_id": s.session_id,
                    "source_name": s.source_name,
                    "category": s.assembly.metadata.garment_category,
                    "revision": s.revision,
                    "panel_count": len(s.assembly.panels),
                    "seam_count": len(s.context.seam_intervals) or len(s.assembly.seams),
                    "created_at": s.created_at,
                    "updated_at": s.updated_at,
                }
                for s in self._sessions.values()
            ]

    def update_panel(
        self,
        session_id: str,
        panel_id: str,
        *,
        semantic_role: Optional[str] = None,
        side: Optional[str] = None,
        target_point_name: Optional[str] = None,
        shape_style: Optional[str] = None,
        orientation_deg: Optional[int] = None,
        position_x: Optional[int] = None,
        position_y: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> WorkbenchSession:
        """
        Validate & apply human-in-the-loop edits to a panel's role, side, or
        avatar arrangement anchor, re-emit lossless CLO PatternJSON, and refresh triage.
        """
        sid = self._validate_session_id(session_id)

        # Up-front input validation before acquiring mutation state
        if semantic_role is not None:
            if not isinstance(semantic_role, str) or not semantic_role.strip():
                raise ValueError("semantic_role must be a non-empty string")
            semantic_role = semantic_role.strip()

        if side is not None:
            if not isinstance(side, str) or side not in VALID_SIDES:
                raise ValueError(f"side must be one of {VALID_SIDES}, got {side!r}")

        pt_info: Optional[AvatarPointInfo] = None
        if target_point_name is not None:
            if not isinstance(target_point_name, str) or not target_point_name.strip():
                raise ValueError("target_point_name must be a non-empty string")
            target_point_name = target_point_name.strip()
            pt_info = self._avatar_points.get(target_point_name)
            if pt_info is None:
                raise ValueError(
                    f"Unknown CLO avatar arrangement point {target_point_name!r}; "
                    f"must be one of the {len(self._avatar_points)} verified points"
                )

        if shape_style is not None:
            if not isinstance(shape_style, str) or shape_style not in VALID_SHAPE_STYLES:
                raise ValueError(
                    f"shape_style must be one of {VALID_SHAPE_STYLES}, got {shape_style!r}"
                )

        if orientation_deg is not None:
            orientation_deg = _validate_int_param(
                orientation_deg, "orientation_deg", min_val=-360, max_val=360
            )
        if position_x is not None:
            position_x = _validate_int_param(position_x, "position_x", min_val=0, max_val=100)
        if position_y is not None:
            position_y = _validate_int_param(position_y, "position_y", min_val=0, max_val=100)
        if offset is not None:
            offset = _validate_int_param(offset, "offset", min_val=-200, max_val=200)

        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")

            panel_idx: Optional[int] = None
            for idx, p in enumerate(session.assembly.panels):
                if p.panel_id == panel_id:
                    panel_idx = idx
                    break
            if panel_idx is None:
                raise PanelNotFoundError(
                    f"Unknown panel_id {panel_id!r} in session {sid!r}"
                )

            # Snapshot for atomic rollback if validation/emit fails
            prev_panel = copy.deepcopy(session.assembly.panels[panel_idx])
            prev_superimpose = copy.deepcopy(session.context.panel_superimpose)

            try:
                panel = session.assembly.panels[panel_idx]
                if semantic_role is not None:
                    panel.semantic_role = semantic_role
                    if semantic_role.startswith("lining") or semantic_role == "facing":
                        session.context.panel_superimpose[panel.panel_id] = "Under"
                    elif session.context.panel_superimpose.get(panel.panel_id) == "Under":
                        session.context.panel_superimpose[panel.panel_id] = "None"

                if side is not None:
                    panel.side = side

                editing_arrangement = any(
                    x is not None
                    for x in (
                        target_point_name,
                        shape_style,
                        orientation_deg,
                        position_x,
                        position_y,
                        offset,
                    )
                )
                if editing_arrangement:
                    existing = panel.arrangement
                    if target_point_name is not None and pt_info is not None:
                        resolved_point = pt_info.name
                        default_px = pt_info.offset_x
                        default_py = pt_info.offset_y
                        default_style = (
                            existing.shape_style if existing is not None else pt_info.shape_style
                        )
                    elif existing is not None:
                        resolved_point = existing.target_point_name
                        default_px = existing.position_x
                        default_py = existing.position_y
                        default_style = existing.shape_style
                    else:
                        raise ValueError(
                            "target_point_name is required when panel has no existing arrangement"
                        )

                    new_arr = ArrangementSpec(
                        target_point_name=resolved_point,
                        shape_style=shape_style if shape_style is not None else default_style,
                        position_x=position_x if position_x is not None else default_px,
                        position_y=position_y if position_y is not None else default_py,
                        offset=(
                            offset
                            if offset is not None
                            else (existing.offset if existing is not None else 0)
                        ),
                        orientation_deg=(
                            orientation_deg
                            if orientation_deg is not None
                            else (existing.orientation_deg if existing is not None else 0)
                        ),
                        confidence=1.0,
                    )
                    new_arr.validate()
                    panel.arrangement = new_arr

                session.assembly.validate()
                session.context.validate()
                self._refresh_report_and_view(session)
                session.feedback_count = self.get_feedback_count()
                session.history.append(
                    {
                        "timestamp": session.updated_at,
                        "action": "update_panel",
                        "panel_id": panel_id,
                        "changes": {
                            k: v
                            for k, v in {
                                "semantic_role": semantic_role,
                                "side": side,
                                "target_point_name": target_point_name,
                                "shape_style": shape_style,
                                "orientation_deg": orientation_deg,
                                "position_x": position_x,
                                "position_y": position_y,
                                "offset": offset,
                            }.items()
                            if v is not None
                        },
                    }
                )
                self._persist_session(session)
            except Exception:
                session.assembly.panels[panel_idx] = prev_panel
                session.context.panel_superimpose = prev_superimpose
                raise

            return session

    def update_seam(
        self,
        session_id: str,
        seam_id: str,
        *,
        flip_second_direction: bool = False,
        flip_first_direction: bool = False,
        fold_angle: Optional[int] = None,
        fold_strength: Optional[int] = None,
        is_turned: Optional[bool] = None,
        delete: bool = False,
        first: Optional[Mapping[str, Any]] = None,
        second: Optional[Mapping[str, Any]] = None,
    ) -> WorkbenchSession:
        """
        Flip seam direction, update endpoint `[start_param, end_param]` intervals,
        update `FoldSpec`, or delete a seam; re-validate and re-emit lossless CLO PatternJSON.
        """
        sid = self._validate_session_id(session_id)

        if not isinstance(flip_second_direction, bool):
            raise ValueError("flip_second_direction must be a boolean")
        if not isinstance(flip_first_direction, bool):
            raise ValueError("flip_first_direction must be a boolean")
        if not isinstance(delete, bool):
            raise ValueError("delete must be a boolean")
        if fold_angle is not None:
            fold_angle = _validate_int_param(fold_angle, "fold_angle", min_val=0, max_val=360)
        if fold_strength is not None:
            fold_strength = _validate_int_param(
                fold_strength, "fold_strength", min_val=1, max_val=10
            )
        if is_turned is not None and not isinstance(is_turned, bool):
            raise ValueError("is_turned must be a boolean")
        if first is not None and not isinstance(first, Mapping):
            raise ValueError("first must be a JSON object")
        if second is not None and not isinstance(second, Mapping):
            raise ValueError("second must be a JSON object")

        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")

            matching_intervals = [
                sp for sp in session.context.seam_intervals if sp.seam_id == seam_id
            ]
            matching_seams = [s for s in session.assembly.seams if s.seam_id == seam_id]
            if not matching_intervals and not matching_seams:
                raise SeamNotFoundError(
                    f"Unknown seam_id {seam_id!r} in session {sid!r}"
                )

            if (first is not None or second is not None) and not matching_intervals:
                raise ValueError(
                    f"Seam {seam_id!r} has no normalized interval metadata to update"
                )

            prev_intervals = copy.deepcopy(session.context.seam_intervals)
            prev_seams = copy.deepcopy(session.assembly.seams)
            panels_by_id = {p.panel_id: p for p in session.assembly.panels}

            try:
                if delete:
                    session.context.seam_intervals = [
                        sp for sp in session.context.seam_intervals if sp.seam_id != seam_id
                    ]
                    session.assembly.seams = [
                        s for s in session.assembly.seams if s.seam_id != seam_id
                    ]
                else:
                    group_keys_to_sync = {
                        sp.group_key
                        for sp in matching_intervals
                        if sp.group_key is not None
                    }
                    updated_first_seg: Optional[int] = None
                    updated_second_seg: Optional[int] = None
                    updated_first_dir: Optional[bool] = None
                    updated_second_dir: Optional[bool] = None

                    for sp in matching_intervals:
                        if first is not None:
                            s1, e1, d1 = _parse_endpoint_interval_update(
                                first,
                                "first",
                                current_direction=sp.first.direction,
                                require_nonzero_span=False,
                            )
                            sp.first.start_param = s1
                            sp.first.end_param = e1
                            sp.first.direction = d1
                            sp.first.validate()
                            if not sp.first.is_internal and sp.first.panel_id in panels_by_id:
                                cur_seg_a = matching_seams[0].segment_a if matching_seams else 0
                                updated_first_seg = _resolve_segment_for_interval(
                                    panels_by_id[sp.first.panel_id],
                                    session.context,
                                    s1,
                                    e1,
                                    fallback_segment=cur_seg_a,
                                )

                        if second is not None:
                            s2, e2, d2 = _parse_endpoint_interval_update(
                                second,
                                "second",
                                current_direction=sp.second.direction,
                                require_nonzero_span=False,
                            )
                            sp.second.start_param = s2
                            sp.second.end_param = e2
                            sp.second.direction = d2
                            sp.second.validate()
                            if not sp.second.is_internal and sp.second.panel_id in panels_by_id:
                                cur_seg_b = matching_seams[0].segment_b if matching_seams else 0
                                updated_second_seg = _resolve_segment_for_interval(
                                    panels_by_id[sp.second.panel_id],
                                    session.context,
                                    s2,
                                    e2,
                                    fallback_segment=cur_seg_b,
                                )

                        if flip_first_direction:
                            old_s, old_e = sp.first.start_param, sp.first.end_param
                            sp.first.direction = not sp.first.direction
                            sp.first.start_param, sp.first.end_param = old_e, old_s
                            sp.first.validate()
                        if flip_second_direction:
                            old_s, old_e = sp.second.start_param, sp.second.end_param
                            sp.second.direction = not sp.second.direction
                            sp.second.start_param, sp.second.end_param = old_e, old_s
                            sp.second.validate()

                        updated_first_dir = sp.first.direction
                        updated_second_dir = sp.second.direction

                        if fold_angle is not None:
                            sp.fold.angle = fold_angle
                        if fold_strength is not None:
                            sp.fold.strength = fold_strength
                        if is_turned is not None:
                            sp.fold.is_turned = is_turned
                        sp.fold.validate()
                        if (
                            first is not None
                            or second is not None
                            or flip_first_direction
                            or flip_second_direction
                            or fold_angle is not None
                            or fold_strength is not None
                            or is_turned is not None
                        ):
                            sp.confidence = 1.0
                        sp.validate()

                    # Sync FoldSpec across grouped pairs so CLO SeamLinePairGroupList FoldData reflects edit
                    if group_keys_to_sync and (
                        fold_angle is not None
                        or fold_strength is not None
                        or is_turned is not None
                    ):
                        for sp in session.context.seam_intervals:
                            if sp.group_key in group_keys_to_sync:
                                if fold_angle is not None:
                                    sp.fold.angle = fold_angle
                                if fold_strength is not None:
                                    sp.fold.strength = fold_strength
                                if is_turned is not None:
                                    sp.fold.is_turned = is_turned
                                sp.fold.validate()

                    for seam in matching_seams:
                        if updated_first_dir is not None:
                            seam.direction_a = updated_first_dir
                        elif flip_first_direction:
                            seam.direction_a = not seam.direction_a

                        if updated_second_dir is not None:
                            seam.direction_b = updated_second_dir
                        elif flip_second_direction:
                            seam.direction_b = not seam.direction_b

                        if updated_first_seg is not None:
                            seam.segment_a = updated_first_seg
                        if updated_second_seg is not None:
                            seam.segment_b = updated_second_seg

                        if (
                            first is not None
                            or second is not None
                            or flip_first_direction
                            or flip_second_direction
                            or fold_angle is not None
                            or fold_strength is not None
                            or is_turned is not None
                        ):
                            seam.confidence = 1.0
                        seam.validate()

                session.assembly.validate()
                session.context.validate()
                self._refresh_report_and_view(session)
                session.feedback_count = self.get_feedback_count()
                session.history.append(
                    {
                        "timestamp": session.updated_at,
                        "action": "delete_seam" if delete else "update_seam",
                        "seam_id": seam_id,
                        "changes": {
                            "first": dict(first) if first is not None else None,
                            "second": dict(second) if second is not None else None,
                            "flip_first_direction": flip_first_direction,
                            "flip_second_direction": flip_second_direction,
                            "fold_angle": fold_angle,
                            "fold_strength": fold_strength,
                            "is_turned": is_turned,
                            "delete": delete,
                        },
                    }
                )
                self._persist_session(session)
            except Exception:
                session.context.seam_intervals = prev_intervals
                session.assembly.seams = prev_seams
                raise

            return session

    def add_seam(
        self,
        session_id: str,
        *,
        first: Mapping[str, Any],
        second: Mapping[str, Any],
        name: Optional[str] = None,
        fold_angle: int = 180,
        fold_strength: int = 5,
        is_turned: bool = False,
    ) -> Tuple[WorkbenchSession, str]:
        """
        Create a new outer boundary seam (`is_internal=False`) connecting two intervals,
        syncing `SeamPair` and `SeamIntervalPair`, re-validating and re-emitting CLO PatternJSON.
        """
        sid = self._validate_session_id(session_id)
        if not isinstance(first, Mapping):
            raise ValueError("first must be a JSON object")
        if not isinstance(second, Mapping):
            raise ValueError("second must be a JSON object")

        allowed_ep_keys = {"panel_id", "start_param", "end_param", "direction"}
        for side_lbl, ep in (("first", first), ("second", second)):
            unknown_ep = set(ep.keys()) - allowed_ep_keys
            if unknown_ep:
                raise ValueError(f"Unsupported {side_lbl} fields: {sorted(unknown_ep)}")
            if not isinstance(ep.get("panel_id"), str) or not str(ep.get("panel_id")).strip():
                raise ValueError(f"{side_lbl}.panel_id must be a non-empty string")

        panel_a_id = str(first["panel_id"]).strip()
        panel_b_id = str(second["panel_id"]).strip()

        s1, e1, d1 = _parse_endpoint_interval_update(
            {k: v for k, v in first.items() if k != "panel_id"},
            "first",
            require_nonzero_span=True,
        )
        s2, e2, d2 = _parse_endpoint_interval_update(
            {k: v for k, v in second.items() if k != "panel_id"},
            "second",
            require_nonzero_span=True,
        )

        fold_angle_int = _validate_int_param(fold_angle, "fold_angle", min_val=0, max_val=360)
        fold_strength_int = _validate_int_param(fold_strength, "fold_strength", min_val=1, max_val=10)
        if not isinstance(is_turned, bool):
            raise ValueError("is_turned must be a boolean")

        clean_name: Optional[str] = None
        if name is not None:
            if not isinstance(name, str):
                raise ValueError("name must be a string or null")
            stripped = name.strip()
            if len(stripped) > 200:
                raise ValueError("name must be at most 200 characters")
            clean_name = stripped or None

        if panel_a_id == panel_b_id:
            a0, a1 = min(s1, e1), max(s1, e1)
            b0, b1 = min(s2, e2), max(s2, e2)
            if min(a1, b1) - max(a0, b0) > 1e-6:
                raise ValueError(
                    f"Cannot create self-overlapping seam interval on panel {panel_a_id!r}"
                )

        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")

            panels_by_id = {p.panel_id: p for p in session.assembly.panels}
            if panel_a_id not in panels_by_id:
                raise PanelNotFoundError(f"Unknown panel_id {panel_a_id!r} in session {sid!r}")
            if panel_b_id not in panels_by_id:
                raise PanelNotFoundError(f"Unknown panel_id {panel_b_id!r} in session {sid!r}")

            prev_intervals = copy.deepcopy(session.context.seam_intervals)
            prev_seams = copy.deepcopy(session.assembly.seams)

            try:
                existing_ids = {s.seam_id for s in session.assembly.seams} | {
                    sp.seam_id for sp in session.context.seam_intervals
                }
                seam_id = f"manual_seam_{uuid.uuid4().hex[:6]}"
                while seam_id in existing_ids:
                    seam_id = f"manual_seam_{uuid.uuid4().hex[:6]}"

                panel_a = panels_by_id[panel_a_id]
                panel_b = panels_by_id[panel_b_id]
                seg_a = _resolve_segment_for_interval(panel_a, session.context, s1, e1, fallback_segment=0)
                seg_b = _resolve_segment_for_interval(panel_b, session.context, s2, e2, fallback_segment=0)

                clo_a = session.context.panel_clo_ids.get(panel_a_id) or panel_a_id
                clo_b = session.context.panel_clo_ids.get(panel_b_id) or panel_b_id

                new_seam_pair = SeamPair(
                    seam_id=seam_id,
                    panel_a=panel_a_id,
                    segment_a=seg_a,
                    panel_b=panel_b_id,
                    segment_b=seg_b,
                    direction_a=d1,
                    direction_b=d2,
                    seam_type="outline_outline",
                    confidence=1.0,
                    evidence=["human_added"],
                )
                new_interval_pair = SeamIntervalPair(
                    seam_id=seam_id,
                    first=NormalizedInterval(
                        panel_id=panel_a_id,
                        start_param=s1,
                        end_param=e1,
                        direction=d1,
                        shape_id=clo_a,
                        is_internal=False,
                        inner_shape_index=None,
                    ),
                    second=NormalizedInterval(
                        panel_id=panel_b_id,
                        start_param=s2,
                        end_param=e2,
                        direction=d2,
                        shape_id=clo_b,
                        is_internal=False,
                        inner_shape_index=None,
                    ),
                    fold=FoldSpec(
                        angle=fold_angle_int,
                        strength=fold_strength_int,
                        is_turned=is_turned,
                    ),
                    name=clean_name or seam_id,
                    group_key=None,
                    confidence=1.0,
                    evidence=["human_added"],
                )

                session.assembly.seams.append(new_seam_pair)
                session.context.seam_intervals.append(new_interval_pair)
                session.assembly.validate()
                session.context.validate()
                self._refresh_report_and_view(session)
                session.feedback_count = self.get_feedback_count()
                session.history.append(
                    {
                        "timestamp": session.updated_at,
                        "action": "add_seam",
                        "seam_id": seam_id,
                        "changes": {
                            "first": {"panel_id": panel_a_id, "start_param": s1, "end_param": e1, "direction": d1},
                            "second": {"panel_id": panel_b_id, "start_param": s2, "end_param": e2, "direction": d2},
                            "fold_angle": fold_angle_int,
                            "fold_strength": fold_strength_int,
                            "is_turned": is_turned,
                        },
                    }
                )
                self._persist_session(session)
            except Exception:
                session.context.seam_intervals = prev_intervals
                session.assembly.seams = prev_seams
                raise

            return session, seam_id

    def preview_3d(
        self,
        session_id: str,
        *,
        num_steps: int = 24,
        gravity_enabled: bool = True,
    ) -> Dict[str, Any]:
        """Run the Phase 6 vectorized 3D XPBD pre-drape simulation for a session."""
        sid = self._validate_session_id(session_id)
        steps_int = _validate_int_param(num_steps, "num_steps", min_val=0, max_val=200)
        if not isinstance(gravity_enabled, bool):
            raise ValueError("gravity_enabled must be a boolean")

        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")
            assembly_snap = copy.deepcopy(session.assembly)
            context_snap = copy.deepcopy(session.context)
            revision = int(session.revision)
            seams_view = list(session.view.get("seams") or [])

        try:
            from core_engine.physics import DrapeSimConfig, simulate_garment_drape
        except ImportError as exc:
            raise RuntimeError(
                "3D XPBD pre-drape simulator (core_engine.physics.xpbd_drape) is unavailable"
            ) from exc

        cfg = DrapeSimConfig(
            num_steps=steps_int,
            gravity_mm_s2=980.0 if gravity_enabled else 0.0,
        )
        sim_res = simulate_garment_drape(
            assembly_snap,
            context_snap,
            proxy=self._avatar_proxy,
            config=cfg,
        )
        preview = sim_res.to_preview_dict()

        seam_ui_map: Dict[str, Tuple[str, str]] = {
            str(item.get("seam_id")): (
                str(item.get("tag") or ""),
                str(item.get("color") or ""),
            )
            for item in seams_view
            if item.get("seam_id")
        }
        enriched_seams: List[Dict[str, Any]] = []
        for idx, sd in enumerate(preview.get("seams_3d") or []):
            sd_copy = dict(sd)
            sm_id = str(sd_copy.get("seam_id") or "")
            tag, color = seam_ui_map.get(sm_id, ("", ""))
            if not tag:
                tag = f"S{idx + 1}"
            if not color:
                color = _SEAM_PALETTE_HEX[idx % len(_SEAM_PALETTE_HEX)]
            sd_copy["tag"] = tag
            sd_copy["color"] = color
            enriched_seams.append(sd_copy)

        preview["seams_3d"] = enriched_seams
        preview["session_id"] = sid
        preview["revision"] = revision
        return preview

    def resolve_bridge_dir(self, bridge_dir: Optional[Union[str, Path]] = None) -> Path:
        """Resolve and validate the CLO live-sync bridge directory outside CLO installation."""
        if bridge_dir is not None:
            return _assert_outside_clo_install(bridge_dir, "bridge_dir")
        env_dir = os.environ.get("CLO_AUTOSEW_BRIDGE_DIR")
        if env_dir and env_dir.strip():
            return _assert_outside_clo_install(env_dir.strip(), "CLO_AUTOSEW_BRIDGE_DIR")
        return _assert_outside_clo_install(self._repo_root / "clo_live_sync", "bridge_dir")

    def get_clo_bridge_status(
        self,
        bridge_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Inspect live-sync heartbeat, pending inbox jobs, and processed acknowledgements."""
        bdir = self.resolve_bridge_dir(bridge_dir)
        heartbeat: Optional[Dict[str, Any]] = None
        watcher_active = False

        hb_path = bdir / "heartbeat.json"
        if hb_path.is_file():
            try:
                parsed_hb = json.loads(hb_path.read_text(encoding="utf-8"))
                if isinstance(parsed_hb, dict):
                    heartbeat = parsed_hb
                    hb_dt = _parse_iso_utc(parsed_hb.get("updated_at_utc"))
                    if hb_dt is not None:
                        age_sec = (datetime.now(timezone.utc) - hb_dt).total_seconds()
                        watcher_active = age_sec <= BRIDGE_HEARTBEAT_TTL_SEC
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                heartbeat = None

        inbox_dir = bdir / "inbox"
        pending_jobs = len(list(inbox_dir.glob("*.job.json"))) if inbox_dir.is_dir() else 0

        proc_dir = bdir / "processed"
        ack_files = sorted(proc_dir.glob("*.ack.json")) if proc_dir.is_dir() else []
        processed_jobs = len(ack_files)

        latest_ack: Optional[Dict[str, Any]] = None
        best_key: Optional[Tuple[str, str]] = None
        for af in ack_files:
            try:
                ack_obj = json.loads(af.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(ack_obj, dict):
                continue
            key = (str(ack_obj.get("processed_at_utc") or ""), af.name)
            if best_key is None or key > best_key:
                best_key = key
                latest_ack = ack_obj

        return {
            "bridge_dir": str(bdir),
            "watcher_active": bool(watcher_active),
            "heartbeat": heartbeat,
            "pending_jobs": int(pending_jobs),
            "processed_jobs": int(processed_jobs),
            "latest_ack": latest_ack,
        }

    def push_session_to_clo(
        self,
        session_id: str,
        *,
        bridge_dir: Optional[Union[str, Path]] = None,
        simulate_steps: int = 50,
        allow_append: bool = False,
    ) -> Dict[str, Any]:
        """Atomically enqueue the session's lossless CLO PatternJSON into the live-sync inbox."""
        sid = self._validate_session_id(session_id)
        steps_int = _validate_int_param(simulate_steps, "simulate_steps", min_val=0, max_val=10000)
        if not isinstance(allow_append, bool):
            raise ValueError("allow_append must be a boolean")

        bdir = self.resolve_bridge_dir(bridge_dir)
        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")
            source_name = session.source_name
            clo_json, _ = self._adapter.emit(session.assembly, session.context)
            session.clo_json = clo_json

        now_utc = datetime.now(timezone.utc)
        job_id = f"sync_{now_utc.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
        inbox_dir = bdir / "inbox"
        inbox_dir.mkdir(parents=True, exist_ok=True)

        pattern_filename = f"{job_id}.pattern.json"
        pattern_path = inbox_dir / pattern_filename
        job_path = inbox_dir / f"{job_id}.job.json"

        _atomic_write_json(pattern_path, clo_json)
        job_payload = {
            "schema_version": "1.0.0",
            "job_id": job_id,
            "created_at_utc": now_utc.isoformat(),
            "session_id": sid,
            "source_name": source_name,
            "pattern_json_filename": pattern_filename,
            "simulate_steps": steps_int,
            "allow_append": allow_append,
        }
        _atomic_write_json(job_path, job_payload)

        return {
            "status": "queued",
            "job_id": job_id,
            "session_id": sid,
            "bridge_dir": str(bdir),
            "pattern_json_path": str(pattern_path),
            "job_json_path": str(job_path),
        }

    def export_clo_json(
        self,
        session_id: str,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Return (and optionally write) the latest lossless CLO PatternJSON for `session_id`.
        """
        sid = self._validate_session_id(session_id)
        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")
            clo_json, _ = self._adapter.emit(session.assembly, session.context)
            session.clo_json = clo_json
            if output_path is not None:
                out_p = Path(output_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(
                    json.dumps(clo_json, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return copy.deepcopy(clo_json)

    def repair_session(self, session_id: str) -> WorkbenchSession:
        """
        Run pre-drape 3D physics auto-repair on the active session, preserving the
        original `before_score` and appending any new repairs to `repairs_applied`.
        """
        sid = self._validate_session_id(session_id)
        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")

            prev_assembly = copy.deepcopy(session.assembly)
            prev_context = copy.deepcopy(session.context)
            prev_report = copy.deepcopy(session.report)

            try:
                before_audit, after_audit = auto_repair_assembly(
                    session.assembly,
                    session.context,
                    proxy=self._avatar_proxy,
                )
                prev_pa = prev_report.get("physics_audit") or {}
                orig_before_score = (
                    round(float(prev_pa["before_score"]), 4)
                    if "before_score" in prev_pa
                    else round(float(before_audit.score), 4)
                )
                existing_repairs = list(prev_pa.get("repairs_applied") or [])
                combined_repairs = existing_repairs + list(after_audit.repairs_applied)

                session.report["physics_audit"] = {
                    "enabled": True,
                    "before_score": orig_before_score,
                    "after_score": round(float(after_audit.score), 4),
                    "passed": bool(after_audit.passed),
                    "repairs_applied": combined_repairs,
                    "remaining_issues": [issue.to_dict() for issue in after_audit.issues],
                }
                session.auto_repair = True
                session.assembly.validate()
                session.context.validate()
                self._refresh_report_and_view(session)
                session.feedback_count = self.get_feedback_count()
                session.history.append(
                    {
                        "timestamp": session.updated_at,
                        "action": "repair_assembly",
                        "repairs_applied": list(after_audit.repairs_applied),
                        "before_score": orig_before_score,
                        "after_score": round(float(after_audit.score), 4),
                    }
                )
                self._persist_session(session)
            except Exception:
                session.assembly = prev_assembly
                session.context = prev_context
                session.report = prev_report
                raise

            return session

    def record_session_feedback(
        self,
        session_id: str,
        *,
        notes: Optional[str] = None,
        feedback_store: Optional[FeedbackStore] = None,
    ) -> FeedbackRecord:
        """
        Diff the session's initial auto-sew state against its current human-edited
        state and append a `FeedbackRecord` to the configured `FeedbackStore`.
        """
        sid = self._validate_session_id(session_id)
        store = feedback_store if feedback_store is not None else self.feedback_store
        if store is None:
            raise ValueError(
                "No FeedbackStore configured on SessionStore; pass feedback_store explicitly"
            )
        with self._lock:
            session = self._sessions.get(sid)
            if session is None:
                raise SessionNotFoundError(f"Unknown session_id: {sid!r}")
            before_assembly = (
                session.initial_assembly
                if session.initial_assembly is not None
                else session.assembly
            )
            before_context = (
                session.initial_context
                if session.initial_context is not None
                else session.context
            )
            record = store.record_correction(
                before_assembly,
                session.assembly,
                before_context,
                session.context,
                source_name=session.source_name,
                notes=notes,
            )
            if store is self.feedback_store:
                session.feedback_count = self.get_feedback_count()
            elif store.jsonl_path.is_file():
                session.feedback_count = len(store.load_records())
            return record


class BatchJobManager:
    """Thread-safe manager for synchronous and background batch pipeline runs."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []

    def start_job(
        self,
        *,
        input_dir: str,
        output_dir: str,
        category: str = "auto",
        mode: Optional[str] = None,
        vlm_provider: Optional[str] = None,
        seam_scorer: Optional[str] = None,
        neural: Optional[bool] = None,
        auto_repair: bool = True,
        recursive: bool = False,
        render_diagnostic: bool = False,
        background: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(input_dir, str) or not input_dir.strip() or "\x00" in input_dir:
            raise ValueError("input_dir must be a non-empty valid directory path")
        in_path = Path(input_dir.strip()).expanduser().resolve()
        if not in_path.exists() or not in_path.is_dir():
            raise ValueError(f"input_dir does not exist or is not a directory: {input_dir!r}")

        if not isinstance(output_dir, str) or not output_dir.strip() or "\x00" in output_dir:
            raise ValueError("output_dir must be a non-empty valid directory path")
        out_path = _assert_outside_clo_install(output_dir.strip(), "output_dir")

        if not isinstance(auto_repair, bool):
            raise ValueError("auto_repair must be a boolean")
        if not isinstance(recursive, bool):
            raise ValueError("recursive must be a boolean")
        if not isinstance(render_diagnostic, bool):
            raise ValueError("render_diagnostic must be a boolean")
        if not isinstance(background, bool):
            raise ValueError("background must be a boolean")

        opts = self._store._validate_pipeline_options(
            category=category,
            vlm_provider=vlm_provider,
            seam_scorer=seam_scorer,
            neural=neural,
            auto_repair=auto_repair,
            mode=mode,
        )

        job_id = f"batch_{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        job: Dict[str, Any] = {
            "job_id": job_id,
            "status": "queued" if background else "running",
            "input_dir": str(in_path),
            "output_dir": str(out_path),
            "category": opts["category"],
            "mode": opts["mode"],
            "vlm_provider": opts["vlm_provider"],
            "seam_scorer": opts["seam_scorer"],
            "neural": bool(opts["neural"]),
            "auto_repair": bool(opts["auto_repair"]),
            "recursive": bool(recursive),
            "render_diagnostic": bool(render_diagnostic),
            "background": bool(background),
            "created_at": now,
            "updated_at": now,
            "summary": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            snapshot = dict(job)

        def _run() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["updated_at"] = _utc_now_iso()
            try:
                from core_engine.batch import run_batch_pipeline

                cfg = self._store.get_config()
                with ollama_env_context(cfg, enabled=(opts["vlm_provider"] == "ollama")):
                    summary = run_batch_pipeline(
                        in_path,
                        out_path,
                        garment_category=opts["category"],
                        vlm_provider=opts["vlm_provider"],
                        seam_scorer=opts["seam_scorer"],
                        recursive=recursive,
                        render_diagnostic=render_diagnostic,
                        auto_repair=opts["auto_repair"],
                        arrangement_list_path=self._store.arrangement_list_path,
                    )
                with self._lock:
                    self._jobs[job_id]["status"] = "succeeded"
                    self._jobs[job_id]["summary"] = summary
                    self._jobs[job_id]["updated_at"] = _utc_now_iso()
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
                    self._jobs[job_id]["updated_at"] = _utc_now_iso()

        if background:
            t = threading.Thread(target=_run, name=f"autosew-batch-{job_id}", daemon=True)
            t.start()
            return snapshot

        _run()
        return self.get_job(job_id) or snapshot

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job is not None else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(self._jobs[jid]) for jid in reversed(self._order) if jid in self._jobs]
