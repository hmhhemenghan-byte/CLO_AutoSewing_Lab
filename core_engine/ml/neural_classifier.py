"""
Phase 4 Runtime ONNX Neural Panel Role Classifier (`core_engine.ml.neural_classifier`).

Provides:
- `CANONICAL_PANEL_ROLES`: 15 canonical garment panel roles aligned with
  `data/arrangement_priors/default_avatar_roles.json`.
- `PANEL_ROLE_FEATURE_NAMES` & `extract_panel_role_features`: deterministic
  48-D pure-geometry panel descriptor shared identically between PyTorch training
  and ONNXRuntime inference (zero train-serve skew, generalizes to obfuscated names).
- `NeuralPanelClassifier(PanelClassifierBackend)`: ONNXRuntime-backed classifier
  loading `models/panel_role.onnx` with optional confidence-based merge/fallback
  to `GeometryRuleClassifier`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from core_engine.geometry.curves import ContourParam, build_panel_contour, signed_area_np
from core_engine.geometry.features import extract_dart_features
from core_engine.ir import AssemblyContext, GarmentAssembly, PanelIR
from core_engine.semantics.classifier import GeometryRuleClassifier
from core_engine.semantics.vlm_interface import (
    PanelClassification,
    PanelClassifierBackend,
)

CANONICAL_PANEL_ROLES: Tuple[str, ...] = (
    "bodice_front",
    "bodice_back",
    "sleeve_left",
    "sleeve_right",
    "collar",
    "cuff_left",
    "cuff_right",
    "waistband",
    "skirt_front",
    "skirt_back",
    "pant_front_left",
    "pant_front_right",
    "pant_back_left",
    "pant_back_right",
    "other",
)

ROLE_TO_INDEX: Dict[str, int] = {r: i for i, r in enumerate(CANONICAL_PANEL_ROLES)}

DEFAULT_PANEL_ROLE_ONNX_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "panel_role.onnx"
)
DEFAULT_PANEL_ROLE_LABELS_PATH: Path = (
    Path(__file__).resolve().parents[2] / "models" / "panel_role_labels.json"
)

PANEL_ROLE_FEATURE_NAMES: Tuple[str, ...] = (
    "log_area_mm2",
    "log_perimeter_mm",
    "log_width_mm",
    "log_height_mm",
    "aspect_wh",
    "log_aspect_wh",
    "fill_ratio",
    "circularity",
    "vertex_count_log",
    "corner_count_log",
    "curve_edge_ratio",
    "dart_count",
    "notch_count",
    "rel_area_to_max",
    "rel_height_to_max",
    "rel_width_to_max",
    "assembly_panel_count_log",
    "top_scoop_ratio",
    "top_center_peak_ratio",
    "armhole_concavity",
    "crotch_hook_score",
    "x_shift_ratio",
    "x_asymmetry_sign",
    "x_mirror_symmetry",
    "y_mirror_symmetry",
    "width_band_0",
    "width_band_1",
    "width_band_2",
    "width_band_3",
    "width_band_4",
    "width_band_5",
    "width_band_6",
    "width_band_7",
    "cx_band_0",
    "cx_band_1",
    "cx_band_2",
    "cx_band_3",
    "cx_band_4",
    "cx_band_5",
    "cx_band_6",
    "cx_band_7",
    "curv_hist_0",
    "curv_hist_1",
    "curv_hist_2",
    "curv_hist_3",
    "curv_hist_4",
    "curv_hist_5",
    "top_vs_bot_width_ratio",
)

PANEL_ROLE_FEATURE_DIM: int = len(PANEL_ROLE_FEATURE_NAMES)  # 48

_PAIRED_ROLE_FAMILIES: Dict[str, str] = {
    "bodice_front": "bodice",
    "bodice_back": "bodice",
    "skirt_front": "skirt",
    "skirt_back": "skirt",
    "sleeve_left": "sleeve",
    "sleeve_right": "sleeve",
    "cuff_left": "cuff",
    "cuff_right": "cuff",
    "pant_front_left": "pant",
    "pant_front_right": "pant",
    "pant_back_left": "pant",
    "pant_back_right": "pant",
}

# Roles that GeometryRuleClassifier detects from strong structural/name evidence
# outside the 15-class head (e.g. lining, pocket, hood, yoke, collar_stand).
_SPECIALIZED_RULE_ROLES = frozenset(
    {
        "lining_front",
        "lining_back",
        "lining_generic",
        "collar_stand",
        "hood",
        "pocket",
        "placket",
        "facing",
        "yoke_front",
        "yoke_back",
        "dress_front",
        "dress_back",
        "dress_skirt_front",
        "dress_skirt_back",
    }
)


def _x_span_at_y_band(pts: np.ndarray, y_lo: float, y_hi: float) -> Tuple[float, float, int]:
    mask = (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)
    cnt = int(np.sum(mask))
    if cnt == 0:
        return (0.0, 0.0, 0)
    sub = pts[mask]
    xmin = float(np.min(sub[:, 0]))
    xmax = float(np.max(sub[:, 0]))
    return (xmax - xmin, 0.5 * (xmin + xmax), cnt)


def _count_sharp_corners(contour: ContourParam, angle_deg_thresh: float = 25.0) -> int:
    pts = contour.points
    if len(pts) < 4:
        return max(0, len(pts))
    poly = pts[:-1] if contour.is_closed else pts
    if len(poly) < 3:
        return len(poly)

    # Subsample slightly to ignore tiny discretization jitter while keeping corners
    diffs = np.diff(np.vstack([poly, poly[:1]]), axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    valid = lens > 1e-4
    if int(np.sum(valid)) < 3:
        return 0
    vecs = diffs[valid] / lens[valid][:, None]
    nxt = np.roll(vecs, -1, axis=0)
    dots = np.clip(np.sum(vecs * nxt, axis=1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    return int(np.sum(angles_deg >= angle_deg_thresh))


def _compute_panel_raw_geom(
    panel: PanelIR,
    context: Optional[AssemblyContext],
) -> Dict[str, Any]:
    ctx = context if context is not None else AssemblyContext()
    spans = ctx.panel_curves.get(panel.panel_id)
    contour = build_panel_contour(panel, spans, samples_per_span=24)
    raw_pts = contour.points
    if len(raw_pts) < 3:
        raw_pts = np.array([(v.x, v.y) for v in panel.vertices], dtype=np.float64)
    if len(raw_pts) == 0:
        raw_pts = np.zeros((3, 2), dtype=np.float64)

    # Uniformly resample contour by arc-length (128 points) so centroid, width/cx
    # bands, and symmetry features are 100% invariant to CAD spline/segment count!
    if contour.total_length_mm > 1e-6 and len(contour.points) >= 3:
        target_arc = np.linspace(0.0, contour.total_length_mm, 128, endpoint=False)
        ux = np.interp(target_arc, contour.cum_arc_mm, contour.points[:, 0])
        uy = np.interp(target_arc, contour.cum_arc_mm, contour.points[:, 1])
        pts = np.column_stack([ux, uy])
    else:
        pts = raw_pts

    min_x = float(np.min(pts[:, 0]))
    max_x = float(np.max(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    max_y = float(np.max(pts[:, 1]))
    width = max(1e-3, max_x - min_x)
    height = max(1e-3, max_y - min_y)

    poly = raw_pts[:-1] if (contour.is_closed and len(raw_pts) > 3) else raw_pts
    area = abs(signed_area_np(poly))
    perim = max(float(contour.total_length_mm), 1e-3)

    return {
        "contour": contour,
        "pts": pts,
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "width": width,
        "height": height,
        "area": area,
        "perim": perim,
    }


def extract_panel_role_features(
    panel: PanelIR,
    context: Optional[AssemblyContext] = None,
    *,
    assembly_max_area: Optional[float] = None,
    assembly_max_height: Optional[float] = None,
    assembly_max_width: Optional[float] = None,
    assembly_panel_count: int = 1,
    _precomputed: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Extract a deterministic 48-D float32 geometric descriptor for `panel`.
    Purely geometric (no panel name dependence), finite, and shared identically
    between PyTorch training and ONNXRuntime inference.
    """
    ctx = context if context is not None else AssemblyContext()
    geom = _precomputed if _precomputed is not None else _compute_panel_raw_geom(panel, ctx)
    contour: ContourParam = geom["contour"]
    pts: np.ndarray = geom["pts"]
    min_x: float = geom["min_x"]
    max_x: float = geom["max_x"]
    min_y: float = geom["min_y"]
    max_y: float = geom["max_y"]
    width: float = geom["width"]
    height: float = geom["height"]
    area: float = geom["area"]
    perim: float = geom["perim"]

    aspect_wh = float(np.clip(width / height, 0.05, 20.0))
    log_aspect_wh = math.log(aspect_wh)
    fill_ratio = float(np.clip(area / max(width * height, 1e-3), 0.0, 1.0))
    circularity = float(np.clip((4.0 * math.pi * area) / (perim * perim + 1e-6), 0.0, 1.0))

    outer_segs = [s for s in panel.segments if not s.is_internal]
    n_verts = max(len(panel.vertices), len(outer_segs))
    vertex_count_log = math.log1p(float(n_verts))
    corner_count_log = math.log1p(float(_count_sharp_corners(contour)))

    # Fraction of outer spans that are curved (chord/arc < 0.99)
    curved_cnt = 0
    total_seg_cnt = max(1, len(outer_segs))
    for seg in outer_segs:
        if seg.segment_index in contour.segment_param_ranges:
            s_p, e_p = contour.segment_param_ranges[seg.segment_index]
            arc_l = contour.interval_length_mm(s_p, e_p)
            p0 = contour.param_to_point(s_p)
            p1 = contour.param_to_point(e_p)
            chord_l = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if arc_l > 1e-3 and (chord_l / arc_l) < 0.99:
                curved_cnt += 1
    curve_edge_ratio = float(curved_cnt) / float(total_seg_cnt)

    internal_shapes = ctx.panel_internal_shapes.get(panel.panel_id, [])
    darts = extract_dart_features(panel, internal_shapes, contour)
    dart_count = min(float(len(darts)), 10.0)
    notch_count = min(float(len(panel.notches)), 10.0)

    max_a = max(float(assembly_max_area) if assembly_max_area is not None else area, area, 1e-3)
    max_h = max(float(assembly_max_height) if assembly_max_height is not None else height, height, 1e-3)
    max_w = max(float(assembly_max_width) if assembly_max_width is not None else width, width, 1e-3)
    rel_area = float(np.clip(area / max_a, 0.0, 1.0))
    rel_height = float(np.clip(height / max_h, 0.0, 1.0))
    rel_width = float(np.clip(width / max_w, 0.0, 1.0))
    panel_count_log = math.log1p(float(max(1, assembly_panel_count)))

    x_center = 0.5 * (min_x + max_x)
    center_mask = np.abs(pts[:, 0] - x_center) <= 0.10 * width
    upper_mask = pts[:, 1] >= min_y + 0.55 * height
    center_upper = pts[center_mask & upper_mask]
    outer_upper = pts[(np.abs(pts[:, 0] - x_center) >= 0.28 * width) & upper_mask]

    if len(center_upper) > 0:
        center_top_y = float(np.max(center_upper[:, 1]))
        top_scoop_ratio = float(np.clip((max_y - center_top_y) / height, 0.0, 1.0))
        if len(outer_upper) > 0:
            outer_top_y = float(np.max(outer_upper[:, 1]))
            top_center_peak_ratio = float(np.clip((center_top_y - outer_top_y) / height, 0.0, 1.0))
        else:
            top_center_peak_ratio = 0.0
    else:
        top_scoop_ratio = 0.0
        top_center_peak_ratio = 0.0

    # Curvature histogram (6 bins) + armhole concavity
    curv_hist = np.zeros(6, dtype=np.float64)
    armhole_concavity = 0.0
    if contour.total_length_mm > 10.0 and len(contour.points) >= 8:
        params, kappa = contour.signed_curvature_samples(smooth_window_mm=10.0)
        if len(kappa) > 0:
            k_arr = np.asarray(kappa, dtype=np.float64)
            edges = np.array([-np.inf, -0.01, -0.002, -0.0003, 0.0003, 0.002, np.inf])
            counts, _ = np.histogram(k_arr, bins=edges)
            curv_hist = counts.astype(np.float64) / float(len(k_arr))

            neg_vals = []
            for p_val, k_val in zip(params, k_arr):
                _, py = contour.param_to_point(float(p_val))
                rel_y = (py - min_y) / height
                if 0.45 <= rel_y <= 0.92 and k_val < -0.0015:
                    neg_vals.append(-float(k_val))
            if neg_vals:
                armhole_concavity = float(np.clip(max(neg_vals) * 50.0, 0.0, 5.0))

    # Crotch hook & X-shift
    hip_w, cx_hip, _ = _x_span_at_y_band(pts, min_y + 0.55 * height, min_y + 0.80 * height)
    ankle_w, cx_ankle, _ = _x_span_at_y_band(pts, min_y + 0.02 * height, min_y + 0.20 * height)
    x_shift_ratio = float(np.clip((cx_hip - cx_ankle) / width, -1.0, 1.0)) if (hip_w > 0 and ankle_w > 0) else 0.0
    aspect_hw = height / width
    crotch_hook_score = 0.0
    if aspect_hw >= 1.15 and ankle_w > 1e-3:
        hip_ankle_ratio = hip_w / ankle_w
        if hip_ankle_ratio >= 1.25 and abs(x_shift_ratio) >= 0.04:
            crotch_hook_score = float(np.clip((hip_ankle_ratio - 1.0) + abs(x_shift_ratio) * 2.0, 0.0, 5.0))
        elif hip_ankle_ratio >= 1.40:
            crotch_hook_score = float(np.clip((hip_ankle_ratio - 1.0) * 0.8, 0.0, 5.0))

    x_asym = float(np.clip((float(np.mean(pts[:, 0])) - x_center) / width, -0.5, 0.5))

    # 8-band horizontal width & center profiles
    width_bands = np.zeros(8, dtype=np.float64)
    cx_bands = np.zeros(8, dtype=np.float64)
    for b in range(8):
        y0 = min_y + (b / 8.0) * height
        y1 = min_y + ((b + 1) / 8.0) * height + (1e-4 if b == 7 else 0.0)
        bw, bcx, cnt = _x_span_at_y_band(pts, y0, y1)
        if cnt > 0:
            width_bands[b] = float(np.clip(bw / width, 0.0, 1.0))
            cx_bands[b] = float(np.clip((bcx - x_center) / width, -0.5, 0.5))

    # X-mirror symmetry (1.0 = perfectly left-right symmetric around bbox center)
    x_mirror_sym = float(np.clip(1.0 - 2.0 * float(np.mean(np.abs(cx_bands))), 0.0, 1.0))
    # Y-mirror symmetry (1.0 = top bands mirror bottom bands)
    y_mirror_sym = float(
        np.clip(1.0 - float(np.mean(np.abs(width_bands - width_bands[::-1]))), 0.0, 1.0)
    )

    w_bot = float(np.mean(width_bands[:2]))
    w_top = float(np.mean(width_bands[-2:]))
    top_vs_bot = float(np.clip((w_top + 0.05) / (w_bot + 0.05), 0.1, 10.0))

    vec = np.array(
        [
            math.log1p(max(area, 0.0)),
            math.log1p(max(perim, 0.0)),
            math.log1p(max(width, 0.0)),
            math.log1p(max(height, 0.0)),
            aspect_wh,
            log_aspect_wh,
            fill_ratio,
            circularity,
            vertex_count_log,
            corner_count_log,
            curve_edge_ratio,
            dart_count,
            notch_count,
            rel_area,
            rel_height,
            rel_width,
            panel_count_log,
            top_scoop_ratio,
            top_center_peak_ratio,
            armhole_concavity,
            crotch_hook_score,
            x_shift_ratio,
            x_asym,
            x_mirror_sym,
            y_mirror_sym,
            *width_bands.tolist(),
            *cx_bands.tolist(),
            *curv_hist.tolist(),
            top_vs_bot,
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    assert vec.shape == (PANEL_ROLE_FEATURE_DIM,)
    return vec


def extract_assembly_panel_role_features(
    assembly: GarmentAssembly,
    context: Optional[AssemblyContext] = None,
) -> np.ndarray:
    """Extract an `(N, 48)` float32 feature matrix for all panels in `assembly`."""
    if not assembly.panels:
        return np.zeros((0, PANEL_ROLE_FEATURE_DIM), dtype=np.float32)

    ctx = context if context is not None else AssemblyContext()
    geoms = [_compute_panel_raw_geom(p, ctx) for p in assembly.panels]
    max_area = max((g["area"] for g in geoms), default=1.0)
    max_height = max((g["height"] for g in geoms), default=1.0)
    max_width = max((g["width"] for g in geoms), default=1.0)
    n_panels = len(assembly.panels)

    rows = [
        extract_panel_role_features(
            panel,
            ctx,
            assembly_max_area=max_area,
            assembly_max_height=max_height,
            assembly_max_width=max_width,
            assembly_panel_count=n_panels,
            _precomputed=g,
        )
        for panel, g in zip(assembly.panels, geoms)
    ]
    return np.stack(rows, axis=0).astype(np.float32, copy=False)


def _infer_side_from_role(role: str) -> str:
    if role.endswith("_left"):
        return "left"
    if role.endswith("_right"):
        return "right"
    if role in (
        "bodice_front",
        "bodice_back",
        "collar",
        "waistband",
        "skirt_front",
        "skirt_back",
    ):
        return "center"
    return "unknown"


def _infer_category_from_roles(roles: Sequence[str], explicit_category: str) -> str:
    if explicit_category in ("top", "bottom", "dress", "outerwear"):
        return explicit_category
    role_set = set(roles)
    if any(r.startswith("pant_") for r in role_set):
        return "bottom"
    has_bodice = any(r.startswith("bodice_") or r.startswith("sleeve_") for r in role_set)
    has_skirt = any(r.startswith("skirt_") for r in role_set)
    if has_bodice and has_skirt:
        return "dress"
    if has_skirt:
        return "bottom"
    if has_bodice or "collar" in role_set or "cuff_left" in role_set or "cuff_right" in role_set:
        return "top"
    if "waistband" in role_set:
        return "bottom"
    return "other"


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


class NeuralPanelClassifier(PanelClassifierBackend):
    """
    ONNXRuntime-backed neural panel role classifier (`models/panel_role.onnx`)
    plugging directly into `apply_semantics_and_matching`.

    Gracefully merges or falls back to `GeometryRuleClassifier` when:
    - ONNX weights are missing (if `fallback_to_rules=True`),
    - neural confidence is below `confidence_threshold`,
    - neural model predicts `"other"` while `GeometryRuleClassifier` has a
      high-confidence specific role, or
    - `GeometryRuleClassifier` identifies a specialized structural role outside
      the 15-class head (e.g. lining, pocket, hood, collar_stand).
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        *,
        labels_path: Optional[Union[str, Path]] = None,
        session: Optional[Any] = None,
        labels: Optional[Sequence[str]] = None,
        providers: Optional[Sequence[str]] = None,
        confidence_threshold: float = 0.50,
        use_rule_fallback: bool = True,
        fallback_to_rules_if_missing: bool = True,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.use_rule_fallback = bool(use_rule_fallback)
        self.fallback_to_rules_if_missing = bool(fallback_to_rules_if_missing)
        self._rule_classifier = GeometryRuleClassifier()
        self._session: Optional[Any] = None
        self._input_name: Optional[str] = None
        self._output_name: Optional[str] = None
        self.model_path: Optional[Path] = None
        self.using_onnx: bool = False
        self.last_probabilities: Dict[str, Dict[str, float]] = {}
        self.last_latency_ms: float = 0.0

        # Resolve class labels
        if labels is not None:
            self.labels: Tuple[str, ...] = tuple(str(x) for x in labels)
        else:
            lbl_path = (
                Path(labels_path)
                if labels_path is not None
                else DEFAULT_PANEL_ROLE_LABELS_PATH
            )
            if lbl_path.is_file():
                raw_lbl = json.loads(lbl_path.read_text(encoding="utf-8"))
                if isinstance(raw_lbl, Mapping) and "labels" in raw_lbl:
                    self.labels = tuple(str(x) for x in raw_lbl["labels"])
                elif isinstance(raw_lbl, list):
                    self.labels = tuple(str(x) for x in raw_lbl)
                else:
                    self.labels = CANONICAL_PANEL_ROLES
            else:
                self.labels = CANONICAL_PANEL_ROLES

        if session is not None:
            for attr in ("get_inputs", "get_outputs", "run"):
                if not hasattr(session, attr):
                    raise TypeError(f"Injected session missing required method {attr!r}")
            self._session = session
            self._input_name = session.get_inputs()[0].name
            self._output_name = session.get_outputs()[0].name
            self.using_onnx = True
        else:
            resolved_path = (
                Path(model_path)
                if model_path is not None
                else DEFAULT_PANEL_ROLE_ONNX_PATH
            )
            self.model_path = resolved_path
            if resolved_path.is_file():
                import onnxruntime as ort

                prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
                self._session = ort.InferenceSession(str(resolved_path), providers=prov)
                self._input_name = self._session.get_inputs()[0].name
                self._output_name = self._session.get_outputs()[0].name
                self.using_onnx = True
            elif not self.fallback_to_rules_if_missing:
                raise FileNotFoundError(
                    f"NeuralPanelClassifier ONNX model not found: {resolved_path}"
                )

    def predict_probabilities(
        self,
        assembly: GarmentAssembly,
        context: Optional[AssemblyContext] = None,
    ) -> np.ndarray:
        """Return `(N, num_classes)` float64 calibrated class probabilities in `[0, 1]`."""
        if not assembly.panels:
            return np.zeros((0, len(self.labels)), dtype=np.float64)
        if self._session is None or self._input_name is None or self._output_name is None:
            raise RuntimeError("ONNX session is not loaded")

        feats = extract_assembly_panel_role_features(assembly, context)
        t0 = time.perf_counter()
        raw_out = self._session.run([self._output_name], {self._input_name: feats})
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        arr = np.asarray(raw_out[0], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != len(assembly.panels):
            raise ValueError(
                f"Expected panel role output shape {(len(assembly.panels), len(self.labels))}, got {arr.shape}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("PanelRoleNet ONNX output contains NaN or Inf values")

        # Handle either probabilities (already in [0, 1] summing to ~1) or raw logits
        row_sums = np.sum(arr, axis=1)
        is_prob = (
            float(np.min(arr)) >= -1e-4
            and float(np.max(arr)) <= 1.0 + 1e-4
            and bool(np.all(np.abs(row_sums - 1.0) <= 1e-2))
        )
        probs = np.clip(arr, 0.0, 1.0) if is_prob else _softmax_rows(arr)
        return probs

    def classify_panels(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        sheet_image: Optional[Any] = None,
    ) -> Dict[str, PanelClassification]:
        if not assembly.panels:
            return {}

        if not self.using_onnx or self._session is None:
            rule_res = self._rule_classifier.classify_panels(assembly, context, sheet_image=sheet_image)
            for res in rule_res.values():
                res.rationale = ["neural_fallback_missing_weights"] + list(res.rationale)
            return rule_res

        probs = self.predict_probabilities(assembly, context)
        rule_res = (
            self._rule_classifier.classify_panels(assembly, context, sheet_image=sheet_image)
            if self.use_rule_fallback
            else {}
        )

        # Store probability distributions for diagnostics/tests
        self.last_probabilities = {}
        raw_roles: List[str] = []
        raw_confs: List[float] = []
        for idx, panel in enumerate(assembly.panels):
            row = probs[idx]
            self.last_probabilities[panel.panel_id] = {
                lbl: float(row[j]) for j, lbl in enumerate(self.labels) if j < len(row)
            }
            best_idx = int(np.argmax(row))
            best_role = self.labels[best_idx] if best_idx < len(self.labels) else "other"
            best_conf = float(np.clip(row[best_idx], 0.0, 1.0))
            raw_roles.append(best_role)
            raw_confs.append(best_conf)

        inferred_cat = _infer_category_from_roles(raw_roles, assembly.metadata.garment_category)
        role_counts: Dict[str, int] = {}
        for rr in raw_roles:
            role_counts[rr] = role_counts.get(rr, 0) + 1

        results: Dict[str, PanelClassification] = {}
        for idx, panel in enumerate(assembly.panels):
            pid = panel.panel_id
            n_role = raw_roles[idx]
            n_conf = raw_confs[idx]
            r_cls = rule_res.get(pid)

            use_rule = False
            merge_reason: Optional[str] = None
            if self.use_rule_fallback and r_cls is not None:
                if r_cls.semantic_role in _SPECIALIZED_RULE_ROLES and r_cls.confidence >= 0.80:
                    use_rule = True
                    merge_reason = f"rule_specialized:{r_cls.semantic_role}"
                elif n_conf < self.confidence_threshold and r_cls.semantic_role != "unknown":
                    use_rule = True
                    merge_reason = f"low_neural_conf:{n_conf:.3f}<{self.confidence_threshold:.2f}"
                elif n_role == "other" and r_cls.semantic_role != "unknown" and r_cls.confidence >= 0.75:
                    use_rule = True
                    merge_reason = f"neural_other_rule_override:{r_cls.semantic_role}"
                elif (
                    role_counts.get(n_role, 0) > 1
                    and n_role in _PAIRED_ROLE_FAMILIES
                    and r_cls.semantic_role != n_role
                    and _PAIRED_ROLE_FAMILIES.get(r_cls.semantic_role) == _PAIRED_ROLE_FAMILIES[n_role]
                    and r_cls.confidence >= 0.70
                ):
                    use_rule = True
                    merge_reason = f"twin_collision_disambig:{n_role}->{r_cls.semantic_role}"

            if use_rule and r_cls is not None:
                results[pid] = PanelClassification(
                    panel_id=pid,
                    semantic_role=r_cls.semantic_role,
                    side=r_cls.side,
                    confidence=r_cls.confidence,
                    garment_category_hint=r_cls.garment_category_hint or inferred_cat,
                    rationale=[
                        f"neural_onnx_pred:{n_role}:{n_conf:.3f}",
                        merge_reason or "rule_fallback",
                        *r_cls.rationale,
                    ],
                )
            else:
                side = _infer_side_from_role(n_role)
                if side == "unknown" and r_cls is not None and r_cls.side != "unknown":
                    side = r_cls.side
                cat_hint = inferred_cat if inferred_cat != "other" else (
                    r_cls.garment_category_hint if r_cls is not None else None
                )
                results[pid] = PanelClassification(
                    panel_id=pid,
                    semantic_role=n_role,
                    side=side,
                    confidence=n_conf,
                    garment_category_hint=cat_hint,
                    rationale=[f"neural_onnx:{n_role}:{n_conf:.3f}"],
                )

        if assembly.metadata.garment_category == "other":
            final_cat = _infer_category_from_roles(
                [r.semantic_role for r in results.values()],
                "other",
            )
            if final_cat != "other":
                assembly.metadata.garment_category = final_cat

        return results


__all__ = [
    "CANONICAL_PANEL_ROLES",
    "DEFAULT_PANEL_ROLE_LABELS_PATH",
    "DEFAULT_PANEL_ROLE_ONNX_PATH",
    "PANEL_ROLE_FEATURE_DIM",
    "PANEL_ROLE_FEATURE_NAMES",
    "ROLE_TO_INDEX",
    "NeuralPanelClassifier",
    "extract_assembly_panel_role_features",
    "extract_panel_role_features",
]
