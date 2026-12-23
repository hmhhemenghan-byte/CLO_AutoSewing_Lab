"""
Offline geometry + structural-feature + name-hint panel classifier (Milestone 3).

Supports all 3 primary garment categories (`top`/`outerwear`, `bottom`, `dress`)
and disambiguates panels even when panel names are obfuscated (e.g. "Piece_1",
"Panel_A") using area, aspect ratio, width profile, neckline scoop, armhole
concavity, crotch hook asymmetry, mirrored X-symmetry, and shell/lining pairing.
"""

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core_engine.geometry.curves import ContourParam, build_panel_contour
from core_engine.geometry.features import DartFeature, extract_dart_features
from core_engine.ir import (
    AssemblyContext,
    GarmentAssembly,
    PanelIR,
)

from .vlm_interface import PanelClassification, PanelClassifierBackend

_OBFUSCATED_NAME_RE = re.compile(
    r"^(?:piece|panel|pat|part|shape|obj|p)[_\-\s]*\d*[a-z]?$",
    re.IGNORECASE,
)


@dataclass
class _PanelFeatures:
    panel: PanelIR
    index: int
    contour: ContourParam
    pts: np.ndarray
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    width: float
    height: float
    aspect_wh: float
    aspect_hw: float
    area_mm2: float
    fill_ratio: float
    perimeter_mm: float
    w_bot: float
    w_mid: float
    w_upper: float
    w_top: float
    top_scoop_ratio: float
    top_center_peak_ratio: float
    armhole_concavity: float
    crotch_hook_score: float
    x_shift_ratio: float
    x_asymmetry_sign: float
    dart_count: int
    norm_profile: np.ndarray  # normalized width/center profile for shape similarity
    name_tokens: List[str] = field(default_factory=list)
    is_obfuscated_name: bool = False
    is_lining_hint: bool = False
    side_hint: str = "unknown"
    role_hint: Optional[str] = None


def _tokenize_name(name: str) -> List[str]:
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9\u4e00-\u9fff]+", cleaned) if t]
    return tokens


def _parse_name_hints(name: str, panel_id: str) -> Tuple[Optional[str], str, bool, bool]:
    """Return `(role_hint, side_hint, is_lining_hint, is_obfuscated)`."""
    combined = f"{name} {panel_id}".strip()
    is_obf = bool(_OBFUSCATED_NAME_RE.match(name.strip())) and (
        not panel_id or bool(_OBFUSCATED_NAME_RE.match(panel_id.strip()))
    )
    tokens = _tokenize_name(combined)
    joined = " ".join(tokens)
    raw_lower = combined.lower()

    is_lining = any(
        k in tokens or k in raw_lower
        for k in ("lining", "liner", "lin", "里布", "里衬", "衬布", "fodera", "doublure")
    )

    side = "unknown"
    if any(t in ("left", "l", "lt", "左") for t in tokens) or re.search(r"(?:^|[_\-\s])left(?:$|[_\-\s])", raw_lower):
        side = "left"
    elif any(t in ("right", "r", "rt", "右") for t in tokens) or re.search(r"(?:^|[_\-\s])right(?:$|[_\-\s])", raw_lower):
        side = "right"
    elif any(t in ("center", "cf", "cb", "mid") for t in tokens):
        side = "center"

    role: Optional[str] = None
    if is_lining:
        if any(t in ("front", "fr", "f", "前") for t in tokens):
            role = "lining_front"
        elif any(t in ("back", "bk", "b", "后") for t in tokens):
            role = "lining_back"
        else:
            role = "lining_generic"
        return (role, side, True, is_obf)

    if any(t in ("collarstand", "stand") for t in tokens) or ("collar" in tokens and "stand" in tokens):
        role = "collar_stand"
    elif any(t in ("collar", "neckband", "lapel", "领", "领子") for t in tokens):
        role = "collar"
    elif any(t in ("hood", "capuche", "帽") for t in tokens):
        role = "hood"
    elif any(t in ("cuff", "wristband", "袖口") for t in tokens):
        role = "cuff"
    elif any(t in ("waistband", "wb", "belt", "腰头") for t in tokens):
        role = "waistband"
    elif any(t in ("yoke", "过肩", "育克") for t in tokens):
        if any(t in ("front", "fr", "f", "前") for t in tokens):
            role = "yoke_front"
        elif any(t in ("back", "bk", "b", "后") for t in tokens):
            role = "yoke_back"
        else:
            role = "yoke"
    elif any(t in ("pocket", "pkt", "口袋", "贴袋") for t in tokens):
        role = "pocket"
    elif any(t in ("placket", "门襟") for t in tokens):
        role = "placket"
    elif any(t in ("facing", "挂面", "贴边") for t in tokens):
        role = "facing"
    elif any(t in ("sleeve", "slv", "arm", "袖", "袖子") for t in tokens):
        role = "sleeve"
    elif any(t in ("pant", "pants", "trouser", "trousers", "leg", "jean", "jeans", "裤") for t in tokens):
        is_front = any(t in ("front", "fr", "f", "前") for t in tokens)
        is_back = any(t in ("back", "bk", "b", "后") for t in tokens)
        if is_front:
            role = "pant_front"
        elif is_back:
            role = "pant_back"
        else:
            role = "pant"
    elif any(t in ("skirt", "裙", "裙片") for t in tokens):
        if any(t in ("front", "fr", "f", "前") for t in tokens):
            role = "skirt_front"
        elif any(t in ("back", "bk", "b", "后") for t in tokens):
            role = "skirt_back"
        else:
            role = "skirt"
    elif any(t in ("dress", "gown", "连衣裙") for t in tokens):
        if any(t in ("front", "fr", "f", "前") for t in tokens):
            role = "dress_front"
        elif any(t in ("back", "bk", "b", "后") for t in tokens):
            role = "dress_back"
        else:
            role = "dress"
    elif any(t in ("bodice", "torso", "chest", "shirt", "jacket", "coat", "top", "tee", "衣身") for t in tokens):
        if any(t in ("front", "fr", "f", "前") for t in tokens):
            role = "bodice_front"
        elif any(t in ("back", "bk", "b", "后") for t in tokens):
            role = "bodice_back"
        else:
            role = "bodice"
    elif "front" in tokens or "前片" in raw_lower:
        role = "generic_front"
    elif "back" in tokens or "后片" in raw_lower:
        role = "generic_back"

    return (role, side, False, is_obf)


def _x_span_at_y_band(pts: np.ndarray, y_lo: float, y_hi: float) -> Tuple[float, float, float]:
    """Return `(width, x_center, count)` for points within `[y_lo, y_hi]`."""
    mask = (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)
    if not np.any(mask):
        return (0.0, 0.0, 0.0)
    sub = pts[mask]
    xmin = float(np.min(sub[:, 0]))
    xmax = float(np.max(sub[:, 0]))
    return (xmax - xmin, 0.5 * (xmin + xmax), float(len(sub)))


def _compute_panel_features(
    panel: PanelIR,
    index: int,
    context: AssemblyContext,
) -> _PanelFeatures:
    spans = context.panel_curves.get(panel.panel_id)
    contour = build_panel_contour(panel, spans, samples_per_span=24)
    pts = contour.points
    if len(pts) < 3:
        pts = np.array([(v.x, v.y) for v in panel.vertices], dtype=np.float64)
    if len(pts) == 0:
        pts = np.zeros((3, 2), dtype=np.float64)

    min_x = float(np.min(pts[:, 0]))
    max_x = float(np.max(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    max_y = float(np.max(pts[:, 1]))
    width = max(1e-3, max_x - min_x)
    height = max(1e-3, max_y - min_y)
    aspect_wh = width / height
    aspect_hw = height / width

    poly_pts = pts[:-1] if (contour.is_closed and len(pts) > 3) else pts
    x = poly_pts[:, 0]
    y = poly_pts[:, 1]
    area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    fill_ratio = area / max(1e-3, width * height)
    perim = contour.total_length_mm

    w_bot, cx_bot, _ = _x_span_at_y_band(pts, min_y + 0.03 * height, min_y + 0.16 * height)
    w_mid, cx_mid, _ = _x_span_at_y_band(pts, min_y + 0.42 * height, min_y + 0.58 * height)
    w_upper, cx_upper, _ = _x_span_at_y_band(pts, min_y + 0.68 * height, min_y + 0.84 * height)
    w_top, cx_top, _ = _x_span_at_y_band(pts, min_y + 0.88 * height, max_y + 1e-3)

    # Top-center neckline scoop vs sleeve cap peak
    # Measure highest y in narrow center band (<= 8% width) vs outer upper shoulders (28%-50% width)
    x_center = 0.5 * (min_x + max_x)
    center_mask = np.abs(pts[:, 0] - x_center) <= 0.08 * width
    upper_mask = pts[:, 1] >= min_y + 0.55 * height
    center_upper = pts[center_mask & upper_mask]
    outer_upper_mask = (np.abs(pts[:, 0] - x_center) >= 0.28 * width) & upper_mask
    outer_upper = pts[outer_upper_mask]
    if len(center_upper) > 0:
        center_top_y = float(np.max(center_upper[:, 1]))
        top_scoop_ratio = max(0.0, (max_y - center_top_y) / height)
        if len(outer_upper) > 0:
            outer_top_y = float(np.max(outer_upper[:, 1]))
            top_center_peak_ratio = max(0.0, (center_top_y - outer_top_y) / height)
        else:
            top_center_peak_ratio = 0.0
    else:
        top_scoop_ratio = 0.0
        top_center_peak_ratio = 0.0

    # Armhole concavity: inward indentation in upper-mid contour (curvature < 0 or side narrowing)
    armhole_concavity = 0.0
    if contour.total_length_mm > 10.0 and len(contour.points) >= 8:
        params, kappa = contour.signed_curvature_samples(smooth_window_mm=10.0)
        if len(params) > 0:
            neg_vals = []
            for p_val, k_val in zip(params, kappa):
                _, py = contour.param_to_point(float(p_val))
                rel_y = (py - min_y) / height
                if 0.45 <= rel_y <= 0.92 and k_val < -0.002:
                    neg_vals.append(-float(k_val))
            if neg_vals:
                armhole_concavity = max(neg_vals)

    # Crotch hook score (pants): hip/crotch band markedly wider than ankle OR strong upper-hip protrusion
    hip_w, cx_hip, _ = _x_span_at_y_band(pts, min_y + 0.55 * height, min_y + 0.80 * height)
    ankle_w, cx_ankle, _ = _x_span_at_y_band(pts, min_y + 0.02 * height, min_y + 0.20 * height)
    x_shift_ratio = (cx_hip - cx_ankle) / width if (hip_w > 0 and ankle_w > 0) else 0.0
    crotch_hook_score = 0.0
    if aspect_hw >= 1.2 and ankle_w > 1e-3:
        hip_ankle_ratio = hip_w / ankle_w
        if hip_ankle_ratio >= 1.28 and abs(x_shift_ratio) >= 0.05:
            crotch_hook_score = (hip_ankle_ratio - 1.0) + abs(x_shift_ratio) * 2.0
        elif hip_ankle_ratio >= 1.45:
            crotch_hook_score = (hip_ankle_ratio - 1.0) * 0.8

    # Normalized 12-band horizontal profile for cross-panel shape & mirror comparison
    prof_vals: List[float] = []
    for b in range(10):
        y0 = min_y + (b / 10.0) * height
        y1 = min_y + ((b + 1) / 10.0) * height
        bw, bcx, cnt = _x_span_at_y_band(pts, y0, y1)
        if cnt > 0:
            prof_vals.append(bw / width)
            prof_vals.append((bcx - x_center) / width)
        else:
            prof_vals.append(0.0)
            prof_vals.append(0.0)
    norm_profile = np.asarray(prof_vals, dtype=np.float64)

    # Left/right asymmetry cue from upper/mid centroid vs bounding box center
    mean_x = float(np.mean(pts[:, 0]))
    x_asym = (mean_x - x_center) / width

    internal_shapes = context.panel_internal_shapes.get(panel.panel_id, [])
    darts: List[DartFeature] = extract_dart_features(panel, internal_shapes, contour)

    role_hint, side_hint, is_lining_hint, is_obf = _parse_name_hints(panel.name, panel.panel_id)

    return _PanelFeatures(
        panel=panel,
        index=index,
        contour=contour,
        pts=pts,
        min_x=min_x,
        max_x=max_x,
        min_y=min_y,
        max_y=max_y,
        width=width,
        height=height,
        aspect_wh=aspect_wh,
        aspect_hw=aspect_hw,
        area_mm2=area,
        fill_ratio=fill_ratio,
        perimeter_mm=perim,
        w_bot=w_bot,
        w_mid=w_mid,
        w_upper=w_upper,
        w_top=w_top,
        top_scoop_ratio=top_scoop_ratio,
        top_center_peak_ratio=top_center_peak_ratio,
        armhole_concavity=armhole_concavity,
        crotch_hook_score=crotch_hook_score,
        x_shift_ratio=x_shift_ratio,
        x_asymmetry_sign=x_asym,
        dart_count=len(darts),
        norm_profile=norm_profile,
        name_tokens=_tokenize_name(panel.name),
        is_obfuscated_name=is_obf,
        is_lining_hint=is_lining_hint,
        side_hint=side_hint,
        role_hint=role_hint,
    )


def _profile_similarity(fa: _PanelFeatures, fb: _PanelFeatures, mirror_x: bool = False) -> float:
    """Return distance (lower = more similar) between normalized shape profiles."""
    pa = fa.norm_profile.copy()
    pb = fb.norm_profile.copy()
    if mirror_x:
        # Odd indices are center X offsets; flip sign for X mirror
        pb[1::2] = -pb[1::2]
    ar_diff = abs(fa.aspect_wh - fb.aspect_wh) / max(fa.aspect_wh, fb.aspect_wh, 1.0)
    fill_diff = abs(fa.fill_ratio - fb.fill_ratio)
    prof_diff = float(np.mean(np.abs(pa - pb)))
    return prof_diff + 0.8 * ar_diff + 0.5 * fill_diff


def _is_strip_candidate(f: _PanelFeatures, max_body_area: float) -> bool:
    is_elongated = f.aspect_wh >= 2.6 or f.aspect_hw >= 2.6
    is_small = f.area_mm2 <= 0.35 * max(max_body_area, 1.0)
    return is_elongated and is_small


def _infer_garment_category(
    feats: Sequence[_PanelFeatures], explicit_category: str
) -> str:
    if explicit_category in ("top", "bottom", "dress", "outerwear"):
        return explicit_category

    # Name hints
    has_pant_hint = any(f.role_hint in ("pant", "pant_front", "pant_back") for f in feats)
    if has_pant_hint:
        return "bottom"
    has_dress_hint = any(f.role_hint in ("dress", "dress_front", "dress_back") for f in feats)
    if has_dress_hint:
        return "dress"
    has_skirt_hint = any(f.role_hint in ("skirt", "skirt_front", "skirt_back") for f in feats)
    has_bodice_hint = any(f.role_hint in ("bodice", "bodice_front", "bodice_back") for f in feats)
    if has_skirt_hint and has_bodice_hint:
        return "dress"
    if has_skirt_hint and not has_bodice_hint:
        return "bottom"
    if has_bodice_hint or any(f.role_hint == "sleeve" for f in feats):
        return "top"

    # Pure geometry cues (for obfuscated names)
    if any(f.crotch_hook_score >= 0.35 for f in feats):
        return "bottom"

    max_area = max((f.area_mm2 for f in feats), default=1.0)
    major_panels = [f for f in feats if f.area_mm2 >= 0.35 * max_area and not _is_strip_candidate(f, max_area)]
    has_tall_dress = any(
        f.height >= 680.0 and (f.top_scoop_ratio >= 0.04 or f.armhole_concavity >= 0.002)
        for f in major_panels
    )
    if has_tall_dress:
        return "dress"

    has_bodice_like = any(
        (f.top_scoop_ratio >= 0.05 or f.armhole_concavity >= 0.0025) and f.height < 680.0
        for f in major_panels
    )
    has_skirt_like = any(
        f.w_bot >= f.w_top * 1.12
        and f.w_bot >= f.w_mid * 1.02
        and f.top_center_peak_ratio < 0.06
        and f.top_scoop_ratio < 0.04
        and f.armhole_concavity < 0.0025
        for f in major_panels
    )
    if has_bodice_like and has_skirt_like:
        return "dress"
    if has_skirt_like and not has_bodice_like:
        return "bottom"
    return "top"


class GeometryRuleClassifier(PanelClassifierBackend):
    """
    Offline rule + geometric-feature + relational panel classifier supporting
    `top`/`outerwear`, `bottom`, and `dress` assemblies, including obfuscated names.
    """

    def classify_panels(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        sheet_image: Optional[Any] = None,
    ) -> Dict[str, PanelClassification]:
        if not assembly.panels:
            return {}

        feats = [
            _compute_panel_features(panel, i, context)
            for i, panel in enumerate(assembly.panels)
        ]
        category = _infer_garment_category(feats, assembly.metadata.garment_category)
        if assembly.metadata.garment_category == "other":
            assembly.metadata.garment_category = category

        max_area = max((f.area_mm2 for f in feats), default=1.0)
        results: Dict[str, PanelClassification] = {}
        assigned_roles: Dict[str, Tuple[str, str, float, List[str]]] = {}

        # Step 1: Identify lining panels (explicit hints first, then geometric smaller companions)
        lining_indices: set[int] = set()
        lining_target_side: Dict[int, str] = {}  # index -> "front" | "back" | "unknown"

        for f in feats:
            if f.is_lining_hint:
                lining_indices.add(f.index)
                if f.role_hint == "lining_front":
                    lining_target_side[f.index] = "front"
                elif f.role_hint == "lining_back":
                    lining_target_side[f.index] = "back"
                else:
                    lining_target_side[f.index] = "unknown"

        # Geometric smaller-companion lining detection (when >= 3 major body panels exist
        # and panels are not pant legs or explicitly named shell roles)
        non_strip_major = [
            f
            for f in feats
            if not _is_strip_candidate(f, max_area)
            and f.area_mm2 >= 0.25 * max_area
            and f.crotch_hook_score < 0.30
        ]
        if category != "bottom" and len(non_strip_major) >= 3 and not lining_indices:
            # Candidate companions must have no explicit non-lining shell role_hint and
            # be noticeably smaller (65%-94% area) than a paired shell panel.
            sorted_major = sorted(non_strip_major, key=lambda x: x.area_mm2, reverse=True)
            potential_pairs: List[Tuple[_PanelFeatures, _PanelFeatures, float]] = []
            for shell_f in sorted_major:
                for cand_f in sorted_major:
                    if cand_f.index == shell_f.index or cand_f.role_hint is not None:
                        continue
                    ratio = cand_f.area_mm2 / max(shell_f.area_mm2, 1.0)
                    if 0.65 <= ratio <= 0.94:
                        sim = min(
                            _profile_similarity(shell_f, cand_f, False),
                            _profile_similarity(shell_f, cand_f, True),
                        )
                        scoop_diff = abs(shell_f.top_scoop_ratio - cand_f.top_scoop_ratio)
                        if sim < 0.25 and scoop_diff < 0.04:
                            potential_pairs.append((shell_f, cand_f, sim + 4.0 * scoop_diff))

            # Select 1:1 best shell->lining pairs greedily by lowest cost, ensuring >= 2 shells remain
            potential_pairs.sort(key=lambda item: item[2])
            matched_shells: set[int] = set()
            matched_linings: set[int] = set()
            chosen: List[Tuple[_PanelFeatures, _PanelFeatures]] = []
            for shell_f, cand_f, _ in potential_pairs:
                if shell_f.index in matched_shells or cand_f.index in matched_linings:
                    continue
                if shell_f.index in matched_linings or cand_f.index in matched_shells:
                    continue
                matched_shells.add(shell_f.index)
                matched_linings.add(cand_f.index)
                chosen.append((shell_f, cand_f))

            remaining_major = [f for f in non_strip_major if f.index not in matched_linings]
            if len(remaining_major) >= 2 and chosen:
                for shell_f, lin_f in chosen:
                    lining_indices.add(lin_f.index)
                    lining_target_side[lin_f.index] = f"companion:{shell_f.index}"

        # Step 2: Classify non-lining panels by category
        shell_feats = [f for f in feats if f.index not in lining_indices]

        if category == "bottom":
            self._classify_bottom(shell_feats, max_area, assigned_roles)
        elif category == "dress":
            self._classify_dress(shell_feats, max_area, assigned_roles)
        else:
            self._classify_top(shell_feats, max_area, assigned_roles)

        # Step 3: Assign lining roles (matching shell twin if paired, or scoop depth)
        lining_feats = [f for f in feats if f.index in lining_indices]
        for f in lining_feats:
            hint_tag = lining_target_side.get(f.index, "unknown")
            if hint_tag == "front":
                assigned_roles[f.panel.panel_id] = ("lining_front", f.side_hint, 0.92, ["lining_front_hint"])
            elif hint_tag == "back":
                assigned_roles[f.panel.panel_id] = ("lining_back", f.side_hint, 0.92, ["lining_back_hint"])
            elif hint_tag.startswith("companion:"):
                shell_idx = int(hint_tag.split(":", 1)[1])
                shell_pid = feats[shell_idx].panel.panel_id
                shell_role = assigned_roles.get(shell_pid, ("bodice_front",))[0]
                if "back" in shell_role:
                    assigned_roles[f.panel.panel_id] = (
                        "lining_back",
                        "center",
                        0.85,
                        [f"smaller_companion_of:{shell_pid}"],
                    )
                else:
                    assigned_roles[f.panel.panel_id] = (
                        "lining_front",
                        "center",
                        0.85,
                        [f"smaller_companion_of:{shell_pid}"],
                    )
            else:
                # Disambiguate multiple generic linings by neckline scoop / dart count
                other_linings = [lf for lf in lining_feats if lf.index != f.index]
                if other_linings and f.top_scoop_ratio >= max(o.top_scoop_ratio for o in other_linings):
                    assigned_roles[f.panel.panel_id] = ("lining_front", "center", 0.78, ["lining_deeper_scoop"])
                elif other_linings:
                    assigned_roles[f.panel.panel_id] = ("lining_back", "center", 0.78, ["lining_shallower_scoop"])
                else:
                    assigned_roles[f.panel.panel_id] = ("lining_front", "center", 0.72, ["single_lining_default"])

        for f in feats:
            role, side, conf, rat = assigned_roles.get(
                f.panel.panel_id, ("unknown", f.side_hint, 0.4, ["unclassified"])
            )
            results[f.panel.panel_id] = PanelClassification(
                panel_id=f.panel.panel_id,
                semantic_role=role,
                side=side,
                confidence=conf,
                garment_category_hint=category,
                rationale=rat,
            )

        return results

    def _assign_left_right_pair(
        self,
        pair: List[_PanelFeatures],
        base_role_left: str,
        base_role_right: str,
        assigned: Dict[str, Tuple[str, str, float, List[str]]],
        reason: str,
    ) -> None:
        if len(pair) == 1:
            f = pair[0]
            side = f.side_hint if f.side_hint in ("left", "right") else "left"
            role = base_role_left if side == "left" else base_role_right
            assigned[f.panel.panel_id] = (role, side, 0.84, [reason, f"single_{side}"])
            return

        # Sort candidates using explicit side hint first, then x_asymmetry_sign, then x_shift_ratio, then index
        left_cand: Optional[_PanelFeatures] = next((p for p in pair if p.side_hint == "left"), None)
        right_cand: Optional[_PanelFeatures] = next((p for p in pair if p.side_hint == "right"), None)
        if left_cand is not None and right_cand is not None and left_cand.index != right_cand.index:
            assigned[left_cand.panel.panel_id] = (base_role_left, "left", 0.94, [reason, "name_left"])
            assigned[right_cand.panel.panel_id] = (base_role_right, "right", 0.94, [reason, "name_right"])
            for extra in pair:
                if extra.index not in (left_cand.index, right_cand.index):
                    s = "left" if extra.x_asymmetry_sign <= 0 else "right"
                    r = base_role_left if s == "left" else base_role_right
                    assigned[extra.panel.panel_id] = (r, s, 0.72, [reason, "extra_side"])
            return

        ordered = sorted(
            pair,
            key=lambda p: (
                0 if p.side_hint == "left" else (2 if p.side_hint == "right" else 1),
                p.x_asymmetry_sign,
                p.x_shift_ratio,
                p.index,
            ),
        )
        for idx, f in enumerate(ordered):
            if idx % 2 == 0:
                assigned[f.panel.panel_id] = (base_role_left, "left", 0.86, [reason, "mirror_left"])
            else:
                assigned[f.panel.panel_id] = (base_role_right, "right", 0.86, [reason, "mirror_right"])

    def _assign_front_back_pair(
        self,
        panels: List[_PanelFeatures],
        front_role: str,
        back_role: str,
        assigned: Dict[str, Tuple[str, str, float, List[str]]],
        reason: str,
    ) -> None:
        if not panels:
            return
        if len(panels) == 1:
            f = panels[0]
            if f.role_hint and "back" in f.role_hint:
                assigned[f.panel.panel_id] = (back_role, "center", 0.88, [reason, "single_back_hint"])
            else:
                assigned[f.panel.panel_id] = (front_role, "center", 0.84, [reason, "single_front_default"])
            return

        remaining = list(panels)
        # Honor explicit hints first
        explicit_fronts = [f for f in remaining if f.role_hint and "front" in f.role_hint]
        explicit_backs = [f for f in remaining if f.role_hint and "back" in f.role_hint]
        for f in explicit_fronts:
            assigned[f.panel.panel_id] = (front_role, "center", 0.94, [reason, "front_hint"])
            remaining.remove(f)
        for f in explicit_backs:
            assigned[f.panel.panel_id] = (back_role, "center", 0.94, [reason, "back_hint"])
            remaining.remove(f)

        if not remaining:
            return
        if len(remaining) == 1:
            f = remaining[0]
            role = back_role if len(explicit_fronts) > len(explicit_backs) else front_role
            assigned[f.panel.panel_id] = (role, "center", 0.82, [reason, "complement_pair"])
            return

        # Geometric disambiguation: deeper top scoop -> front; else more darts -> front; else smaller area -> front
        scored = sorted(
            remaining,
            key=lambda f: (f.top_scoop_ratio, f.dart_count * 0.01, -f.area_mm2 * 1e-6),
            reverse=True,
        )
        half = max(1, len(scored) // 2)
        for idx, f in enumerate(scored):
            if idx < half:
                assigned[f.panel.panel_id] = (front_role, "center", 0.86, [reason, "deeper_scoop_front"])
            else:
                assigned[f.panel.panel_id] = (back_role, "center", 0.86, [reason, "shallower_scoop_back"])

    def _classify_strips_and_small(
        self,
        strips: List[_PanelFeatures],
        category: str,
        assigned: Dict[str, Tuple[str, str, float, List[str]]],
    ) -> None:
        cuffs: List[_PanelFeatures] = []
        collars: List[_PanelFeatures] = []
        yokes: List[_PanelFeatures] = []
        for f in strips:
            if f.role_hint == "collar_stand":
                assigned[f.panel.panel_id] = ("collar_stand", "center", 0.95, ["collar_stand_hint"])
            elif f.role_hint == "collar":
                collars.append(f)
            elif f.role_hint == "waistband":
                assigned[f.panel.panel_id] = ("waistband", "center", 0.95, ["waistband_hint"])
            elif f.role_hint == "cuff":
                cuffs.append(f)
            elif f.role_hint == "pocket":
                assigned[f.panel.panel_id] = ("pocket", f.side_hint, 0.92, ["pocket_hint"])
            elif f.role_hint == "placket":
                assigned[f.panel.panel_id] = ("placket", "center", 0.92, ["placket_hint"])
            elif f.role_hint == "facing":
                assigned[f.panel.panel_id] = ("facing", "center", 0.92, ["facing_hint"])
            elif f.role_hint in ("yoke", "yoke_front", "yoke_back"):
                yokes.append(f)
            elif f.aspect_hw >= 2.8 and f.height >= 180.0 and f.width <= 90.0:
                assigned[f.panel.panel_id] = ("placket", "center", 0.78, ["tall_narrow_placket"])
            elif category == "bottom":
                if f.aspect_wh >= 2.5 and f.width >= 260.0:
                    assigned[f.panel.panel_id] = ("waistband", "center", 0.88, ["bottom_long_waistband"])
                else:
                    assigned[f.panel.panel_id] = ("pocket", f.side_hint, 0.80, ["bottom_small_pocket"])
            else:
                # Top or dress small pieces:
                if f.aspect_wh < 1.8 and f.area_mm2 < 28000.0:
                    assigned[f.panel.panel_id] = ("pocket", f.side_hint, 0.78, ["compact_pocket"])
                elif f.aspect_wh >= 2.2 and f.width >= 480.0 and category == "dress":
                    assigned[f.panel.panel_id] = ("waistband", "center", 0.84, ["dress_wide_waistband"])
                elif f.aspect_wh >= 2.0 and 250.0 <= f.width <= 580.0:
                    collars.append(f)
                elif f.aspect_wh >= 1.8 and f.width < 260.0:
                    cuffs.append(f)
                else:
                    assigned[f.panel.panel_id] = ("facing", "center", 0.72, ["small_trim_facing"])

        if collars:
            if len(collars) == 1:
                assigned[collars[0].panel.panel_id] = ("collar", "center", 0.90, ["collar_strip"])
            else:
                collars_sorted = sorted(collars, key=lambda c: c.height, reverse=True)
                assigned[collars_sorted[0].panel.panel_id] = ("collar", "center", 0.90, ["primary_collar"])
                for extra in collars_sorted[1:]:
                    role = "collar_stand" if category == "dress" or extra.role_hint == "collar_stand" else "collar"
                    assigned[extra.panel.panel_id] = (role, "center", 0.84, ["secondary_collar_stand"])

        if cuffs:
            self._assign_left_right_pair(cuffs, "cuff_left", "cuff_right", assigned, "cuff_pair")
        if yokes:
            self._assign_front_back_pair(yokes, "yoke_front", "yoke_back", assigned, "yoke_pair")

    def _classify_top(
        self,
        feats: List[_PanelFeatures],
        max_area: float,
        assigned: Dict[str, Tuple[str, str, float, List[str]]],
    ) -> None:
        strips: List[_PanelFeatures] = []
        sleeves: List[_PanelFeatures] = []
        bodices: List[_PanelFeatures] = []
        hoods: List[_PanelFeatures] = []

        for f in feats:
            if f.role_hint in (
                "collar", "collar_stand", "cuff", "waistband", "pocket", "placket", "facing",
                "yoke", "yoke_front", "yoke_back",
            ):
                strips.append(f)
            elif f.role_hint == "hood":
                hoods.append(f)
            elif f.role_hint == "sleeve":
                sleeves.append(f)
            elif f.role_hint in ("bodice", "bodice_front", "bodice_back"):
                bodices.append(f)
            elif _is_strip_candidate(f, max_area):
                strips.append(f)
            elif f.top_center_peak_ratio >= 0.06 and f.top_scoop_ratio <= 0.03 and f.w_mid > f.w_bot * 1.12:
                # Convex cap peak at top-center + tapered hem -> sleeve
                sleeves.append(f)
            elif (
                f.aspect_hw >= 1.15
                and f.top_scoop_ratio <= 0.025
                and f.armhole_concavity < 0.0025
                and f.area_mm2 <= 0.82 * max_area
                and f.w_upper >= f.w_bot * 1.12
            ):
                sleeves.append(f)
            else:
                bodices.append(f)

        # If obfuscated sleeve pair was missed by peak ratio, detect mirrored pair narrower than bodice
        if not sleeves and len(bodices) >= 4:
            # Find mirrored pair with smaller area or higher top peak
            candidates = sorted(bodices, key=lambda b: (b.top_scoop_ratio, b.area_mm2))
            if len(candidates) >= 2:
                c0, c1 = candidates[0], candidates[1]
                if (
                    abs(c0.area_mm2 - c1.area_mm2) / max(c0.area_mm2, c1.area_mm2, 1.0) < 0.12
                    and c0.top_scoop_ratio < 0.04
                    and c1.top_scoop_ratio < 0.04
                ):
                    sleeves.extend([c0, c1])
                    bodices.remove(c0)
                    bodices.remove(c1)

        self._classify_strips_and_small(strips, "top", assigned)
        for h in hoods:
            assigned[h.panel.panel_id] = ("hood", h.side_hint, 0.90, ["hood_hint"])
        if sleeves:
            self._assign_left_right_pair(sleeves, "sleeve_left", "sleeve_right", assigned, "sleeve_pair")
        if bodices:
            self._assign_front_back_pair(bodices, "bodice_front", "bodice_back", assigned, "bodice_pair")

    def _classify_bottom(
        self,
        feats: List[_PanelFeatures],
        max_area: float,
        assigned: Dict[str, Tuple[str, str, float, List[str]]],
    ) -> None:
        strips: List[_PanelFeatures] = []
        pants: List[_PanelFeatures] = []
        skirts: List[_PanelFeatures] = []

        for f in feats:
            if f.role_hint in ("waistband", "pocket", "facing"):
                strips.append(f)
            elif f.role_hint in ("pant", "pant_front", "pant_back"):
                pants.append(f)
            elif f.role_hint in ("skirt", "skirt_front", "skirt_back"):
                skirts.append(f)
            elif _is_strip_candidate(f, max_area):
                strips.append(f)
            elif f.crotch_hook_score >= 0.30:
                pants.append(f)
            elif f.w_bot >= f.w_top * 1.05 and f.crotch_hook_score < 0.25:
                skirts.append(f)
            else:
                # Default tall bottom panel to pant if any crotch cue exists in assembly, else skirt
                if any(o.crotch_hook_score >= 0.30 or "pant" in (o.role_hint or "") for o in feats):
                    pants.append(f)
                else:
                    skirts.append(f)

        self._classify_strips_and_small(strips, "bottom", assigned)

        if pants:
            # Separate into front vs back (2 front + 2 back, or 1+1)
            front_pants: List[_PanelFeatures] = []
            back_pants: List[_PanelFeatures] = []
            ambig_pants: List[_PanelFeatures] = []

            for f in pants:
                if f.role_hint == "pant_front" or f.role_hint == "generic_front":
                    front_pants.append(f)
                elif f.role_hint == "pant_back" or f.role_hint == "generic_back":
                    back_pants.append(f)
                else:
                    ambig_pants.append(f)

            if ambig_pants:
                # Back pant leg has larger area / wider upper seat / deeper crotch hook than front
                scored = sorted(
                    ambig_pants,
                    key=lambda p: (p.area_mm2, p.w_upper, p.crotch_hook_score),
                    reverse=True,
                )
                n_back = max(1, len(scored) // 2) if len(scored) >= 2 else 0
                for idx, p in enumerate(scored):
                    if idx < n_back:
                        back_pants.append(p)
                    else:
                        front_pants.append(p)

            if front_pants:
                self._assign_left_right_pair(
                    front_pants, "pant_front_left", "pant_front_right", assigned, "pant_front_pair"
                )
            if back_pants:
                self._assign_left_right_pair(
                    back_pants, "pant_back_left", "pant_back_right", assigned, "pant_back_pair"
                )

        if skirts:
            self._assign_front_back_pair(skirts, "skirt_front", "skirt_back", assigned, "skirt_pair")

    def _classify_dress(
        self,
        feats: List[_PanelFeatures],
        max_area: float,
        assigned: Dict[str, Tuple[str, str, float, List[str]]],
    ) -> None:
        strips: List[_PanelFeatures] = []
        sleeves: List[_PanelFeatures] = []
        dresses: List[_PanelFeatures] = []
        bodices: List[_PanelFeatures] = []
        skirts: List[_PanelFeatures] = []

        for f in feats:
            if f.role_hint in (
                "collar", "collar_stand", "cuff", "waistband", "pocket", "placket", "facing",
                "yoke", "yoke_front", "yoke_back",
            ):
                strips.append(f)
            elif f.role_hint == "sleeve":
                sleeves.append(f)
            elif f.role_hint in ("dress", "dress_front", "dress_back"):
                dresses.append(f)
            elif f.role_hint in ("bodice", "bodice_front", "bodice_back"):
                bodices.append(f)
            elif f.role_hint in ("skirt", "skirt_front", "skirt_back"):
                skirts.append(f)
            elif _is_strip_candidate(f, max_area):
                strips.append(f)
            elif f.top_center_peak_ratio >= 0.06 and f.top_scoop_ratio <= 0.03 and f.w_mid > f.w_bot * 1.12:
                sleeves.append(f)
            elif f.height >= 680.0 and (f.top_scoop_ratio >= 0.03 or f.armhole_concavity >= 0.002):
                dresses.append(f)
            elif f.w_bot >= f.w_top * 1.12 and f.top_scoop_ratio < 0.04 and f.armhole_concavity < 0.0025:
                skirts.append(f)
            else:
                bodices.append(f)

        self._classify_strips_and_small(strips, "dress", assigned)
        if sleeves:
            self._assign_left_right_pair(sleeves, "sleeve_left", "sleeve_right", assigned, "dress_sleeve_pair")
        if dresses:
            self._assign_front_back_pair(dresses, "dress_front", "dress_back", assigned, "dress_full_pair")
        if bodices:
            self._assign_front_back_pair(bodices, "bodice_front", "bodice_back", assigned, "dress_bodice_pair")
        if skirts:
            self._assign_front_back_pair(skirts, "skirt_front", "skirt_back", assigned, "dress_skirt_pair")
