"""
Semantic-aware seam matching, shell/lining isolation, dart & self-seam pairing,
1:N composite chain DP matching, direction alignment, and FoldData assignment
(Milestone 3).
"""

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from core_engine.geometry.curves import ContourParam, build_panel_contour
from core_engine.geometry.features import (
    ContourAnchor,
    DartFeature,
    extract_dart_features,
    extract_panel_anchors,
)
from core_engine.geometry.segmentation import (
    BoundaryInterval,
    dp_match_intervals,
    segment_panel_boundaries,
)
from core_engine.ir import (
    AssemblyContext,
    FoldSpec,
    GarmentAssembly,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
)


@dataclass
class _TaggedEdge:
    panel: PanelIR
    contour: ContourParam
    interval: BoundaryInterval
    edge_role: str
    mid_x: float
    mid_y: float
    rel_x: float
    rel_y: float


@dataclass
class _PanelAnalysis:
    panel: PanelIR
    contour: ContourParam
    anchors: List[ContourAnchor]
    boundaries: List[BoundaryInterval]
    sub_boundaries: List[BoundaryInterval]
    darts: List[DartFeature]
    tagged_edges: List[_TaggedEdge]
    is_lining: bool


def _interval_endpoints_and_mid(
    contour: ContourParam, iv: BoundaryInterval
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    p0 = contour.param_to_point(iv.start_param)
    p1 = contour.param_to_point(iv.end_param)
    if iv.wraps_origin:
        span = (1.0 - iv.start_param) + iv.end_param
        mid_p = (iv.start_param + 0.5 * span) % 1.0
    else:
        mid_p = 0.5 * (iv.start_param + iv.end_param)
    pm = contour.param_to_point(mid_p)
    return (p0, p1, pm)


def _interval_overlaps_dart(
    iv: BoundaryInterval,
    darts: Sequence[DartFeature],
    tol: float = 1e-4,
) -> bool:
    for d in darts:
        if d.kind != "boundary":
            continue
        for leg_s, leg_e in (d.leg_a, d.leg_b):
            lo, hi = min(leg_s, leg_e), max(leg_s, leg_e)
            iv_lo, iv_hi = min(iv.start_param, iv.end_param), max(iv.start_param, iv.end_param)
            if not iv.wraps_origin and abs(iv_lo - lo) <= tol and abs(iv_hi - hi) <= tol:
                return True
            if not iv.wraps_origin and iv_lo >= lo - tol and iv_hi <= hi + tol and (hi - lo) > 1e-5:
                return True
    return False


def _tag_panel_edges(
    panel: PanelIR,
    contour: ContourParam,
    boundaries: Sequence[BoundaryInterval],
    darts: Sequence[DartFeature],
) -> List[_TaggedEdge]:
    if not boundaries or len(contour.points) == 0:
        return []

    xs = contour.points[:, 0]
    ys = contour.points[:, 1]
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_y, max_y = float(np.min(ys)), float(np.max(ys))
    w = max(1e-3, max_x - min_x)
    h = max(1e-3, max_y - min_y)
    role = panel.semantic_role

    # Filter out boundary-cut V-dart legs from outer seam matching
    non_dart_ivs = [iv for iv in boundaries if not _interval_overlaps_dart(iv, darts)]
    if not non_dart_ivs:
        return []

    raw_items: List[Tuple[BoundaryInterval, float, float, float, float, float, float]] = []
    for iv in non_dart_ivs:
        (x0, y0), (x1, y1), (mx, my) = _interval_endpoints_and_mid(contour, iv)
        rx = (mx - min_x) / w
        ry = (my - min_y) / h
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        raw_items.append((iv, mx, my, rx, ry, dx, dy))

    tagged: List[_TaggedEdge] = []

    if role in (
        "bodice_front",
        "bodice_back",
        "dress_front",
        "dress_back",
        "yoke_front",
        "yoke_back",
        "lining_front",
        "lining_back",
    ):
        # Identify neckline/top, hem/bottom, side_left/side_right, armhole_left/right, shoulder_left/right
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            is_horiz = dx >= 1.15 * dy
            is_vert = dy >= 1.15 * dx

            if ry <= 0.16 and is_horiz:
                erole = "hem"
            elif ry >= 0.72 and 0.28 <= rx <= 0.72 and (is_horiz or iv.mean_curvature < -0.001 or dx > 0.22 * w):
                erole = "neckline"
            elif ry >= 0.78 and (0.14 <= rx <= 0.45 or 0.55 <= rx <= 0.86) and dx >= 0.8 * dy and len(raw_items) >= 6:
                erole = "shoulder_left" if rx < 0.5 else "shoulder_right"
            elif 0.42 <= ry <= 0.88 and (rx < 0.35 or rx > 0.65) and (
                iv.mean_curvature < -0.0015 or (len(raw_items) >= 6 and ry >= 0.48)
            ):
                erole = "armhole_left" if rx < 0.5 else "armhole_right"
            elif rx <= 0.32 and (is_vert or ry < 0.65):
                erole = "side_left"
            elif rx >= 0.68 and (is_vert or ry < 0.65):
                erole = "side_right"
            elif ry >= 0.75:
                erole = "neckline"
            elif ry <= 0.25:
                erole = "hem"
            else:
                erole = "side_left" if rx < 0.5 else "side_right"

            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role in ("sleeve_left", "sleeve_right"):
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry <= 0.14 and dx >= dy:
                erole = "sleeve_hem"
            elif ry >= 0.52 and (0.18 <= rx <= 0.82 or iv.mean_curvature > 0.0005 or dx >= dy):
                erole = "sleeve_cap"
            elif rx < 0.5:
                erole = "sleeve_underarm_left"
            else:
                erole = "sleeve_underarm_right"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role in ("cuff_left", "cuff_right"):
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry >= 0.70 and dx >= dy:
                erole = "cuff_attach"
            elif ry <= 0.30 and dx >= dy:
                erole = "cuff_hem"
            elif rx < 0.5:
                erole = "cuff_end_left"
            else:
                erole = "cuff_end_right"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role in ("collar", "collar_stand", "facing"):
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry <= 0.42 and dx >= 1.2 * dy:
                erole = "collar_attach"
            elif ry >= 0.58 and dx >= 1.2 * dy:
                erole = "collar_outer"
            elif rx < 0.5:
                erole = "collar_end_left"
            else:
                erole = "collar_end_right"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role == "waistband":
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry <= 0.42 and dx >= 1.2 * dy:
                erole = "waistband_attach"
            elif ry >= 0.58 and dx >= 1.2 * dy:
                erole = "waistband_top"
            elif rx < 0.5:
                erole = "waistband_end_left"
            else:
                erole = "waistband_end_right"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role.startswith("pant_"):
        # Determine which side (rx < 0.5 or rx > 0.5) has the crotch protrusion:
        # Compare extreme x in upper-mid (0.50..0.85) vs ankle (0.0..0.25)
        upper_pts = contour.points[(contour.points[:, 1] >= min_y + 0.50 * h) & (contour.points[:, 1] <= min_y + 0.85 * h)]
        lower_pts = contour.points[(contour.points[:, 1] >= min_y) & (contour.points[:, 1] <= min_y + 0.25 * h)]
        crotch_on_right = True
        if len(upper_pts) > 0 and len(lower_pts) > 0:
            right_ext = float(np.max(upper_pts[:, 0])) - float(np.max(lower_pts[:, 0]))
            left_ext = float(np.min(lower_pts[:, 0])) - float(np.min(upper_pts[:, 0]))
            crotch_on_right = right_ext >= left_ext

        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry >= 0.82 and dx >= dy:
                erole = "waist"
            elif ry <= 0.14 and dx >= dy:
                erole = "hem"
            else:
                on_crotch_side = (rx >= 0.5) if crotch_on_right else (rx < 0.5)
                if on_crotch_side:
                    if ry >= 0.52 or dy < 0.55 * h:
                        # Upper curved crotch rise vs lower inseam
                        if ry >= 0.55:
                            erole = "crotch_rise"
                        else:
                            erole = "inseam"
                    else:
                        erole = "inseam"
                else:
                    erole = "outseam"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role in ("skirt_front", "skirt_back", "dress_skirt_front", "dress_skirt_back"):
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry >= 0.78 and dx >= dy:
                erole = "waist"
            elif ry <= 0.20 and dx >= dy:
                erole = "hem"
            elif rx < 0.5:
                erole = "side_left"
            else:
                erole = "side_right"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    elif role == "hood":
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry <= 0.22 and dx >= dy:
                erole = "hood_neck"
            elif rx >= 0.65:
                erole = "hood_crown"
            else:
                erole = "hood_face"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    else:
        for iv, mx, my, rx, ry, dx, dy in raw_items:
            if ry >= 0.75 and dx >= dy:
                erole = "top"
            elif ry <= 0.25 and dx >= dy:
                erole = "bottom"
            elif rx < 0.5:
                erole = "side_left"
            else:
                erole = "side_right"
            tagged.append(_TaggedEdge(panel, contour, iv, erole, mx, my, rx, ry))

    return tagged


def _subdivide_interval_by_weights(
    iv: BoundaryInterval,
    contour: ContourParam,
    weights: Sequence[float],
    anchors: Sequence[ContourAnchor],
) -> List[BoundaryInterval]:
    """
    Subdivide a single `BoundaryInterval` into `len(weights)` proportional
    sub-intervals (snapping interior splits to nearby notches/extremum anchors
    within 12 mm if available).
    """
    if len(weights) <= 1:
        return [iv]
    tot_w = sum(max(1e-3, float(w)) for w in weights)
    if tot_w <= 1e-6 or iv.wraps_origin:
        return [iv]

    span = iv.end_param - iv.start_param
    if span <= 1e-9:
        return [iv]

    split_params: List[float] = [iv.start_param]
    acc = 0.0
    candidate_anchors = [
        a.param
        for a in anchors
        if a.kind in ("notch", "curvature_extremum")
        and iv.start_param + 1e-4 < a.param < iv.end_param - 1e-4
    ]
    for w in weights[:-1]:
        acc += max(1e-3, float(w))
        target_p = iv.start_param + span * (acc / tot_w)
        # Snap to anchor if within 15 mm
        best_p = target_p
        best_dist = 15.0
        for ap in candidate_anchors:
            d_mm = abs(ap - target_p) * contour.total_length_mm
            if d_mm < best_dist:
                best_dist = d_mm
                best_p = ap
        if best_p > split_params[-1] + 1e-5 and best_p < iv.end_param - 1e-5:
            split_params.append(best_p)
        else:
            split_params.append(target_p)
    split_params.append(iv.end_param)

    sub_ivs: List[BoundaryInterval] = []
    for k in range(len(split_params) - 1):
        sp = split_params[k]
        ep = split_params[k + 1]
        sub_ivs.append(
            BoundaryInterval(
                panel_id=iv.panel_id,
                start_param=sp,
                end_param=ep,
                length_mm=contour.interval_length_mm(sp, ep),
                mean_curvature=contour.mean_signed_curvature(sp, ep),
                notch_params=[np_val for np_val in iv.notch_params if sp - 1e-6 <= np_val <= ep + 1e-6],
                anchors=iv.anchors,
                is_closed_loop=False,
            )
        )
    return sub_ivs


def _resolve_segment_index_for_interval(
    panel: PanelIR,
    contour: ContourParam,
    iv: NormalizedInterval,
    prefer_second_internal: bool = False,
) -> int:
    if iv.is_internal and iv.inner_shape_index is not None:
        matches = [
            s.segment_index
            for s in panel.segments
            if s.is_internal and s.inner_shape_index == iv.inner_shape_index
        ]
        if matches:
            return matches[-1] if (prefer_second_internal and len(matches) > 1) else matches[0]
        internal_any = [s.segment_index for s in panel.segments if s.is_internal]
        if internal_any:
            return internal_any[0]

    lo = min(iv.start_param, iv.end_param)
    hi = max(iv.start_param, iv.end_param)
    best_seg = 0
    best_overlap = -1.0
    for seg_idx, (s0, s1) in contour.segment_param_ranges.items():
        ov = min(hi, s1) - max(lo, s0)
        if ov > best_overlap:
            best_overlap = ov
            best_seg = seg_idx
    if best_overlap > 1e-9:
        return best_seg

    mid_p = 0.5 * (iv.start_param + iv.end_param)
    px, py = contour.param_to_point(mid_p)
    _, _, seg_idx = contour.project_point(px, py)
    return seg_idx


def _bipartite_match_edges(
    edges_a: Sequence[_TaggedEdge],
    edges_b: Sequence[_TaggedEdge],
    *,
    max_length_ratio_diff: float = 0.45,
    side_pair_bonus: Optional[Dict[Tuple[str, str], float]] = None,
) -> List[Tuple[_TaggedEdge, _TaggedEdge, float]]:
    if not edges_a or not edges_b:
        return []
    m, n = len(edges_a), len(edges_b)
    cost = np.full((m, n), 1e6, dtype=np.float64)
    for i, ea in enumerate(edges_a):
        for j, eb in enumerate(edges_b):
            la = ea.interval.length_mm
            lb = eb.interval.length_mm
            len_diff = abs(la - lb) / max(la, lb, 1.0)
            if len_diff > max_length_ratio_diff:
                continue
            curv_diff = 0.25 * abs(ea.interval.mean_curvature + eb.interval.mean_curvature)
            notch_diff = 0.30 * abs(len(ea.interval.notch_params) - len(eb.interval.notch_params))
            prior = 0.0
            if side_pair_bonus is not None:
                prior = side_pair_bonus.get((ea.edge_role, eb.edge_role), 0.15)
            cost[i, j] = len_diff + curv_diff + notch_diff + prior

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: List[Tuple[_TaggedEdge, _TaggedEdge, float]] = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < 1e5:
            matched.append((edges_a[r], edges_b[c], float(cost[r, c])))
    return matched


class SeamMatcher:
    """
    Semantic- and geometry-aware seam matcher producing both `SeamPair` entries
    on `GarmentAssembly.seams` and `SeamIntervalPair` entries on `AssemblyContext.seam_intervals`.
    """

    def match_assembly(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        *,
        clear_existing: bool = True,
    ) -> List[SeamIntervalPair]:
        if clear_existing:
            assembly.seams.clear()
            context.seam_intervals.clear()

        analyses: Dict[str, _PanelAnalysis] = {}
        for panel in assembly.panels:
            contour = build_panel_contour(panel, context.panel_curves.get(panel.panel_id))
            anchors = extract_panel_anchors(panel, context)
            internal_shapes = context.panel_internal_shapes.get(panel.panel_id, [])
            darts = extract_dart_features(panel, internal_shapes, contour)
            boundaries = segment_panel_boundaries(
                panel,
                anchors,
                contour,
                include_notches=False,
                include_curvature_extrema=False,
                allow_wraparound=True,
            )
            # If smooth curve produced fewer than 3 macro boundaries (e.g. lens collar / rounded sleeve),
            # re-segment with curvature extrema to separate top vs bottom edges.
            if len(boundaries) < 3 and contour.total_length_mm > 20.0:
                boundaries = segment_panel_boundaries(
                    panel,
                    anchors,
                    contour,
                    include_notches=True,
                    include_curvature_extrema=True,
                    allow_wraparound=True,
                )
            sub_boundaries = segment_panel_boundaries(
                panel,
                anchors,
                contour,
                include_notches=True,
                include_curvature_extrema=False,
                allow_wraparound=False,
            )
            tagged = _tag_panel_edges(panel, contour, boundaries, darts)
            is_lining = panel.semantic_role.startswith("lining")
            analyses[panel.panel_id] = _PanelAnalysis(
                panel=panel,
                contour=contour,
                anchors=anchors,
                boundaries=boundaries,
                sub_boundaries=sub_boundaries,
                darts=darts,
                tagged_edges=tagged,
                is_lining=is_lining,
            )

        seam_counter = 1
        used_intervals: Set[Tuple[str, float, float]] = set()

        def _mark_used(iv: NormalizedInterval) -> None:
            key = (iv.panel_id, round(min(iv.start_param, iv.end_param), 4), round(max(iv.start_param, iv.end_param), 4))
            used_intervals.add(key)

        def _is_edge_used(edge: _TaggedEdge) -> bool:
            key = (
                edge.panel.panel_id,
                round(edge.interval.start_param, 4),
                round(edge.interval.end_param, 4),
            )
            return key in used_intervals

        def _emit_pair(
            first: NormalizedInterval,
            second: NormalizedInterval,
            fold: FoldSpec,
            name: str,
            confidence: float,
            evidence: List[str],
            seam_type: str = "outline_outline",
            group_key: Optional[str] = None,
        ) -> None:
            nonlocal seam_counter
            sid = f"seam_{seam_counter:03d}"
            seam_counter += 1

            pa = analyses[first.panel_id]
            pb = analyses[second.panel_id]
            seg_a = _resolve_segment_index_for_interval(pa.panel, pa.contour, first, prefer_second_internal=False)
            seg_b = _resolve_segment_index_for_interval(
                pb.panel,
                pb.contour,
                second,
                prefer_second_internal=(first.panel_id == second.panel_id and first.is_internal),
            )

            assembly.seams.append(
                SeamPair(
                    seam_id=sid,
                    panel_a=first.panel_id,
                    segment_a=seg_a,
                    inner_shape_a=first.inner_shape_index if first.is_internal else None,
                    panel_b=second.panel_id,
                    segment_b=seg_b,
                    inner_shape_b=second.inner_shape_index if second.is_internal else None,
                    direction_a=first.direction,
                    direction_b=second.direction,
                    seam_type=seam_type,
                    confidence=max(0.0, min(1.0, confidence)),
                    evidence=list(evidence),
                )
            )
            context.seam_intervals.append(
                SeamIntervalPair(
                    seam_id=sid,
                    first=first,
                    second=second,
                    fold=fold,
                    name=name,
                    group_key=group_key,
                    confidence=max(0.0, min(1.0, confidence)),
                    evidence=list(evidence),
                )
            )
            if not first.is_internal:
                _mark_used(first)
            if not second.is_internal:
                _mark_used(second)

        def _emit_dp_match(
            chain_a: Sequence[BoundaryInterval],
            chain_b: Sequence[BoundaryInterval],
            pa: _PanelAnalysis,
            pb: _PanelAnalysis,
            fold: FoldSpec,
            name: str,
            evidence: List[str],
            *,
            self_seam: bool = False,
        ) -> None:
            dir_a = True
            if self_seam:
                dir_b = False
            else:
                dir_b = False if pa.contour.winding_sign == pb.contour.winding_sign else True

            dp_res = dp_match_intervals(
                chain_a,
                chain_b,
                direction_a=dir_a,
                direction_b=dir_b,
            )
            gk = f"{name}_group" if len(dp_res) > 1 else None
            for iv_a, iv_b, cost in dp_res:
                conf = max(0.5, min(0.99, 1.0 - 0.35 * cost))
                _emit_pair(
                    iv_a,
                    iv_b,
                    fold=fold,
                    name=name,
                    confidence=conf,
                    evidence=evidence,
                    seam_type="outline_outline",
                    group_key=gk,
                )

        def _sub_chain_for_edge(pa: _PanelAnalysis, edge: _TaggedEdge) -> List[BoundaryInterval]:
            if edge.interval.wraps_origin:
                return [edge.interval]
            subs = [
                sb
                for sb in pa.sub_boundaries
                if sb.start_param >= edge.interval.start_param - 1e-5
                and sb.end_param <= edge.interval.end_param + 1e-5
            ]
            return subs if subs else [edge.interval]

        flat_fold = FoldSpec(angle=180, strength=5, is_turned=False)
        turned_fold = FoldSpec(angle=0, strength=5, is_turned=False)

        # ------------------------------------------------------------------
        # 1. Darts (Boundary-Cut V-Darts + Internal Darts) across ALL panels
        # ------------------------------------------------------------------
        for pa in analyses.values():
            for d_idx, dart in enumerate(pa.darts):
                raw_pairs = getattr(dart, "leg_pairs", None)
                if raw_pairs:
                    pairs_to_emit = list(raw_pairs)
                elif dart.leg_a_interval is not None and dart.leg_b_interval is not None:
                    pairs_to_emit = [(dart.leg_a_interval, dart.leg_b_interval)]
                else:
                    continue

                seam_type = "outline_outline" if dart.kind == "boundary" else "inner_inner"
                base_name = (
                    f"{pa.panel.panel_id}_boundary_dart_{d_idx}"
                    if dart.kind == "boundary"
                    else f"{pa.panel.panel_id}_internal_dart_{d_idx}"
                )
                ev = (
                    ["boundary_v_dart", f"depth_{dart.depth_mm:.1f}mm"]
                    if dart.kind == "boundary"
                    else ["internal_dart", f"shape_{dart.shape_id}"]
                )
                gk = f"{base_name}_group" if len(pairs_to_emit) > 1 else None
                for iv_a, iv_b in pairs_to_emit:
                    _emit_pair(
                        iv_a,
                        iv_b,
                        fold=turned_fold,
                        name=base_name,
                        confidence=0.95,
                        evidence=ev,
                        seam_type=seam_type,
                        group_key=gk,
                    )

        # ------------------------------------------------------------------
        # 2. Partition Shell vs. Lining Panels
        # ------------------------------------------------------------------
        shell_list = [pa for pa in analyses.values() if not pa.is_lining]
        lining_list = [pa for pa in analyses.values() if pa.is_lining]

        # Helper to match standard front <-> back bodice / dress / lining panels
        def _match_front_back_group(
            fronts: Sequence[_PanelAnalysis],
            backs: Sequence[_PanelAnalysis],
            group_label: str,
        ) -> None:
            if not fronts or not backs:
                return
            # Side seams: front side_left <-> back side_right; front side_right <-> back side_left
            f_sides = [e for pa in fronts for e in pa.tagged_edges if e.edge_role in ("side_left", "side_right") and not _is_edge_used(e)]
            b_sides = [e for pa in backs for e in pa.tagged_edges if e.edge_role in ("side_left", "side_right") and not _is_edge_used(e)]
            side_bonus = {
                ("side_left", "side_right"): 0.0,
                ("side_right", "side_left"): 0.0,
                ("side_left", "side_left"): 0.25,
                ("side_right", "side_right"): 0.25,
            }
            for ea, eb, _ in _bipartite_match_edges(f_sides, b_sides, side_pair_bonus=side_bonus):
                pa, pb = analyses[ea.panel.panel_id], analyses[eb.panel.panel_id]
                _emit_dp_match(
                    _sub_chain_for_edge(pa, ea),
                    _sub_chain_for_edge(pb, eb),
                    pa,
                    pb,
                    flat_fold,
                    f"{group_label}_side_{ea.panel.panel_id}_{eb.panel.panel_id}",
                    [f"{group_label}_side_seam"],
                )

            # Shoulders: front shoulder_left <-> back shoulder_right; front shoulder_right <-> back shoulder_left
            f_sh = [e for pa in fronts for e in pa.tagged_edges if e.edge_role in ("shoulder_left", "shoulder_right") and not _is_edge_used(e)]
            b_sh = [e for pa in backs for e in pa.tagged_edges if e.edge_role in ("shoulder_left", "shoulder_right") and not _is_edge_used(e)]
            # Fallback to `neckline` / `top` if 4-edge rectangular front/back panels have no shoulder_left/right
            if not f_sh and not b_sh:
                f_sh = [e for pa in fronts for e in pa.tagged_edges if e.edge_role in ("neckline", "top") and not _is_edge_used(e)]
                b_sh = [e for pa in backs for e in pa.tagged_edges if e.edge_role in ("neckline", "top") and not _is_edge_used(e)]
                # Only use neckline-as-top fallback if no collar/yoke/hood exists
                has_neck_attach = any(
                    sp.panel.semantic_role in ("collar", "collar_stand", "hood", "facing")
                    for sp in shell_list
                )
                if has_neck_attach:
                    f_sh, b_sh = [], []
            sh_bonus = {
                ("shoulder_left", "shoulder_right"): 0.0,
                ("shoulder_right", "shoulder_left"): 0.0,
                ("shoulder_left", "shoulder_left"): 0.25,
                ("shoulder_right", "shoulder_right"): 0.25,
                ("neckline", "neckline"): 0.0,
                ("top", "top"): 0.0,
            }
            for ea, eb, _ in _bipartite_match_edges(f_sh, b_sh, side_pair_bonus=sh_bonus):
                pa, pb = analyses[ea.panel.panel_id], analyses[eb.panel.panel_id]
                _emit_dp_match(
                    _sub_chain_for_edge(pa, ea),
                    _sub_chain_for_edge(pb, eb),
                    pa,
                    pb,
                    flat_fold,
                    f"{group_label}_shoulder_{ea.panel.panel_id}_{eb.panel.panel_id}",
                    [f"{group_label}_shoulder_seam"],
                )

        # ------------------------------------------------------------------
        # 3. Shell Garment Matching
        # ------------------------------------------------------------------
        by_role: Dict[str, List[_PanelAnalysis]] = {}
        for pa in shell_list:
            by_role.setdefault(pa.panel.semantic_role, []).append(pa)

        bodice_fronts = by_role.get("bodice_front", []) + by_role.get("dress_front", [])
        bodice_backs = by_role.get("bodice_back", []) + by_role.get("dress_back", [])
        _match_front_back_group(bodice_fronts, bodice_backs, "shell_bodice")

        # Yokes: yoke_front <-> yoke_back shoulders, yoke bottom <-> bodice top
        yoke_fronts = by_role.get("yoke_front", [])
        yoke_backs = by_role.get("yoke_back", [])
        _match_front_back_group(yoke_fronts, yoke_backs, "shell_yoke")
        for yf in yoke_fronts:
            yf_bot = [e for e in yf.tagged_edges if e.edge_role == "hem" and not _is_edge_used(e)]
            bf_top = [e for bf in bodice_fronts for e in bf.tagged_edges if e.edge_role in ("neckline", "top") and not _is_edge_used(e)]
            for ea, eb, _ in _bipartite_match_edges(yf_bot, bf_top):
                _emit_dp_match([ea.interval], [eb.interval], yf, analyses[eb.panel.panel_id], flat_fold, "yoke_front_bodice", ["yoke_attach"])
        for yb in yoke_backs:
            yb_bot = [e for e in yb.tagged_edges if e.edge_role == "hem" and not _is_edge_used(e)]
            bb_top = [e for bb in bodice_backs for e in bb.tagged_edges if e.edge_role in ("neckline", "top") and not _is_edge_used(e)]
            for ea, eb, _ in _bipartite_match_edges(yb_bot, bb_top):
                _emit_dp_match([ea.interval], [eb.interval], yb, analyses[eb.panel.panel_id], flat_fold, "yoke_back_bodice", ["yoke_attach"])

        # Skirts (bottoms or 2-piece dresses)
        skirt_fronts = by_role.get("skirt_front", []) + by_role.get("dress_skirt_front", [])
        skirt_backs = by_role.get("skirt_back", []) + by_role.get("dress_skirt_back", [])
        if skirt_fronts and skirt_backs:
            f_sk_sides = [e for pa in skirt_fronts for e in pa.tagged_edges if e.edge_role in ("side_left", "side_right") and not _is_edge_used(e)]
            b_sk_sides = [e for pa in skirt_backs for e in pa.tagged_edges if e.edge_role in ("side_left", "side_right") and not _is_edge_used(e)]
            sk_bonus = {("side_left", "side_right"): 0.0, ("side_right", "side_left"): 0.0}
            for ea, eb, _ in _bipartite_match_edges(f_sk_sides, b_sk_sides, side_pair_bonus=sk_bonus):
                pa, pb = analyses[ea.panel.panel_id], analyses[eb.panel.panel_id]
                _emit_dp_match(
                    _sub_chain_for_edge(pa, ea),
                    _sub_chain_for_edge(pb, eb),
                    pa,
                    pb,
                    flat_fold,
                    f"skirt_side_{ea.panel.panel_id}_{eb.panel.panel_id}",
                    ["skirt_side_seam"],
                )
        elif len(skirt_fronts) == 1 and not skirt_backs:
            # Wrap skirt single-panel self-seam
            sk = skirt_fronts[0]
            sl = [e for e in sk.tagged_edges if e.edge_role == "side_left" and not _is_edge_used(e)]
            sr = [e for e in sk.tagged_edges if e.edge_role == "side_right" and not _is_edge_used(e)]
            for ea, eb, _ in _bipartite_match_edges(sl, sr):
                _emit_dp_match([ea.interval], [eb.interval], sk, sk, flat_fold, "wrap_skirt_self", ["self_seam"], self_seam=True)

        # Two-piece dress: bodice waist (hem) <-> skirt waist (waist)
        if (by_role.get("bodice_front") or by_role.get("bodice_back")) and (skirt_fronts or skirt_backs):
            for bf in by_role.get("bodice_front", []):
                bf_w = [e for e in bf.tagged_edges if e.edge_role == "hem" and not _is_edge_used(e)]
                sf_w = [e for sf in skirt_fronts for e in sf.tagged_edges if e.edge_role == "waist" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(bf_w, sf_w):
                    _emit_dp_match([ea.interval], [eb.interval], bf, analyses[eb.panel.panel_id], flat_fold, "dress_waist_front", ["bodice_to_skirt_waist"])
            for bb in by_role.get("bodice_back", []):
                bb_w = [e for e in bb.tagged_edges if e.edge_role == "hem" and not _is_edge_used(e)]
                sb_w = [e for sb in skirt_backs for e in sb.tagged_edges if e.edge_role == "waist" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(bb_w, sb_w):
                    _emit_dp_match([ea.interval], [eb.interval], bb, analyses[eb.panel.panel_id], flat_fold, "dress_waist_back", ["bodice_to_skirt_waist"])

        # Sleeves: underarm self-seam + 1:N sleeve cap <-> front + back armhole
        for slv_role, arm_front_role, arm_back_role in (
            ("sleeve_left", "armhole_right", "armhole_left"),
            ("sleeve_right", "armhole_left", "armhole_right"),
        ):
            for slv in by_role.get(slv_role, []):
                # Tubular underarm self-seam
                ul = [e for e in slv.tagged_edges if e.edge_role == "sleeve_underarm_left" and not _is_edge_used(e)]
                ur = [e for e in slv.tagged_edges if e.edge_role == "sleeve_underarm_right" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(ul, ur):
                    _emit_dp_match(
                        [ea.interval],
                        [eb.interval],
                        slv,
                        slv,
                        flat_fold,
                        f"{slv.panel.panel_id}_underarm_self",
                        ["sleeve_underarm_self_seam"],
                        self_seam=True,
                    )

                # Sleeve cap <-> front armhole + back armhole (1:N composite chain)
                cap_edges = [e for e in slv.tagged_edges if e.edge_role == "sleeve_cap" and not _is_edge_used(e)]
                f_arm = [e for pa in bodice_fronts for e in pa.tagged_edges if e.edge_role == arm_front_role and not _is_edge_used(e)]
                b_arm = [e for pa in bodice_backs for e in pa.tagged_edges if e.edge_role == arm_back_role and not _is_edge_used(e)]
                # Fallback if armhole side didn't match due to mirror convention
                if not f_arm:
                    f_arm = [e for pa in bodice_fronts for e in pa.tagged_edges if e.edge_role.startswith("armhole_") and not _is_edge_used(e)]
                if not b_arm:
                    b_arm = [e for pa in bodice_backs for e in pa.tagged_edges if e.edge_role.startswith("armhole_") and not _is_edge_used(e)]

                arm_targets = [e for e in (f_arm[:1] + b_arm[:1])]
                if cap_edges and arm_targets:
                    if len(cap_edges) == 1 and len(arm_targets) >= 2:
                        cap_subs = _subdivide_interval_by_weights(
                            cap_edges[0].interval,
                            slv.contour,
                            [t.interval.length_mm for t in arm_targets],
                            slv.anchors,
                        )
                        for sub_cap, arm_edge in zip(cap_subs, arm_targets):
                            _emit_dp_match(
                                [sub_cap],
                                _sub_chain_for_edge(analyses[arm_edge.panel.panel_id], arm_edge),
                                slv,
                                analyses[arm_edge.panel.panel_id],
                                flat_fold,
                                f"{slv.panel.panel_id}_armhole_{arm_edge.panel.panel_id}",
                                ["sleeve_cap_1n_armhole"],
                            )
                    elif len(cap_edges) >= 2 and len(arm_targets) >= 2:
                        for ea, eb, _ in _bipartite_match_edges(cap_edges, arm_targets, max_length_ratio_diff=0.5):
                            _emit_dp_match(
                                [ea.interval],
                                [eb.interval],
                                slv,
                                analyses[eb.panel.panel_id],
                                flat_fold,
                                f"{slv.panel.panel_id}_armhole_{eb.panel.panel_id}",
                                ["sleeve_cap_armhole"],
                            )
                    elif cap_edges and len(arm_targets) == 1:
                        arm_edge = arm_targets[0]
                        _emit_dp_match(
                            [c.interval for c in cap_edges],
                            _sub_chain_for_edge(analyses[arm_edge.panel.panel_id], arm_edge),
                            slv,
                            analyses[arm_edge.panel.panel_id],
                            flat_fold,
                            f"{slv.panel.panel_id}_armhole_{arm_edge.panel.panel_id}",
                            ["sleeve_cap_single_armhole"],
                        )

        # Cuffs: self-seam short ends + cuff_attach <-> sleeve_hem
        for cuff_role, slv_role in (("cuff_left", "sleeve_left"), ("cuff_right", "sleeve_right")):
            for cuff in by_role.get(cuff_role, []):
                cl = [e for e in cuff.tagged_edges if e.edge_role == "cuff_end_left" and not _is_edge_used(e)]
                cr = [e for e in cuff.tagged_edges if e.edge_role == "cuff_end_right" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(cl, cr):
                    _emit_dp_match([ea.interval], [eb.interval], cuff, cuff, flat_fold, f"{cuff.panel.panel_id}_self", ["cuff_tube_self_seam"], self_seam=True)
                c_top = [e for e in cuff.tagged_edges if e.edge_role == "cuff_attach" and not _is_edge_used(e)]
                s_hem = [e for slv in by_role.get(slv_role, []) for e in slv.tagged_edges if e.edge_role == "sleeve_hem" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(c_top, s_hem, max_length_ratio_diff=0.5):
                    _emit_dp_match([ea.interval], [eb.interval], cuff, analyses[eb.panel.panel_id], turned_fold, f"{cuff.panel.panel_id}_to_{eb.panel.panel_id}", ["cuff_sleeve_hem"])

        # Collar / Collar Stand / Facing <-> Front + Back Neckline (1:N composite chain)
        neck_targets: List[_TaggedEdge] = []
        for pa in bodice_fronts + bodice_backs + yoke_fronts + yoke_backs:
            neck_targets.extend(
                e for e in pa.tagged_edges if e.edge_role == "neckline" and not _is_edge_used(e)
            )

        collar_stands = by_role.get("collar_stand", [])
        collars = by_role.get("collar", [])
        if collar_stands and collars:
            # Collar attaches to collar_stand; collar_stand attaches to neckline
            for col in collars:
                c_att = [e for e in col.tagged_edges if e.edge_role == "collar_attach" and not _is_edge_used(e)]
                cs_top = [e for cs in collar_stands for e in cs.tagged_edges if e.edge_role == "collar_outer" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(c_att, cs_top, max_length_ratio_diff=0.45):
                    _emit_dp_match([ea.interval], [eb.interval], col, analyses[eb.panel.panel_id], turned_fold, "collar_to_stand", ["collar_stand_join"])
            neck_attachers = collar_stands
        else:
            neck_attachers = collars

        for col in neck_attachers:
            att_edges = [e for e in col.tagged_edges if e.edge_role == "collar_attach" and not _is_edge_used(e)]
            if not att_edges or not neck_targets:
                continue
            if len(att_edges) == 1 and len(neck_targets) >= 2:
                sub_cols = _subdivide_interval_by_weights(
                    att_edges[0].interval,
                    col.contour,
                    [nt.interval.length_mm for nt in neck_targets],
                    col.anchors,
                )
                for sc, nt in zip(sub_cols, neck_targets):
                    _emit_dp_match(
                        [sc],
                        _sub_chain_for_edge(analyses[nt.panel.panel_id], nt),
                        col,
                        analyses[nt.panel.panel_id],
                        turned_fold,
                        f"{col.panel.panel_id}_neck_{nt.panel.panel_id}",
                        ["collar_1n_neckline"],
                    )
            else:
                for ea, eb, _ in _bipartite_match_edges(att_edges, neck_targets, max_length_ratio_diff=0.6):
                    _emit_dp_match(
                        [ea.interval],
                        _sub_chain_for_edge(analyses[eb.panel.panel_id], eb),
                        col,
                        analyses[eb.panel.panel_id],
                        turned_fold,
                        f"{col.panel.panel_id}_neck_{eb.panel.panel_id}",
                        ["collar_neckline"],
                    )

        # Facing <-> remaining neckline
        for fac in by_role.get("facing", []):
            f_att = [e for e in fac.tagged_edges if e.edge_role == "collar_attach" and not _is_edge_used(e)]
            rem_neck = [nt for nt in neck_targets if not _is_edge_used(nt)]
            if f_att and rem_neck:
                if len(f_att) == 1 and len(rem_neck) >= 2:
                    sub_fs = _subdivide_interval_by_weights(
                        f_att[0].interval,
                        fac.contour,
                        [nt.interval.length_mm for nt in rem_neck],
                        fac.anchors,
                    )
                    for sf, nt in zip(sub_fs, rem_neck):
                        _emit_dp_match([sf], [nt.interval], fac, analyses[nt.panel.panel_id], turned_fold, f"facing_{nt.panel.panel_id}", ["facing_1n_neckline"])
                else:
                    for ea, eb, _ in _bipartite_match_edges(f_att, rem_neck, max_length_ratio_diff=0.5):
                        _emit_dp_match([ea.interval], [eb.interval], fac, analyses[eb.panel.panel_id], turned_fold, f"facing_{eb.panel.panel_id}", ["facing_neckline"])

        # Hood <-> remaining neckline
        for hood in by_role.get("hood", []):
            h_neck = [e for e in hood.tagged_edges if e.edge_role == "hood_neck" and not _is_edge_used(e)]
            rem_neck = [nt for nt in neck_targets if not _is_edge_used(nt)]
            if h_neck and rem_neck:
                for ea, eb, _ in _bipartite_match_edges(h_neck, rem_neck, max_length_ratio_diff=0.6):
                    _emit_dp_match([ea.interval], [eb.interval], hood, analyses[eb.panel.panel_id], flat_fold, f"hood_neck_{eb.panel.panel_id}", ["hood_neckline"])

        # Pants: left/right front <-> back inseam & outseam; center front & center back crotch rise
        for side_tag in ("left", "right"):
            pf_list = by_role.get(f"pant_front_{side_tag}", [])
            pb_list = by_role.get(f"pant_back_{side_tag}", [])
            if pf_list and pb_list:
                pf_in = [e for p in pf_list for e in p.tagged_edges if e.edge_role == "inseam" and not _is_edge_used(e)]
                pb_in = [e for p in pb_list for e in p.tagged_edges if e.edge_role == "inseam" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(pf_in, pb_in):
                    _emit_dp_match([ea.interval], [eb.interval], analyses[ea.panel.panel_id], analyses[eb.panel.panel_id], flat_fold, f"pant_inseam_{side_tag}", ["pant_inseam"])

                pf_out = [e for p in pf_list for e in p.tagged_edges if e.edge_role == "outseam" and not _is_edge_used(e)]
                pb_out = [e for p in pb_list for e in p.tagged_edges if e.edge_role == "outseam" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(pf_out, pb_out):
                    _emit_dp_match([ea.interval], [eb.interval], analyses[ea.panel.panel_id], analyses[eb.panel.panel_id], flat_fold, f"pant_outseam_{side_tag}", ["pant_outseam"])

        # Front crotch rise (pant_front_left <-> pant_front_right) & back crotch rise
        for fb_tag in ("front", "back"):
            pl_list = by_role.get(f"pant_{fb_tag}_left", [])
            pr_list = by_role.get(f"pant_{fb_tag}_right", [])
            if pl_list and pr_list:
                l_cr = [e for p in pl_list for e in p.tagged_edges if e.edge_role == "crotch_rise" and not _is_edge_used(e)]
                r_cr = [e for p in pr_list for e in p.tagged_edges if e.edge_role == "crotch_rise" and not _is_edge_used(e)]
                for ea, eb, _ in _bipartite_match_edges(l_cr, r_cr):
                    _emit_dp_match([ea.interval], [eb.interval], analyses[ea.panel.panel_id], analyses[eb.panel.panel_id], flat_fold, f"pant_{fb_tag}_crotch_rise", ["pant_center_crotch"])

        # Waistband <-> Waist edges (1:N composite chain)
        waist_targets: List[_TaggedEdge] = []
        for pa in (
            by_role.get("pant_front_left", [])
            + by_role.get("pant_front_right", [])
            + by_role.get("pant_back_left", [])
            + by_role.get("pant_back_right", [])
            + skirt_fronts
            + skirt_backs
        ):
            waist_targets.extend(
                e for e in pa.tagged_edges if e.edge_role == "waist" and not _is_edge_used(e)
            )
        for wb in by_role.get("waistband", []):
            wb_att = [e for e in wb.tagged_edges if e.edge_role == "waistband_attach" and not _is_edge_used(e)]
            if not wb_att or not waist_targets:
                continue
            if len(wb_att) == 1 and len(waist_targets) >= 2:
                sub_wbs = _subdivide_interval_by_weights(
                    wb_att[0].interval,
                    wb.contour,
                    [wt.interval.length_mm for wt in waist_targets],
                    wb.anchors,
                )
                for swb, wt in zip(sub_wbs, waist_targets):
                    _emit_dp_match(
                        [swb],
                        _sub_chain_for_edge(analyses[wt.panel.panel_id], wt),
                        wb,
                        analyses[wt.panel.panel_id],
                        turned_fold,
                        f"waistband_{wt.panel.panel_id}",
                        ["waistband_1n_waist"],
                    )
            else:
                for ea, eb, _ in _bipartite_match_edges(wb_att, waist_targets, max_length_ratio_diff=0.6):
                    _emit_dp_match(
                        [ea.interval],
                        [eb.interval],
                        wb,
                        analyses[eb.panel.panel_id],
                        turned_fold,
                        f"waistband_{eb.panel.panel_id}",
                        ["waistband_waist"],
                    )

        # ------------------------------------------------------------------
        # 4. Isolated Lining Group Matching (never cross-stitch lining_front <-> bodice_back)
        # ------------------------------------------------------------------
        lin_fronts = [pa for pa in lining_list if pa.panel.semantic_role == "lining_front"]
        lin_backs = [pa for pa in lining_list if pa.panel.semantic_role == "lining_back"]
        _match_front_back_group(lin_fronts, lin_backs, "lining")

        # Designated same-side neckline lining-to-shell facing attachment (ONLY front<->front and back<->back)
        for lf in lin_fronts:
            lf_neck = [e for e in lf.tagged_edges if e.edge_role == "neckline" and not _is_edge_used(e)]
            bf_neck = [e for bf in bodice_fronts for e in bf.tagged_edges if e.edge_role == "neckline" and not _is_edge_used(e)]
            for ea, eb, _ in _bipartite_match_edges(lf_neck, bf_neck, max_length_ratio_diff=0.35):
                _emit_dp_match([ea.interval], [eb.interval], lf, analyses[eb.panel.panel_id], turned_fold, f"lining_shell_front_neck_{eb.panel.panel_id}", ["lining_front_shell_front_neck"])
        for lb in lin_backs:
            lb_neck = [e for e in lb.tagged_edges if e.edge_role == "neckline" and not _is_edge_used(e)]
            bb_neck = [e for bb in bodice_backs for e in bb.tagged_edges if e.edge_role == "neckline" and not _is_edge_used(e)]
            for ea, eb, _ in _bipartite_match_edges(lb_neck, bb_neck, max_length_ratio_diff=0.35):
                _emit_dp_match([ea.interval], [eb.interval], lb, analyses[eb.panel.panel_id], turned_fold, f"lining_shell_back_neck_{eb.panel.panel_id}", ["lining_back_shell_back_neck"])

        assembly.validate()
        context.validate()
        return list(context.seam_intervals)
