"""
Boundary segmentation, wrap-around seam splitting, M:N dynamic programming
interval alignment, and pre-split discrete IR reconstruction.
"""

from dataclasses import dataclass, field
import itertools
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core_engine.ir import (
    EdgeSegment,
    FoldSpec,
    Notch2D,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
    Vertex2D,
)

from .curves import ContourParam
from .features import ContourAnchor


@dataclass
class BoundaryInterval:
    """Macro- or sub-boundary interval along a panel's outer contour `[0.0, 1.0]`."""

    panel_id: str
    start_param: float
    end_param: float
    length_mm: float
    mean_curvature: float
    notch_params: List[float] = field(default_factory=list)
    anchors: Tuple[str, str] = ("corner", "corner")
    is_closed_loop: bool = False

    @property
    def wraps_origin(self) -> bool:
        return (not self.is_closed_loop) and (self.start_param > self.end_param)


def _param_in_interval(p: float, start: float, end: float, wraps: bool, tol: float = 1e-6) -> bool:
    if wraps:
        return p >= start - tol or p <= end + tol
    return start - tol <= p <= end + tol


def segment_panel_boundaries(
    panel: PanelIR,
    anchors: Sequence[ContourAnchor],
    contour: ContourParam,
    *,
    include_curvature_extrema: bool = False,
    include_notches: bool = False,
    allow_wraparound: bool = False,
    min_interval_mm: float = 2.0,
) -> List[BoundaryInterval]:
    """
    Partition `[0.0, 1.0]` at strong structural anchors (`corner`, `dart_mouth`,
    and optionally `notch` / `curvature_extremum`) into sewable `BoundaryInterval`s.

    When `allow_wraparound=False` (default), intervals are cleanly split at `0.0 / 1.0`
    so every emitted interval satisfies `0.0 <= start_param <= end_param <= 1.0`.
    When `allow_wraparound=True`, a macro-boundary that spans `1.0 / 0.0` (when `0.0`
    is not a split anchor) is preserved with `start_param > end_param` for downstream
    `split_wraparound_pair`.
    """
    if contour.total_length_mm <= 1e-6:
        return []

    split_kinds = {"corner", "dart_mouth"}
    if include_curvature_extrema:
        split_kinds.add("curvature_extremum")
    if include_notches:
        split_kinds.add("notch")

    all_notches = sorted(a.param for a in anchors if a.kind == "notch")
    split_anchors = sorted(
        (a for a in anchors if a.kind in split_kinds),
        key=lambda a: a.param,
    )

    # Deduplicate near-identical params (e.g. 0.0 and ~1.0)
    dedup_splits: List[ContourAnchor] = []
    for a in split_anchors:
        if not dedup_splits:
            dedup_splits.append(a)
            continue
        dp = abs(a.param - dedup_splits[-1].param)
        if dp * contour.total_length_mm >= min_interval_mm:
            dedup_splits.append(a)
    if (
        len(dedup_splits) > 1
        and contour.is_closed
        and (1.0 - dedup_splits[-1].param + dedup_splits[0].param) * contour.total_length_mm < min_interval_mm
    ):
        dedup_splits.pop()

    if len(dedup_splits) <= 1:
        kind_lbl = dedup_splits[0].kind if dedup_splits else "closed_loop"
        return [
            BoundaryInterval(
                panel_id=panel.panel_id,
                start_param=0.0,
                end_param=1.0,
                length_mm=contour.total_length_mm,
                mean_curvature=contour.mean_signed_curvature(0.0, 1.0),
                notch_params=list(all_notches),
                anchors=(kind_lbl, kind_lbl),
                is_closed_loop=True,
            )
        ]

    # Build raw anchor pairs around contour
    boundaries: List[BoundaryInterval] = []
    has_origin_split = dedup_splits[0].param * contour.total_length_mm <= min_interval_mm

    if allow_wraparound and contour.is_closed and not has_origin_split:
        n = len(dedup_splits)
        for i in range(n):
            a_s = dedup_splits[i]
            a_e = dedup_splits[(i + 1) % n]
            s_p = a_s.param
            e_p = a_e.param
            wraps = i == n - 1
            length_mm = contour.interval_length_mm(s_p, e_p, wrap=wraps)
            if length_mm < min_interval_mm:
                continue
            mean_k = contour.mean_signed_curvature(s_p, e_p, wrap=wraps)
            n_params = [
                np_val for np_val in all_notches if _param_in_interval(np_val, s_p, e_p, wraps)
            ]
            boundaries.append(
                BoundaryInterval(
                    panel_id=panel.panel_id,
                    start_param=s_p,
                    end_param=e_p,
                    length_mm=length_mm,
                    mean_curvature=mean_k,
                    notch_params=n_params,
                    anchors=(a_s.kind, a_e.kind),
                    is_closed_loop=False,
                )
            )
        return boundaries

    # Non-wrapping partition of [0.0, 1.0]
    split_pts: List[Tuple[float, str]] = []
    if not has_origin_split:
        split_pts.append((0.0, "origin"))
    for idx, a in enumerate(dedup_splits):
        p = 0.0 if (idx == 0 and has_origin_split) else a.param
        split_pts.append((p, a.kind))
    split_pts.append((1.0, split_pts[0][1]))

    for i in range(len(split_pts) - 1):
        s_p, s_kind = split_pts[i]
        e_p, e_kind = split_pts[i + 1]
        if e_p <= s_p:
            continue
        length_mm = contour.interval_length_mm(s_p, e_p)
        if length_mm < min_interval_mm:
            continue
        mean_k = contour.mean_signed_curvature(s_p, e_p)
        n_params = [
            np_val for np_val in all_notches if _param_in_interval(np_val, s_p, e_p, False)
        ]
        boundaries.append(
            BoundaryInterval(
                panel_id=panel.panel_id,
                start_param=s_p,
                end_param=e_p,
                length_mm=length_mm,
                mean_curvature=mean_k,
                notch_params=n_params,
                anchors=(s_kind, e_kind),
                is_closed_loop=False,
            )
        )

    return boundaries


def split_wraparound_pair(
    *,
    seam_id: str,
    wrap_panel_id: str,
    wrap_start_param: float,
    wrap_end_param: float,
    len1_mm: float,
    len2_mm: float,
    other_panel_id: str,
    other_start_param: float,
    other_end_param: float,
    wrap_direction: bool = True,
    other_direction: bool = False,
    fold: Optional[FoldSpec] = None,
    name: Optional[str] = None,
    group_key: Optional[str] = None,
    confidence: float = 1.0,
    evidence: Optional[List[str]] = None,
    wrap_is_first: bool = True,
) -> List[SeamIntervalPair]:
    """
    Split a seam whose wrap-around interval crosses `1.0 / 0.0` into two
    non-wrapping `SeamIntervalPair` entries sharing the same `group_key`.

    For `wrap_direction=True`:
      - Sub-interval 1 on wrap panel is `[a, 1.0]` (length `len1_mm`)
      - Sub-interval 2 on wrap panel is `[0.0, b]` (length `len2_mm`)
      - Opposing interval `[c, d]` is split proportionally at
        `m = c + (d - c) * (L1 / (L1 + L2))`.
    """
    a = max(0.0, min(1.0, float(wrap_start_param)))
    b = max(0.0, min(1.0, float(wrap_end_param)))
    c = max(0.0, min(1.0, float(other_start_param)))
    d = max(0.0, min(1.0, float(other_end_param)))
    l1 = max(0.0, float(len1_mm))
    l2 = max(0.0, float(len2_mm))
    tot = l1 + l2
    frac1 = (l1 / tot) if tot > 1e-9 else 0.5
    frac2 = (l2 / tot) if tot > 1e-9 else 0.5

    fold_spec = fold if fold is not None else FoldSpec(angle=180, strength=5, is_turned=False)
    gk = group_key or f"{seam_id}_wrap"
    ev = list(evidence) if evidence is not None else []

    if wrap_direction:
        w1 = NormalizedInterval(
            panel_id=wrap_panel_id, start_param=a, end_param=1.0, direction=True
        )
        w2 = NormalizedInterval(
            panel_id=wrap_panel_id, start_param=0.0, end_param=b, direction=True
        )
        m = c + (d - c) * frac1
    else:
        w1 = NormalizedInterval(
            panel_id=wrap_panel_id, start_param=b, end_param=0.0, direction=False
        )
        w2 = NormalizedInterval(
            panel_id=wrap_panel_id, start_param=1.0, end_param=a, direction=False
        )
        m = c + (d - c) * frac2

    o1 = NormalizedInterval(
        panel_id=other_panel_id, start_param=c, end_param=m, direction=other_direction
    )
    o2 = NormalizedInterval(
        panel_id=other_panel_id, start_param=m, end_param=d, direction=other_direction
    )

    if wrap_is_first:
        p1 = SeamIntervalPair(
            seam_id=f"{seam_id}_part1",
            first=w1,
            second=o1,
            fold=fold_spec,
            name=name,
            group_key=gk,
            confidence=confidence,
            evidence=ev,
        )
        p2 = SeamIntervalPair(
            seam_id=f"{seam_id}_part2",
            first=w2,
            second=o2,
            fold=fold_spec,
            name=name,
            group_key=gk,
            confidence=confidence,
            evidence=ev,
        )
    else:
        p1 = SeamIntervalPair(
            seam_id=f"{seam_id}_part1",
            first=o1,
            second=w1,
            fold=fold_spec,
            name=name,
            group_key=gk,
            confidence=confidence,
            evidence=ev,
        )
        p2 = SeamIntervalPair(
            seam_id=f"{seam_id}_part2",
            first=o2,
            second=w2,
            fold=fold_spec,
            name=name,
            group_key=gk,
            confidence=confidence,
            evidence=ev,
        )

    return [p1, p2]


def _relative_notch_positions(
    intervals: Sequence[BoundaryInterval],
    reverse_traversal: bool,
    *,
    reverse_list: Optional[bool] = None,
) -> List[float]:
    total_len = sum(iv.length_mm for iv in intervals)
    if total_len <= 1e-9:
        return []
    do_rev_list = reverse_traversal if reverse_list is None else reverse_list
    seq = list(reversed(intervals)) if do_rev_list else list(intervals)
    acc = 0.0
    out: List[float] = []
    for iv in seq:
        for np_val in iv.notch_params:
            if iv.wraps_origin:
                span = (1.0 - iv.start_param) + iv.end_param
                d = (np_val - iv.start_param) if np_val >= iv.start_param else ((1.0 - iv.start_param) + np_val)
                frac = d / max(span, 1e-9)
            else:
                span = iv.end_param - iv.start_param
                frac = (np_val - iv.start_param) / max(span, 1e-9)
            frac = max(0.0, min(1.0, frac))
            if reverse_traversal:
                frac = 1.0 - frac
            out.append((acc + frac * iv.length_mm) / total_len)
        acc += iv.length_mm
    out.sort()
    deduped: List[float] = []
    for p in out:
        if not deduped or abs(p - deduped[-1]) > 1e-4:
            deduped.append(p)
    return deduped


def _notch_mismatch_cost(notches_a: Sequence[float], notches_b: Sequence[float]) -> float:
    na = len(notches_a)
    nb = len(notches_b)
    if na == 0 and nb == 0:
        return 0.0
    count_penalty = float(abs(na - nb))
    if na == 0 or nb == 0:
        return count_penalty
    # Greedy sorted pairing penalty on overlapping count
    k = min(na, nb)
    sa = sorted(notches_a)
    sb = sorted(notches_b)
    if na == nb:
        pos_diff = sum(abs(a - b) for a, b in zip(sa, sb)) / float(k)
    else:
        # Match shorter list to closest distinct elements of longer list
        shorter, longer = (sa, sb) if na < nb else (sb, sa)
        diffs: List[float] = []
        used = set()
        for val in shorter:
            best_j = min((j for j in range(len(longer)) if j not in used), key=lambda j: abs(longer[j] - val))
            used.add(best_j)
            diffs.append(abs(longer[best_j] - val))
        pos_diff = sum(diffs) / float(k)
    return count_penalty + pos_diff


def _merged_chain_cost(
    sub_a: Sequence[BoundaryInterval],
    sub_b: Sequence[BoundaryInterval],
    *,
    w_len: float,
    w_notch: float,
    w_curv: float,
    w_split: float,
    opposite_sense: bool,
    reverse_b: bool,
    pair_cost_fn: Optional[Callable[[Sequence[BoundaryInterval], Sequence[BoundaryInterval]], float]] = None,
    w_neural: float = 0.45,
) -> float:
    len_a = sum(iv.length_mm for iv in sub_a)
    len_b = sum(iv.length_mm for iv in sub_b)
    len_cost = abs(len_a - len_b) / max(len_a, len_b, 1.0)

    notches_a = _relative_notch_positions(sub_a, reverse_traversal=False)
    # When reverse_b=True, seq_b (and hence sub_b) is already in reversed interval order,
    # while each individual BoundaryInterval still stores forward [start_param, end_param].
    notches_b = _relative_notch_positions(
        sub_b,
        reverse_traversal=(opposite_sense or reverse_b),
        reverse_list=(opposite_sense and not reverse_b),
    )
    notch_cost = _notch_mismatch_cost(notches_a, notches_b)

    curv_a = (
        sum(iv.mean_curvature * iv.length_mm for iv in sub_a) / len_a
        if len_a > 1e-9
        else 0.0
    )
    curv_b = (
        sum(iv.mean_curvature * iv.length_mm for iv in sub_b) / len_b
        if len_b > 1e-9
        else 0.0
    )
    curv_cost = abs(curv_a + curv_b)

    split_penalty = float(len(sub_a) + len(sub_b) - 2)
    base_cost = (
        w_len * len_cost
        + w_notch * notch_cost
        + w_curv * curv_cost
        + w_split * split_penalty
    )
    if pair_cost_fn is not None:
        base_cost += float(w_neural) * float(pair_cost_fn(sub_a, sub_b))
    return base_cost


def _chain_to_param_span(
    chain: Sequence[BoundaryInterval],
    reverse_order: bool,
) -> Tuple[str, float, float, float, float, bool]:
    """
    Return `(panel_id, start_param, end_param, len1_mm, len2_mm, wraps)`.
    If `reverse_order` is True, `chain` came from a reversed sequence, so its
    forward parametric span runs from `chain[-1].start_param` to `chain[0].end_param`.
    """
    ordered = list(reversed(chain)) if reverse_order else list(chain)
    panel_id = ordered[0].panel_id
    s = ordered[0].start_param
    e = ordered[-1].end_param
    wraps = False
    l1 = 0.0
    l2 = 0.0
    total = sum(iv.length_mm for iv in ordered)

    if len(ordered) == 1 and ordered[0].is_closed_loop and abs(s - e) <= 1e-9:
        return (panel_id, s, e, 0.0, 0.0, False)

    for k, iv in enumerate(ordered):
        if iv.wraps_origin:
            wraps = True
            span_iv = (1.0 - iv.start_param) + iv.end_param
            before = sum(x.length_mm for x in ordered[:k])
            in_iv_1 = iv.length_mm * ((1.0 - iv.start_param) / span_iv) if span_iv > 1e-9 else iv.length_mm * 0.5
            l1 = before + in_iv_1
            l2 = total - l1
            break
        if k + 1 < len(ordered) and iv.end_param - ordered[k + 1].start_param > 1e-6:
            wraps = True
            l1 = sum(x.length_mm for x in ordered[: k + 1])
            l2 = sum(x.length_mm for x in ordered[k + 1 :])
            break

    return (panel_id, s, e, l1, l2, wraps)


def dp_match_intervals(
    intervals_a: Sequence[BoundaryInterval],
    intervals_b: Sequence[BoundaryInterval],
    *,
    w_len: float = 1.0,
    w_notch: float = 0.35,
    w_curv: float = 0.25,
    w_split: float = 0.15,
    max_merge: int = 3,
    direction_a: bool = True,
    direction_b: bool = False,
    reverse_b: bool = False,
    pair_cost_fn: Optional[Callable[[Sequence[BoundaryInterval], Sequence[BoundaryInterval]], float]] = None,
    w_neural: float = 0.45,
) -> List[Tuple[NormalizedInterval, NormalizedInterval, float]]:
    """
    Optimal monotone M:N dynamic programming alignment between two boundary
    sequences `intervals_a` (length M) and `intervals_b` (length N) supporting
    1:1, M:1, 1:N, and M:N merge/split transitions.

    When `pair_cost_fn` is provided, adds `w_neural * pair_cost_fn(sub_a, sub_b)`
    to each merge/split candidate transition cost.

    Returns non-wrapping `(NormalizedInterval, NormalizedInterval, cost)` tuples.
    Any interval wrapping `1.0 / 0.0` is automatically split into two valid
    non-wrapping pairs via `split_wraparound_pair` semantics.
    """
    seq_a = list(intervals_a)
    seq_b = list(reversed(intervals_b)) if reverse_b else list(intervals_b)
    m = len(seq_a)
    n = len(seq_b)
    if m == 0 or n == 0:
        return []

    max_k = max(1, int(max_merge))
    inf = float("inf")
    dp: List[List[float]] = [[inf] * (n + 1) for _ in range(m + 1)]
    back: List[List[Optional[Tuple[int, int, float]]]] = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0

    opposite_sense = direction_a != direction_b

    for i in range(m):
        for j in range(n):
            if dp[i][j] == inf:
                continue
            for da in range(1, min(max_k, m - i) + 1):
                sub_a = seq_a[i : i + da]
                for db in range(1, min(max_k, n - j) + 1):
                    sub_b = seq_b[j : j + db]
                    step_cost = _merged_chain_cost(
                        sub_a,
                        sub_b,
                        w_len=w_len,
                        w_notch=w_notch,
                        w_curv=w_curv,
                        w_split=w_split,
                        opposite_sense=opposite_sense,
                        reverse_b=reverse_b,
                        pair_cost_fn=pair_cost_fn,
                        w_neural=w_neural,
                    )
                    cand = dp[i][j] + step_cost
                    if cand < dp[i + da][j + db]:
                        dp[i + da][j + db] = cand
                        back[i + da][j + db] = (i, j, step_cost)

    if dp[m][n] == inf:
        # Fallback if max_merge could not cover extreme M/N ratio: allow full-chain alignment
        full_cost = _merged_chain_cost(
            seq_a,
            seq_b,
            w_len=w_len,
            w_notch=w_notch,
            w_curv=w_curv,
            w_split=w_split,
            opposite_sense=opposite_sense,
            reverse_b=reverse_b,
            pair_cost_fn=pair_cost_fn,
            w_neural=w_neural,
        )
        steps = [(0, m, 0, n, full_cost)]
    else:
        steps_rev: List[Tuple[int, int, int, int, float]] = []
        ci, cj = m, n
        while ci > 0 or cj > 0:
            prev = back[ci][cj]
            if prev is None:
                break
            pi, pj, step_cost = prev
            steps_rev.append((pi, ci, pj, cj, step_cost))
            ci, cj = pi, pj
        steps = list(reversed(steps_rev))

    results: List[Tuple[NormalizedInterval, NormalizedInterval, float]] = []
    for i0, i1, j0, j1, step_cost in steps:
        sub_a = seq_a[i0:i1]
        sub_b = seq_b[j0:j1]
        pid_a, sa_fwd, ea_fwd, l1a, l2a, wraps_a = _chain_to_param_span(sub_a, reverse_order=False)
        pid_b, sb_fwd, eb_fwd, l1b, l2b, wraps_b = _chain_to_param_span(sub_b, reverse_order=reverse_b)

        a_start, a_end = (sa_fwd, ea_fwd) if direction_a else (ea_fwd, sa_fwd)
        b_start, b_end = (sb_fwd, eb_fwd) if direction_b else (eb_fwd, sb_fwd)

        if wraps_a and not wraps_b:
            pairs = split_wraparound_pair(
                seam_id="dp_wrap",
                wrap_panel_id=pid_a,
                wrap_start_param=sa_fwd,
                wrap_end_param=ea_fwd,
                len1_mm=l1a,
                len2_mm=l2a,
                other_panel_id=pid_b,
                other_start_param=b_start,
                other_end_param=b_end,
                wrap_direction=direction_a,
                other_direction=direction_b,
                wrap_is_first=True,
            )
            for p in pairs:
                results.append((p.first, p.second, step_cost))
        elif wraps_b and not wraps_a:
            pairs = split_wraparound_pair(
                seam_id="dp_wrap",
                wrap_panel_id=pid_b,
                wrap_start_param=sb_fwd,
                wrap_end_param=eb_fwd,
                len1_mm=l1b,
                len2_mm=l2b,
                other_panel_id=pid_a,
                other_start_param=a_start,
                other_end_param=a_end,
                wrap_direction=direction_b,
                other_direction=direction_a,
                wrap_is_first=False,
            )
            for p in pairs:
                results.append((p.first, p.second, step_cost))
        else:
            if wraps_a and wraps_b:
                # Split both at origin if both wrap simultaneously
                a_start_1, a_end_1 = (sa_fwd, 1.0) if direction_a else (ea_fwd, 0.0)
                a_start_2, a_end_2 = (0.0, ea_fwd) if direction_a else (1.0, sa_fwd)
                b_start_1, b_end_1 = (sb_fwd, 1.0) if direction_b else (eb_fwd, 0.0)
                b_start_2, b_end_2 = (0.0, eb_fwd) if direction_b else (1.0, sb_fwd)
                results.append(
                    (
                        NormalizedInterval(pid_a, a_start_1, a_end_1, direction=direction_a),
                        NormalizedInterval(pid_b, b_start_1, b_end_1, direction=direction_b),
                        step_cost,
                    )
                )
                results.append(
                    (
                        NormalizedInterval(pid_a, a_start_2, a_end_2, direction=direction_a),
                        NormalizedInterval(pid_b, b_start_2, b_end_2, direction=direction_b),
                        step_cost,
                    )
                )
            else:
                results.append(
                    (
                        NormalizedInterval(pid_a, a_start, a_end, direction=direction_a),
                        NormalizedInterval(pid_b, b_start, b_end, direction=direction_b),
                        step_cost,
                    )
                )

    return results


def _unwrapped_interval_offset(
    p: float,
    start_param: float,
    wraps: bool,
) -> float:
    if not wraps:
        return p - start_param
    if p >= start_param - 1e-9:
        return max(0.0, p - start_param)
    return (1.0 - start_param) + p


def _build_subdivision_candidates(
    composite_iv: BoundaryInterval,
    weights: Sequence[float],
    contour: ContourParam,
    anchors: Sequence[ContourAnchor],
    *,
    snap_to_anchors: bool = True,
    snap_tol_mm: float = 15.0,
) -> List[Tuple[float, float, bool]]:
    """
    Generate ordered `(raw_start_param, raw_end_param, wraps_k)` spans along
    `composite_iv` (handling `wraps_origin=True` via unwrapped offset space).
    """
    wraps = composite_iv.wraps_origin
    span = (
        (1.0 - composite_iv.start_param) + composite_iv.end_param
        if wraps
        else (composite_iv.end_param - composite_iv.start_param)
    )
    if span <= 1e-9 or len(weights) <= 1:
        return [(composite_iv.start_param, composite_iv.end_param, wraps)]

    tot_w = sum(max(1e-3, float(w)) for w in weights)
    if tot_w <= 1e-9:
        return [(composite_iv.start_param, composite_iv.end_param, wraps)]

    candidate_offsets: List[float] = []
    if snap_to_anchors:
        for a in anchors:
            if a.kind not in ("notch", "curvature_extremum"):
                continue
            if not _param_in_interval(a.param, composite_iv.start_param, composite_iv.end_param, wraps, tol=1e-6):
                continue
            off = _unwrapped_interval_offset(a.param, composite_iv.start_param, wraps)
            if 1e-4 < off < span - 1e-4:
                candidate_offsets.append(off)

    eps = min(1e-5, span / max(len(weights) * 10.0, 1.0))
    split_offsets: List[float] = [0.0]
    acc = 0.0
    total_len = max(contour.total_length_mm, 1e-6)
    for w in weights[:-1]:
        acc += max(1e-3, float(w))
        target_off = span * (acc / tot_w)
        best_off = target_off
        if candidate_offsets:
            best_dist = float(snap_tol_mm)
            for cand_off in candidate_offsets:
                d_mm = abs(cand_off - target_off) * total_len
                if d_mm < best_dist:
                    best_dist = d_mm
                    best_off = cand_off
        if best_off > split_offsets[-1] + eps and best_off < span - eps:
            split_offsets.append(best_off)
        else:
            clamped = max(split_offsets[-1] + eps, min(span - eps, target_off))
            if split_offsets[-1] < clamped < span:
                split_offsets.append(clamped)
            elif span - split_offsets[-1] > 2.0 * eps:
                split_offsets.append(0.5 * (split_offsets[-1] + span))
    split_offsets.append(span)

    u_origin = (1.0 - composite_iv.start_param) if wraps else float("inf")
    raw_spans: List[Tuple[float, float, bool]] = []
    for k in range(len(split_offsets) - 1):
        u0 = split_offsets[k]
        u1 = split_offsets[k + 1]
        if u1 <= u0 + 1e-8:
            continue
        if not wraps:
            sp = composite_iv.start_param + u0
            ep = composite_iv.start_param + u1
            raw_spans.append((sp, ep, False))
        else:
            crosses = u0 < u_origin - 1e-6 and u1 > u_origin + 1e-6
            if abs(u0 - u_origin) <= 1e-6:
                sp = 0.0
            else:
                sp = (composite_iv.start_param + u0) % 1.0
            if abs(u1 - u_origin) <= 1e-6:
                ep = 1.0
            else:
                ep = (composite_iv.start_param + u1) % 1.0
            raw_spans.append((sp, ep, crosses))
    return raw_spans


def _materialize_non_wrapping_intervals(
    composite_iv: BoundaryInterval,
    raw_spans: Sequence[Tuple[float, float, bool]],
    contour: ContourParam,
) -> List[BoundaryInterval]:
    """
    Convert logical spans (some possibly crossing `1.0 / 0.0`) into strictly
    non-wrapping, non-overlapping `BoundaryInterval`s.
    """
    out: List[BoundaryInterval] = []
    for sp, ep, crosses in raw_spans:
        pieces: List[Tuple[float, float]] = []
        if crosses or (sp > ep + 1e-6):
            if 1.0 - sp > 1e-6:
                pieces.append((sp, 1.0))
            if ep > 1e-6:
                pieces.append((0.0, ep))
        elif ep > sp + 1e-8:
            pieces.append((sp, ep))

        for ps, pe in pieces:
            length_mm = contour.interval_length_mm(ps, pe, wrap=False)
            if length_mm <= 1e-6:
                continue
            mean_k = contour.mean_signed_curvature(ps, pe, wrap=False)
            n_params = [
                np_val
                for np_val in composite_iv.notch_params
                if ps - 1e-6 <= np_val <= pe + 1e-6
            ]
            out.append(
                BoundaryInterval(
                    panel_id=composite_iv.panel_id,
                    start_param=max(0.0, min(1.0, ps)),
                    end_param=max(0.0, min(1.0, pe)),
                    length_mm=length_mm,
                    mean_curvature=mean_k,
                    notch_params=n_params,
                    anchors=composite_iv.anchors,
                    is_closed_loop=False,
                )
            )
    return out


def predict_neural_split_assignment(
    composite_iv: BoundaryInterval,
    target_intervals: Sequence[BoundaryInterval],
    contour: ContourParam,
    anchors: Sequence[ContourAnchor],
    *,
    pair_score_fn: Optional[Callable[[BoundaryInterval, BoundaryInterval], float]] = None,
    snap_tol_mm: float = 15.0,
) -> Tuple[List[BoundaryInterval], List[BoundaryInterval]]:
    """
    Compute optimal split sub-intervals along `composite_iv` and the corresponding
    ordered target sequence `(sub_intervals, ordered_targets)`.
    """
    targets = list(target_intervals)
    k = len(targets)
    if k <= 1:
        if composite_iv.wraps_origin:
            raw = [(composite_iv.start_param, composite_iv.end_param, True)]
            return (_materialize_non_wrapping_intervals(composite_iv, raw, contour), targets)
        return ([composite_iv], targets)

    if pair_score_fn is not None and 2 <= k <= 4:
        perm_indices = list(itertools.permutations(range(k)))
        snap_modes = (True, False)
    else:
        perm_indices = [tuple(range(k))]
        snap_modes = (True,)

    best_score = -float("inf")
    best_raw_spans: Optional[List[Tuple[float, float, bool]]] = None
    best_targets: List[BoundaryInterval] = targets

    for perm in perm_indices:
        ordered_tgts = [targets[idx] for idx in perm]
        weights = [max(1e-3, float(t.length_mm)) for t in ordered_tgts]
        for use_snap in snap_modes:
            raw_spans = _build_subdivision_candidates(
                composite_iv,
                weights,
                contour,
                anchors,
                snap_to_anchors=use_snap,
                snap_tol_mm=snap_tol_mm,
            )
            if len(raw_spans) != k:
                continue

            geom_score = 0.0
            neural_score = 0.0
            for (sp, ep, crosses), tgt in zip(raw_spans, ordered_tgts):
                sub_len = contour.interval_length_mm(sp, ep, wrap=crosses)
                len_err = abs(sub_len - tgt.length_mm) / max(sub_len, tgt.length_mm, 1.0)
                geom_score -= len_err
                if pair_score_fn is not None:
                    sub_iv = BoundaryInterval(
                        panel_id=composite_iv.panel_id,
                        start_param=sp,
                        end_param=ep,
                        length_mm=sub_len,
                        mean_curvature=contour.mean_signed_curvature(sp, ep, wrap=crosses),
                        notch_params=[
                            np_val
                            for np_val in composite_iv.notch_params
                            if _param_in_interval(np_val, sp, ep, crosses, tol=1e-6)
                        ],
                        anchors=composite_iv.anchors,
                        is_closed_loop=False,
                    )
                    neural_score += float(pair_score_fn(sub_iv, tgt))

            snap_bonus = 0.01 if use_snap else 0.0
            total_score = neural_score + 0.5 * geom_score + snap_bonus
            if total_score > best_score:
                best_score = total_score
                best_raw_spans = raw_spans
                best_targets = ordered_tgts

    if best_raw_spans is None:
        weights = [max(1e-3, float(t.length_mm)) for t in targets]
        best_raw_spans = _build_subdivision_candidates(
            composite_iv,
            weights,
            contour,
            anchors,
            snap_to_anchors=True,
            snap_tol_mm=snap_tol_mm,
        )
        best_targets = targets

    emitted = _materialize_non_wrapping_intervals(composite_iv, best_raw_spans, contour)
    if not emitted:
        return ([composite_iv], best_targets)
    return (emitted, best_targets)


def predict_neural_split_points(
    composite_iv: BoundaryInterval,
    target_intervals: Sequence[BoundaryInterval],
    contour: ContourParam,
    anchors: Sequence[ContourAnchor],
    *,
    pair_score_fn: Optional[Callable[[BoundaryInterval, BoundaryInterval], float]] = None,
) -> List[BoundaryInterval]:
    """
    Split an unsplit `composite_iv` against `K >= 2` `target_intervals` using
    proportional length weights, anchor snapping (`notch` / `curvature_extremum`
    within 15 mm), explicit `wraps_origin=True` unwrapping across `1.0 / 0.0`,
    and neural + geometric permutation/snap scoring when `pair_score_fn` is set.
    """
    sub_ivs, _ = predict_neural_split_assignment(
        composite_iv,
        target_intervals,
        contour,
        anchors,
        pair_score_fn=pair_score_fn,
    )
    return sub_ivs


def build_presplit_ir(
    panel: PanelIR,
    split_params: Sequence[float],
    contour: ContourParam,
    *,
    snap_tol_mm: float = 0.5,
) -> PanelIR:
    """
    Build a new `PanelIR` with `Vertex2D(..., is_sewing_split_point=True)` injected
    at `split_params` and 1:1 rebuilt outer `EdgeSegment`s for discrete-segment
    backends (`CreatePatternWithPoints`), without mutating `panel` or any raw
    CLO PatternJSON in `AssemblyContext`.
    """
    outer_segs = [s for s in panel.segments if not s.is_internal]
    internal_segs = [s for s in panel.segments if s.is_internal]

    if not outer_segs or contour.total_length_mm <= 1e-6:
        return PanelIR.from_dict(panel.to_dict())

    # Collect existing outer vertices keyed by normalized parameter in [0, 1)
    # entry: (param, Vertex2D_copy)
    ordered_nodes: List[Tuple[float, Vertex2D]] = []
    for seg in outer_segs:
        s_p, _ = contour.segment_param_range(seg.segment_index)
        orig_v = panel.vertices[seg.start_vertex]
        ordered_nodes.append(
            (
                s_p,
                Vertex2D(
                    x=orig_v.x,
                    y=orig_v.y,
                    vertex_type=orig_v.vertex_type,
                    is_sewing_split_point=orig_v.is_sewing_split_point,
                ),
            )
        )

    # Inject split points that are not already within snap_tol_mm of existing outer vertices
    for raw_p in split_params:
        p = float(raw_p)
        if p <= 0.0 or p >= 1.0:
            p = p % 1.0
        too_close = False
        for existing_p, _ in ordered_nodes:
            dp = abs(p - existing_p)
            if contour.is_closed:
                dp = min(dp, 1.0 - dp)
            if dp * contour.total_length_mm <= snap_tol_mm:
                too_close = True
                break
        if too_close:
            continue

        x, y = contour.param_to_point(p)
        # Inherit curve type from the enclosing segment if curved, else straight (0)
        _, _, enc_seg_idx = contour.project_point(x, y)
        enc_seg = next((s for s in outer_segs if s.segment_index == enc_seg_idx), outer_segs[0])
        vt_start = panel.vertices[enc_seg.start_vertex].vertex_type
        vt_end = panel.vertices[enc_seg.end_vertex].vertex_type
        split_vtype = vt_start if vt_start != 0 else (vt_end if vt_end != 0 else 0)
        ordered_nodes.append(
            (
                p,
                Vertex2D(
                    x=x,
                    y=y,
                    vertex_type=split_vtype,
                    is_sewing_split_point=True,
                ),
            )
        )

    ordered_nodes.sort(key=lambda item: item[0])

    new_vertices: List[Vertex2D] = [v for _, v in ordered_nodes]
    new_segments: List[EdgeSegment] = []

    n_outer = len(ordered_nodes)
    is_closed_outer = outer_segs[0].start_vertex == outer_segs[-1].end_vertex
    if is_closed_outer:
        for i in range(n_outer):
            p_s = ordered_nodes[i][0]
            p_e = ordered_nodes[(i + 1) % n_outer][0] if i + 1 < n_outer else 1.0
            arc_mm = contour.interval_length_mm(p_s, p_e, wrap=False)
            new_segments.append(
                EdgeSegment(
                    segment_index=i,
                    start_vertex=i,
                    end_vertex=(i + 1) % n_outer,
                    arc_length_mm=arc_mm,
                    is_internal=False,
                    inner_shape_index=None,
                )
            )
    else:
        for i in range(n_outer - 1):
            p_s = ordered_nodes[i][0]
            p_e = ordered_nodes[i + 1][0]
            arc_mm = contour.interval_length_mm(p_s, p_e, wrap=False)
            new_segments.append(
                EdgeSegment(
                    segment_index=i,
                    start_vertex=i,
                    end_vertex=i + 1,
                    arc_length_mm=arc_mm,
                    is_internal=False,
                    inner_shape_index=None,
                )
            )

    # Preserve internal vertices and segments cleanly
    vertex_remap: Dict[int, int] = {}
    for seg in internal_segs:
        for old_v_idx in (seg.start_vertex, seg.end_vertex):
            if old_v_idx not in vertex_remap and 0 <= old_v_idx < len(panel.vertices):
                ov = panel.vertices[old_v_idx]
                vertex_remap[old_v_idx] = len(new_vertices)
                new_vertices.append(
                    Vertex2D(
                        x=ov.x,
                        y=ov.y,
                        vertex_type=ov.vertex_type,
                        is_sewing_split_point=ov.is_sewing_split_point,
                    )
                )
        new_segments.append(
            EdgeSegment(
                segment_index=len(new_segments),
                start_vertex=vertex_remap.get(seg.start_vertex, seg.start_vertex),
                end_vertex=vertex_remap.get(seg.end_vertex, seg.end_vertex),
                arc_length_mm=seg.arc_length_mm,
                is_internal=True,
                inner_shape_index=seg.inner_shape_index,
            )
        )

    # Re-project notches onto rebuilt outer segments
    new_outer_segs = [s for s in new_segments if not s.is_internal]
    new_notches: List[Notch2D] = []
    for n in panel.notches:
        param, _, _ = contour.project_point(n.x, n.y)
        best_seg_idx = 0
        best_ratio = 0.0
        for idx in range(len(new_outer_segs)):
            p_s = ordered_nodes[idx][0]
            p_e = ordered_nodes[(idx + 1) % n_outer][0] if idx + 1 < n_outer else 1.0
            if p_s - 1e-9 <= param <= p_e + 1e-9:
                best_seg_idx = idx
                span = p_e - p_s
                best_ratio = max(0.0, min(1.0, (param - p_s) / span)) if span > 1e-9 else 0.0
                break
        new_notches.append(
            Notch2D(
                x=n.x,
                y=n.y,
                segment_index=best_seg_idx,
                arc_ratio=best_ratio,
                notch_type=n.notch_type,
            )
        )

    rebuilt = PanelIR(
        panel_id=panel.panel_id,
        name=panel.name,
        semantic_role=panel.semantic_role,
        side=panel.side,
        vertices=new_vertices,
        segments=new_segments,
        notches=new_notches,
        grainline=panel.grainline,
        arrangement=panel.arrangement,
    )
    rebuilt.validate()
    return rebuilt
