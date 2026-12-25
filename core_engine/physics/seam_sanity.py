"""
Pre-drape 3D physics sanity auditor for assembled garments.

Detects:
  - SEAM_TWIST (error): 3D seam ribbon crossing/twisting where flipping `second`
    strictly reduces 3D endpoint + interior alignment energy.
  - SEAM_STRETCH_SPIKE (error): impossibly large 3D bridge distance (e.g. left
    sleeve sewn to right armhole or cross-body mismatch).
  - SEAM_LENGTH_MISMATCH (warning): non-shirred/non-ease seams whose arc-length
    ratio `max(lenA, lenB) / min(lenA, lenB) > 1.45`.
  - PANEL_NORMAL_INVERTED (error): placed panel outward normal pointing toward
    the body cylinder axis (`dot <= 0`).
  - ORPHAN_PANEL (warning): panels with 0 seams attached.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from core_engine.physics.xpbd_drape import DrapeSimConfig

from core_engine.geometry.curves import build_internal_shape_param
from core_engine.ir import (
    AssemblyContext,
    GarmentAssembly,
    NormalizedInterval,
    PanelIR,
    SeamIntervalPair,
)
from core_engine.physics.avatar_proxy import (
    AvatarProxy,
    Panel3DPlacement,
    place_panel_in_3d,
)

# Keywords in seam name/evidence indicating intentional gathering/ease/shirring
_EASE_KEYWORDS: Tuple[str, ...] = (
    "shirr",
    "gather",
    "pleat",
    "ease",
    "ruffle",
    "ruche",
    "elastic",
    "smock",
)


@dataclass
class PhysicsIssue:
    """Single pre-drape 3D physics issue detected on an assembly."""

    code: str
    severity: str  # "error" | "warning"
    seam_id: Optional[str]
    panel_ids: List[str]
    metric_value: float
    message: str
    suggested_fix: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "seam_id": self.seam_id,
            "panel_ids": list(self.panel_ids),
            "metric_value": float(self.metric_value),
            "message": self.message,
            "suggested_fix": self.suggested_fix,
        }


@dataclass
class PhysicsAuditReport:
    """Structured pre-drape 3D physics audit summary."""

    passed: bool
    score: float
    issues: List[PhysicsIssue] = field(default_factory=list)
    repairs_applied: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "score": round(float(self.score), 4),
            "issues": [issue.to_dict() for issue in self.issues],
            "repairs_applied": list(self.repairs_applied),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class SeamRibbonMetrics:
    """3D ribbon distance & twist diagnostics for one outer `SeamIntervalPair`."""

    seam_id: str
    panel_a: str
    panel_b: str
    len_a_mm: float
    len_b_mm: float
    energy_direct_mm: float
    energy_flipped_mm: float
    mean_bridge_direct_mm: float
    mean_bridge_flipped_mm: float
    min_bridge_mm: float
    min_max_endpoint_mm: float
    saving_mm: float
    rel_saving: float


def compute_seam_ribbon_metrics(
    pair: SeamIntervalPair,
    placements: Dict[str, Panel3DPlacement],
) -> Optional[SeamRibbonMetrics]:
    """
    Evaluate 3D direct vs flipped ribbon energy for a non-internal `SeamIntervalPair`.

    Samples 5 evenly-spaced points `[0.0, 0.25, 0.5, 0.75, 1.0]` along each interval
    and compares endpoint crossing `||A_start - B_start|| + ||A_end - B_end||` plus
    quarter-point & midpoint alignment against reversing `B`.
    """
    if pair.first.is_internal or pair.second.is_internal:
        return None
    pa = placements.get(pair.first.panel_id)
    pb = placements.get(pair.second.panel_id)
    if pa is None or pb is None:
        return None

    pts_a = pa.sample_interval_3d(pair.first.start_param, pair.first.end_param, num_samples=5)
    pts_b = pb.sample_interval_3d(pair.second.start_param, pair.second.end_param, num_samples=5)
    pts_b_rev = pts_b[::-1]

    d_direct = np.linalg.norm(pts_a - pts_b, axis=1)
    d_flipped = np.linalg.norm(pts_a - pts_b_rev, axis=1)

    end_direct = float(d_direct[0] + d_direct[-1])
    end_flipped = float(d_flipped[0] + d_flipped[-1])
    quarter_direct = float(d_direct[1] + d_direct[3])
    quarter_flipped = float(d_flipped[1] + d_flipped[3])
    mid_dist = float(d_direct[2])

    energy_direct = end_direct + 0.5 * quarter_direct + 0.25 * mid_dist
    energy_flipped = end_flipped + 0.5 * quarter_flipped + 0.25 * mid_dist

    mean_direct = float(np.mean(d_direct))
    mean_flipped = float(np.mean(d_flipped))
    min_bridge = min(mean_direct, mean_flipped)
    min_max_endpoint = min(
        float(max(d_direct[0], d_direct[-1])),
        float(max(d_flipped[0], d_flipped[-1])),
    )

    saving = energy_direct - energy_flipped
    rel_saving = saving / max(energy_direct, 1e-6)

    len_a = pa.interval_length_mm(pair.first.start_param, pair.first.end_param)
    len_b = pb.interval_length_mm(pair.second.start_param, pair.second.end_param)

    return SeamRibbonMetrics(
        seam_id=pair.seam_id,
        panel_a=pair.first.panel_id,
        panel_b=pair.second.panel_id,
        len_a_mm=float(len_a),
        len_b_mm=float(len_b),
        energy_direct_mm=float(energy_direct),
        energy_flipped_mm=float(energy_flipped),
        mean_bridge_direct_mm=mean_direct,
        mean_bridge_flipped_mm=mean_flipped,
        min_bridge_mm=min_bridge,
        min_max_endpoint_mm=min_max_endpoint,
        saving_mm=float(saving),
        rel_saving=float(rel_saving),
    )


def _is_ease_or_shirred(pair: SeamIntervalPair) -> bool:
    tokens: List[str] = []
    if pair.name:
        tokens.append(pair.name.lower())
    if pair.group_key:
        tokens.append(pair.group_key.lower())
    for ev in pair.evidence:
        tokens.append(str(ev).lower())
    combined = " ".join(tokens)
    return any(kw in combined for kw in _EASE_KEYWORDS)


def _interval_length_mm(
    interval: NormalizedInterval,
    placements: Dict[str, Panel3DPlacement],
    context: AssemblyContext,
) -> float:
    if not interval.is_internal:
        pl = placements.get(interval.panel_id)
        if pl is None:
            return 0.0
        return pl.interval_length_mm(interval.start_param, interval.end_param)

    shapes = context.panel_internal_shapes.get(interval.panel_id, [])
    target_shape = None
    if interval.shape_id:
        for sh in shapes:
            if sh.shape_id == interval.shape_id:
                target_shape = sh
                break
    if target_shape is None and interval.inner_shape_index is not None:
        for sh in shapes:
            if sh.shape_index == interval.inner_shape_index:
                target_shape = sh
                break
    if target_shape is None:
        return 0.0
    cparam = build_internal_shape_param(target_shape)
    return cparam.interval_length_mm(interval.start_param, interval.end_param, wrap=False)


def _synthesize_fallback_intervals(
    assembly: GarmentAssembly,
    placements: Dict[str, Panel3DPlacement],
) -> List[SeamIntervalPair]:
    """Derive read-only SeamIntervalPairs from `assembly.seams` if `context.seam_intervals` is empty."""
    pairs: List[SeamIntervalPair] = []
    for seam in assembly.seams:
        pa = placements.get(seam.panel_a)
        pb = placements.get(seam.panel_b)
        if pa is None or pb is None:
            continue
        is_int_a = seam.inner_shape_a is not None
        is_int_b = seam.inner_shape_b is not None
        if not is_int_a and seam.segment_a in pa.contour.segment_param_ranges:
            a0, a1 = pa.contour.segment_param_ranges[seam.segment_a]
        else:
            a0, a1 = 0.0, 1.0
        if not is_int_b and seam.segment_b in pb.contour.segment_param_ranges:
            b0, b1 = pb.contour.segment_param_ranges[seam.segment_b]
        else:
            b0, b1 = 0.0, 1.0

        iv_a = NormalizedInterval(
            panel_id=seam.panel_a,
            start_param=a0 if seam.direction_a else a1,
            end_param=a1 if seam.direction_a else a0,
            direction=seam.direction_a,
            is_internal=is_int_a,
            inner_shape_index=seam.inner_shape_a,
        )
        iv_b = NormalizedInterval(
            panel_id=seam.panel_b,
            start_param=b0 if seam.direction_b else b1,
            end_param=b1 if seam.direction_b else b0,
            direction=seam.direction_b,
            is_internal=is_int_b,
            inner_shape_index=seam.inner_shape_b,
        )
        pairs.append(
            SeamIntervalPair(
                seam_id=seam.seam_id,
                first=iv_a,
                second=iv_b,
                confidence=seam.confidence,
                evidence=list(seam.evidence),
            )
        )
    return pairs


def place_assembly_in_3d(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: Optional[AvatarProxy] = None,
) -> Dict[str, Panel3DPlacement]:
    """Place all panels in `assembly` onto the 3D `AvatarProxy`."""
    avatar = proxy if proxy is not None else AvatarProxy()
    return {
        panel.panel_id: place_panel_in_3d(panel, context, avatar)
        for panel in assembly.panels
    }


def audit_assembly_physics(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: Optional[AvatarProxy] = None,
    *,
    twist_saving_min_mm: float = 18.0,
    twist_rel_saving_min: float = 0.12,
    stretch_bridge_max_mm: float = 260.0,
    stretch_endpoint_max_mm: float = 340.0,
    length_ratio_max: float = 1.45,
    run_simulation: bool = True,
    sim_config: Optional["DrapeSimConfig"] = None,
) -> PhysicsAuditReport:
    """
    Run all pre-drape 3D physics sanity checks on `(assembly, context)` without mutating them.
    """
    avatar = proxy if proxy is not None else AvatarProxy()
    placements = place_assembly_in_3d(assembly, context, avatar)

    issues: List[PhysicsIssue] = []

    # 1. Panel normal inversion check
    for panel in assembly.panels:
        pl = placements[panel.panel_id]
        if pl.radial_axis_dot <= 0.0:
            issues.append(
                PhysicsIssue(
                    code="PANEL_NORMAL_INVERTED",
                    severity="error",
                    seam_id=None,
                    panel_ids=[panel.panel_id],
                    metric_value=round(pl.radial_axis_dot, 4),
                    message=(
                        f"Panel '{panel.panel_id}' at '{pl.anchor_name}' has inverted outward normal "
                        f"(radial dot={pl.radial_axis_dot:.3f}, orientation_deg={pl.orientation_deg})."
                    ),
                    suggested_fix=(
                        f"Rotate panel '{panel.panel_id}' arrangement orientation_deg by +180 deg (mod 360)."
                    ),
                )
            )

    # Active seam interval list (prefer context.seam_intervals, fallback to assembly.seams)
    seam_pairs: Sequence[SeamIntervalPair] = (
        context.seam_intervals
        if context.seam_intervals
        else _synthesize_fallback_intervals(assembly, placements)
    )

    connected_panels: Set[str] = set()
    for s in assembly.seams:
        connected_panels.add(s.panel_a)
        connected_panels.add(s.panel_b)
    for pair in seam_pairs:
        connected_panels.add(pair.first.panel_id)
        connected_panels.add(pair.second.panel_id)

    total_bridge_energy = 0.0
    bridge_distances: List[float] = []
    max_length_ratio = 1.0
    outer_seam_count = 0

    # 2, 3, 4. Seam twist, stretch spike, and arc-length ratio checks
    for pair in seam_pairs:
        panel_ids = (
            [pair.first.panel_id]
            if pair.first.panel_id == pair.second.panel_id
            else [pair.first.panel_id, pair.second.panel_id]
        )

        # Arc-length ratio check (applies to non-shirred/non-ease seams)
        len_a = _interval_length_mm(pair.first, placements, context)
        len_b = _interval_length_mm(pair.second, placements, context)
        if min(len_a, len_b) > 1.0:
            ratio = max(len_a, len_b) / min(len_a, len_b)
            max_length_ratio = max(max_length_ratio, ratio)
            if ratio > length_ratio_max and not _is_ease_or_shirred(pair):
                issues.append(
                    PhysicsIssue(
                        code="SEAM_LENGTH_MISMATCH",
                        severity="warning",
                        seam_id=pair.seam_id,
                        panel_ids=panel_ids,
                        metric_value=round(ratio, 4),
                        message=(
                            f"Seam '{pair.seam_id}' ({pair.first.panel_id} <-> {pair.second.panel_id}) "
                            f"arc-length ratio {ratio:.2f} ({len_a:.1f} mm vs {len_b:.1f} mm) "
                            f"exceeds {length_ratio_max:.2f}."
                        ),
                        suggested_fix=(
                            "Verify seam interval split points or mark seam as shirred/gathered if ease is intentional."
                        ),
                    )
                )

        # 3D outer seam checks
        if pair.first.is_internal or pair.second.is_internal:
            continue

        rm = compute_seam_ribbon_metrics(pair, placements)
        if rm is None:
            continue

        outer_seam_count += 1
        total_bridge_energy += rm.energy_direct_mm
        bridge_distances.append(rm.mean_bridge_direct_mm)

        # Seam ribbon twist check
        if (
            min(rm.len_a_mm, rm.len_b_mm) >= 10.0
            and rm.saving_mm > twist_saving_min_mm
            and rm.rel_saving > twist_rel_saving_min
        ):
            issues.append(
                PhysicsIssue(
                    code="SEAM_TWIST",
                    severity="error",
                    seam_id=pair.seam_id,
                    panel_ids=panel_ids,
                    metric_value=round(rm.saving_mm, 2),
                    message=(
                        f"Seam '{pair.seam_id}' ({pair.first.panel_id} <-> {pair.second.panel_id}) "
                        f"is twisted in 3D: direct ribbon energy {rm.energy_direct_mm:.1f} mm vs "
                        f"flipped {rm.energy_flipped_mm:.1f} mm (saving {rm.saving_mm:.1f} mm, {rm.rel_saving*100:.1f}%)."
                    ),
                    suggested_fix=(
                        f"Flip second.direction on seam '{pair.seam_id}' and swap second.start_param/end_param."
                    ),
                )
            )

        # Excessive 3D bridge stretch check (uses untwisted bridge distance so pure twists aren't misclassified)
        if (
            rm.min_bridge_mm > stretch_bridge_max_mm
            or rm.min_max_endpoint_mm > stretch_endpoint_max_mm
        ):
            issues.append(
                PhysicsIssue(
                    code="SEAM_STRETCH_SPIKE",
                    severity="error",
                    seam_id=pair.seam_id,
                    panel_ids=panel_ids,
                    metric_value=round(rm.min_bridge_mm, 2),
                    message=(
                        f"Seam '{pair.seam_id}' ({pair.first.panel_id} <-> {pair.second.panel_id}) "
                        f"spans an excessive 3D bridge distance ({rm.min_bridge_mm:.1f} mm mean, "
                        f"{rm.min_max_endpoint_mm:.1f} mm max endpoint)."
                    ),
                    suggested_fix=(
                        "Check left/right symmetric arrangement anchors or cross-body seam pairing."
                    ),
                )
            )

    # 5. Orphan / disconnected panels check
    for panel in assembly.panels:
        if panel.panel_id not in connected_panels:
            issues.append(
                PhysicsIssue(
                    code="ORPHAN_PANEL",
                    severity="warning",
                    seam_id=None,
                    panel_ids=[panel.panel_id],
                    metric_value=0.0,
                    message=f"Panel '{panel.panel_id}' ({panel.semantic_role}) has 0 seams attached.",
                    suggested_fix="Connect panel edges to matching garment seams or remove unused panel.",
                )
            )

    # 6. Vectorized 3D XPBD pre-drape simulation (when enabled)
    sim_metrics: Dict[str, Any] = {}
    if run_simulation:
        from core_engine.physics.xpbd_drape import simulate_garment_drape

        sim_res = simulate_garment_drape(
            assembly,
            context,
            proxy=avatar,
            config=sim_config,
        )
        static_seam_error_ids: Set[str] = {
            iss.seam_id
            for iss in issues
            if iss.seam_id and iss.code in ("SEAM_STRETCH_SPIKE", "SEAM_TWIST")
        }
        orphan_panel_ids: Set[str] = {
            pid
            for iss in issues
            if iss.code == "ORPHAN_PANEL"
            for pid in iss.panel_ids
        }
        for sim_iss in sim_res.issues:
            if sim_iss.code == "SEAM_STRAIN_SPIKE" and sim_iss.seam_id in static_seam_error_ids:
                continue
            if (
                sim_iss.code == "GRAVITY_DROP"
                and sim_iss.severity == "warning"
                and sim_iss.panel_ids
                and all(pid in orphan_panel_ids for pid in sim_iss.panel_ids)
            ):
                continue
            issues.append(sim_iss)

        for key, val in sim_res.metrics.items():
            m_key = key if key.startswith("sim_") else f"sim_{key}"
            sim_metrics[m_key] = val

    error_count = sum(1 for i in issues if i.severity == "error")
    warning_count = sum(1 for i in issues if i.severity == "warning")
    issue_counts: Dict[str, int] = {}
    for issue in issues:
        issue_counts[issue.code] = issue_counts.get(issue.code, 0) + 1

    # Score in [0.0, 1.0]: penalize errors heavily, warnings lightly
    score = max(0.0, min(1.0, 1.0 - 0.22 * error_count - 0.06 * warning_count))
    passed = error_count == 0

    metrics: Dict[str, Any] = {
        "panel_count": len(assembly.panels),
        "seam_count": len(seam_pairs),
        "outer_seam_count": outer_seam_count,
        "total_bridge_energy_mm": round(total_bridge_energy, 2),
        "mean_bridge_distance_mm": round(
            float(np.mean(bridge_distances)) if bridge_distances else 0.0, 2
        ),
        "max_bridge_distance_mm": round(
            float(max(bridge_distances)) if bridge_distances else 0.0, 2
        ),
        "max_length_ratio": round(max_length_ratio, 4),
        "error_count": error_count,
        "warning_count": warning_count,
        "issue_counts": issue_counts,
        **sim_metrics,
    }

    return PhysicsAuditReport(
        passed=passed,
        score=round(score, 4),
        issues=issues,
        repairs_applied=[],
        metrics=metrics,
    )
