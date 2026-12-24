"""
Pre-drape 3D physics auto-repair engine.

Mutates `(assembly, context)` in-place across up to `max_rounds` iterations:
  1. Fixes `PANEL_NORMAL_INVERTED` by rotating `orientation_deg` by `+180 % 360`.
  2. Evaluates swapping left/right symmetric arrangement anchors (e.g.,
     `sleeve_left` <-> `sleeve_right`, `Arm_Outside_2_L` <-> `Arm_Outside_2_R`)
     whenever doing so reduces incident/total 3D bridge energy by > 25%.
  3. Fixes `SEAM_TWIST` by flipping `SeamIntervalPair.second.direction` (swapping
     `second.start_param` and `second.end_param` to preserve the `NormalizedInterval`
     invariant) and synchronizing the matching `assembly.seams` entry.
  4. Re-validates `assembly.validate()` and `context.validate()` after every repair.
"""

from typing import Dict, List, Optional, Sequence, Set, Tuple

from core_engine.ir import (
    ArrangementSpec,
    AssemblyContext,
    GarmentAssembly,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
)
from core_engine.physics.avatar_proxy import AvatarProxy, place_panel_in_3d
from core_engine.physics.seam_sanity import (
    PhysicsAuditReport,
    audit_assembly_physics,
    compute_seam_ribbon_metrics,
    place_assembly_in_3d,
)


def _flip_seam_second_direction(
    pair: SeamIntervalPair,
    seams_by_id: Dict[str, SeamPair],
) -> None:
    """
    Flip `pair.second.direction` while swapping `start_param` and `end_param`
    to maintain `NormalizedInterval` invariant, and sync `assembly.seams`.
    """
    pair.second.direction = not pair.second.direction
    pair.second.start_param, pair.second.end_param = (
        pair.second.end_param,
        pair.second.start_param,
    )
    pair.second.validate(f"seam_interval_pair({pair.seam_id}).second")

    seam = seams_by_id.get(pair.seam_id)
    if seam is not None:
        seam.direction_b = pair.second.direction
        seam.validate(f"seam({pair.seam_id})")


def _swap_arrangement_anchors(p1: PanelIR, p2: PanelIR) -> None:
    """Swap `ArrangementSpec` placement fields between two symmetric panels."""
    a1 = p1.arrangement
    a2 = p2.arrangement
    if a1 is None or a2 is None:
        return
    p1.arrangement, p2.arrangement = (
        ArrangementSpec(
            target_point_name=a2.target_point_name,
            shape_style=a2.shape_style,
            position_x=a2.position_x,
            position_y=a2.position_y,
            offset=a2.offset,
            orientation_deg=a2.orientation_deg,
            confidence=a1.confidence,
        ),
        ArrangementSpec(
            target_point_name=a1.target_point_name,
            shape_style=a1.shape_style,
            position_x=a1.position_x,
            position_y=a1.position_y,
            offset=a1.offset,
            orientation_deg=a1.orientation_deg,
            confidence=a2.confidence,
        ),
    )


def _is_symmetric_role_pair(r1: str, r2: str) -> bool:
    if r1.endswith("_left") and r2 == r1[:-5] + "_right":
        return True
    if r1.endswith("_right") and r2 == r1[:-6] + "_left":
        return True
    return False


def _candidate_lr_pairs(
    assembly: GarmentAssembly,
    proxy: AvatarProxy,
) -> List[Tuple[PanelIR, PanelIR]]:
    """Find symmetric left/right panel pairs eligible for arrangement swap testing."""
    pairs: List[Tuple[PanelIR, PanelIR]] = []
    seen: Set[Tuple[str, str]] = set()
    panels = assembly.panels

    for i in range(len(panels)):
        p1 = panels[i]
        if p1.arrangement is None:
            continue
        mirror1 = proxy.mirror_anchor_name(p1.arrangement.target_point_name)
        for j in range(i + 1, len(panels)):
            p2 = panels[j]
            if p2.arrangement is None:
                continue
            key = (p1.panel_id, p2.panel_id)
            if key in seen:
                continue

            anchor_mirror = (
                mirror1 is not None and p2.arrangement.target_point_name == mirror1
            )
            role_mirror = _is_symmetric_role_pair(p1.semantic_role, p2.semantic_role)
            if anchor_mirror or (
                role_mirror
                and p1.arrangement.target_point_name != p2.arrangement.target_point_name
            ):
                seen.add(key)
                pairs.append((p1, p2))
    return pairs


def _incident_untwisted_bridge_energy(
    panel_ids: Set[str],
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: AvatarProxy,
) -> float:
    """
    Sum of untwisted 3D bridge distances (`min_bridge_mm`) across all outer
    seams connecting any panel in `panel_ids` to a panel outside `panel_ids`
    (or within `panel_ids` if non-self).
    """
    placements = place_assembly_in_3d(assembly, context, proxy)
    total = 0.0
    for pair in context.seam_intervals:
        if pair.first.is_internal or pair.second.is_internal:
            continue
        pa_id = pair.first.panel_id
        pb_id = pair.second.panel_id
        if pa_id == pb_id:
            continue
        if pa_id not in panel_ids and pb_id not in panel_ids:
            continue
        rm = compute_seam_ribbon_metrics(pair, placements)
        if rm is not None:
            total += rm.min_bridge_mm
    return total


def _repair_inverted_normals(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: AvatarProxy,
    repairs_applied: List[str],
) -> bool:
    """Fix any panel with `radial_axis_dot <= 0` by rotating `orientation_deg` by +180 % 360."""
    changed = False
    for panel in assembly.panels:
        pl = place_panel_in_3d(panel, context, proxy)
        if pl.radial_axis_dot <= 0.0 and panel.arrangement is not None:
            old_deg = int(panel.arrangement.orientation_deg)
            new_deg = (old_deg + 180) % 360
            panel.arrangement.orientation_deg = new_deg
            assembly.validate()
            context.validate()
            repairs_applied.append(
                f"Flipped inverted panel '{panel.panel_id}' orientation_deg {old_deg} -> {new_deg}."
            )
            changed = True
    return changed


def _repair_swapped_lr_anchors(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: AvatarProxy,
    repairs_applied: List[str],
    *,
    min_reduction_ratio: float = 0.25,
    min_reduction_mm: float = 50.0,
) -> bool:
    """
    Swap left/right symmetric arrangement anchors when total incident 3D bridge
    energy drops significantly (> 25% reduction).
    """
    changed = False
    candidates = _candidate_lr_pairs(assembly, proxy)
    for p1, p2 in candidates:
        if p1.arrangement is None or p2.arrangement is None:
            continue
        involved = {p1.panel_id, p2.panel_id}
        before_energy = _incident_untwisted_bridge_energy(involved, assembly, context, proxy)
        if before_energy <= 1e-6:
            continue

        old_a1 = p1.arrangement.target_point_name
        old_a2 = p2.arrangement.target_point_name
        _swap_arrangement_anchors(p1, p2)
        after_energy = _incident_untwisted_bridge_energy(involved, assembly, context, proxy)

        reduction = before_energy - after_energy
        rel_reduction = reduction / before_energy
        if rel_reduction > min_reduction_ratio and reduction > min_reduction_mm:
            assembly.validate()
            context.validate()
            repairs_applied.append(
                f"Swapped symmetric arrangements '{p1.panel_id}' ({old_a1} -> {old_a2}) "
                f"<-> '{p2.panel_id}' ({old_a2} -> {old_a1}); "
                f"3D bridge energy {before_energy:.1f} -> {after_energy:.1f} mm (-{rel_reduction*100:.1f}%)."
            )
            changed = True
        else:
            # Revert swap if it did not produce a significant energy reduction
            _swap_arrangement_anchors(p1, p2)

    # Also evaluate single unmatched L/R panels (e.g. a lone sleeve on the wrong arm)
    if not changed:
        used_anchors = {
            p.arrangement.target_point_name
            for p in assembly.panels
            if p.arrangement is not None
        }
        for panel in assembly.panels:
            if panel.arrangement is None:
                continue
            mirror = proxy.mirror_anchor_name(panel.arrangement.target_point_name)
            if mirror is None or mirror in used_anchors:
                continue
            involved = {panel.panel_id}
            before_energy = _incident_untwisted_bridge_energy(involved, assembly, context, proxy)
            if before_energy <= 1e-6:
                continue
            old_anchor = panel.arrangement.target_point_name
            panel.arrangement.target_point_name = mirror
            after_energy = _incident_untwisted_bridge_energy(involved, assembly, context, proxy)
            reduction = before_energy - after_energy
            rel_reduction = reduction / before_energy
            if rel_reduction > min_reduction_ratio and reduction > min_reduction_mm:
                assembly.validate()
                context.validate()
                used_anchors.discard(old_anchor)
                used_anchors.add(mirror)
                repairs_applied.append(
                    f"Mirrored arrangement for '{panel.panel_id}' ({old_anchor} -> {mirror}); "
                    f"3D bridge energy {before_energy:.1f} -> {after_energy:.1f} mm (-{rel_reduction*100:.1f}%)."
                )
                changed = True
            else:
                panel.arrangement.target_point_name = old_anchor

    return changed


def _repair_twisted_seams(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: AvatarProxy,
    repairs_applied: List[str],
    *,
    twist_saving_min_mm: float = 18.0,
    twist_rel_saving_min: float = 0.12,
) -> bool:
    """
    Flip `SeamIntervalPair.second.direction` (and swap start/end params) plus
    matching `assembly.seams` entry whenever `SEAM_TWIST` is detected and flipping
    strictly reduces 3D ribbon energy.
    """
    changed = False
    placements = place_assembly_in_3d(assembly, context, proxy)
    seams_by_id: Dict[str, SeamPair] = {s.seam_id: s for s in assembly.seams}

    for pair in context.seam_intervals:
        if pair.first.is_internal or pair.second.is_internal:
            continue
        rm = compute_seam_ribbon_metrics(pair, placements)
        if rm is None:
            continue
        if (
            min(rm.len_a_mm, rm.len_b_mm) >= 10.0
            and rm.saving_mm > twist_saving_min_mm
            and rm.rel_saving > twist_rel_saving_min
            and rm.energy_flipped_mm < rm.energy_direct_mm
        ):
            old_dir = pair.second.direction
            _flip_seam_second_direction(pair, seams_by_id)
            assembly.validate()
            context.validate()
            repairs_applied.append(
                f"Flipped twisted seam '{pair.seam_id}' second.direction {old_dir} -> {pair.second.direction} "
                f"(3D ribbon energy {rm.energy_direct_mm:.1f} -> {rm.energy_flipped_mm:.1f} mm)."
            )
            changed = True

    return changed


def auto_repair_assembly(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    *,
    max_rounds: int = 3,
    proxy: Optional[AvatarProxy] = None,
) -> Tuple[PhysicsAuditReport, PhysicsAuditReport]:
    """
    Audit and iteratively auto-repair `(assembly, context)` in-place.

    Returns `(before_report, after_report)` where `after_report.repairs_applied`
    lists every applied repair in chronological order.
    """
    avatar = proxy if proxy is not None else AvatarProxy()
    assembly.validate()
    context.validate()

    before_report = audit_assembly_physics(assembly, context, proxy=avatar)
    repairs_applied: List[str] = []

    rounds = max(1, int(max_rounds))
    for _ in range(rounds):
        round_changed = False

        # 1. Fix inverted panel normals first so 3D seam geometry reflects right-side-out panels
        if _repair_inverted_normals(assembly, context, avatar, repairs_applied):
            round_changed = True

        # 2. Swap left/right symmetric anchors when doing so drops 3D bridge energy > 25%
        if _repair_swapped_lr_anchors(assembly, context, avatar, repairs_applied):
            round_changed = True

        # 3. Untwist crossed seam ribbons and sync assembly.seams
        if _repair_twisted_seams(assembly, context, avatar, repairs_applied):
            round_changed = True

        if not round_changed:
            break

    assembly.validate()
    context.validate()

    after_report = audit_assembly_physics(assembly, context, proxy=avatar)
    after_report.repairs_applied = list(repairs_applied)
    return (before_report, after_report)
