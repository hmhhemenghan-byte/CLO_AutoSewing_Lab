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

import math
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
from core_engine.physics.xpbd_drape import simulate_garment_drape
from core_engine.semantics.arrangement_mapper import ArrangementMapper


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


_CYLINDRICAL_ANCHOR_PREFIXES: Tuple[str, ...] = (
    "Body_",
    "Arm_",
    "Wrist_",
    "Leg_",
    "Ankle_",
    "Neck_",
)


def _is_cylindrical_anchor(anchor_name: str) -> bool:
    return anchor_name.startswith(_CYLINDRICAL_ANCHOR_PREFIXES)


def _repair_xpbd_defects(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: AvatarProxy,
    repairs_applied: List[str],
    *,
    clipped_before_pids: Set[str],
) -> Tuple[bool, Set[str]]:
    """
    Run XPBD pre-drape simulation and apply targeted repairs for:
      - `BODY_CLIPPING`
      - `DRAPE_EXPLOSION`
      - `SEAM_STRAIN_SPIKE`
      - `GRAVITY_DROP` (excessive positive offset floating off-body)
    """
    sim_res = simulate_garment_drape(assembly, context, proxy=proxy)
    if not sim_res.issues:
        return (False, set())

    changed = False
    panels_by_id: Dict[str, PanelIR] = {p.panel_id: p for p in assembly.panels}
    mapper: Optional[ArrangementMapper] = None
    next_clipped: Set[str] = set()

    has_explosion = any(i.code == "DRAPE_EXPLOSION" for i in sim_res.issues)
    strain_panel_ids: Set[str] = set()

    for issue in sim_res.issues:
        if issue.code == "BODY_CLIPPING":
            for pid in issue.panel_ids:
                panel = panels_by_id.get(pid)
                if panel is None:
                    continue
                next_clipped.add(pid)
                if panel.arrangement is None:
                    try:
                        if mapper is None:
                            mapper = ArrangementMapper()
                        panel.arrangement = mapper.map_panel(
                            panel,
                            garment_category=assembly.metadata.garment_category,
                            context=context,
                        )
                        assembly.validate()
                        context.validate()
                        repairs_applied.append(
                            f"Materialized missing ArrangementSpec for clipping panel '{pid}' "
                            f"({panel.arrangement.target_point_name})."
                        )
                        changed = True
                    except Exception:
                        continue

                arr = panel.arrangement
                pen = float(sim_res.panel_clip_penetration_mm.get(pid, 0.0))
                min_delta = int(math.ceil(max(0.0, pen) + 8.0))
                old_offset = int(arr.offset)
                new_offset = max(-200, min(200, old_offset + min_delta))

                # Switch Flat -> Curved on cylindrical anchors when clipping persists or Flat caused intersection
                switched_style = False
                if (
                    arr.shape_style == "Flat"
                    and _is_cylindrical_anchor(arr.target_point_name)
                    and (pid in clipped_before_pids or old_offset >= 0)
                ):
                    arr.shape_style = "Curved"
                    switched_style = True
                    changed = True

                if new_offset != old_offset and not switched_style:
                    arr.offset = new_offset
                    changed = True
                    repairs_applied.append(
                        f"Pushed clipping panel '{pid}' offset radially outward {old_offset} -> {new_offset} mm "
                        f"(penetration={pen:.1f} mm)."
                    )
                elif switched_style:
                    if new_offset != old_offset and old_offset < 0:
                        arr.offset = new_offset
                    repairs_applied.append(
                        f"Switched clipping panel '{pid}' shape_style Flat -> Curved "
                        f"(offset={arr.offset} mm) on cylindrical anchor '{arr.target_point_name}'."
                    )

                if changed:
                    assembly.validate()
                    context.validate()

        elif issue.code == "SEAM_STRAIN_SPIKE":
            strain_panel_ids.update(issue.panel_ids)

        elif issue.code == "GRAVITY_DROP" and issue.severity == "error":
            for pid in issue.panel_ids:
                panel = panels_by_id.get(pid)
                if panel is None or panel.arrangement is None:
                    continue
                arr = panel.arrangement
                panel_changed = False
                if arr.offset > 15:
                    old_off = int(arr.offset)
                    arr.offset = 0
                    panel_changed = True
                    repairs_applied.append(
                        f"Reset floating panel '{pid}' offset {old_off} -> 0 mm to restore avatar support."
                    )
                if arr.shape_style == "Flat" and _is_cylindrical_anchor(arr.target_point_name):
                    arr.shape_style = "Curved"
                    panel_changed = True
                    repairs_applied.append(
                        f"Switched unsupported panel '{pid}' shape_style Flat -> Curved."
                    )
                if panel_changed:
                    assembly.validate()
                    context.validate()
                    changed = True

    if has_explosion:
        for panel in assembly.panels:
            if panel.arrangement is None:
                continue
            arr = panel.arrangement
            if arr.shape_style == "Flat" and _is_cylindrical_anchor(arr.target_point_name):
                arr.shape_style = "Curved"
                changed = True
                repairs_applied.append(
                    f"Converted unstable panel '{panel.panel_id}' shape_style Flat -> Curved."
                )
            if arr.offset < -10 or arr.offset > 60:
                old_off = int(arr.offset)
                arr.offset = max(0, min(15, old_off))
                changed = True
                repairs_applied.append(
                    f"Clamped extreme offset on unstable panel '{panel.panel_id}' {old_off} -> {arr.offset} mm."
                )
        if _repair_swapped_lr_anchors(
            assembly,
            context,
            proxy,
            repairs_applied,
            min_reduction_ratio=0.10,
            min_reduction_mm=20.0,
        ):
            changed = True
        if _repair_twisted_seams(
            assembly,
            context,
            proxy,
            repairs_applied,
            twist_saving_min_mm=5.0,
            twist_rel_saving_min=0.05,
        ):
            changed = True
        if changed:
            assembly.validate()
            context.validate()

    if strain_panel_ids:
        if _repair_swapped_lr_anchors(
            assembly,
            context,
            proxy,
            repairs_applied,
            min_reduction_ratio=0.15,
            min_reduction_mm=30.0,
        ):
            changed = True
        if _repair_twisted_seams(
            assembly,
            context,
            proxy,
            repairs_applied,
            twist_saving_min_mm=8.0,
            twist_rel_saving_min=0.06,
        ):
            changed = True
        for pid in sorted(strain_panel_ids):
            panel = panels_by_id.get(pid)
            if panel is None or panel.arrangement is None:
                continue
            arr = panel.arrangement
            if arr.shape_style == "Flat" and _is_cylindrical_anchor(arr.target_point_name):
                arr.shape_style = "Curved"
                changed = True
                repairs_applied.append(
                    f"Switched strained panel '{pid}' shape_style Flat -> Curved."
                )
            elif abs(int(arr.offset)) > 40:
                old_off = int(arr.offset)
                arr.offset = 0
                changed = True
                repairs_applied.append(
                    f"Normalized excessive offset on strained panel '{pid}' {old_off} -> 0 mm."
                )
        if changed:
            assembly.validate()
            context.validate()

    return (changed, next_clipped)


def auto_repair_assembly(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    *,
    max_rounds: int = 3,
    proxy: Optional[AvatarProxy] = None,
    run_simulation: bool = True,
) -> Tuple[PhysicsAuditReport, PhysicsAuditReport]:
    """
    Audit and iteratively auto-repair `(assembly, context)` in-place.

    Returns `(before_report, after_report)` where `after_report.repairs_applied`
    lists every applied repair in chronological order.
    """
    avatar = proxy if proxy is not None else AvatarProxy()
    assembly.validate()
    context.validate()

    before_report = audit_assembly_physics(
        assembly, context, proxy=avatar, run_simulation=run_simulation
    )
    repairs_applied: List[str] = []
    clipped_before: Set[str] = set()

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

        # 4. XPBD-guided repairs (BODY_CLIPPING, SEAM_STRAIN_SPIKE, DRAPE_EXPLOSION, GRAVITY_DROP)
        if run_simulation:
            sim_changed, clipped_before = _repair_xpbd_defects(
                assembly,
                context,
                avatar,
                repairs_applied,
                clipped_before_pids=clipped_before,
            )
            if sim_changed:
                round_changed = True

        if not round_changed:
            break

    assembly.validate()
    context.validate()

    after_report = audit_assembly_physics(
        assembly, context, proxy=avatar, run_simulation=run_simulation
    )
    after_report.repairs_applied = list(repairs_applied)
    return (before_report, after_report)
