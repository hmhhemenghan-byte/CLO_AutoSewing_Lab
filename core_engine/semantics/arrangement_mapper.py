"""
Avatar arrangement anchor mapper seeded from `phase0_output/arrangement_list.json`
(110 verified CLO avatar arrangement points) and `data/arrangement_priors/default_avatar_roles.json`.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from core_engine.ir import (
    ArrangementSpec,
    AssemblyContext,
    GarmentAssembly,
    PanelIR,
)

# Embedded read-only snapshot of the 110 CLO avatar arrangement points from
# `phase0_output/arrangement_list.json`: (name, offset_x, offset_y, shape_style)
_EMBEDDED_ARRANGEMENT_SNAPSHOT: Tuple[Tuple[str, int, int, str], ...] = (
    ("Arm_Back_1_L", 75, 75, "Curved"),
    ("Arm_Back_1_R", 75, 75, "Curved"),
    ("Arm_Back_2_L", 75, 50, "Curved"),
    ("Arm_Back_2_R", 75, 50, "Curved"),
    ("Arm_Back_3_L", 75, 25, "Curved"),
    ("Arm_Back_3_R", 75, 25, "Curved"),
    ("Arm_Front_1_L", 25, 75, "Curved"),
    ("Arm_Front_1_R", 25, 75, "Curved"),
    ("Arm_Front_2_L", 25, 50, "Curved"),
    ("Arm_Front_2_R", 25, 50, "Curved"),
    ("Arm_Front_3_L", 25, 25, "Curved"),
    ("Arm_Front_3_R", 25, 25, "Curved"),
    ("Arm_Inside_1_L", 0, 75, "Curved"),
    ("Arm_Inside_1_R", 0, 75, "Curved"),
    ("Arm_Inside_2_L", 0, 50, "Curved"),
    ("Arm_Inside_2_R", 0, 50, "Curved"),
    ("Arm_Inside_3_L", 0, 25, "Curved"),
    ("Arm_Inside_3_R", 0, 25, "Curved"),
    ("Arm_Outside_1_L", 50, 75, "Curved"),
    ("Arm_Outside_1_R", 50, 75, "Curved"),
    ("Arm_Outside_2_L", 50, 50, "Curved"),
    ("Arm_Outside_2_R", 50, 50, "Curved"),
    ("Arm_Outside_3_L", 50, 25, "Curved"),
    ("Arm_Outside_3_R", 50, 25, "Curved"),
    ("Wrist_Back_L", 75, 50, "Curved"),
    ("Wrist_Back_R", 75, 50, "Curved"),
    ("Wrist_Front_L", 25, 50, "Curved"),
    ("Wrist_Front_R", 25, 50, "Curved"),
    ("Wrist_Inside_L", 0, 50, "Curved"),
    ("Wrist_Inside_R", 0, 50, "Curved"),
    ("Wrist_Outside_L", 50, 50, "Curved"),
    ("Wrist_Outside_R", 50, 50, "Curved"),
    ("Body_Back_1_L", 90, 90, "Curved"),
    ("Body_Back_1_R", 90, 90, "Curved"),
    ("Body_Back_2_L", 90, 75, "Curved"),
    ("Body_Back_2_R", 90, 75, "Curved"),
    ("Body_Back_3_L", 90, 55, "Curved"),
    ("Body_Back_3_R", 90, 55, "Curved"),
    ("Body_Back_4_L", 90, 35, "Curved"),
    ("Body_Back_4_R", 90, 35, "Curved"),
    ("Body_Back_5_L", 90, 15, "Curved"),
    ("Body_Back_5_R", 90, 15, "Curved"),
    ("Body_Back_Center_1", 0, 90, "Curved"),
    ("Body_Back_Center_2", 0, 75, "Curved"),
    ("Body_Back_Center_3", 0, 55, "Curved"),
    ("Body_Back_Waist", 0, 35, "Curved"),
    ("Body_Back_Center_5", 0, 15, "Curved"),
    ("Body_Back_Side_R", 80, 55, "Curved"),
    ("Body_Back_Side_L", 80, 55, "Curved"),
    ("Body_Front_1_L", 60, 90, "Curved"),
    ("Body_Front_1_R", 60, 90, "Curved"),
    ("Body_Front_2_L", 60, 75, "Curved"),
    ("Body_Front_2_R", 60, 75, "Curved"),
    ("Body_Front_3_L", 60, 55, "Curved"),
    ("Body_Front_3_R", 60, 55, "Curved"),
    ("Body_Front_4_L", 60, 35, "Curved"),
    ("Body_Front_4_R", 60, 35, "Curved"),
    ("Body_Front_5_L", 60, 15, "Curved"),
    ("Body_Front_5_R", 60, 15, "Curved"),
    ("Body_Front_Center_1", 50, 90, "Curved"),
    ("Body_Front_Center_2", 50, 75, "Curved"),
    ("Body_Front_Center_3", 50, 55, "Curved"),
    ("Body_Front_Waist", 50, 35, "Curved"),
    ("Body_Front_Center_5", 50, 15, "Curved"),
    ("Body_Side_R", 70, 55, "Curved"),
    ("Body_Side_L", 70, 55, "Curved"),
    ("Body_Waist_L", 75, 35, "Curved"),
    ("Body_Waist_R", 75, 35, "Curved"),
    ("Shoulder_L", 45, 50, "Curved"),
    ("Shoulder_R", 45, 50, "Curved"),
    ("Head", 0, 50, "Curved"),
    ("Head_L", 75, 50, "Curved"),
    ("Head_R", 75, 50, "Curved"),
    ("Head_Top_Back", 25, 15, "Curved"),
    ("Head_Top_Center", 25, 50, "Curved"),
    ("Head_Top_Front", 25, 85, "Curved"),
    ("Neck_Back", 50, 50, "Curved"),
    ("Neck_Collar", 50, 50, "Curved"),
    ("Neck_Front", 0, 50, "Curved"),
    ("Neck_L", 25, 50, "Curved"),
    ("Neck_R", 25, 50, "Curved"),
    ("Leg_Calf_Front_L", 75, 30, "Curved"),
    ("Leg_Calf_Front_R", 75, 30, "Curved"),
    ("Leg_Front_L", 75, 55, "Curved"),
    ("Leg_Front_R", 75, 55, "Curved"),
    ("Leg_Calf_Back_L", 25, 30, "Curved"),
    ("Leg_Calf_Back_R", 25, 30, "Curved"),
    ("Leg_Back_L", 25, 55, "Curved"),
    ("Leg_Back_R", 25, 55, "Curved"),
    ("Leg_Outside_1_L", 100, 85, "Curved"),
    ("Leg_Outside_1_R", 100, 85, "Curved"),
    ("Leg_Outside_2_L", 100, 55, "Curved"),
    ("Leg_Outside_2_R", 100, 55, "Curved"),
    ("Leg_Outside_3_L", 100, 30, "Curved"),
    ("Leg_Outside_3_R", 100, 30, "Curved"),
    ("Leg_Skirt_Front", 0, 80, "Curved"),
    ("Leg_Skirt_Front_L", 10, 80, "Curved"),
    ("Leg_Skirt_Front_R", 10, 80, "Curved"),
    ("Leg_Skirt_Back", 50, 80, "Curved"),
    ("Leg_Skirt_Back_L", 40, 80, "Curved"),
    ("Leg_Skirt_Back_R", 40, 80, "Curved"),
    ("Ankle_Back_L", 75, 50, "Curved"),
    ("Ankle_Back_R", 75, 50, "Curved"),
    ("Ankle_Front_L", 25, 50, "Curved"),
    ("Ankle_Front_R", 25, 50, "Curved"),
    ("Ankle_Outside_L", 50, 50, "Curved"),
    ("Ankle_Outside_R", 50, 50, "Curved"),
    ("Ankle_Inside_L", 100, 50, "Curved"),
    ("Ankle_Inside_R", 100, 50, "Curved"),
    ("Head_Front", 50, 20, "Curved"),
)

# Extended role priors beyond the 14 base roles in `default_avatar_roles.json`
_EXTENDED_ROLE_PRIORS: Dict[str, Dict[str, Any]] = {
    "dress_front": {
        "target_point_name": "Body_Front_Center_3",
        "fallback_point_name": "Body_Front_Center_2",
        "shape_style": "Curved",
    },
    "dress_back": {
        "target_point_name": "Body_Back_Center_3",
        "fallback_point_name": "Body_Back_Center_2",
        "shape_style": "Curved",
    },
    "dress_skirt_front": {
        "target_point_name": "Leg_Skirt_Front",
        "fallback_point_name": "Body_Front_Waist",
        "shape_style": "Curved",
    },
    "dress_skirt_back": {
        "target_point_name": "Leg_Skirt_Back",
        "fallback_point_name": "Body_Back_Waist",
        "shape_style": "Curved",
    },
    "collar_stand": {
        "target_point_name": "Neck_Collar",
        "fallback_point_name": "Neck_Back",
        "shape_style": "Curved",
    },
    "hood": {
        "target_point_name": "Head_Top_Back",
        "fallback_point_name": "Neck_Back",
        "shape_style": "Curved",
    },
    "yoke_front": {
        "target_point_name": "Body_Front_Center_1",
        "fallback_point_name": "Body_Front_Center_2",
        "shape_style": "Curved",
    },
    "yoke_back": {
        "target_point_name": "Body_Back_Center_1",
        "fallback_point_name": "Body_Back_Center_2",
        "shape_style": "Curved",
    },
    "placket": {
        "target_point_name": "Body_Front_Center_2",
        "fallback_point_name": "Body_Front_Center_3",
        "shape_style": "Flat",
    },
    "facing": {
        "target_point_name": "Neck_Front",
        "fallback_point_name": "Body_Front_Center_2",
        "shape_style": "Curved",
        "superimpose": "Under",
        "offset": -5,
    },
    "pocket": {
        "target_point_name": "Body_Front_4_L",
        "fallback_point_name": "Body_Front_Center_3",
        "shape_style": "Flat",
    },
    "lining_front": {
        "target_point_name": "Body_Front_Center_3",
        "fallback_point_name": "Body_Front_Center_2",
        "shape_style": "Curved",
        "superimpose": "Under",
        "offset": -5,
    },
    "lining_back": {
        "target_point_name": "Body_Back_Center_3",
        "fallback_point_name": "Body_Back_Center_2",
        "shape_style": "Curved",
        "superimpose": "Under",
        "offset": -5,
    },
    "lining_sleeve_left": {
        "target_point_name": "Arm_Outside_2_L",
        "fallback_point_name": "Arm_Front_2_L",
        "shape_style": "Curved",
        "superimpose": "Under",
        "offset": -5,
    },
    "lining_sleeve_right": {
        "target_point_name": "Arm_Outside_2_R",
        "fallback_point_name": "Arm_Front_2_R",
        "shape_style": "Curved",
        "superimpose": "Under",
        "offset": -5,
    },
}


@dataclass(frozen=True)
class AvatarPointInfo:
    """Metadata for one verified CLO avatar arrangement point."""

    name: str
    offset_x: int
    offset_y: int
    offset_z: int = 50
    orientation_deg: int = 180
    shape_style: str = "Curved"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_avatar_arrangement_points(
    arrangement_list_path: Optional[Union[str, Path]] = None,
) -> Dict[str, AvatarPointInfo]:
    """
    Load the 110 CLO avatar arrangement points from `phase0_output/arrangement_list.json`
    (or an explicit path), falling back to the embedded read-only snapshot if missing.
    """
    path = (
        Path(arrangement_list_path)
        if arrangement_list_path is not None
        else _repo_root() / "phase0_output" / "arrangement_list.json"
    )
    points: Dict[str, AvatarPointInfo] = {}
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, Mapping):
                    continue
                name = str(entry.get("ArrangementName", "")).strip()
                if not name:
                    continue
                ox = int(round(float(entry.get("ArrangementOffsetX", 50))))
                oy = int(round(float(entry.get("ArrangementOffsetY", 50))))
                oz = int(round(float(entry.get("ArrangementOffsetZ", 50))))
                ori = int(round(float(entry.get("ArrangementOrientation", 180))))
                style = str(entry.get("ArrangementType", "Curved"))
                if style not in ("Flat", "Curved"):
                    style = "Curved"
                points[name] = AvatarPointInfo(
                    name=name,
                    offset_x=ox,
                    offset_y=oy,
                    offset_z=oz,
                    orientation_deg=ori,
                    shape_style=style,
                )
    if not points:
        for name, ox, oy, style in _EMBEDDED_ARRANGEMENT_SNAPSHOT:
            points[name] = AvatarPointInfo(
                name=name,
                offset_x=ox,
                offset_y=oy,
                shape_style=style,
            )
    return points


def load_role_priors(
    roles_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Load `data/arrangement_priors/default_avatar_roles.json` merged with extended
    Phase 1 role priors (linings, hoods, yokes, pockets, plackets, facings, dresses).
    """
    merged: Dict[str, Dict[str, Any]] = {}
    path = (
        Path(roles_path)
        if roles_path is not None
        else _repo_root() / "data" / "arrangement_priors" / "default_avatar_roles.json"
    )
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        roles_raw = raw.get("roles", {}) if isinstance(raw, Mapping) else {}
        if isinstance(roles_raw, Mapping):
            for k, v in roles_raw.items():
                if isinstance(v, Mapping):
                    merged[str(k)] = dict(v)

    for k, v in _EXTENDED_ROLE_PRIORS.items():
        if k not in merged:
            merged[k] = dict(v)
    return merged


class ArrangementMapper:
    """
    Maps panel `(semantic_role, side, garment_category)` to validated CLO avatar
    `ArrangementSpec` entries and `AssemblyContext.panel_superimpose`.
    """

    def __init__(
        self,
        arrangement_list_path: Optional[Union[str, Path]] = None,
        roles_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.avatar_points: Dict[str, AvatarPointInfo] = load_avatar_arrangement_points(
            arrangement_list_path
        )
        self.role_priors: Dict[str, Dict[str, Any]] = load_role_priors(roles_path)

    def _resolve_valid_point(
        self,
        candidates: Iterable[Optional[str]],
    ) -> AvatarPointInfo:
        for cand in candidates:
            if cand and cand in self.avatar_points:
                return self.avatar_points[cand]
        raise ValueError(
            "Unable to resolve any valid avatar arrangement point from candidates; "
            f"loaded {len(self.avatar_points)} avatar points."
        )

    def _candidate_points_for_role(
        self,
        role: str,
        side: str,
        garment_category: str,
    ) -> Tuple[List[Optional[str]], Dict[str, Any]]:
        prior = dict(self.role_priors.get(role, {}))
        cands: List[Optional[str]] = []

        # Category & side refinements
        if role == "lining_front":
            if garment_category == "bottom":
                cands.extend(["Leg_Skirt_Front", "Leg_Front_L" if side == "left" else "Leg_Front_R"])
            else:
                cands.append("Body_Front_Center_3")
        elif role == "lining_back":
            if garment_category == "bottom":
                cands.extend(["Leg_Skirt_Back", "Leg_Back_L" if side == "left" else "Leg_Back_R"])
            else:
                cands.append("Body_Back_Center_3")
        elif role == "pocket":
            if garment_category == "bottom":
                if side == "right":
                    cands.extend(["Leg_Front_R", "Leg_Skirt_Front_R", "Leg_Skirt_Front"])
                else:
                    cands.extend(["Leg_Front_L", "Leg_Skirt_Front_L", "Leg_Skirt_Front"])
            else:
                if side == "right":
                    cands.extend(["Body_Front_4_R", "Body_Front_3_R", "Body_Front_Center_3"])
                elif side == "left":
                    cands.extend(["Body_Front_4_L", "Body_Front_3_L", "Body_Front_Center_3"])
                else:
                    cands.extend(["Body_Front_Center_3", "Body_Front_4_L"])
        elif role == "hood" and side in ("left", "right"):
            cands.extend([f"Head_{'L' if side == 'left' else 'R'}", "Head_Top_Back", "Neck_Back"])
        elif role == "yoke_front" and side in ("left", "right"):
            cands.extend([f"Body_Front_1_{'L' if side == 'left' else 'R'}", "Body_Front_Center_1"])
        elif role == "yoke_back" and side in ("left", "right"):
            cands.extend([f"Body_Back_1_{'L' if side == 'left' else 'R'}", "Body_Back_Center_1"])
        elif role == "sleeve" or (role.startswith("sleeve_") and role not in self.role_priors):
            cands.append("Arm_Outside_2_R" if side == "right" else "Arm_Outside_2_L")
        elif role == "cuff" or (role.startswith("cuff_") and role not in self.role_priors):
            cands.append("Wrist_Outside_R" if side == "right" else "Wrist_Outside_L")

        if prior.get("target_point_name"):
            cands.append(prior["target_point_name"])
        if prior.get("fallback_point_name"):
            cands.append(prior["fallback_point_name"])

        # Safe category fallback
        if garment_category == "bottom":
            cands.extend(["Leg_Skirt_Front", "Body_Front_Waist"])
        cands.extend(["Body_Front_Center_3", next(iter(self.avatar_points))])
        return (cands, prior)

    def map_panel(
        self,
        panel: PanelIR,
        *,
        garment_category: str = "top",
        confidence: float = 0.9,
        context: Optional[AssemblyContext] = None,
    ) -> ArrangementSpec:
        """
        Compute a validated `ArrangementSpec` for `panel` from its `semantic_role`
        and `side`, resolving `position_x`/`position_y` from `arrangement_list.json`.
        """
        role = panel.semantic_role or "unknown"
        side = panel.side or "unknown"
        cands, prior = self._candidate_points_for_role(role, side, garment_category)
        point = self._resolve_valid_point(cands)

        # Always resolve coordinates from arrangement_list.json (fallback 50, 50),
        # NEVER blindly inheriting placeholder position_x=0 from default_avatar_roles.json.
        pos_x = point.offset_x if point is not None else 50
        pos_y = point.offset_y if point is not None else 50

        shape_style = prior.get("shape_style") or point.shape_style or "Curved"
        if shape_style not in ("Flat", "Curved"):
            shape_style = "Curved"

        is_underlay = role.startswith("lining") or role == "facing"
        offset = int(prior.get("offset", -5 if is_underlay else 0))
        orientation_deg = int(prior.get("orientation_deg", 0))

        if context is not None:
            if is_underlay:
                context.panel_superimpose[panel.panel_id] = str(prior.get("superimpose", "Under"))
            else:
                context.panel_superimpose.setdefault(panel.panel_id, "None")

        spec = ArrangementSpec(
            target_point_name=point.name,
            shape_style=shape_style,
            position_x=int(pos_x),
            position_y=int(pos_y),
            offset=offset,
            orientation_deg=orientation_deg,
            confidence=max(0.0, min(1.0, float(confidence))),
        )
        spec.validate()
        return spec

    def map_assembly(
        self,
        assembly: GarmentAssembly,
        context: Optional[AssemblyContext] = None,
        *,
        confidences: Optional[Mapping[str, float]] = None,
        overwrite_existing: bool = True,
    ) -> Dict[str, ArrangementSpec]:
        """Assign validated `ArrangementSpec` to every panel in `assembly`."""
        mapped: Dict[str, ArrangementSpec] = {}
        category = assembly.metadata.garment_category
        for panel in assembly.panels:
            if not overwrite_existing and panel.arrangement is not None:
                if panel.arrangement.target_point_name in self.avatar_points:
                    mapped[panel.panel_id] = panel.arrangement
                    continue
            conf = float(confidences.get(panel.panel_id, 0.9)) if confidences else 0.9
            spec = self.map_panel(
                panel,
                garment_category=category,
                confidence=conf,
                context=context,
            )
            panel.arrangement = spec
            mapped[panel.panel_id] = spec
        return mapped
