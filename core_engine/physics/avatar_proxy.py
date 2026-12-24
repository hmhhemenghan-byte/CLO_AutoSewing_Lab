"""
Parametric 3D avatar body proxy and 2D-to-3D pre-drape panel placement.

Coordinate system (CLO 3D right-handed Y-up, millimeters):
  - +X: Avatar's Left (viewer's right when facing the front of the avatar)
  - +Y: Up (floor = 0 mm, waist ~1045 mm, chest ~1245 mm, neck ~1445 mm)
  - +Z: Forward (out of chest / front of body)

Every anchor pose provides an orthonormal right-handed frame `(tangent_u_3d, tangent_v_3d, normal_3d)`
satisfying `tangent_u_3d x tangent_v_3d = normal_3d` so that 2D `+x` maps to `+tangent_u_3d`,
2D `+y` maps to `+tangent_v_3d`, and outward fabric normals point along `+normal_3d`.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from core_engine.geometry.curves import ContourParam, build_panel_contour
from core_engine.ir import ArrangementSpec, AssemblyContext, PanelIR
from core_engine.semantics.arrangement_mapper import (
    AvatarPointInfo,
    load_avatar_arrangement_points,
)

Vec3 = Tuple[float, float, float]


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v / norm


def _to_vec3(arr: np.ndarray) -> Vec3:
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass(frozen=True)
class AnchorPose3D:
    """3D cylindrical/ellipsoidal anchor pose on the parametric avatar (units: mm)."""

    name: str
    center_3d: Vec3
    normal_3d: Vec3
    tangent_u_3d: Vec3
    tangent_v_3d: Vec3
    radius_mm: float
    axis_origin_3d: Vec3 = (0.0, 0.0, 0.0)
    ellipse_z_scale: float = 1.0
    region: str = "torso"
    default_offset_x: int = 50
    default_offset_y: int = 50


# Semantic-role fallback anchor names if a panel has no explicit ArrangementSpec
_ROLE_DEFAULT_ANCHOR: Dict[str, str] = {
    "bodice_front": "Body_Front_Center_3",
    "bodice_back": "Body_Back_Center_3",
    "dress_front": "Body_Front_Center_3",
    "dress_back": "Body_Back_Center_3",
    "lining_front": "Body_Front_Center_3",
    "lining_back": "Body_Back_Center_3",
    "yoke_front": "Body_Front_Center_1",
    "yoke_back": "Body_Back_Center_1",
    "placket": "Body_Front_Center_2",
    "facing": "Neck_Front",
    "pocket": "Body_Front_4_L",
    "collar": "Neck_Back",
    "collar_stand": "Neck_Collar",
    "hood": "Head_Top_Back",
    "waistband": "Body_Front_Waist",
    "skirt_front": "Leg_Skirt_Front",
    "skirt_back": "Leg_Skirt_Back",
    "dress_skirt_front": "Leg_Skirt_Front",
    "dress_skirt_back": "Leg_Skirt_Back",
    "sleeve_left": "Arm_Outside_2_L",
    "sleeve_right": "Arm_Outside_2_R",
    "lining_sleeve_left": "Arm_Outside_2_L",
    "lining_sleeve_right": "Arm_Outside_2_R",
    "cuff_left": "Wrist_Outside_L",
    "cuff_right": "Wrist_Outside_R",
    "pant_front_left": "Leg_Front_L",
    "pant_front_right": "Leg_Front_R",
    "pant_back_left": "Leg_Back_L",
    "pant_back_right": "Leg_Back_R",
}


def _vertical_cylinder_pose(
    name: str,
    axis_x: float,
    y: float,
    axis_z: float,
    theta_deg: float,
    radius_mm: float,
    *,
    ellipse_z_scale: float = 1.0,
    region: str = "torso",
    default_offset_x: int = 50,
    default_offset_y: int = 50,
) -> AnchorPose3D:
    """
    Build a pose on a vertical cylinder/ellipsoid centered at `(axis_x, y, axis_z)`.

    `theta_deg = 0` is `+Z` (Front), `+90` is `+X` (Avatar Left), `180` is `-Z` (Back),
    `-90` is `-X` (Avatar Right).
    """
    rad = math.radians(theta_deg)
    st = math.sin(rad)
    ct = math.cos(rad)

    normal = _normalize(np.array([st, 0.0, ct], dtype=np.float64))
    tangent_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tangent_u = _normalize(np.array([ct, 0.0, -st], dtype=np.float64))

    cx = axis_x + radius_mm * st
    cz = axis_z + (radius_mm * ellipse_z_scale) * ct
    return AnchorPose3D(
        name=name,
        center_3d=(cx, y, cz),
        normal_3d=_to_vec3(normal),
        tangent_u_3d=_to_vec3(tangent_u),
        tangent_v_3d=_to_vec3(tangent_v),
        radius_mm=float(radius_mm),
        axis_origin_3d=(axis_x, y, axis_z),
        ellipse_z_scale=float(ellipse_z_scale),
        region=region,
        default_offset_x=int(default_offset_x),
        default_offset_y=int(default_offset_y),
    )


def _arm_cylinder_pose(
    name: str,
    side: str,  # "L" or "R"
    station_t: float,  # 0.0 at shoulder -> 1.0 at wrist
    aspect: str,  # "Outside" | "Inside" | "Front" | "Back"
    radius_mm: float,
    *,
    default_offset_x: int = 50,
    default_offset_y: int = 50,
) -> AnchorPose3D:
    """
    Build a pose along an A-pose arm cylinder from shoulder `(±195, 1385, 0)`
    to wrist `(±340, 860, 0)`.
    """
    side_sign = 1.0 if side == "L" else -1.0
    shoulder = np.array([side_sign * 195.0, 1385.0, 0.0], dtype=np.float64)
    wrist = np.array([side_sign * 340.0, 860.0, 0.0], dtype=np.float64)
    axis_origin = shoulder + float(station_t) * (wrist - shoulder)

    # +v points UP along arm toward shoulder
    tangent_v = _normalize(shoulder - wrist)
    # arm_out points radially away from torso in XY plane, orthogonal to tangent_v
    arm_out = _normalize(np.array([side_sign * tangent_v[1], -side_sign * tangent_v[0], 0.0], dtype=np.float64))
    arm_front = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if aspect == "Outside":
        normal = arm_out
    elif aspect == "Inside":
        normal = -arm_out
    elif aspect == "Front":
        normal = arm_front
    elif aspect == "Back":
        normal = -arm_front
    else:
        normal = arm_out

    normal = _normalize(normal)
    # Right-handed frame u x v = n  =>  u = v x n
    tangent_u = _normalize(np.cross(tangent_v, normal))
    center = axis_origin + float(radius_mm) * normal
    region = "arm_l" if side == "L" else "arm_r"

    return AnchorPose3D(
        name=name,
        center_3d=_to_vec3(center),
        normal_3d=_to_vec3(normal),
        tangent_u_3d=_to_vec3(tangent_u),
        tangent_v_3d=_to_vec3(tangent_v),
        radius_mm=float(radius_mm),
        axis_origin_3d=_to_vec3(axis_origin),
        ellipse_z_scale=1.0,
        region=region,
        default_offset_x=int(default_offset_x),
        default_offset_y=int(default_offset_y),
    )


def _synthesize_pose_for_name(
    name: str,
    info: Optional[AvatarPointInfo] = None,
) -> AnchorPose3D:
    """Resolve any of CLO's 110 arrangement point names to a realistic 3D AnchorPose3D."""
    ox = info.offset_x if info is not None else 50
    oy = info.offset_y if info is not None else 50

    # --- Arms & Wrists ---
    if name.startswith("Arm_") or name.startswith("Wrist_"):
        parts = name.split("_")
        side = "R" if parts[-1] == "R" else "L"
        aspect = parts[1] if len(parts) >= 3 else "Outside"
        if name.startswith("Wrist_"):
            station_t = 0.94
            radius = 36.0
        else:
            lvl = parts[2] if len(parts) >= 4 else "2"
            if lvl == "1":
                station_t, radius = 0.22, 60.0
            elif lvl == "3":
                station_t, radius = 0.72, 46.0
            else:
                station_t, radius = 0.45, 54.0
        return _arm_cylinder_pose(
            name,
            side=side,
            station_t=station_t,
            aspect=aspect,
            radius_mm=radius,
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # --- Torso (Body_Front_*, Body_Back_*, Body_Side_*, Body_Waist_*) ---
    if name.startswith("Body_"):
        level_map = {
            "1": (1340.0, 158.0, 0.72),
            "2": (1245.0, 160.0, 0.76),
            "3": (1150.0, 152.0, 0.75),
            "4": (1045.0, 138.0, 0.76),
            "5": (940.0, 166.0, 0.74),
        }
        y, rx, z_scale = level_map["3"]
        if "Waist" in name:
            y, rx, z_scale = level_map["4"]
        else:
            for k, vals in level_map.items():
                if f"_{k}_" in name or name.endswith(f"_{k}"):
                    y, rx, z_scale = vals
                    break

        if name.startswith("Body_Front_Center") or name == "Body_Front_Waist":
            theta = 0.0
        elif name.startswith("Body_Back_Center") or name == "Body_Back_Waist":
            theta = 180.0
        elif name == "Body_Side_L" or name == "Body_Waist_L":
            theta = 90.0
        elif name == "Body_Side_R" or name == "Body_Waist_R":
            theta = -90.0
        elif name == "Body_Back_Side_L":
            theta = 125.0
        elif name == "Body_Back_Side_R":
            theta = -125.0
        elif name.startswith("Body_Front_"):
            theta = 28.0 if name.endswith("_L") else (-28.0 if name.endswith("_R") else 0.0)
        elif name.startswith("Body_Back_"):
            theta = 152.0 if name.endswith("_L") else (-152.0 if name.endswith("_R") else 180.0)
        else:
            theta = 0.0

        return _vertical_cylinder_pose(
            name,
            axis_x=0.0,
            y=y,
            axis_z=0.0,
            theta_deg=theta,
            radius_mm=rx,
            ellipse_z_scale=z_scale,
            region="torso",
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # --- Shoulders ---
    if name.startswith("Shoulder_"):
        side_sign = 1.0 if name.endswith("_L") else -1.0
        axis_origin = np.array([side_sign * 155.0, 1365.0, 0.0], dtype=np.float64)
        normal = _normalize(np.array([side_sign * 0.25, 0.968, 0.0], dtype=np.float64))
        tangent_v = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        tangent_u = _normalize(np.cross(tangent_v, normal))
        center = axis_origin + 58.0 * normal
        return AnchorPose3D(
            name=name,
            center_3d=_to_vec3(center),
            normal_3d=_to_vec3(normal),
            tangent_u_3d=_to_vec3(tangent_u),
            tangent_v_3d=_to_vec3(tangent_v),
            radius_mm=58.0,
            axis_origin_3d=_to_vec3(axis_origin),
            ellipse_z_scale=1.0,
            region="shoulder_l" if side_sign > 0 else "shoulder_r",
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # --- Neck ---
    if name.startswith("Neck_"):
        y = 1455.0 if name == "Neck_Collar" else 1445.0
        radius = 66.0 if name == "Neck_Collar" else 62.0
        if name == "Neck_Front":
            theta = 0.0
        elif name == "Neck_L":
            theta = 90.0
        elif name == "Neck_R":
            theta = -90.0
        else:  # Neck_Back, Neck_Collar
            theta = 180.0
        return _vertical_cylinder_pose(
            name,
            axis_x=0.0,
            y=y,
            axis_z=0.0,
            theta_deg=theta,
            radius_mm=radius,
            ellipse_z_scale=0.95,
            region="neck",
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # --- Head ---
    if name.startswith("Head"):
        if name == "Head_Top_Center":
            axis_origin = np.array([0.0, 1590.0, 0.0], dtype=np.float64)
            normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            tangent_v = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            tangent_u = _normalize(np.cross(tangent_v, normal))
            return AnchorPose3D(
                name=name,
                center_3d=(0.0, 1685.0, 0.0),
                normal_3d=_to_vec3(normal),
                tangent_u_3d=_to_vec3(tangent_u),
                tangent_v_3d=_to_vec3(tangent_v),
                radius_mm=95.0,
                axis_origin_3d=_to_vec3(axis_origin),
                region="head",
                default_offset_x=ox,
                default_offset_y=oy,
            )
        if name == "Head_Top_Back":
            axis_origin = np.array([0.0, 1590.0, 0.0], dtype=np.float64)
            normal = _normalize(np.array([0.0, 0.707, -0.707], dtype=np.float64))
            tangent_u = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            tangent_v = _normalize(np.cross(normal, tangent_u))
            return AnchorPose3D(
                name=name,
                center_3d=_to_vec3(axis_origin + 95.0 * normal),
                normal_3d=_to_vec3(normal),
                tangent_u_3d=_to_vec3(tangent_u),
                tangent_v_3d=_to_vec3(tangent_v),
                radius_mm=95.0,
                axis_origin_3d=_to_vec3(axis_origin),
                region="head",
                default_offset_x=ox,
                default_offset_y=oy,
            )
        if name == "Head_Top_Front":
            axis_origin = np.array([0.0, 1590.0, 0.0], dtype=np.float64)
            normal = _normalize(np.array([0.0, 0.707, 0.707], dtype=np.float64))
            tangent_u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            tangent_v = _normalize(np.cross(normal, tangent_u))
            return AnchorPose3D(
                name=name,
                center_3d=_to_vec3(axis_origin + 95.0 * normal),
                normal_3d=_to_vec3(normal),
                tangent_u_3d=_to_vec3(tangent_u),
                tangent_v_3d=_to_vec3(tangent_v),
                radius_mm=95.0,
                axis_origin_3d=_to_vec3(axis_origin),
                region="head",
                default_offset_x=ox,
                default_offset_y=oy,
            )

        y = 1570.0 if name == "Head_Front" else 1590.0
        if name == "Head_Front":
            theta = 0.0
        elif name == "Head_L":
            theta = 90.0
        elif name == "Head_R":
            theta = -90.0
        else:
            theta = 180.0
        return _vertical_cylinder_pose(
            name,
            axis_x=0.0,
            y=y,
            axis_z=0.0,
            theta_deg=theta,
            radius_mm=92.0,
            region="head",
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # --- Skirt cylinder ---
    if name.startswith("Leg_Skirt_"):
        if name == "Leg_Skirt_Front":
            theta = 0.0
        elif name == "Leg_Skirt_Front_L":
            theta = 28.0
        elif name == "Leg_Skirt_Front_R":
            theta = -28.0
        elif name == "Leg_Skirt_Back":
            theta = 180.0
        elif name == "Leg_Skirt_Back_L":
            theta = 152.0
        elif name == "Leg_Skirt_Back_R":
            theta = -152.0
        else:
            theta = 0.0
        return _vertical_cylinder_pose(
            name,
            axis_x=0.0,
            y=735.0,
            axis_z=0.0,
            theta_deg=theta,
            radius_mm=176.0,
            ellipse_z_scale=0.76,
            region="skirt",
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # --- Individual Legs & Ankles ---
    if name.startswith("Leg_") or name.startswith("Ankle_"):
        is_left = name.endswith("_L")
        axis_x = 95.0 if is_left else -95.0
        region = "leg_l" if is_left else "leg_r"

        if name.startswith("Ankle_"):
            y, radius = 110.0, 44.0
        elif "Calf" in name or "_Outside_3_" in name:
            y, radius = 330.0, 64.0
        elif "_Outside_1_" in name:
            y, radius = 820.0, 96.0
        else:
            # Leg_Front_*, Leg_Back_*, Leg_Outside_2_*
            y, radius = 560.0, 84.0

        if "Front" in name:
            theta = 0.0
        elif "Back" in name:
            theta = 180.0
        elif "Outside" in name:
            theta = 90.0 if is_left else -90.0
        elif "Inside" in name:
            theta = -90.0 if is_left else 90.0
        else:
            theta = 0.0

        return _vertical_cylinder_pose(
            name,
            axis_x=axis_x,
            y=y,
            axis_z=0.0,
            theta_deg=theta,
            radius_mm=radius,
            ellipse_z_scale=0.95,
            region=region,
            default_offset_x=ox,
            default_offset_y=oy,
        )

    # Fallback: mid-front torso
    return _vertical_cylinder_pose(
        name,
        axis_x=0.0,
        y=1150.0,
        axis_z=0.0,
        theta_deg=0.0,
        radius_mm=152.0,
        ellipse_z_scale=0.75,
        region="torso",
        default_offset_x=ox,
        default_offset_y=oy,
    )


class AvatarProxy:
    """
    Parametric 3D mannequin mapping all 110 CLO avatar arrangement point names
    (and semantic role defaults) to cylindrical/ellipsoidal `AnchorPose3D` poses.
    """

    def __init__(
        self,
        arrangement_list_path: Optional[Union[str, Path]] = None,
        *,
        fabric_clearance_mm: float = 12.0,
    ) -> None:
        self.fabric_clearance_mm = float(fabric_clearance_mm)
        self.avatar_points: Dict[str, AvatarPointInfo] = load_avatar_arrangement_points(
            arrangement_list_path
        )
        self.poses: Dict[str, AnchorPose3D] = {}
        for name, info in self.avatar_points.items():
            self.poses[name] = _synthesize_pose_for_name(name, info)

    def get_anchor_pose(
        self,
        point_name: Optional[str],
        *,
        semantic_role: str = "unknown",
        side: str = "unknown",
    ) -> AnchorPose3D:
        """
        Look up the 3D pose for `point_name`, synthesizing on-the-fly for custom names
        or falling back to `semantic_role` / `side` defaults.
        """
        if point_name:
            if point_name in self.poses:
                return self.poses[point_name]
            pose = _synthesize_pose_for_name(point_name, self.avatar_points.get(point_name))
            self.poses[point_name] = pose
            return pose

        fallback_name = self.default_anchor_for_role(semantic_role, side)
        if fallback_name in self.poses:
            return self.poses[fallback_name]
        return _synthesize_pose_for_name(fallback_name, self.avatar_points.get(fallback_name))

    def default_anchor_for_role(self, semantic_role: str, side: str = "unknown") -> str:
        role = (semantic_role or "unknown").strip().lower()
        if role in _ROLE_DEFAULT_ANCHOR:
            return _ROLE_DEFAULT_ANCHOR[role]
        if role == "sleeve":
            return "Arm_Outside_2_R" if side == "right" else "Arm_Outside_2_L"
        if role == "cuff":
            return "Wrist_Outside_R" if side == "right" else "Wrist_Outside_L"
        return "Body_Front_Center_3"

    def mirror_anchor_name(self, point_name: str) -> Optional[str]:
        """Return the left/right symmetric mirror of `point_name` if one exists."""
        if not point_name:
            return None
        if point_name.endswith("_L"):
            cand = point_name[:-2] + "_R"
            return cand if (cand in self.poses or cand in self.avatar_points) else None
        if point_name.endswith("_R"):
            cand = point_name[:-2] + "_L"
            return cand if (cand in self.poses or cand in self.avatar_points) else None
        return None


@dataclass
class Panel3DPlacement:
    """3D placement of a 2D panel contour onto the parametric AvatarProxy (units: mm)."""

    panel_id: str
    anchor_name: str
    pose: AnchorPose3D
    contour: ContourParam
    shape_style: str  # "Curved" | "Flat"
    orientation_deg: int
    center_3d: Vec3
    outward_normal_3d: Vec3
    radial_axis_dot: float
    points_3d: np.ndarray  # shape (M, 3), parallel to contour.points
    panel_cx: float
    panel_cy: float
    du_offset: float
    dv_offset: float
    wrap_radius_mm: float
    flip_sign: float
    cos_ori: float
    sin_ori: float

    def project_2d_to_3d(self, x: float, y: float) -> Vec3:
        """Project a single 2D pattern coordinate `(x, y)` in mm into 3D avatar space (mm)."""
        lx = (float(x) - self.panel_cx) + self.du_offset
        ly = (float(y) - self.panel_cy) + self.dv_offset

        origin = np.asarray(self.pose.axis_origin_3d, dtype=np.float64)
        n_vec = np.asarray(self.pose.normal_3d, dtype=np.float64)
        u_vec = np.asarray(self.pose.tangent_u_3d, dtype=np.float64)
        v_vec = np.asarray(self.pose.tangent_v_3d, dtype=np.float64)

        if self.shape_style == "Flat":
            # Flat plane tangent to anchor, rotated by orientation_deg around tangent_v
            u_rot = self.cos_ori * u_vec + self.sin_ori * n_vec
            anchor_surface = origin + self.wrap_radius_mm * n_vec
            if self.pose.ellipse_z_scale != 1.0:
                radial = anchor_surface - origin
                radial[2] *= self.pose.ellipse_z_scale
                anchor_surface = origin + radial
            pt = anchor_surface + lx * u_rot + ly * v_vec
            return _to_vec3(pt)

        # Curved cylindrical/ellipsoidal wrap around the limb/body axis
        r = max(20.0, self.wrap_radius_mm)
        alpha = (lx * self.flip_sign) / r
        radial = r * (math.cos(alpha) * n_vec + math.sin(alpha) * u_vec)
        if self.pose.ellipse_z_scale != 1.0:
            radial[2] *= self.pose.ellipse_z_scale
        pt = origin + ly * v_vec + radial
        return _to_vec3(pt)

    def param_to_3d(self, param: float) -> Vec3:
        """Map any normalized outer perimeter parameter `p in [0.0, 1.0]` to exact 3D `(x, y, z)` in mm."""
        x2d, y2d = self.contour.param_to_point(param)
        return self.project_2d_to_3d(x2d, y2d)

    def sample_interval_3d(
        self,
        start_param: float,
        end_param: float,
        num_samples: int = 5,
    ) -> np.ndarray:
        """
        Sample `num_samples` 3D points linearly in parameter from `start_param` to `end_param`.
        Respects reversed traversal (`start_param > end_param` when `direction=False`).
        """
        n = max(2, int(num_samples))
        ps = np.linspace(float(start_param), float(end_param), n, endpoint=True)
        out = np.empty((n, 3), dtype=np.float64)
        for i, p in enumerate(ps):
            out[i] = self.param_to_3d(float(p))
        return out

    def interval_length_mm(self, start_param: float, end_param: float) -> float:
        """Arc length in mm along the 2D outer contour between `start_param` and `end_param`."""
        return self.contour.interval_length_mm(start_param, end_param, wrap=False)


def _extract_raw_arrangement_map(
    panel: PanelIR,
    context: Optional[AssemblyContext],
) -> Optional[Mapping[str, Any]]:
    if context is None or not isinstance(context.raw_clo_pattern_json, Mapping):
        return None
    pat_list = context.raw_clo_pattern_json.get("PatternList")
    if not isinstance(pat_list, list):
        return None
    clo_id = context.panel_clo_ids.get(panel.panel_id) or panel.panel_id
    for pat in pat_list:
        if isinstance(pat, Mapping) and str(pat.get("ID") or "") == clo_id:
            arr_map = pat.get("ArrangementPointDataMap")
            if isinstance(arr_map, Mapping):
                return arr_map
    return None


def place_panel_in_3d(
    panel: PanelIR,
    context: Optional[AssemblyContext],
    proxy: Optional[AvatarProxy] = None,
) -> Panel3DPlacement:
    """
    Project a 2D `PanelIR` onto the parametric 3D `AvatarProxy`, honoring
    `shape_style` (`Curved` vs `Flat`), `position_x/y` (`fOffSetX/Y`),
    radial `offset`, and `orientation_deg` (`fAngle`).
    """
    avatar = proxy if proxy is not None else AvatarProxy()
    spans = context.panel_curves.get(panel.panel_id) if context is not None else None
    contour = build_panel_contour(panel, spans)

    arr: Optional[ArrangementSpec] = panel.arrangement
    raw_arr = _extract_raw_arrangement_map(panel, context)

    point_name: Optional[str] = None
    shape_style = "Curved"
    orientation_deg = 0
    radial_offset_mm = 0.0
    pos_x: Optional[int] = None
    pos_y: Optional[int] = None

    if arr is not None:
        point_name = arr.target_point_name
        shape_style = arr.shape_style if arr.shape_style in ("Curved", "Flat") else "Curved"
        orientation_deg = int(arr.orientation_deg)
        radial_offset_mm = float(arr.offset)
        pos_x = int(arr.position_x)
        pos_y = int(arr.position_y)
    elif raw_arr is not None:
        pn = str(raw_arr.get("PointName") or "").strip()
        if pn:
            point_name = pn
        if "fOffSetX" in raw_arr:
            try:
                pos_x = int(round(50.0 + float(raw_arr["fOffSetX"]) * 100.0))
            except (TypeError, ValueError):
                pos_x = None
        if "fOffSetY" in raw_arr:
            try:
                pos_y = int(round(50.0 + float(raw_arr["fOffSetY"]) * 100.0))
            except (TypeError, ValueError):
                pos_y = None
        if "fAngle" in raw_arr:
            try:
                orientation_deg = int(round(float(raw_arr["fAngle"])))
            except (TypeError, ValueError):
                orientation_deg = 0

    pose = avatar.get_anchor_pose(
        point_name,
        semantic_role=panel.semantic_role,
        side=panel.side,
    )

    # Panel 2D bounding center
    if len(contour.points) > 0:
        min_x = float(np.min(contour.points[:, 0]))
        max_x = float(np.max(contour.points[:, 0]))
        min_y = float(np.min(contour.points[:, 1]))
        max_y = float(np.max(contour.points[:, 1]))
        panel_cx = 0.5 * (min_x + max_x)
        panel_cy = 0.5 * (min_y + max_y)
    elif panel.vertices:
        xs = [v.x for v in panel.vertices]
        ys = [v.y for v in panel.vertices]
        panel_cx = 0.5 * (min(xs) + max(xs))
        panel_cy = 0.5 * (min(ys) + max(ys))
    else:
        panel_cx, panel_cy = 0.0, 0.0

    # Gentle offset from ArrangementSpec position_x/y (fOffSetX/Y) relative to anchor defaults.
    # Ignore placeholder defaults (position_x in {0, 50, default_offset_x}, position_y in {50, default_offset_y}).
    du_offset = 0.0
    dv_offset = 0.0
    if pos_x is not None and pos_x not in (0, 50, pose.default_offset_x):
        du_offset = ((float(pos_x) - float(pose.default_offset_x)) / 100.0) * 100.0
    if pos_y is not None and pos_y not in (50, pose.default_offset_y):
        dv_offset = ((float(pos_y) - float(pose.default_offset_y)) / 100.0) * 100.0

    # Orientation rotation around local vertical axis `tangent_v`
    ori_mod = orientation_deg % 360
    ori_rad = math.radians(ori_mod)
    cos_ori = math.cos(ori_rad)
    sin_ori = math.sin(ori_rad)
    flip_sign = 1.0 if cos_ori >= 0.0 else -1.0

    wrap_radius_mm = max(20.0, pose.radius_mm + avatar.fabric_clearance_mm + radial_offset_mm)

    n_vec = np.asarray(pose.normal_3d, dtype=np.float64)
    u_vec = np.asarray(pose.tangent_u_3d, dtype=np.float64)
    outward_normal = _normalize(cos_ori * n_vec - sin_ori * u_vec)
    radial_axis_dot = float(np.dot(outward_normal, n_vec))

    placement = Panel3DPlacement(
        panel_id=panel.panel_id,
        anchor_name=pose.name,
        pose=pose,
        contour=contour,
        shape_style=shape_style,
        orientation_deg=orientation_deg,
        center_3d=pose.center_3d,
        outward_normal_3d=_to_vec3(outward_normal),
        radial_axis_dot=radial_axis_dot,
        points_3d=np.zeros((0, 3), dtype=np.float64),
        panel_cx=panel_cx,
        panel_cy=panel_cy,
        du_offset=du_offset,
        dv_offset=dv_offset,
        wrap_radius_mm=wrap_radius_mm,
        flip_sign=flip_sign,
        cos_ori=cos_ori,
        sin_ori=sin_ori,
    )

    if len(contour.points) > 0:
        pts3 = np.empty((len(contour.points), 3), dtype=np.float64)
        for i, (px, py) in enumerate(contour.points):
            pts3[i] = placement.project_2d_to_3d(float(px), float(py))
        placement.points_3d = pts3

    placement.center_3d = placement.project_2d_to_3d(panel_cx, panel_cy)
    return placement
