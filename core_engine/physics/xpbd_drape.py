"""
Vectorized 3D XPBD pre-drape cloth simulation verifier.

Provides:
  - `triangulate_panel_2d`: Deterministic 2D panel triangulation via `shapely` + `scipy.spatial.Delaunay`
  - `build_avatar_collision_primitives`: Analytical collision primitives matching `AvatarProxy`
  - `DrapeSimConfig` & `DrapeSimResult`: Configuration, diagnostics, and Web UI v2 `to_preview_dict()`
  - `simulate_garment_drape`: Vectorized NumPy XPBD pre-drape simulator and defect detector
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import Delaunay, QhullError
import shapely
from shapely.geometry import Polygon

from core_engine.geometry.curves import build_panel_contour
from core_engine.ir import (
    AssemblyContext,
    GarmentAssembly,
    PanelIR,
    SeamIntervalPair,
)
from core_engine.physics.avatar_proxy import (
    AvatarProxy,
    Panel3DPlacement,
    place_panel_in_3d,
)
from core_engine.physics.seam_sanity import PhysicsIssue


@dataclass
class PanelTriMesh:
    """Triangulated 2D panel and its initial 3D placement."""

    panel_id: str
    vertices_2d: np.ndarray  # (V_p, 2)
    vertices_3d_init: np.ndarray  # (V_p, 3)
    triangles: np.ndarray  # (T_p, 3)
    edges: np.ndarray  # (E_p, 2)
    edge_rest_lengths: np.ndarray  # (E_p,)
    boundary_vertex_indices: np.ndarray  # (B_p,)
    boundary_params: np.ndarray  # (B_p,)


@dataclass
class DrapeSimConfig:
    """Parameters for the vectorized 3D XPBD pre-drape cloth simulator."""

    target_edge_mm: float = 40.0
    max_verts_per_panel: int = 160
    num_steps: int = 24
    substeps: int = 3
    dt: float = 0.012
    gravity_mm_s2: float = 980.0
    cloth_compliance: float = 1e-4
    seam_compliance: float = 5e-5
    damping: float = 0.88
    contact_friction: float = 0.85
    collision_margin_mm: float = 3.0
    seam_samples_per_pair: int = 5


@dataclass
class DrapeSimResult:
    """Result of `simulate_garment_drape`, including Web UI v2 preview export."""

    vertices_3d: np.ndarray  # (V, 3)
    triangles: np.ndarray  # (T, 3)
    panel_ranges: List[Dict[str, Any]] = field(default_factory=list)
    seam_diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    avatar_primitives: List[Dict[str, Any]] = field(default_factory=list)
    issues: List[PhysicsIssue] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    panel_clip_penetration_mm: Dict[str, float] = field(default_factory=dict)

    def to_preview_dict(self) -> Dict[str, Any]:
        """Serialize to the exact Web UI v2 `/api/sessions/<id>/preview-3d` schema."""
        safe_verts = np.nan_to_num(
            self.vertices_3d, nan=0.0, posinf=2000.0, neginf=-2000.0
        )
        panels_out: List[Dict[str, Any]] = []
        for pr in self.panel_ranges:
            v_start = int(pr["start_vertex"])
            v_count = int(pr["vertex_count"])
            t_start = int(pr["triangle_start"])
            t_count = int(pr["triangle_count"])

            panel_verts = safe_verts[v_start : v_start + v_count]
            local_tris = (
                self.triangles[t_start : t_start + t_count] - v_start
                if t_count > 0
                else np.zeros((0, 3), dtype=np.int64)
            )
            outline_indices = [
                int(idx) for idx in pr.get("outline_vertex_indices", []) if 0 <= int(idx) < v_count
            ]

            panels_out.append(
                {
                    "panel_id": str(pr["panel_id"]),
                    "semantic_role": str(pr.get("semantic_role", "unknown")),
                    "vertices": [
                        [round(float(c), 2) for c in v] for v in panel_verts
                    ],
                    "triangles": [
                        [int(i0), int(i1), int(i2)] for i0, i1, i2 in local_tris
                    ],
                    "outline_3d": [
                        [round(float(c), 2) for c in panel_verts[idx]]
                        for idx in outline_indices
                    ],
                }
            )

        seams_out: List[Dict[str, Any]] = [
            {
                "seam_id": str(sd["seam_id"]),
                "points_a": sd["points_a"],
                "points_b": sd["points_b"],
                "mean_gap_mm": float(sd["mean_gap_mm"]),
                "strain_ratio": float(sd["strain_ratio"]),
            }
            for sd in self.seam_diagnostics
        ]

        return {
            "sim_metrics": dict(self.metrics),
            "avatar_primitives": list(self.avatar_primitives),
            "panels": panels_out,
            "seams_3d": seams_out,
            "issues": [iss.to_dict() for iss in self.issues],
        }


def _largest_polygon(geom: Any) -> Optional[Polygon]:
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        polys = [g for g in geom.geoms if not g.is_empty and g.area > 0.0]
        return max(polys, key=lambda g: g.area) if polys else None
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0.0]
        return max(polys, key=lambda g: g.area) if polys else None
    return None


def _ensure_ccw_triangles(verts_2d: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if len(tris) == 0:
        return tris
    p0 = verts_2d[tris[:, 0]]
    p1 = verts_2d[tris[:, 1]]
    p2 = verts_2d[tris[:, 2]]
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )
    out = tris.copy()
    cw = cross < 0.0
    if np.any(cw):
        out[cw, 1], out[cw, 2] = tris[cw, 2], tris[cw, 1]
    return out


def _fallback_triangle_mesh(
    pts: np.ndarray,
    boundary_params: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(pts) < 3:
        base = pts[0] if len(pts) > 0 else np.array([0.0, 0.0], dtype=np.float64)
        v2d = np.array(
            [
                [base[0], base[1]],
                [base[0] + 10.0, base[1]],
                [base[0], base[1] + 10.0],
            ],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2]], dtype=np.int64)
        b_idx = np.array([0, 1, 2], dtype=np.int64)
        b_par = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
        return v2d, tris, b_idx, b_par

    # Sequential fan around vertex 0 (or centroid)
    n = len(pts)
    tris_list: List[List[int]] = []
    for i in range(1, n - 1):
        p0, p1, p2 = pts[0], pts[i], pts[i + 1]
        area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if area2 > 1e-6:
            tris_list.append([0, i, i + 1])

    if not tris_list:
        # Completely collinear vertices: synthesize a tiny thin-width triangle
        v2d = pts.copy()
        d = v2d[min(1, n - 1)] - v2d[0]
        norm = float(np.hypot(d[0], d[1]))
        if norm <= 1e-6:
            perp = np.array([0.0, 2.0], dtype=np.float64)
        else:
            perp = np.array([-d[1] / norm, d[0] / norm], dtype=np.float64) * 2.0
        v2d = np.vstack([v2d, (v2d[0] + v2d[n // 2]) * 0.5 + perp])
        tris = np.array([[0, n - 1, n]], dtype=np.int64)
        b_idx = np.arange(n, dtype=np.int64)
        return v2d, tris, b_idx, boundary_params

    tris = _ensure_ccw_triangles(pts, np.asarray(tris_list, dtype=np.int64))
    b_idx = np.arange(n, dtype=np.int64)
    return pts, tris, b_idx, boundary_params


def triangulate_panel_2d(
    panel: PanelIR,
    context: Optional[AssemblyContext] = None,
    *,
    target_edge_mm: float = 40.0,
    max_verts: int = 160,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministically triangulate a 2D `PanelIR` using `shapely` containment + `scipy.spatial.Delaunay`.

    Returns:
        `(vertices_2d (V_p, 2), triangles (T_p, 3), boundary_vertex_indices (B_p,), boundary_params (B_p,))`
    """
    spans = context.panel_curves.get(panel.panel_id) if context is not None else None
    contour = build_panel_contour(panel, spans)
    step = max(8.0, float(target_edge_mm))
    max_v = max(6, int(max_verts))

    if contour.total_length_mm <= 1e-6 or len(contour.points) < 3:
        if len(panel.vertices) >= 3:
            pts = np.asarray([[v.x, v.y] for v in panel.vertices], dtype=np.float64)
            bp = np.linspace(0.0, 1.0, len(pts), endpoint=False, dtype=np.float64)
            return _fallback_triangle_mesh(pts, bp)
        return _fallback_triangle_mesh(np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64))

    max_perim = max(8, min(max_v, int(math.floor(max_v * 0.6))))
    n_perim = max(8, min(max_perim, int(math.ceil(contour.total_length_mm / step))))
    boundary_params = np.linspace(0.0, 1.0, n_perim, endpoint=False, dtype=np.float64)
    perim_pts = np.asarray(
        [contour.param_to_point(float(p)) for p in boundary_params],
        dtype=np.float64,
    )

    poly_raw = Polygon(perim_pts)
    poly = _largest_polygon(poly_raw if poly_raw.is_valid else poly_raw.buffer(0.0))
    if poly is None or poly.area <= 1e-3:
        return _fallback_triangle_mesh(perim_pts, boundary_params)

    minx, miny, maxx, maxy = poly.bounds
    rem = max(0, max_v - n_perim)
    pts_chunks: List[np.ndarray] = [perim_pts]

    if rem > 0 and (maxx - minx) > 1e-3 and (maxy - miny) > 1e-3:
        w = maxx - minx
        h = maxy - miny
        g = step
        while (w / g) * (h / g) > rem * 1.4 and g < max(w, h):
            g *= 1.15
        xs = np.arange(minx + 0.5 * g, maxx, g, dtype=np.float64)
        ys = np.arange(miny + 0.5 * g, maxy, g, dtype=np.float64)
        if len(xs) > 0 and len(ys) > 0:
            gx, gy = np.meshgrid(xs, ys)
            gx_flat = gx.ravel()
            gy_flat = gy.ravel()
            inner = poly.buffer(-0.28 * min(g, step))
            if not inner.is_empty:
                inside_mask = shapely.contains_xy(inner, gx_flat, gy_flat)
                cand = np.column_stack([gx_flat[inside_mask], gy_flat[inside_mask]])
                if len(cand) > rem:
                    pick = np.linspace(0, len(cand) - 1, rem, dtype=np.int64)
                    cand = cand[pick]
                if len(cand) > 0:
                    pts_chunks.append(cand)

    verts_2d = np.vstack(pts_chunks)
    boundary_vertex_indices = np.arange(n_perim, dtype=np.int64)

    try:
        tri = Delaunay(verts_2d)
        simplices = tri.simplices
    except QhullError:
        try:
            tri = Delaunay(verts_2d, qhull_options="QJ")
            simplices = tri.simplices
        except QhullError:
            return _fallback_triangle_mesh(perim_pts, boundary_params)

    if len(simplices) == 0:
        return _fallback_triangle_mesh(perim_pts, boundary_params)

    centroids = verts_2d[simplices].mean(axis=1)
    p0 = verts_2d[simplices[:, 0]]
    p1 = verts_2d[simplices[:, 1]]
    p2 = verts_2d[simplices[:, 2]]
    area2 = np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    )
    in_poly = shapely.contains_xy(poly, centroids[:, 0], centroids[:, 1])
    keep = in_poly & (area2 > 1e-4)
    tris = simplices[keep]

    if len(tris) == 0:
        # Thin/sliver panel tolerance
        buffered = poly.buffer(0.5)
        in_buf = shapely.contains_xy(buffered, centroids[:, 0], centroids[:, 1])
        tris = simplices[in_buf & (area2 > 1e-4)]
    if len(tris) == 0:
        return _fallback_triangle_mesh(perim_pts, boundary_params)

    tris = _ensure_ccw_triangles(verts_2d, np.asarray(tris, dtype=np.int64))
    return verts_2d, tris, boundary_vertex_indices, boundary_params


def build_avatar_collision_primitives(proxy: AvatarProxy) -> List[Dict[str, Any]]:
    """
    Build deterministic analytical collision primitives matching `AvatarProxy`:
      - torso (shoulder slope, upper chest, waist)
      - neck & head
      - L/R upper & lower arms
      - L/R thigh & calf legs
    Every primitive uses `skin_radius_mm = max(20.0, pose.radius_mm - 2.0)`.
    """

    def _skin_r(anchor_name: str, fallback: float) -> float:
        pose = proxy.poses.get(anchor_name)
        r = pose.radius_mm if pose is not None else fallback
        return round(max(20.0, float(r) - 2.0), 3)

    arm_l_mid = [
        round(195.0 + 0.45 * (340.0 - 195.0), 2),
        round(1385.0 + 0.45 * (860.0 - 1385.0), 2),
        0.0,
    ]
    arm_r_mid = [-arm_l_mid[0], arm_l_mid[1], 0.0]

    return [
        {
            "id": "torso_shoulder",
            "region": "torso",
            "kind": "elliptic_cylinder",
            "p0": [0.0, 1340.0, 0.0],
            "p1": [0.0, 1385.0, 0.0],
            "radius_mm": 130.0,
            "z_scale": 0.60,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "torso_upper",
            "region": "torso",
            "kind": "elliptic_cylinder",
            "p0": [0.0, 1100.0, 0.0],
            "p1": [0.0, 1340.0, 0.0],
            "radius_mm": _skin_r("Body_Front_Center_3", 152.0),
            "z_scale": 0.75,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "torso_waist",
            "region": "torso",
            "kind": "elliptic_cylinder",
            "p0": [0.0, 1038.0, 0.0],
            "p1": [0.0, 1100.0, 0.0],
            "radius_mm": _skin_r("Body_Front_Waist", 138.0),
            "z_scale": 0.76,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "neck",
            "region": "neck",
            "kind": "elliptic_cylinder",
            "p0": [0.0, 1385.0, 0.0],
            "p1": [0.0, 1500.0, 0.0],
            "radius_mm": _skin_r("Neck_Back", 62.0),
            "z_scale": 0.95,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "head",
            "region": "head",
            "kind": "capsule",
            "p0": [0.0, 1590.0, 0.0],
            "p1": [0.0, 1605.0, 0.0],
            "radius_mm": _skin_r("Head_Front", 92.0),
            "z_scale": 1.0,
            "cap0": True,
            "cap1": True,
        },
        {
            "id": "arm_l_upper",
            "region": "arm_l",
            "kind": "capsule",
            "p0": [195.0, 1385.0, 0.0],
            "p1": arm_l_mid,
            "radius_mm": _skin_r("Arm_Outside_2_L", 54.0),
            "z_scale": 1.0,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "arm_l_lower",
            "region": "arm_l",
            "kind": "capsule",
            "p0": arm_l_mid,
            "p1": [340.0, 860.0, 0.0],
            "radius_mm": _skin_r("Arm_Outside_3_L", 46.0),
            "z_scale": 1.0,
            "cap0": False,
            "cap1": True,
        },
        {
            "id": "arm_r_upper",
            "region": "arm_r",
            "kind": "capsule",
            "p0": [-195.0, 1385.0, 0.0],
            "p1": arm_r_mid,
            "radius_mm": _skin_r("Arm_Outside_2_R", 54.0),
            "z_scale": 1.0,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "arm_r_lower",
            "region": "arm_r",
            "kind": "capsule",
            "p0": arm_r_mid,
            "p1": [-340.0, 860.0, 0.0],
            "radius_mm": _skin_r("Arm_Outside_3_R", 46.0),
            "z_scale": 1.0,
            "cap0": False,
            "cap1": True,
        },
        {
            "id": "leg_l_thigh",
            "region": "leg_l",
            "kind": "elliptic_cylinder",
            "p0": [95.0, 560.0, 0.0],
            "p1": [95.0, 860.0, 0.0],
            "radius_mm": _skin_r("Leg_Front_L", 84.0),
            "z_scale": 0.95,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "leg_l_calf",
            "region": "leg_l",
            "kind": "elliptic_cylinder",
            "p0": [95.0, 110.0, 0.0],
            "p1": [95.0, 560.0, 0.0],
            "radius_mm": _skin_r("Leg_Calf_Front_L", 64.0),
            "z_scale": 0.95,
            "cap0": True,
            "cap1": False,
        },
        {
            "id": "leg_r_thigh",
            "region": "leg_r",
            "kind": "elliptic_cylinder",
            "p0": [-95.0, 560.0, 0.0],
            "p1": [-95.0, 860.0, 0.0],
            "radius_mm": _skin_r("Leg_Front_R", 84.0),
            "z_scale": 0.95,
            "cap0": False,
            "cap1": False,
        },
        {
            "id": "leg_r_calf",
            "region": "leg_r",
            "kind": "elliptic_cylinder",
            "p0": [-95.0, 110.0, 0.0],
            "p1": [-95.0, 560.0, 0.0],
            "radius_mm": _skin_r("Leg_Calf_Front_R", 64.0),
            "z_scale": 0.95,
            "cap0": True,
            "cap1": False,
        },
    ]


def _project_vertices_3d(verts_2d: np.ndarray, pl: Panel3DPlacement) -> np.ndarray:
    """Vectorized projection of `(V_p, 2)` 2D pattern coordinates onto 3D `AvatarProxy`."""
    lx = (verts_2d[:, 0] - pl.panel_cx) + pl.du_offset
    ly = (verts_2d[:, 1] - pl.panel_cy) + pl.dv_offset

    origin = np.asarray(pl.pose.axis_origin_3d, dtype=np.float64)
    n_vec = np.asarray(pl.pose.normal_3d, dtype=np.float64)
    u_vec = np.asarray(pl.pose.tangent_u_3d, dtype=np.float64)
    v_vec = np.asarray(pl.pose.tangent_v_3d, dtype=np.float64)

    if pl.shape_style == "Flat":
        u_rot = pl.cos_ori * u_vec + pl.sin_ori * n_vec
        anchor_surface = origin + pl.wrap_radius_mm * n_vec
        if pl.pose.ellipse_z_scale != 1.0:
            radial = anchor_surface - origin
            radial[2] *= pl.pose.ellipse_z_scale
            anchor_surface = origin + radial
        return (
            anchor_surface[None, :]
            + lx[:, None] * u_rot[None, :]
            + ly[:, None] * v_vec[None, :]
        )

    r = max(20.0, pl.wrap_radius_mm)
    alpha = (lx * pl.flip_sign) / r
    radial = r * (
        np.cos(alpha)[:, None] * n_vec[None, :]
        + np.sin(alpha)[:, None] * u_vec[None, :]
    )
    if pl.pose.ellipse_z_scale != 1.0:
        radial[:, 2] *= pl.pose.ellipse_z_scale
    return origin[None, :] + ly[:, None] * v_vec[None, :] + radial


def _synthesize_fallback_intervals_from_seams(
    assembly: GarmentAssembly,
    placements: Dict[str, Panel3DPlacement],
) -> List[SeamIntervalPair]:
    from core_engine.ir import NormalizedInterval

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
        pairs.append(
            SeamIntervalPair(
                seam_id=seam.seam_id,
                first=NormalizedInterval(
                    panel_id=seam.panel_a,
                    start_param=a0 if seam.direction_a else a1,
                    end_param=a1 if seam.direction_a else a0,
                    direction=seam.direction_a,
                    is_internal=is_int_a,
                    inner_shape_index=seam.inner_shape_a,
                ),
                second=NormalizedInterval(
                    panel_id=seam.panel_b,
                    start_param=b0 if seam.direction_b else b1,
                    end_param=b1 if seam.direction_b else b0,
                    direction=seam.direction_b,
                    is_internal=is_int_b,
                    inner_shape_index=seam.inner_shape_b,
                ),
                confidence=seam.confidence,
                evidence=list(seam.evidence),
            )
        )
    return pairs


def _prepare_primitive_arrays(
    primitives: Sequence[Dict[str, Any]],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, bool, bool, bool]]:
    prepared = []
    for prim in primitives:
        p0 = np.asarray(prim["p0"], dtype=np.float64)
        p1 = np.asarray(prim["p1"], dtype=np.float64)
        ba = p1 - p0
        seg_len = float(np.linalg.norm(ba))
        u = ba / max(seg_len, 1e-9)
        is_vertical = abs(float(u[0])) < 1e-6 and abs(float(u[2])) < 1e-6
        prepared.append(
            (
                p0,
                ba,
                u,
                seg_len,
                float(prim["radius_mm"]),
                float(prim.get("z_scale", 1.0)),
                bool(prim.get("cap0", False)),
                bool(prim.get("cap1", False)),
                is_vertical,
            )
        )
    return prepared


def _evaluate_min_sdf(
    x: np.ndarray,
    prepared_prims: Sequence[
        Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, bool, bool, bool]
    ],
) -> np.ndarray:
    """Evaluate minimum signed distance from all vertices `x (V, 3)` to avatar primitives."""
    min_sdf = np.full(len(x), 1e9, dtype=np.float64)
    for p0, ba, u, seg_len, radius, z_scale, cap0, cap1, is_vertical in prepared_prims:
        rel = x - p0
        proj = rel @ u
        t_c = np.clip(proj / max(seg_len, 1e-9), 0.0, 1.0)
        closest = p0 + t_c[:, None] * ba
        diff = x - closest
        if is_vertical and z_scale != 1.0:
            rad = np.hypot(diff[:, 0], diff[:, 2] / z_scale)
        else:
            diff_perp = diff - ((diff @ u)[:, None] * u)
            rad = np.linalg.norm(diff_perp, axis=1)
        ax_out = np.where(proj < 0.0, -proj, np.where(proj > seg_len, proj - seg_len, 0.0))
        active = (ax_out == 0.0) | ((proj < 0.0) & cap0) | ((proj > seg_len) & cap1)
        d_tot = np.where(ax_out == 0.0, rad, np.hypot(rad, ax_out))
        sdf = np.where(active, d_tot - radius, 1e9)
        min_sdf = np.minimum(min_sdf, sdf)
    return min_sdf


def _project_avatar_collisions(
    x: np.ndarray,
    prepared_prims: Sequence[
        Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, bool, bool, bool]
    ],
    margin: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Push penetrating vertices outward to `margin` and return `(in_contact, contact_n, min_sdf_pre)`."""
    n_verts = len(x)
    in_contact = np.zeros(n_verts, dtype=bool)
    contact_n = np.zeros_like(x)
    min_sdf_pre = np.full(n_verts, 1e9, dtype=np.float64)

    for p0, ba, u, seg_len, radius, z_scale, cap0, cap1, is_vertical in prepared_prims:
        rel = x - p0
        proj = rel @ u
        t_c = np.clip(proj / max(seg_len, 1e-9), 0.0, 1.0)
        closest = p0 + t_c[:, None] * ba
        diff = x - closest

        if is_vertical and z_scale != 1.0:
            rad = np.hypot(diff[:, 0], diff[:, 2] / z_scale)
        else:
            diff_perp = diff - ((diff @ u)[:, None] * u)
            rad = np.linalg.norm(diff_perp, axis=1)

        ax_out = np.where(proj < 0.0, -proj, np.where(proj > seg_len, proj - seg_len, 0.0))
        active = (ax_out == 0.0) | ((proj < 0.0) & cap0) | ((proj > seg_len) & cap1)
        d_tot = np.where(ax_out == 0.0, rad, np.hypot(rad, ax_out))
        sdf = np.where(active, d_tot - radius, 1e9)
        min_sdf_pre = np.minimum(min_sdf_pre, sdf)

        hit = active & (sdf < margin)
        if np.any(hit):
            dh = diff[hit]
            if is_vertical and z_scale != 1.0:
                g_rad = np.column_stack(
                    [dh[:, 0], np.zeros(len(dh), dtype=np.float64), dh[:, 2] / (z_scale * z_scale)]
                )
                ax_sign = np.where(
                    proj[hit] < 0.0, -1.0, np.where(proj[hit] > seg_len, 1.0, 0.0)
                )
                g_raw = g_rad + ax_sign[:, None] * u[None, :]
            else:
                g_raw = dh
            gn = np.linalg.norm(g_raw, axis=1, keepdims=True)
            g_tot = np.where(
                gn > 1e-9,
                g_raw / np.maximum(gn, 1e-9),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
            x[hit] += (margin - sdf[hit])[:, None] * g_tot
            in_contact[hit] = True
            contact_n[hit] = g_tot

    return in_contact, contact_n, min_sdf_pre


def simulate_garment_drape(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    proxy: Optional[AvatarProxy] = None,
    *,
    config: Optional[DrapeSimConfig] = None,
) -> DrapeSimResult:
    """
    Run deterministic vectorized NumPy XPBD 3D pre-drape simulation over `assembly`.

    Detects:
      - `DRAPE_EXPLOSION` (error)
      - `BODY_CLIPPING` (error)
      - `SEAM_STRAIN_SPIKE` (error)
      - `GRAVITY_DROP` (warning for 0-seam orphan panels, error for sewn components)
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else DrapeSimConfig()
    avatar = proxy if proxy is not None else AvatarProxy()
    avatar_primitives = build_avatar_collision_primitives(avatar)
    prepared_prims = _prepare_primitive_arrays(avatar_primitives)

    if not assembly.panels:
        sim_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return DrapeSimResult(
            vertices_3d=np.zeros((0, 3), dtype=np.float64),
            triangles=np.zeros((0, 3), dtype=np.int64),
            panel_ranges=[],
            seam_diagnostics=[],
            avatar_primitives=avatar_primitives,
            issues=[],
            metrics={
                "sim_ms": sim_ms,
                "vertex_count": 0,
                "triangle_count": 0,
                "seam_spring_count": 0,
                "exploded": False,
                "max_displacement_mm": 0.0,
                "max_edge_strain": 0.0,
                "mean_edge_strain": 0.0,
                "body_clip_ratio": 0.0,
                "max_penetration_mm": 0.0,
                "max_seam_gap_mm": 0.0,
                "max_seam_strain": 0.0,
                "max_gravity_drop_mm": 0.0,
                "dropped_panels": [],
            },
        )

    placements: Dict[str, Panel3DPlacement] = {
        panel.panel_id: place_panel_in_3d(panel, context, avatar)
        for panel in assembly.panels
    }

    verts_3d_chunks: List[np.ndarray] = []
    tris_chunks: List[np.ndarray] = []
    edges_chunks: List[np.ndarray] = []
    rest_chunks: List[np.ndarray] = []
    panel_ranges: List[Dict[str, Any]] = []
    panel_meta: Dict[str, Tuple[int, int, int, Panel3DPlacement, PanelIR]] = {}

    v_offset = 0
    t_offset = 0
    for panel in assembly.panels:
        pl = placements[panel.panel_id]
        v2d, tris_local, boundary_idx, boundary_params = triangulate_panel_2d(
            panel,
            context,
            target_edge_mm=cfg.target_edge_mm,
            max_verts=cfg.max_verts_per_panel,
        )
        v3d_init = _project_vertices_3d(v2d, pl)

        if len(tris_local) > 0:
            e_raw = np.vstack(
                [tris_local[:, [0, 1]], tris_local[:, [1, 2]], tris_local[:, [2, 0]]]
            )
            edges_local = np.unique(np.sort(e_raw, axis=1), axis=0)
            rest_local = np.linalg.norm(
                v3d_init[edges_local[:, 1]] - v3d_init[edges_local[:, 0]], axis=1
            )
            edges_chunks.append(edges_local + v_offset)
            rest_chunks.append(rest_local)
            tris_chunks.append(tris_local + v_offset)

        n_v = len(v2d)
        n_t = len(tris_local)
        verts_3d_chunks.append(v3d_init)
        panel_ranges.append(
            {
                "panel_id": panel.panel_id,
                "semantic_role": panel.semantic_role,
                "start_vertex": v_offset,
                "vertex_count": n_v,
                "triangle_start": t_offset,
                "triangle_count": n_t,
                "outline_vertex_indices": [int(i) for i in boundary_idx],
            }
        )
        panel_meta[panel.panel_id] = (v_offset, n_v, len(boundary_idx), pl, panel)
        v_offset += n_v
        t_offset += n_t

    x = np.vstack(verts_3d_chunks)
    x_init = x.copy()
    v = np.zeros_like(x)
    triangles = (
        np.vstack(tris_chunks) if tris_chunks else np.zeros((0, 3), dtype=np.int64)
    )
    edges = np.vstack(edges_chunks) if edges_chunks else np.zeros((0, 2), dtype=np.int64)
    rest = (
        np.maximum(np.concatenate(rest_chunks), 1e-6)
        if rest_chunks
        else np.zeros(0, dtype=np.float64)
    )

    seam_pairs: Sequence[SeamIntervalPair] = (
        context.seam_intervals
        if context.seam_intervals
        else _synthesize_fallback_intervals_from_seams(assembly, placements)
    )

    # Build 4-node seam spring constraints for all outer seam pairs
    sa0_l: List[int] = []
    sa1_l: List[int] = []
    wa_l: List[float] = []
    sb0_l: List[int] = []
    sb1_l: List[int] = []
    wb_l: List[float] = []
    seam_groups: List[Tuple[str, str, str, int, int, float]] = []

    k_samples = max(2, int(cfg.seam_samples_per_pair))
    for pair in seam_pairs:
        if pair.first.is_internal or pair.second.is_internal:
            continue
        ma = panel_meta.get(pair.first.panel_id)
        mb = panel_meta.get(pair.second.panel_id)
        if ma is None or mb is None or ma[2] < 2 or mb[2] < 2:
            continue

        idx_start = len(sa0_l)
        ps_a = np.linspace(float(pair.first.start_param), float(pair.first.end_param), k_samples)
        ps_b = np.linspace(float(pair.second.start_param), float(pair.second.end_param), k_samples)
        for pa_val, pb_val in zip(ps_a, ps_b):
            fa = (pa_val % 1.0) * ma[2]
            ia0 = int(math.floor(fa)) % ma[2]
            ia1 = (ia0 + 1) % ma[2]
            fwa = fa - math.floor(fa)

            fb = (pb_val % 1.0) * mb[2]
            ib0 = int(math.floor(fb)) % mb[2]
            ib1 = (ib0 + 1) % mb[2]
            fwb = fb - math.floor(fb)

            sa0_l.append(ma[0] + ia0)
            sa1_l.append(ma[0] + ia1)
            wa_l.append(fwa)
            sb0_l.append(mb[0] + ib0)
            sb1_l.append(mb[0] + ib1)
            wb_l.append(fwb)

        len_a = ma[3].interval_length_mm(pair.first.start_param, pair.first.end_param)
        len_b = mb[3].interval_length_mm(pair.second.start_param, pair.second.end_param)
        seam_len = max(0.5 * (len_a + len_b), 40.0)
        seam_groups.append(
            (
                pair.seam_id,
                pair.first.panel_id,
                pair.second.panel_id,
                idx_start,
                len(sa0_l),
                seam_len,
            )
        )

    sa0 = np.asarray(sa0_l, dtype=np.int64)
    sa1 = np.asarray(sa1_l, dtype=np.int64)
    wa = np.asarray(wa_l, dtype=np.float64)
    sb0 = np.asarray(sb0_l, dtype=np.int64)
    sb1 = np.asarray(sb1_l, dtype=np.int64)
    wb = np.asarray(wb_l, dtype=np.float64)

    # Initial SDF penetration before collision push-out (with Under-lining clearance allowance)
    under_allowance = np.zeros(len(x), dtype=np.float64)
    for pr in panel_ranges:
        pid = pr["panel_id"]
        if context.panel_superimpose.get(pid) == "Under":
            s, c = int(pr["start_vertex"]), int(pr["vertex_count"])
            under_allowance[s : s + c] = 6.0

    init_raw_sdf = _evaluate_min_sdf(x_init, prepared_prims) + under_allowance
    resolved_raw_sdf = init_raw_sdf.copy()

    # Vectorized XPBD simulation loop
    num_steps = max(0, int(cfg.num_steps))
    substeps = max(1, int(cfg.substeps))
    dt = max(1e-4, float(cfg.dt))
    h = dt / float(substeps)
    # Pre-drape gravity scaled from 980 cm/s^2 -> ~8500 mm/s^2 effective 1G pre-drape
    g_eff = float(cfg.gravity_mm_s2) * (8500.0 / 980.0)
    g_vec = np.array([0.0, -g_eff, 0.0], dtype=np.float64)

    alpha_cloth = float(cfg.cloth_compliance) / (h * h)
    alpha_seam = float(cfg.seam_compliance) / (dt * dt)
    margin = float(cfg.collision_margin_mm)
    friction = max(0.0, min(1.0, float(cfg.contact_friction)))
    damping = max(0.0, min(1.0, float(cfg.damping)))

    exploded = False
    for step in range(num_steps):
        ramp = min(1.0, float(step) / 6.0)
        for _ in range(substeps):
            v += h * (ramp * g_vec)
            x_prev = x.copy()
            x += h * v

            # 1. Seam spring constraints (momentum-isolated so initial seam closure doesn't catapult)
            if len(sa0) > 0:
                x_before_seam = x.copy()
                pa_pt = (1.0 - wa)[:, None] * x[sa0] + wa[:, None] * x[sa1]
                pb_pt = (1.0 - wb)[:, None] * x[sb0] + wb[:, None] * x[sb1]
                diff = pa_pt - pb_pt
                denom = (1.0 - wa) ** 2 + wa ** 2 + (1.0 - wb) ** 2 + wb ** 2 + alpha_seam
                corr = (-0.65 / np.maximum(denom, 1e-9))[:, None] * diff
                np.add.at(x, sa0, (1.0 - wa)[:, None] * corr)
                np.add.at(x, sa1, wa[:, None] * corr)
                np.add.at(x, sb0, -(1.0 - wb)[:, None] * corr)
                np.add.at(x, sb1, -wb[:, None] * corr)
                x_prev += x - x_before_seam

            # 2. Cloth edge distance constraints (2 Jacobi passes)
            if len(edges) > 0:
                for _ in range(2):
                    d = x[edges[:, 1]] - x[edges[:, 0]]
                    edge_len = np.linalg.norm(d, axis=1)
                    valid = edge_len > 1e-9
                    n = np.zeros_like(d)
                    n[valid] = d[valid] / edge_len[valid, None]
                    dl = -0.35 * (edge_len - rest) / (2.0 + alpha_cloth)
                    corr = dl[:, None] * n
                    np.add.at(x, edges[:, 0], -corr)
                    np.add.at(x, edges[:, 1], corr)

            # 3. Avatar collision projection + contact friction
            in_contact, contact_n, _ = _project_avatar_collisions(
                x, prepared_prims, margin
            )

            if not np.all(np.isfinite(x)):
                exploded = True
                break

            v = (x - x_prev) / h
            if np.any(in_contact):
                vn_scalar = np.sum(v[in_contact] * contact_n[in_contact], axis=1, keepdims=True)
                vt = v[in_contact] - vn_scalar * contact_n[in_contact]
                v[in_contact] = (
                    np.maximum(0.0, vn_scalar) * contact_n[in_contact]
                    + (1.0 - friction) * vt
                )
        if exploded:
            break
        v *= damping

    # Check numerical stability / explosion metrics
    if not np.all(np.isfinite(x)):
        exploded = True

    if exploded:
        disp_norm = np.zeros(len(x), dtype=np.float64)
        max_disp = 9999.0
    else:
        disp_norm = np.linalg.norm(x - x_init, axis=1)
        max_disp = float(np.max(disp_norm)) if len(disp_norm) > 0 else 0.0
        if not math.isfinite(max_disp) or max_disp > 1500.0:
            exploded = True

    if len(edges) > 0 and np.all(np.isfinite(x)):
        final_lens = np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1)
        edge_strains = np.abs(final_lens - rest) / rest
        max_edge_strain = float(np.max(edge_strains))
        p95_edge_strain = float(np.percentile(edge_strains, 95))
        mean_edge_strain = float(np.mean(edge_strains))
        if (
            not math.isfinite(max_edge_strain)
            or (max_edge_strain > 2.5 and p95_edge_strain > 1.2)
            or mean_edge_strain > 0.75
        ):
            exploded = True
    elif exploded:
        max_edge_strain = 9999.0
        mean_edge_strain = 9999.0
    else:
        max_edge_strain = 0.0
        mean_edge_strain = 0.0

    # Sanitize coordinates for downstream JSON/UI safety
    safe_x = np.nan_to_num(x, nan=0.0, posinf=2000.0, neginf=-2000.0)

    # Body clipping metrics (from initial placement + residual post-simulation penetration)
    if np.all(np.isfinite(x)):
        resolved_raw_sdf = _evaluate_min_sdf(safe_x, prepared_prims) + under_allowance
    worst_sdf = np.minimum(init_raw_sdf, resolved_raw_sdf)
    penetrations = np.maximum(0.0, -worst_sdf)
    max_penetration_mm = float(np.max(penetrations)) if len(penetrations) > 0 else 0.0
    body_clip_ratio = float(np.mean(penetrations > 0.25)) if len(penetrations) > 0 else 0.0

    issues: List[PhysicsIssue] = []

    if exploded:
        issues.append(
            PhysicsIssue(
                code="DRAPE_EXPLOSION",
                severity="error",
                seam_id=None,
                panel_ids=[p.panel_id for p in assembly.panels],
                metric_value=round(
                    min(9999.0, max(max_disp, max_edge_strain)), 3
                ),
                message=(
                    f"XPBD pre-drape simulation became numerically unstable "
                    f"(max_disp={min(9999.0, max_disp):.1f} mm, max_edge_strain={min(9999.0, max_edge_strain):.2f})."
                ),
                suggested_fix=(
                    "Verify panel 3D arrangement orientations, switch Flat panels to Curved, or resolve crossed seams."
                ),
            )
        )

    panel_clip_penetration_mm: Dict[str, float] = {}
    for pr in panel_ranges:
        pid = pr["panel_id"]
        s, c = int(pr["start_vertex"]), int(pr["vertex_count"])
        p_pen = penetrations[s : s + c]
        p_max_pen = float(np.max(p_pen)) if c > 0 else 0.0
        p_clip_ratio = float(np.mean(p_pen > 0.25)) if c > 0 else 0.0
        panel_clip_penetration_mm[pid] = round(p_max_pen, 2)
        if p_max_pen > 12.0 or p_clip_ratio > 0.15:
            issues.append(
                PhysicsIssue(
                    code="BODY_CLIPPING",
                    severity="error",
                    seam_id=None,
                    panel_ids=[pid],
                    metric_value=round(max(p_max_pen, p_clip_ratio * 100.0), 2),
                    message=(
                        f"Panel '{pid}' clips into the 3D avatar proxy "
                        f"(max_penetration={p_max_pen:.1f} mm, clip_ratio={p_clip_ratio*100:.1f}%)."
                    ),
                    suggested_fix=(
                        f"Increase radial offset on panel '{pid}' by +{math.ceil(p_max_pen + 8.0)} mm "
                        f"or switch shape_style to 'Curved'."
                    ),
                )
            )

    # Seam diagnostics & SEAM_STRAIN_SPIKE
    seam_diagnostics: List[Dict[str, Any]] = []
    max_seam_gap_mm = 0.0
    max_seam_strain = 0.0
    panel_max_incident_gap: Dict[str, float] = {p.panel_id: 0.0 for p in assembly.panels}

    if len(sa0) > 0:
        pa_pts_all = (1.0 - wa)[:, None] * safe_x[sa0] + wa[:, None] * safe_x[sa1]
        pb_pts_all = (1.0 - wb)[:, None] * safe_x[sb0] + wb[:, None] * safe_x[sb1]
        all_gaps = np.linalg.norm(pa_pts_all - pb_pts_all, axis=1)

        for seam_id, pa_id, pb_id, idx0, idx1, seam_len in seam_groups:
            seg_gaps = all_gaps[idx0:idx1]
            mean_gap = float(np.mean(seg_gaps)) if len(seg_gaps) > 0 else 0.0
            max_gap = float(np.max(seg_gaps)) if len(seg_gaps) > 0 else 0.0
            strain_ratio = mean_gap / max(seam_len, 1e-6)

            pts_a = [
                [round(float(c), 2) for c in pt]
                for pt in pa_pts_all[idx0:idx1]
            ]
            pts_b = [
                [round(float(c), 2) for c in pt]
                for pt in pb_pts_all[idx0:idx1]
            ]
            seam_diagnostics.append(
                {
                    "seam_id": seam_id,
                    "points_a": pts_a,
                    "points_b": pts_b,
                    "mean_gap_mm": round(mean_gap, 2),
                    "max_gap_mm": round(max_gap, 2),
                    "strain_ratio": round(strain_ratio, 4),
                }
            )

            max_seam_gap_mm = max(max_seam_gap_mm, mean_gap)
            max_seam_strain = max(max_seam_strain, strain_ratio)
            panel_max_incident_gap[pa_id] = max(panel_max_incident_gap.get(pa_id, 0.0), mean_gap)
            panel_max_incident_gap[pb_id] = max(panel_max_incident_gap.get(pb_id, 0.0), mean_gap)

            if pa_id != pb_id and (mean_gap > 95.0 or strain_ratio > 0.65):
                issues.append(
                    PhysicsIssue(
                        code="SEAM_STRAIN_SPIKE",
                        severity="error",
                        seam_id=seam_id,
                        panel_ids=[pa_id, pb_id],
                        metric_value=round(max(mean_gap, strain_ratio), 3),
                        message=(
                            f"Seam '{seam_id}' ({pa_id} <-> {pb_id}) failed to close under XPBD pre-drape "
                            f"(mean_gap={mean_gap:.1f} mm, strain_ratio={strain_ratio:.2f})."
                        ),
                        suggested_fix=(
                            "Check seam direction, L/R panel mirror assignment, or incompatible seam pairing."
                        ),
                    )
                )

    # Gravity drop detection (connected-component aware)
    adj: Dict[str, Set[str]] = {p.panel_id: set() for p in assembly.panels}
    outer_seam_counts: Dict[str, int] = {p.panel_id: 0 for p in assembly.panels}
    for _, pa_id, pb_id, _, _, _ in seam_groups:
        if pa_id in adj and pb_id in adj:
            outer_seam_counts[pa_id] += 1
            outer_seam_counts[pb_id] += 1
            if pa_id != pb_id:
                adj[pa_id].add(pb_id)
                adj[pb_id].add(pa_id)
    # Also include assembly.seams outer connectivity if seam_intervals omitted any
    for seam in assembly.seams:
        if seam.inner_shape_a is None and seam.inner_shape_b is None:
            if seam.panel_a in adj and seam.panel_b in adj:
                outer_seam_counts[seam.panel_a] = max(outer_seam_counts[seam.panel_a], 1)
                outer_seam_counts[seam.panel_b] = max(outer_seam_counts[seam.panel_b], 1)
                if seam.panel_a != seam.panel_b:
                    adj[seam.panel_a].add(seam.panel_b)
                    adj[seam.panel_b].add(seam.panel_a)

    panel_delta_y: Dict[str, float] = {}
    panel_final_y_mean: Dict[str, float] = {}
    panel_vert_count: Dict[str, int] = {}
    for pr in panel_ranges:
        pid = pr["panel_id"]
        s, c = int(pr["start_vertex"]), int(pr["vertex_count"])
        if c > 0 and not exploded:
            dy = float(np.mean(safe_x[s : s + c, 1] - x_init[s : s + c, 1]))
            y_fin = float(np.mean(safe_x[s : s + c, 1]))
        else:
            dy = 0.0
            y_fin = float(np.mean(x_init[s : s + c, 1])) if c > 0 else 0.0
        panel_delta_y[pid] = dy
        panel_final_y_mean[pid] = y_fin
        panel_vert_count[pid] = c

    # Connected components
    visited: Set[str] = set()
    components: List[List[str]] = []
    for p in assembly.panels:
        pid = p.panel_id
        if pid in visited:
            continue
        stack = [pid]
        comp: List[str] = []
        visited.add(pid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adj.get(cur, ())):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        components.append(comp)

    dropped_panels: List[str] = []
    max_gravity_drop_mm = 0.0
    for pid, dy in panel_delta_y.items():
        if dy < 0.0:
            max_gravity_drop_mm = max(max_gravity_drop_mm, -dy)

    for comp in components:
        if len(comp) == 1:
            pid = comp[0]
            dy = panel_delta_y[pid]
            if dy < -120.0:
                dropped_panels.append(pid)
                has_outer = outer_seam_counts.get(pid, 0) > 0
                sev = "error" if has_outer else "warning"
                issues.append(
                    PhysicsIssue(
                        code="GRAVITY_DROP",
                        severity=sev,
                        seam_id=None,
                        panel_ids=[pid],
                        metric_value=round(dy, 2),
                        message=(
                            f"Panel '{pid}' dropped {abs(dy):.1f} mm under pre-drape gravity "
                            f"({'0 outer seams' if not has_outer else 'unsupported on avatar'})."
                        ),
                        suggested_fix=(
                            "Attach panel to garment seams or adjust arrangement anchor/curvature onto avatar body."
                        ),
                    )
                )
        else:
            tot_v = sum(panel_vert_count[pid] for pid in comp)
            comp_dy = (
                sum(panel_delta_y[pid] * panel_vert_count[pid] for pid in comp) / float(tot_v)
                if tot_v > 0
                else 0.0
            )
            if comp_dy < -120.0:
                for pid in comp:
                    if panel_delta_y[pid] < -120.0:
                        dropped_panels.append(pid)
                issues.append(
                    PhysicsIssue(
                        code="GRAVITY_DROP",
                        severity="error",
                        seam_id=None,
                        panel_ids=list(comp),
                        metric_value=round(comp_dy, 2),
                        message=(
                            f"Sewn component {comp} dropped {abs(comp_dy):.1f} mm under pre-drape gravity "
                            "without sufficient avatar support."
                        ),
                        suggested_fix=(
                            "Verify garment arrangement anchors and radial offsets so panels rest on the avatar."
                        ),
                    )
                )
            else:
                # Check if an individual panel fell away below its neighbors or stretched its seam
                for pid in comp:
                    dy = panel_delta_y[pid]
                    if dy >= -120.0:
                        continue
                    nbrs = adj.get(pid, set())
                    min_nbr_y = (
                        min(panel_final_y_mean[n] for n in nbrs)
                        if nbrs
                        else panel_final_y_mean[pid]
                    )
                    fell_below_garment = panel_final_y_mean[pid] < (min_nbr_y - 80.0)
                    seam_broken = panel_max_incident_gap.get(pid, 0.0) > 95.0
                    if fell_below_garment or seam_broken:
                        dropped_panels.append(pid)
                        issues.append(
                            PhysicsIssue(
                                code="GRAVITY_DROP",
                                severity="error",
                                seam_id=None,
                                panel_ids=[pid],
                                metric_value=round(dy, 2),
                                message=(
                                    f"Panel '{pid}' dropped {abs(dy):.1f} mm away from its connected component."
                                ),
                                suggested_fix=(
                                    "Check arrangement offset and seam connections supporting this panel."
                                ),
                            )
                        )

    sim_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics: Dict[str, Any] = {
        "sim_ms": sim_ms,
        "vertex_count": int(len(safe_x)),
        "triangle_count": int(len(triangles)),
        "seam_spring_count": int(len(sa0)),
        "exploded": bool(exploded),
        "max_displacement_mm": round(min(9999.0, float(max_disp)), 2),
        "max_edge_strain": round(min(9999.0, float(max_edge_strain)), 4),
        "mean_edge_strain": round(min(9999.0, float(mean_edge_strain)), 4),
        "body_clip_ratio": round(float(body_clip_ratio), 4),
        "max_penetration_mm": round(float(max_penetration_mm), 2),
        "max_seam_gap_mm": round(float(max_seam_gap_mm), 2),
        "max_seam_strain": round(float(max_seam_strain), 4),
        "max_gravity_drop_mm": round(float(max_gravity_drop_mm), 2),
        "dropped_panels": sorted(set(dropped_panels)),
    }

    return DrapeSimResult(
        vertices_3d=safe_x,
        triangles=triangles,
        panel_ranges=panel_ranges,
        seam_diagnostics=seam_diagnostics,
        avatar_primitives=avatar_primitives,
        issues=issues,
        metrics=metrics,
        panel_clip_penetration_mm=panel_clip_penetration_mm,
    )
