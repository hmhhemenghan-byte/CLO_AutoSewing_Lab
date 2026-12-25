"""
Phase 3 Pre-Drape 3D Physics Sanity Checker & Seam Auto-Repair Engine.

Public API:
  - AvatarProxy
  - AnchorPose3D
  - Panel3DPlacement
  - place_panel_in_3d
  - PhysicsIssue
  - PhysicsAuditReport
  - audit_assembly_physics
  - auto_repair_assembly
"""

from .auto_repair import auto_repair_assembly
from .avatar_proxy import (
    AnchorPose3D,
    AvatarProxy,
    Panel3DPlacement,
    place_panel_in_3d,
)
from .seam_sanity import (
    PhysicsAuditReport,
    PhysicsIssue,
    audit_assembly_physics,
)
from .xpbd_drape import (
    DrapeSimConfig,
    DrapeSimResult,
    PanelTriMesh,
    build_avatar_collision_primitives,
    simulate_garment_drape,
    triangulate_panel_2d,
)

__all__ = [
    "AnchorPose3D",
    "AvatarProxy",
    "DrapeSimConfig",
    "DrapeSimResult",
    "Panel3DPlacement",
    "PanelTriMesh",
    "PhysicsAuditReport",
    "PhysicsIssue",
    "audit_assembly_physics",
    "auto_repair_assembly",
    "build_avatar_collision_primitives",
    "place_panel_in_3d",
    "simulate_garment_drape",
    "triangulate_panel_2d",
]
