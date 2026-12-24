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

__all__ = [
    "AnchorPose3D",
    "AvatarProxy",
    "Panel3DPlacement",
    "PhysicsAuditReport",
    "PhysicsIssue",
    "audit_assembly_physics",
    "auto_repair_assembly",
    "place_panel_in_3d",
]
