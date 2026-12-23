"""
Programmatic multi-category DXF & PatternJSON fixture builders for M4 E2E tests.

Note: `.gitignore` ignores `*.dxf`, so DXF fixtures are generated on demand
into `tmp_path` via `ezdxf`.
"""

from pathlib import Path

from .garment_builders import (
    build_dress_dxf,
    build_pants_dxf,
    build_skirt_dxf,
    build_top_dxf,
    load_curved_unseen_pattern_json,
)

FIXTURES_DIR = Path(__file__).resolve().parent
CURVED_UNSEEN_JSON_PATH = FIXTURES_DIR / "curved_unseen_garment.json"

__all__ = [
    "CURVED_UNSEEN_JSON_PATH",
    "FIXTURES_DIR",
    "build_dress_dxf",
    "build_pants_dxf",
    "build_skirt_dxf",
    "build_top_dxf",
    "load_curved_unseen_pattern_json",
]
