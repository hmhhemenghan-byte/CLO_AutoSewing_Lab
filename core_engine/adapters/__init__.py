"""
Target 3D software output adapters.

Exports:
  - `CLO3DAdapter`: Emits `(clo_pattern_json_dict, garment_assembly_dict)` and writes artifacts.
  - `write_clo_pattern_json`: Lossless/synthesizing CLO PatternJSON writer.
"""

from .clo3d_adapter import CLO3DAdapter
from .clo_pattern_json_writer import write_clo_pattern_json

__all__ = [
    "CLO3DAdapter",
    "write_clo_pattern_json",
]
