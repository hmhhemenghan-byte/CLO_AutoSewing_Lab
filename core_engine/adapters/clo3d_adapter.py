"""
CLO 3D output adapter emitting `(clo_pattern_json_dict, garment_assembly_dict)`
and writing artifacts cleanly to disk.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from core_engine.ir import AssemblyContext, GarmentAssembly

from .clo_pattern_json_writer import write_clo_pattern_json


class CLO3DAdapter:
    """Target adapter converting `(GarmentAssembly, AssemblyContext)` to CLO 3D PatternJSON."""

    def emit(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Return `(clo_pattern_json_dict, garment_assembly_dict)`."""
        assembly_dict = assembly.to_dict()
        pattern_json = write_clo_pattern_json(assembly, context, output_path=None)
        return pattern_json, assembly_dict

    def write(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        *,
        pattern_json_path: Union[str, Path],
        assembly_json_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Emit and persist CLO PatternJSON and optional `GarmentAssembly` JSON."""
        p_path = Path(pattern_json_path)
        p_path.parent.mkdir(parents=True, exist_ok=True)

        assembly_dict = assembly.to_dict()
        pattern_json = write_clo_pattern_json(assembly, context, output_path=p_path)

        a_path: Optional[Path] = None
        if assembly_json_path is not None:
            a_path = Path(assembly_json_path)
            a_path.parent.mkdir(parents=True, exist_ok=True)
            a_path.write_text(
                json.dumps(assembly_dict, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        return {
            "clo_pattern_json": pattern_json,
            "garment_assembly": assembly_dict,
            "pattern_json_path": str(p_path),
            "assembly_json_path": str(a_path) if a_path is not None else None,
        }
