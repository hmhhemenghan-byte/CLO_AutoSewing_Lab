# -*- coding: utf-8 -*-
"""
Phase 0 - Gate 0 & Gate 1a Probe Script for CLO Standalone (v2025.0.128).

Purpose:
  1. Verify Gate 0: whether CLO Standalone OnlineAuth allows Python API imports
     and execution without license/authentication errors.
  2. Verify Gate 1a: capture exact undocumented runtime schemas for:
       - pattern_api.ExportPatternJSON
       - pattern_api.GetPatternInformation(0)
       - pattern_api.GetPatternInputInformation()
       - pattern_api.GetArrangementList()
       - pattern_api.GetArrangementOfPattern()
       - pattern_api.GetAllStitchProperty()
       - export_api.ExportDXF

Compatibility:
  Strictly pure Python 3.7 standard library (matching CLO's embedded runtime).
  Read-only with respect to the CLO scene (does not modify patterns or seams).
"""

import json
import os
import sys
import time
import traceback

OUT_DIR = r"H:\CLO_AutoSewing_Lab\phase0_output"
API_MODULES = [
    "pattern_api",
    "utility_api",
    "import_api",
    "export_api",
    "fabric_api",
    "rest_api",
    "ApiTypes",
]


def _ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def _write_raw_or_json(path, value):
    """If value is a JSON string, pretty-print it; otherwise store as raw wrapper."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
                _write_json(path, parsed)
                return {"parsed_as_json": True, "length": len(value)}
            except Exception:
                pass
        with open(path, "w", encoding="utf-8") as f:
            f.write(value)
        return {"parsed_as_json": False, "length": len(value)}
    _write_json(path, value)
    return {"parsed_as_json": True, "type": type(value).__name__}


def _safe_call(label, func, report_errors):
    try:
        return True, func()
    except Exception as exc:
        err_entry = {
            "step": label,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        report_errors.append(err_entry)
        return False, None


def _notify(utility_mod, message):
    print(message)
    if utility_mod is not None:
        try:
            utility_mod.DisplayMessageBox(message)
        except Exception as exc:
            print("[DisplayMessageBox failed] {}: {}".format(type(exc).__name__, exc))


def main():
    _ensure_dir(OUT_DIR)
    report = {
        "script": "phase0_probe_scene.py",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": OUT_DIR,
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "path": list(sys.path),
        },
        "imports": {},
        "clo_info": {},
        "scene_summary": {},
        "dumps": {},
        "errors": [],
    }
    errors = report["errors"]

    loaded = {}
    for mod_name in API_MODULES:
        try:
            loaded[mod_name] = __import__(mod_name)
            report["imports"][mod_name] = {"ok": True}
        except Exception as exc:
            loaded[mod_name] = None
            report["imports"][mod_name] = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

    utility_api = loaded.get("utility_api")
    pattern_api = loaded.get("pattern_api")
    export_api = loaded.get("export_api")
    api_types = loaded.get("ApiTypes")

    if utility_api is not None:
        ok_maj, major = _safe_call("GetMajorVersion", utility_api.GetMajorVersion, errors)
        ok_min, minor = _safe_call("GetMinorVersion", utility_api.GetMinorVersion, errors)
        ok_pat, patch = _safe_call("GetPatchVersion", utility_api.GetPatchVersion, errors)
        ok_name, proj_name = _safe_call("GetProjectName", utility_api.GetProjectName, errors)
        ok_path, proj_path = _safe_call("GetProjectFilePath", utility_api.GetProjectFilePath, errors)
        report["clo_info"] = {
            "version": "{}.{}.{}".format(major, minor, patch) if (ok_maj and ok_min and ok_pat) else None,
            "project_name": proj_name if ok_name else None,
            "project_file_path": proj_path if ok_path else None,
        }

    pattern_count = 0
    if pattern_api is not None:
        ok_cnt, cnt = _safe_call("GetPatternCount", pattern_api.GetPatternCount, errors)
        if ok_cnt and cnt is not None:
            pattern_count = int(cnt)
        report["scene_summary"]["pattern_count"] = pattern_count

        ok_scnt, scnt = _safe_call(
            "GetSeamlinePairGroupCount", pattern_api.GetSeamlinePairGroupCount, errors
        )
        if ok_scnt:
            report["scene_summary"]["seamline_pair_group_count"] = scnt

        # Collect summary for up to first 20 patterns
        patterns_preview = []
        limit = pattern_count if pattern_count < 20 else 20
        for idx in range(limit):
            entry = {"index": idx}
            ok, val = _safe_call("GetPatternPieceName({})".format(idx), lambda i=idx: pattern_api.GetPatternPieceName(i), errors)
            if ok:
                entry["name"] = val
            ok, val = _safe_call("GetPatternPieceArea({})".format(idx), lambda i=idx: pattern_api.GetPatternPieceArea(i), errors)
            if ok:
                entry["area"] = val
            ok, val = _safe_call("GetBoundingBoxOfPattern({})".format(idx), lambda i=idx: pattern_api.GetBoundingBoxOfPattern(i), errors)
            if ok:
                entry["bbox"] = dict(val) if hasattr(val, "items") else val
            ok, val = _safe_call(
                "GetSeamlinePairGroupListInPattern({})".format(idx),
                lambda i=idx: pattern_api.GetSeamlinePairGroupListInPattern(i),
                errors,
            )
            if ok:
                entry["seamline_group_indices"] = list(val) if val is not None else []
            patterns_preview.append(entry)
        report["scene_summary"]["patterns_preview"] = patterns_preview

        if pattern_count > 0:
            # Probe line lengths of pattern 0
            line_lengths = []
            for line_idx in range(32):
                try:
                    length = pattern_api.GetLineLength(0, line_idx)
                except Exception as exc:
                    line_lengths.append({
                        "line_index": line_idx,
                        "stopped_on_error": "{}: {}".format(type(exc).__name__, exc),
                    })
                    break
                if length is None or length <= 0:
                    break
                line_lengths.append({"line_index": line_idx, "length": float(length)})
            report["scene_summary"]["pattern_0_line_lengths"] = line_lengths

            # Dump GetPatternInformation(0)
            ok, info_0 = _safe_call("GetPatternInformation(0)", lambda: pattern_api.GetPatternInformation(0), errors)
            if ok:
                out_path = os.path.join(OUT_DIR, "pattern_0_info.json")
                report["dumps"]["pattern_0_info.json"] = _write_raw_or_json(out_path, info_0)

            # Dump GetPatternInputInformation()
            ok, input_info = _safe_call("GetPatternInputInformation()", pattern_api.GetPatternInputInformation, errors)
            if ok:
                out_path = os.path.join(OUT_DIR, "pattern_input_info.json")
                report["dumps"]["pattern_input_info.json"] = _write_raw_or_json(out_path, input_info)

            # Dump ExportPatternJSON
            json_export_path = os.path.join(OUT_DIR, "exported_pattern.json")
            ok, exported_ok = _safe_call(
                "ExportPatternJSON",
                lambda: pattern_api.ExportPatternJSON(json_export_path),
                errors,
            )
            if ok:
                size_bytes = os.path.getsize(json_export_path) if os.path.exists(json_export_path) else 0
                report["dumps"]["exported_pattern.json"] = {
                    "api_returned": bool(exported_ok),
                    "exists": os.path.exists(json_export_path),
                    "size_bytes": size_bytes,
                }

            # Dump ExportDXF (if export_api & ApiTypes available)
            if export_api is not None and api_types is not None:
                dxf_export_path = os.path.join(OUT_DIR, "exported_scene.dxf")

                def _do_export_dxf():
                    opt = api_types.ExportDxfOption()
                    if hasattr(opt, "m_bMetric"):
                        opt.m_bMetric = True
                    if hasattr(opt, "m_bDuplicateNotch"):
                        opt.m_bDuplicateNotch = True
                    if hasattr(opt, "m_bExportWithoutGrading"):
                        opt.m_bExportWithoutGrading = False
                    if hasattr(opt, "m_bOptimizeCurvePoints"):
                        opt.m_bOptimizeCurvePoints = False
                    return export_api.ExportDXF(dxf_export_path, opt)

                ok, dxf_ret = _safe_call("ExportDXF", _do_export_dxf, errors)
                if ok:
                    dxf_exists = os.path.exists(dxf_export_path)
                    report["dumps"]["exported_scene.dxf"] = {
                        "api_returned": dxf_ret,
                        "exists": dxf_exists,
                        "size_bytes": os.path.getsize(dxf_export_path) if dxf_exists else 0,
                    }

        # Always dump arrangement list, arrangement of patterns, and stitch properties
        ok, arr_list = _safe_call("GetArrangementList", pattern_api.GetArrangementList, errors)
        if ok and arr_list is not None:
            normalized_arr = [dict(item) if hasattr(item, "items") else item for item in arr_list]
            out_path = os.path.join(OUT_DIR, "arrangement_list.json")
            _write_json(out_path, normalized_arr)
            report["dumps"]["arrangement_list.json"] = {
                "count": len(normalized_arr),
                "sample_first_5": normalized_arr[:5],
            }

        ok, arr_of_pat = _safe_call("GetArrangementOfPattern", pattern_api.GetArrangementOfPattern, errors)
        if ok and arr_of_pat is not None:
            normalized_pat_arr = [dict(item) if hasattr(item, "items") else item for item in arr_of_pat]
            out_path = os.path.join(OUT_DIR, "arrangement_of_patterns.json")
            _write_json(out_path, normalized_pat_arr)
            report["dumps"]["arrangement_of_patterns.json"] = {
                "count": len(normalized_pat_arr),
            }

        ok, stitch_json = _safe_call("GetAllStitchProperty", pattern_api.GetAllStitchProperty, errors)
        if ok:
            out_path = os.path.join(OUT_DIR, "all_stitch_property.json")
            report["dumps"]["all_stitch_property.json"] = _write_raw_or_json(out_path, stitch_json)

    report_path = os.path.join(OUT_DIR, "probe_report.json")
    _write_json(report_path, report)

    imported_ok_count = sum(1 for v in report["imports"].values() if v.get("ok"))
    arr_count = report["dumps"].get("arrangement_list.json", {}).get("count", "N/A")
    summary_msg = (
        "Phase 0 Probe Complete\n"
        "API Modules OK: {}/{}\n"
        "CLO Version: {}\n"
        "Pattern Count: {}\n"
        "Arrangement Points: {}\n"
        "Errors: {}\n"
        "Saved to: {}"
    ).format(
        imported_ok_count,
        len(API_MODULES),
        report["clo_info"].get("version"),
        pattern_count,
        arr_count,
        len(errors),
        report_path,
    )
    _notify(utility_api, summary_msg)


if __name__ == "__main__":
    main()
