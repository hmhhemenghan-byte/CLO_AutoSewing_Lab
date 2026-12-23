# -*- coding: utf-8 -*-
"""
Phase 0 - Gate 1c End-to-End Test Script for CLO Standalone (v2025.0.128).

Purpose:
  Test whether pattern_api.ImportPatternJSON() can inject:
    1. Two UNSPLIT 4-vertex panels (no mid-edge vertices),
    2. TRUE partial FREE-SEWING seams via normalized perimeter LengthParam
       {fStart, fEnd} stopping mid-edge (0.361111 / 0.861111) with NO vertex,
    3. Direct FoldData {iAngle, iStrength},
    4. Direct ArrangementPointDataMap (Body_Front_Center_3 / Body_Back_Center_3)
       without calling SetArrangement().

Safety:
  Does NOT call NewProject() and does NOT wipe existing user scenes.
  Open a blank scene containing a default CLO Avatar (0 patterns) before running.
  Aborts safely if GetPatternCount() > 0 unless ALLOW_APPEND_TO_EXISTING = True.

Compatibility:
  Strictly pure Python 3.7 standard library (matching CLO's embedded runtime).
"""

import json
import os
import sys
import time
import traceback

OUT_DIR = r"H:\CLO_AutoSewing_Lab\phase0_output"
ALLOW_APPEND_TO_EXISTING = False


def _ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def _safe_call(label, func, errors):
    try:
        return True, func()
    except Exception as exc:
        errors.append({
            "step": label,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        return False, None


def _notify(utility_mod, message):
    print(message)
    if utility_mod is not None:
        try:
            utility_mod.DisplayMessageBox(message)
        except Exception as exc:
            print("[DisplayMessageBox failed] {}: {}".format(type(exc).__name__, exc))


def _make_rect_lines(prefix, x0, y0, width, height):
    """Build 4 unsplit Straight lines forming a closed rectangle (perimeter CCW)."""
    pts = [
        {"ID": prefix + "_P0", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": float(x0), "y": float(y0)}},
        {"ID": prefix + "_P1", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": float(x0 + width), "y": float(y0)}},
        {"ID": prefix + "_P2", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": float(x0 + width), "y": float(y0 + height)}},
        {"ID": prefix + "_P3", "PointType": "Straight", "GradingRuleID": -1, "Position": {"x": float(x0), "y": float(y0 + height)}},
    ]
    lines = []
    for i in range(4):
        lines.append({
            "ID": "{}_L{}".format(prefix, i),
            "PointList": [pts[i], pts[(i + 1) % 4]],
        })
    return lines


def _make_seam(name, shape_a, start_a, end_a, dir_a, shape_b, start_b, end_b, dir_b):
    return {
        "Name": name,
        "bIsTurned": False,
        "FoldData": {
            "iAngle": 180,
            "iStrength": 5,
        },
        "PairList": [
            {
                "First": {
                    "ShapeID": shape_a,
                    "LengthParam": {
                        "fStart": float(start_a),
                        "fEnd": float(end_a),
                    },
                    "Direction": bool(dir_a),
                },
                "Second": {
                    "ShapeID": shape_b,
                    "LengthParam": {
                        "fStart": float(start_b),
                        "fEnd": float(end_b),
                    },
                    "Direction": bool(dir_b),
                },
            }
        ],
    }


def _build_freesew_payload():
    """
    Build CLO PatternJSON matching the verified schema from
    phase0_output/synthetic_2panel_exported.json.

    Both panels are 400 x 500 mm UNSPLIT rectangles (perimeter = 1800 mm):
      Edge 0 (bottom, 400 mm): [0.000000, 0.222222]
      Edge 1 (right,  500 mm): [0.222222, 0.500000]  (mid = 0.361111)
      Edge 2 (top,    400 mm): [0.500000, 0.722222]
      Edge 3 (left,   500 mm): [0.722222, 1.000000]  (mid = 0.861111)
    """
    fabric_uuid = "fab001"
    pat_front_id = "PAT_F1"
    pat_back_id = "PAT_B1"

    return {
        "FabricList": [
            {
                "FabricName": "FREESEW_TEST_FABRIC",
                "FabricUUID": fabric_uuid,
                "FabricType": "None",
                "strBaseColorHexCode": "#DCE6F2",
                "FabricContent": "None",
            }
        ],
        "SeamLinePairGroupList": [
            _make_seam("FreeSew_RightLower", pat_front_id, 0.222222, 0.361111, True, pat_back_id, 1.0, 0.861111, False),
            _make_seam("FreeSew_RightUpper", pat_front_id, 0.361111, 0.5, True, pat_back_id, 0.861111, 0.722222, False),
            _make_seam("FreeSew_LeftUpper", pat_front_id, 0.722222, 0.861111, True, pat_back_id, 0.5, 0.361111, False),
            _make_seam("FreeSew_LeftLower", pat_front_id, 0.861111, 1.0, True, pat_back_id, 0.361111, 0.222222, False),
            _make_seam("FreeSew_TopShoulder", pat_front_id, 0.5, 0.722222, True, pat_back_id, 0.722222, 0.5, False),
        ],
        "GradingRuleTableList": [],
        "PatternList": [
            {
                "ID": pat_front_id,
                "CurrentFabricUUID": fabric_uuid,
                "Name": "FreeSew_Front",
                "fGrainlineAngle": 0.0,
                "strGrainlineOrientation": "One Way",
                "IsClosed": True,
                "strSuperImposeSide": "None",
                "IsHalfSymmetric": False,
                "ShapeInfo": {
                    "IsSlashed": False,
                    "LineList": _make_rect_lines("F", 0.0, 0.0, 400.0, 500.0),
                },
                "InternalLineList": [],
                "ButtonHeadList": [],
                "ButtonHoleList": [],
                "NotchList": [],
                "AnnotationList": [],
                "ArrangementPointDataMap": {
                    "PointName": "Body_Front_Center_3",
                    "fOffSetX": 0.0,
                    "fOffSetY": 0.0,
                    "fAngle": 0.0,
                },
            },
            {
                "ID": pat_back_id,
                "CurrentFabricUUID": fabric_uuid,
                "Name": "FreeSew_Back",
                "fGrainlineAngle": 0.0,
                "strGrainlineOrientation": "One Way",
                "IsClosed": True,
                "strSuperImposeSide": "None",
                "IsHalfSymmetric": False,
                "ShapeInfo": {
                    "IsSlashed": False,
                    "LineList": _make_rect_lines("B", 500.0, 0.0, 400.0, 500.0),
                },
                "InternalLineList": [],
                "ButtonHeadList": [],
                "ButtonHoleList": [],
                "NotchList": [],
                "AnnotationList": [],
                "ArrangementPointDataMap": {
                    "PointName": "Body_Back_Center_3",
                    "fOffSetX": 0.0,
                    "fOffSetY": 0.0,
                    "fAngle": 0.0,
                },
            },
        ],
        "SymmetricDataList": [
            {"SymmetricPatternID": "None", "OriginPatternID": pat_front_id},
            {"SymmetricPatternID": "None", "OriginPatternID": pat_back_id},
        ],
        "InstanceDataList": [
            {"OriginPatternID": pat_front_id, "InstancePatternIDArray": []},
            {"OriginPatternID": pat_back_id, "InstancePatternIDArray": []},
        ],
    }


def _probe_line_lengths(pattern_api, pattern_idx, max_lines=6):
    lengths = []
    for line_idx in range(max_lines):
        try:
            val = pattern_api.GetLineLength(pattern_idx, line_idx)
        except Exception as exc:
            lengths.append({
                "line_index": line_idx,
                "stopped_on_error": "{}: {}".format(type(exc).__name__, exc),
            })
            break
        if val is None or val <= 0:
            break
        lengths.append({"line_index": line_idx, "length": float(val)})
    return lengths


def main():
    _ensure_dir(OUT_DIR)
    input_json_path = os.path.join(OUT_DIR, "test_freesew_input.json")
    roundtrip_json_path = os.path.join(OUT_DIR, "test_freesew_roundtrip.json")
    report_path = os.path.join(OUT_DIR, "freesew_import_report.json")

    report = {
        "script": "phase0_test_import_json_freesew.py",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": sys.version,
        "aborted": False,
        "abort_reason": None,
        "input_json_path": input_json_path,
        "import_result": {},
        "post_import": {},
        "roundtrip_export": {},
        "simulate_result": {},
        "errors": [],
    }
    errors = report["errors"]

    try:
        import pattern_api
        import utility_api
    except Exception as exc:
        report["aborted"] = True
        report["abort_reason"] = "Failed to import CLO APIs: {}: {}".format(type(exc).__name__, exc)
        errors.append({"step": "import", "traceback": traceback.format_exc()})
        _write_json(report_path, report)
        print(report["abort_reason"])
        return

    ok_cnt, existing_count = _safe_call("GetPatternCount(before)", pattern_api.GetPatternCount, errors)
    if ok_cnt and existing_count and existing_count > 0 and not ALLOW_APPEND_TO_EXISTING:
        msg = (
            "Aborted for safety: scene already has {} pattern(s).\n"
            "Please open a blank project containing a default CLO Avatar "
            "(no garments/patterns) and run this script again."
        ).format(existing_count)
        report["aborted"] = True
        report["abort_reason"] = msg
        _write_json(report_path, report)
        _notify(utility_api, msg)
        return

    # 1. Write synthetic unsplit free-sewing PatternJSON
    payload = _build_freesew_payload()
    _write_json(input_json_path, payload)

    # 2. ImportPatternJSON
    ok_imp, imp_ret = _safe_call(
        "ImportPatternJSON",
        lambda: pattern_api.ImportPatternJSON(input_json_path),
        errors,
    )
    report["import_result"] = {
        "call_ok": ok_imp,
        "api_returned": bool(imp_ret) if ok_imp else False,
    }

    # 3. Inspect post-import scene state
    ok_pc, pat_count = _safe_call("GetPatternCount(after)", pattern_api.GetPatternCount, errors)
    pat_names = []
    if ok_pc and pat_count is not None:
        for idx in range(int(pat_count)):
            ok_n, nm = _safe_call(
                "GetPatternPieceName({})".format(idx),
                lambda i=idx: pattern_api.GetPatternPieceName(i),
                errors,
            )
            pat_names.append({"index": idx, "name": nm if ok_n else None})

    line_lengths_0 = _probe_line_lengths(pattern_api, 0, max_lines=6) if (ok_pc and pat_count and pat_count > 0) else []
    seg_count_0 = sum(1 for x in line_lengths_0 if "length" in x)

    ok_sc, seam_count = _safe_call("GetSeamlinePairGroupCount", pattern_api.GetSeamlinePairGroupCount, errors)

    ok_st, stitch_raw = _safe_call("GetAllStitchProperty", pattern_api.GetAllStitchProperty, errors)
    stitch_parsed = stitch_raw
    if ok_st and isinstance(stitch_raw, str):
        try:
            stitch_parsed = json.loads(stitch_raw)
        except Exception:
            pass

    ok_arr, arr_of_pat = _safe_call("GetArrangementOfPattern", pattern_api.GetArrangementOfPattern, errors)
    normalized_arr = []
    if ok_arr and arr_of_pat is not None:
        normalized_arr = [dict(item) if hasattr(item, "items") else item for item in arr_of_pat]

    report["post_import"] = {
        "pattern_count": pat_count if ok_pc else None,
        "patterns": pat_names,
        "pattern_0_lines": line_lengths_0,
        "pattern_0_segment_count": seg_count_0,
        "pattern_0_stayed_unsplit_4_edges": (seg_count_0 == 4),
        "seamline_pair_group_count": seam_count if ok_sc else None,
        "all_stitch_property": stitch_parsed if ok_st else None,
        "arrangement_of_patterns": normalized_arr,
    }

    # 4. Re-export via ExportPatternJSON for round-trip inspection
    ok_exp, exp_ret = _safe_call(
        "ExportPatternJSON(roundtrip)",
        lambda: pattern_api.ExportPatternJSON(roundtrip_json_path),
        errors,
    )
    report["roundtrip_export"] = {
        "call_ok": ok_exp,
        "api_returned": bool(exp_ret) if ok_exp else False,
        "exists": os.path.exists(roundtrip_json_path),
        "size_bytes": os.path.getsize(roundtrip_json_path) if os.path.exists(roundtrip_json_path) else 0,
    }

    # 5. Simulate 50 steps
    t0 = time.time()
    ok_sim, sim_ret = _safe_call("Simulate(50)", lambda: utility_api.Simulate(50), errors)
    report["simulate_result"] = {
        "call_ok": ok_sim,
        "api_returned": bool(sim_ret) if ok_sim else False,
        "elapsed_sec": round(time.time() - t0, 3),
    }

    _write_json(report_path, report)

    msg = (
        "Phase 0 Gate 1c (ImportPatternJSON Free-Sew) Complete\n"
        "ImportPatternJSON: {}\n"
        "Patterns: {} (P0 edges: {}, stayed 4: {})\n"
        "Seams Loaded: {}\n"
        "Arrangements Applied: {}\n"
        "Simulate(50): {}\n"
        "Errors: {}\n"
        "Saved to: {}"
    ).format(
        report["import_result"].get("api_returned"),
        report["post_import"].get("pattern_count"),
        seg_count_0,
        report["post_import"].get("pattern_0_stayed_unsplit_4_edges"),
        report["post_import"].get("seamline_pair_group_count"),
        len(normalized_arr),
        report["simulate_result"].get("api_returned"),
        len(errors),
        report_path,
    )
    _notify(utility_api, msg)


if __name__ == "__main__":
    main()
