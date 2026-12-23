# -*- coding: utf-8 -*-
"""
Phase 0 - Gate 1b End-to-End Test Script for CLO Standalone (v2025.0.128).

Purpose:
  Verify programmatic creation of 2 panels WITH explicit collinear mid-edge
  sewing split points, deterministic _lineIndex ordering, 3D cloth arrangement,
  programmatic sewing (AddSeamlinePairGroup), JSON export, and Simulate(50).

Safety:
  Does NOT call NewProject() and does NOT wipe existing user scenes.
  Open a blank scene containing a default CLO Avatar before running.
  If patterns already exist in the scene, this script aborts unless
  ALLOW_APPEND_TO_EXISTING is explicitly set to True.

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

# Two 400 x 500 panels, each with an explicit mid-edge split vertex at y = 250
# on BOTH vertical edges (6 vertices total per panel -> expect 6 segments if
# CLO preserves collinear split vertices).
FRONT_POINTS = [
    (0.0, 0.0, 0),
    (400.0, 0.0, 0),
    (400.0, 250.0, 0),
    (400.0, 500.0, 0),
    (0.0, 500.0, 0),
    (0.0, 250.0, 0),
]

BACK_POINTS = [
    (500.0, 0.0, 0),
    (900.0, 0.0, 0),
    (900.0, 250.0, 0),
    (900.0, 500.0, 0),
    (500.0, 500.0, 0),
    (500.0, 250.0, 0),
]

TARGET_ARRANGEMENT_FRONT = "Body_Front_Center_3"
TARGET_ARRANGEMENT_BACK = "Body_Back_Center_3"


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


def _find_arrangement_index(arr_list, target_name):
    """Find arrangement point index by name with defensive key lookup."""
    target_lower = target_name.lower()
    for list_idx, item in enumerate(arr_list):
        if not hasattr(item, "items"):
            continue
        name_val = None
        idx_val = None
        for k, v in item.items():
            kl = str(k).lower()
            if "name" in kl:
                name_val = str(v)
            elif "index" in kl:
                idx_val = v
        if name_val is not None and name_val.lower() == target_lower:
            if idx_val is not None:
                try:
                    return int(idx_val), dict(item)
                except Exception:
                    return list_idx, dict(item)
            return list_idx, dict(item)
    return None, None


def _probe_line_lengths(pattern_api, pattern_idx, max_lines=8):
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
    report = {
        "script": "phase0_test_auto_sew_and_arrange.py",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": sys.version,
        "aborted": False,
        "abort_reason": None,
        "patterns_created": {},
        "line_probes": {},
        "arrangement_results": {},
        "seam_results": [],
        "export_result": {},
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
        _write_json(os.path.join(OUT_DIR, "e2e_test_report.json"), report)
        print(report["abort_reason"])
        return

    ok_cnt, existing_count = _safe_call("GetPatternCount", pattern_api.GetPatternCount, errors)
    if ok_cnt and existing_count and existing_count > 0 and not ALLOW_APPEND_TO_EXISTING:
        msg = (
            "Aborted for safety: scene already has {} pattern(s).\n"
            "Please open a blank project containing a default CLO Avatar "
            "(no garments/patterns) and run this script again."
        ).format(existing_count)
        report["aborted"] = True
        report["abort_reason"] = msg
        _write_json(os.path.join(OUT_DIR, "e2e_test_report.json"), report)
        _notify(utility_api, msg)
        return

    # 1. Create Front & Back panels with mid-edge split points
    ok_f, front_idx = _safe_call(
        "CreatePatternWithPoints(Front)",
        lambda: pattern_api.CreatePatternWithPoints(FRONT_POINTS),
        errors,
    )
    ok_b, back_idx = _safe_call(
        "CreatePatternWithPoints(Back)",
        lambda: pattern_api.CreatePatternWithPoints(BACK_POINTS),
        errors,
    )
    report["patterns_created"] = {
        "front_ok": ok_f,
        "front_index": front_idx,
        "back_ok": ok_b,
        "back_index": back_idx,
    }

    if not (ok_f and ok_b and front_idx is not None and back_idx is not None and front_idx >= 0 and back_idx >= 0):
        report["aborted"] = True
        report["abort_reason"] = "CreatePatternWithPoints failed; check errors list."
        report_path = os.path.join(OUT_DIR, "e2e_test_report.json")
        _write_json(report_path, report)
        _notify(utility_api, "Phase 0 E2E failed at CreatePatternWithPoints.\nSee: {}".format(report_path))
        return

    _safe_call(
        "SetPatternPieceName(Front)",
        lambda: pattern_api.SetPatternPieceName(front_idx, "AutoSew_Test_Front"),
        errors,
    )
    _safe_call(
        "SetPatternPieceName(Back)",
        lambda: pattern_api.SetPatternPieceName(back_idx, "AutoSew_Test_Back"),
        errors,
    )

    # 2. Verify line counts & exact _lineIndex ordering + coordinate unit
    front_lines = _probe_line_lengths(pattern_api, front_idx, max_lines=8)
    back_lines = _probe_line_lengths(pattern_api, back_idx, max_lines=8)
    report["line_probes"] = {
        "front_segment_count": sum(1 for x in front_lines if "length" in x),
        "front_lines": front_lines,
        "back_segment_count": sum(1 for x in back_lines if "length" in x),
        "back_lines": back_lines,
        "split_points_preserved_6_edges": (
            sum(1 for x in front_lines if "length" in x) == 6
            and sum(1 for x in back_lines if "length" in x) == 6
        ),
    }

    # 3. Assign 3D Arrangement Points
    ok_arr, arr_list = _safe_call("GetArrangementList", pattern_api.GetArrangementList, errors)
    if ok_arr and arr_list is not None:
        report["arrangement_results"]["total_points_in_scene"] = len(arr_list)
        targets = [
            ("front", front_idx, TARGET_ARRANGEMENT_FRONT),
            ("back", back_idx, TARGET_ARRANGEMENT_BACK),
        ]
        for label, p_idx, arr_name in targets:
            found_idx, found_meta = _find_arrangement_index(arr_list, arr_name)
            entry = {
                "target_name": arr_name,
                "found_index": found_idx,
                "found_meta": found_meta,
            }
            if found_idx is not None:
                ok_s, _ = _safe_call(
                    "SetArrangement({})".format(label),
                    lambda pi=p_idx, ai=found_idx: pattern_api.SetArrangement(pi, ai),
                    errors,
                )
                ok_st, _ = _safe_call(
                    "SetArrangementShapeStyle({})".format(label),
                    lambda pi=p_idx: pattern_api.SetArrangementShapeStyle(pi, "Curved"),
                    errors,
                )
                ok_pos, _ = _safe_call(
                    "SetArrangementPosition({})".format(label),
                    lambda pi=p_idx: pattern_api.SetArrangementPosition(pi, 0, 50, 0),
                    errors,
                )
                ok_ori, _ = _safe_call(
                    "SetArrangementOrientation({})".format(label),
                    lambda pi=p_idx: pattern_api.SetArrangementOrientation(pi, 0),
                    errors,
                )
                entry.update({
                    "set_arrangement_ok": ok_s,
                    "set_shape_style_ok": ok_st,
                    "set_position_ok": ok_pos,
                    "set_orientation_ok": ok_ori,
                })
            else:
                entry["warning"] = "Arrangement point not found in current scene (is a default CLO Avatar loaded?)"
            report["arrangement_results"][label] = entry
    else:
        report["arrangement_results"]["warning"] = "GetArrangementList returned no data."

    # 4. Create seams on the expected 6-edge indexing:
    #    line 0: bottom edge  (0,0)->(400,0)     [400]
    #    line 1: right lower  (400,0)->(400,250) [250]
    #    line 2: right upper  (400,250)->(400,500) [250]
    #    line 3: top/shoulder (400,500)->(0,500) [400]
    #    line 4: left upper   (0,500)->(0,250)   [250]
    #    line 5: left lower   (0,250)->(0,0)     [250]
    seam_plan = [
        ("right_lower", front_idx, 1, back_idx, 5, True, False),
        ("right_upper", front_idx, 2, back_idx, 4, True, False),
        ("left_upper", front_idx, 4, back_idx, 2, True, False),
        ("left_lower", front_idx, 5, back_idx, 1, True, False),
        ("top_shoulder", front_idx, 3, back_idx, 3, True, False),
    ]
    for seam_name, pa, la, pb, lb, da, db in seam_plan:
        ok_call, res = _safe_call(
            "AddSeamlinePairGroup({})".format(seam_name),
            lambda a=pa, x=la, b=pb, y=lb, u=da, v=db: pattern_api.AddSeamlinePairGroup(a, x, b, y, u, v),
            errors,
        )
        report["seam_results"].append({
            "name": seam_name,
            "args": [pa, la, pb, lb, da, db],
            "call_ok": ok_call,
            "returned": res,
        })

    ok_scnt, seam_count = _safe_call(
        "GetSeamlinePairGroupCount", pattern_api.GetSeamlinePairGroupCount, errors
    )
    if ok_scnt:
        report["seamline_pair_group_count_after"] = seam_count

    # 5. Export JSON of our freshly created 2-panel garment
    export_json_path = os.path.join(OUT_DIR, "synthetic_2panel_exported.json")
    ok_exp, exp_ret = _safe_call(
        "ExportPatternJSON(synthetic)",
        lambda: pattern_api.ExportPatternJSON(export_json_path),
        errors,
    )
    report["export_result"] = {
        "call_ok": ok_exp,
        "api_returned": bool(exp_ret) if ok_exp else False,
        "exists": os.path.exists(export_json_path),
        "size_bytes": os.path.getsize(export_json_path) if os.path.exists(export_json_path) else 0,
    }

    # 6. Run physics simulation (50 steps)
    t0 = time.time()
    ok_sim, sim_ret = _safe_call("Simulate(50)", lambda: utility_api.Simulate(50), errors)
    report["simulate_result"] = {
        "call_ok": ok_sim,
        "api_returned": bool(sim_ret) if ok_sim else False,
        "elapsed_sec": round(time.time() - t0, 3),
    }

    report_path = os.path.join(OUT_DIR, "e2e_test_report.json")
    _write_json(report_path, report)

    seams_true = sum(1 for s in report["seam_results"] if s.get("returned") is True)
    msg = (
        "Phase 0 E2E Test Complete\n"
        "Front/Back Edges: {}/{} (split preserved: {})\n"
        "Seams Added (True): {}/{}\n"
        "Simulate(50): {}\n"
        "Errors: {}\n"
        "Saved to: {}"
    ).format(
        report["line_probes"]["front_segment_count"],
        report["line_probes"]["back_segment_count"],
        report["line_probes"]["split_points_preserved_6_edges"],
        seams_true,
        len(seam_plan),
        report["simulate_result"].get("api_returned"),
        len(errors),
        report_path,
    )
    _notify(utility_api, msg)


if __name__ == "__main__":
    main()
