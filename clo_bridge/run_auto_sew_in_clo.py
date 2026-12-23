# -*- coding: utf-8 -*-
"""
One-click drag-and-drop launcher for CLO Standalone (v2025.0.128).

Usage inside CLO 3D:
  Drag and drop this file into the CLO viewport OR select it via
  `Edit > Python Script`.

Optional environment variables:
  CLO_AUTOSEW_CATEGORY        auto | top | bottom | dress | outerwear (default: auto)
  CLO_AUTOSEW_SIMULATE_STEPS  integer steps to simulate after import (default: 50)
  CLO_AUTOSEW_VLM_PROVIDER    rules | mock | openai | gemini (default: rules)
  CLO_AUTOSEW_OUTPUT_DIR      custom run folder (default: <repo>/clo_runs/run_<timestamp>)
  CLO_AUTOSEW_INPUT_PATH      optional external DXF/SVG/PDF/AI/JSON file instead of active scene

Compatibility:
  Strictly pure Python 3.7.9 standard library only.
"""

import importlib.util
import os
import sys
import time
import traceback


def _load_bridge_module(repo_root):
    bridge_path = os.path.join(repo_root, "clo_bridge", "auto_sew_bridge.py")
    spec = importlib.util.spec_from_file_location("auto_sew_bridge", bridge_path)
    if spec is None or spec.loader is None:
        raise ImportError("Failed to create module spec for {}".format(bridge_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _safe_notify(message):
    print(message)
    try:
        import utility_api  # type: ignore

        utility_api.DisplayMessageBox(message)
    except Exception as exc:
        print("[DisplayMessageBox failed] {}: {}".format(type(exc).__name__, exc))


def _parse_int_env(name, default_val):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default_val
    return int(str(raw).strip())


def main(pattern_api=None, utility_api=None):
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    default_out = os.path.join(root, "clo_runs", "run_{}".format(timestamp))
    output_dir = os.environ.get("CLO_AUTOSEW_OUTPUT_DIR") or default_out
    category = (os.environ.get("CLO_AUTOSEW_CATEGORY") or "auto").strip()
    vlm_provider = (os.environ.get("CLO_AUTOSEW_VLM_PROVIDER") or "rules").strip()
    input_path = os.environ.get("CLO_AUTOSEW_INPUT_PATH") or None
    simulate_steps = 50

    try:
        simulate_steps = _parse_int_env("CLO_AUTOSEW_SIMULATE_STEPS", 50)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        bridge_mod = _load_bridge_module(root)

        return bridge_mod.one_click_auto_sew(
            repo_root=root,
            input_path=input_path,
            output_dir=output_dir,
            category=category,
            simulate_steps=simulate_steps,
            vlm_provider=vlm_provider,
            pattern_api=pattern_api,
            utility_api=utility_api,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        err_file = None
        try:
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            err_file = os.path.join(output_dir, "error_traceback.txt")
            with open(err_file, "w", encoding="utf-8") as f:
                f.write(tb)
        except Exception:
            pass
        msg = "CLO Auto-Sew Failed: {}: {}\nTraceback saved to: {}".format(
            type(exc).__name__, exc, err_file
        )
        if utility_api is not None and hasattr(utility_api, "DisplayMessageBox"):
            try:
                utility_api.DisplayMessageBox(msg)
            except Exception:
                print(msg)
        else:
            _safe_notify(msg)
        raise


if __name__ == "__main__":
    main()
