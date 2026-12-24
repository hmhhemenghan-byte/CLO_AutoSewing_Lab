# -*- coding: utf-8 -*-
"""
One-click drag-and-drop launcher for CLO Standalone (v2025.0.128).

Usage inside CLO 3D:
  Drag and drop this file into the CLO viewport OR select it via
  `Edit > Python Script`.

Configuration precedence (highest to lowest):
  1. Environment variables:
       CLO_AUTOSEW_MODE            rules | neural | ollama
       CLO_AUTOSEW_NEURAL          1 | 0 (true | false)
       CLO_AUTOSEW_VLM_PROVIDER    rules | mock | openai | gemini | ollama | neural
       CLO_AUTOSEW_SEAM_SCORER     rules | sinkhorn | onnx
       CLO_AUTOSEW_AUTO_REPAIR     1 | 0 (true | false)
       CLO_AUTOSEW_CATEGORY        auto | top | bottom | dress | outerwear | other
       CLO_AUTOSEW_SIMULATE_STEPS  integer steps to simulate after import
       CLO_AUTOSEW_OUTPUT_DIR      custom run folder (default: <repo>/clo_runs/run_<timestamp>)
       CLO_AUTOSEW_INPUT_PATH      optional external DXF/SVG/PDF/AI/JSON file instead of active scene
       CLO_AUTOSEW_CONFIG          optional explicit path to autosew_config.json
  2. Persistent `autosew_config.json` (<repo>/autosew_config.json or ~/.clo_autosew/autosew_config.json)
  3. Built-in defaults (mode=rules, category=auto, simulate_steps=50, auto_repair=True)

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


def main(pattern_api=None, utility_api=None):
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    default_out = os.path.join(root, "clo_runs", "run_{}".format(timestamp))
    output_dir = os.environ.get("CLO_AUTOSEW_OUTPUT_DIR") or default_out
    input_path = os.environ.get("CLO_AUTOSEW_INPUT_PATH") or None
    config_path = (os.environ.get("CLO_AUTOSEW_CONFIG") or "").strip() or None

    try:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        bridge_mod = _load_bridge_module(root)
        opts = bridge_mod.resolve_bridge_options(
            repo_root=root,
            config_path=config_path,
        )

        return bridge_mod.one_click_auto_sew(
            repo_root=root,
            input_path=input_path,
            output_dir=output_dir,
            category=opts["category"],
            simulate_steps=opts["simulate_steps"],
            vlm_provider=opts["vlm_provider"],
            seam_scorer=opts["seam_scorer"],
            neural=opts["neural"],
            auto_repair=opts["auto_repair"],
            config_path=config_path,
            mode=opts["mode"],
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
