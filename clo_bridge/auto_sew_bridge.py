# -*- coding: utf-8 -*-
"""
CLO 3D Auto-Sewing Bridge (strictly Python 3.7.9 standard library only).

Supports:
  - Workflow 1 (File-Based Handoff):
      * `export_scene_for_engine`
      * `clear_patterns_preserving_avatar` (reverse-order DeletePatternPiece; never NewProject)
      * `import_engine_result` (with automatic rollback via `backup_json_path` on failure)
  - Workflow 2 (One-Click Subprocess Invocation):
      * `resolve_engine_command` (CLO_AUTOSEW_PYTHON -> .venv -> uv)
      * `run_core_engine_subprocess` (explicit argv list, cwd=repo_root, no shell=True)
      * `one_click_auto_sew`
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

DEFAULT_UV_PATH = r"C:\Users\HMH\.local\bin\uv.exe"

VALID_MODES = ("rules", "neural", "ollama")
VALID_VLM_PROVIDERS = ("rules", "mock", "openai", "gemini", "ollama", "neural")
VALID_SEAM_SCORERS = ("rules", "sinkhorn", "onnx")
VALID_CATEGORIES = ("auto", "top", "bottom", "dress", "outerwear", "other")

_MODE_DEFAULTS = {
    "rules": {
        "vlm_provider": "rules",
        "seam_scorer": "rules",
        "neural": False,
    },
    "neural": {
        "vlm_provider": "neural",
        "seam_scorer": "onnx",
        "neural": True,
    },
    "ollama": {
        "vlm_provider": "ollama",
        "seam_scorer": "rules",
        "neural": False,
    },
}

DEFAULT_AUTOSEW_CONFIG = {
    "schema_version": "1.0.0",
    "mode": "rules",
    "category": "auto",
    "vlm_provider": "rules",
    "seam_scorer": "rules",
    "neural": False,
    "auto_repair": True,
    "simulate_steps": 50,
    "render_diagnostic": True,
    "ollama_base_url": "http://127.0.0.1:11434/v1",
    "ollama_model": "qwen2.5vl:7b",
    "ollama_keep_alive": None,
    "web_ui_host": "127.0.0.1",
    "web_ui_port": 8765,
    "feedback_jsonl_path": "data/feedback/corrections.jsonl",
}


def _default_repo_root():
    # type: () -> str
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_bool_value(raw, field_name):
    # type: (Any, str) -> bool
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "y", "on"):
        return True
    if text in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError("Invalid boolean for {}: {!r}".format(field_name, raw))


def _normalize_choice(raw, allowed, field_name):
    # type: (Any, tuple, str) -> str
    val = str(raw).strip().lower()
    if val not in allowed:
        raise ValueError(
            "Invalid {} {!r}; expected one of: {}".format(
                field_name, raw, ", ".join(allowed)
            )
        )
    return val


def _find_config_path(repo_root=None, config_path=None):
    # type: (Optional[str], Optional[str]) -> Optional[str]
    if config_path is not None and str(config_path).strip():
        explicit = os.path.abspath(str(config_path).strip())
        return explicit if os.path.isfile(explicit) else None

    env_cfg = (os.environ.get("CLO_AUTOSEW_CONFIG") or "").strip()
    if env_cfg:
        env_path = os.path.abspath(env_cfg)
        return env_path if os.path.isfile(env_path) else None

    root = os.path.abspath(repo_root or _default_repo_root())
    repo_cfg = os.path.join(root, "autosew_config.json")
    if os.path.isfile(repo_cfg):
        return repo_cfg

    home_cfg = os.path.join(os.path.expanduser("~"), ".clo_autosew", "autosew_config.json")
    if os.path.isfile(home_cfg):
        return home_cfg

    return None


def _load_raw_autosew_config(repo_root=None, config_path=None):
    # type: (Optional[str], Optional[str]) -> Dict[str, Any]
    found = _find_config_path(repo_root=repo_root, config_path=config_path)
    if not found:
        return {}
    with open(found, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("autosew_config.json root must be a JSON object: {}".format(found))
    return data


def _apply_mode_and_overrides(state, raw_mode, raw_vlm, raw_scorer, raw_neural, from_config=False):
    # type: (Dict[str, Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], bool) -> None
    has_mode = raw_mode is not None and str(raw_mode).strip() != ""
    has_vlm = raw_vlm is not None and str(raw_vlm).strip() != ""
    has_scorer = raw_scorer is not None and str(raw_scorer).strip() != ""
    has_neural = raw_neural is not None and (not isinstance(raw_neural, str) or raw_neural.strip() != "")

    norm_mode = _normalize_choice(raw_mode, VALID_MODES, "mode") if has_mode else None
    norm_vlm = _normalize_choice(raw_vlm, VALID_VLM_PROVIDERS, "vlm_provider") if has_vlm else None
    norm_scorer = _normalize_choice(raw_scorer, VALID_SEAM_SCORERS, "seam_scorer") if has_scorer else None
    norm_neural = _parse_bool_value(raw_neural, "neural") if has_neural else None

    if from_config and norm_mode is not None and norm_mode != "rules":
        # When reading raw JSON where mode != 'rules', apply mode defaults first,
        # then only apply explicit vlm_provider/seam_scorer/neural if non-default.
        mode_defs = _MODE_DEFAULTS[norm_mode]
        state["mode"] = norm_mode
        state["vlm_provider"] = mode_defs["vlm_provider"]
        state["seam_scorer"] = mode_defs["seam_scorer"]
        state["neural"] = bool(mode_defs["neural"])
        if norm_vlm is not None and norm_vlm != "rules":
            state["vlm_provider"] = norm_vlm
        if norm_scorer is not None and norm_scorer != "rules":
            state["seam_scorer"] = norm_scorer
        if norm_neural is not None and norm_neural is not False:
            state["neural"] = norm_neural
        return

    if norm_mode is not None:
        mode_defs = _MODE_DEFAULTS[norm_mode]
        state["mode"] = norm_mode
        if norm_vlm is None:
            state["vlm_provider"] = mode_defs["vlm_provider"]
        if norm_scorer is None:
            state["seam_scorer"] = mode_defs["seam_scorer"]
        if norm_neural is None:
            state["neural"] = bool(mode_defs["neural"])

    if norm_neural is not None:
        state["neural"] = norm_neural
        if norm_neural is True and norm_mode is None and norm_vlm is None and norm_scorer is None:
            state["mode"] = "neural"
            state["vlm_provider"] = "neural"
            state["seam_scorer"] = "onnx"
        elif norm_neural is False and norm_mode is None and norm_vlm is None and norm_scorer is None:
            state["mode"] = "rules"
            state["vlm_provider"] = "rules"
            state["seam_scorer"] = "rules"

    if norm_vlm is not None:
        state["vlm_provider"] = norm_vlm
    if norm_scorer is not None:
        state["seam_scorer"] = norm_scorer


def load_autosew_config(repo_root=None, config_path=None):
    # type: (Optional[str], Optional[str]) -> Dict[str, Any]
    """
    Load persistent `autosew_config.json` (strictly stdlib Python 3.7).

    Search order when `config_path` is None:
      1. `CLO_AUTOSEW_CONFIG` environment variable
      2. `<repo_root>/autosew_config.json`
      3. `~/.clo_autosew/autosew_config.json`
    """
    cfg = dict(DEFAULT_AUTOSEW_CONFIG)
    raw = _load_raw_autosew_config(repo_root=repo_root, config_path=config_path)
    if not raw:
        return cfg

    if "schema_version" in raw and raw["schema_version"] is not None:
        cfg["schema_version"] = str(raw["schema_version"])
    if "category" in raw and raw["category"] is not None:
        cfg["category"] = _normalize_choice(raw["category"], VALID_CATEGORIES, "category")
    if "auto_repair" in raw and raw["auto_repair"] is not None:
        cfg["auto_repair"] = _parse_bool_value(raw["auto_repair"], "auto_repair")
    if "simulate_steps" in raw and raw["simulate_steps"] is not None:
        steps = int(raw["simulate_steps"])
        if steps < 0 or steps > 10000:
            raise ValueError("simulate_steps must be in [0, 10000], got {}".format(steps))
        cfg["simulate_steps"] = steps
    if "render_diagnostic" in raw and raw["render_diagnostic"] is not None:
        cfg["render_diagnostic"] = _parse_bool_value(raw["render_diagnostic"], "render_diagnostic")
    if "ollama_base_url" in raw and raw["ollama_base_url"] is not None:
        cfg["ollama_base_url"] = str(raw["ollama_base_url"]).strip()
    if "ollama_model" in raw and raw["ollama_model"] is not None:
        cfg["ollama_model"] = str(raw["ollama_model"]).strip()
    if "ollama_keep_alive" in raw:
        ka = raw["ollama_keep_alive"]
        cfg["ollama_keep_alive"] = str(ka).strip() if ka is not None and str(ka).strip() else None
    if "web_ui_host" in raw and raw["web_ui_host"] is not None:
        cfg["web_ui_host"] = str(raw["web_ui_host"]).strip()
    if "web_ui_port" in raw and raw["web_ui_port"] is not None:
        port = int(raw["web_ui_port"])
        if port < 0 or port > 65535:
            raise ValueError("web_ui_port must be in [0, 65535], got {}".format(port))
        cfg["web_ui_port"] = port
    if "feedback_jsonl_path" in raw and raw["feedback_jsonl_path"] is not None:
        cfg["feedback_jsonl_path"] = str(raw["feedback_jsonl_path"]).strip()

    _apply_mode_and_overrides(
        cfg,
        raw.get("mode"),
        raw.get("vlm_provider"),
        raw.get("seam_scorer"),
        raw.get("neural"),
        from_config=True,
    )
    return cfg


def resolve_bridge_options(
    repo_root=None,
    config_path=None,
    category=None,
    vlm_provider=None,
    seam_scorer=None,
    neural=None,
    auto_repair=None,
    simulate_steps=None,
    mode=None,
):
    # type: (Optional[str], Optional[str], Optional[str], Optional[str], Optional[str], Optional[bool], Optional[bool], Optional[int], Optional[str]) -> Dict[str, Any]
    """
    Resolve CLO bridge execution options with exact precedence:
      1. Explicit function arguments
      2. `CLO_AUTOSEW_*` environment variables
      3. Persistent `autosew_config.json`
      4. Built-in defaults
    """
    cfg = load_autosew_config(repo_root=repo_root, config_path=config_path)
    state = {
        "mode": cfg["mode"],
        "category": cfg["category"],
        "vlm_provider": cfg["vlm_provider"],
        "seam_scorer": cfg["seam_scorer"],
        "neural": bool(cfg["neural"]),
        "auto_repair": bool(cfg["auto_repair"]),
        "simulate_steps": int(cfg["simulate_steps"]),
        "ollama_base_url": cfg["ollama_base_url"],
        "ollama_model": cfg["ollama_model"],
        "ollama_keep_alive": cfg["ollama_keep_alive"],
    }

    # Layer 2: Environment variables
    env_mode = (os.environ.get("CLO_AUTOSEW_MODE") or "").strip() or None
    env_vlm = (os.environ.get("CLO_AUTOSEW_VLM_PROVIDER") or "").strip() or None
    env_scorer = (os.environ.get("CLO_AUTOSEW_SEAM_SCORER") or "").strip() or None
    env_neural = (os.environ.get("CLO_AUTOSEW_NEURAL") or "").strip() or None
    env_auto_repair = (os.environ.get("CLO_AUTOSEW_AUTO_REPAIR") or "").strip() or None
    env_category = (os.environ.get("CLO_AUTOSEW_CATEGORY") or "").strip() or None
    env_steps = (os.environ.get("CLO_AUTOSEW_SIMULATE_STEPS") or "").strip() or None

    _apply_mode_and_overrides(state, env_mode, env_vlm, env_scorer, env_neural, from_config=False)
    if env_auto_repair is not None:
        state["auto_repair"] = _parse_bool_value(env_auto_repair, "CLO_AUTOSEW_AUTO_REPAIR")
    if env_category is not None:
        state["category"] = _normalize_choice(env_category, VALID_CATEGORIES, "CLO_AUTOSEW_CATEGORY")
    if env_steps is not None:
        steps = int(env_steps)
        if steps < 0 or steps > 10000:
            raise ValueError("CLO_AUTOSEW_SIMULATE_STEPS must be in [0, 10000], got {}".format(steps))
        state["simulate_steps"] = steps

    # Layer 3: Explicit function arguments
    _apply_mode_and_overrides(state, mode, vlm_provider, seam_scorer, neural, from_config=False)
    if auto_repair is not None:
        state["auto_repair"] = _parse_bool_value(auto_repair, "auto_repair")
    if category is not None and str(category).strip() != "":
        state["category"] = _normalize_choice(category, VALID_CATEGORIES, "category")
    if simulate_steps is not None:
        steps = int(simulate_steps)
        if steps < 0 or steps > 10000:
            raise ValueError("simulate_steps must be in [0, 10000], got {}".format(steps))
        state["simulate_steps"] = steps

    return state


def _resolve_pattern_api(pattern_api=None):
    # type: (Optional[Any]) -> Any
    if pattern_api is not None:
        return pattern_api
    import pattern_api as clo_pattern_api  # type: ignore

    return clo_pattern_api


def _resolve_utility_api(utility_api=None):
    # type: (Optional[Any]) -> Optional[Any]
    if utility_api is not None:
        return utility_api
    try:
        import utility_api as clo_utility_api  # type: ignore

        return clo_utility_api
    except Exception:
        return None


def _notify(utility_api, message):
    # type: (Optional[Any], str) -> None
    print(message)
    if utility_api is not None and hasattr(utility_api, "DisplayMessageBox"):
        try:
            utility_api.DisplayMessageBox(message)
        except Exception as exc:
            print("[DisplayMessageBox failed] {}: {}".format(type(exc).__name__, exc))


def _validate_pattern_json_file(json_path):
    # type: (str) -> Dict[str, Any]
    if not json_path or not os.path.isfile(json_path):
        raise FileNotFoundError("PatternJSON file not found: {}".format(json_path))
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("PatternJSON root must be a JSON object: {}".format(json_path))
    if not isinstance(data.get("PatternList"), list):
        raise ValueError("PatternJSON missing list 'PatternList': {}".format(json_path))
    if not isinstance(data.get("SeamLinePairGroupList"), list):
        raise ValueError("PatternJSON missing list 'SeamLinePairGroupList': {}".format(json_path))
    return data


def export_scene_for_engine(export_json_path, pattern_api=None):
    # type: (str, Optional[Any]) -> str
    """Export current CLO scene to PatternJSON via `pattern_api.ExportPatternJSON`."""
    api = _resolve_pattern_api(pattern_api)
    out_dir = os.path.dirname(os.path.abspath(export_json_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    ok = api.ExportPatternJSON(export_json_path)
    if ok is False:
        raise RuntimeError("pattern_api.ExportPatternJSON returned False for {}".format(export_json_path))
    _validate_pattern_json_file(export_json_path)
    return export_json_path


def clear_patterns_preserving_avatar(pattern_api=None):
    # type: (Optional[Any]) -> int
    """
    Delete all existing pattern pieces in reverse index order without calling
    `NewProject()`, preserving the currently loaded avatar and scene lighting.
    """
    api = _resolve_pattern_api(pattern_api)
    count = int(api.GetPatternCount() or 0)
    deleted = 0
    for idx in range(count - 1, -1, -1):
        api.DeletePatternPiece(idx)
        deleted += 1
    return deleted


def import_engine_result(
    pattern_json_path,
    pattern_api=None,
    utility_api=None,
    simulate_steps=0,
    allow_append=False,
    backup_json_path=None,
):
    # type: (str, Optional[Any], Optional[Any], int, bool, Optional[str]) -> Dict[str, Any]
    """
    Validate and import generated CLO PatternJSON into the active CLO scene.

    If existing patterns are cleared prior to import and `ImportPatternJSON`
    raises or returns False, automatically rolls back via `backup_json_path`
    when provided.
    """
    payload = _validate_pattern_json_file(pattern_json_path)
    api = _resolve_pattern_api(pattern_api)
    util = _resolve_utility_api(utility_api)

    existing_count = int(api.GetPatternCount() or 0)
    cleared_existing = False
    if not allow_append and existing_count > 0:
        clear_patterns_preserving_avatar(api)
        cleared_existing = True

    import_error = None  # type: Optional[str]
    try:
        imp_ok = api.ImportPatternJSON(pattern_json_path)
        if imp_ok is False:
            import_error = "pattern_api.ImportPatternJSON returned False"
    except Exception as exc:
        import_error = "{}: {}".format(type(exc).__name__, exc)

    if import_error is not None:
        rolled_back = False
        if cleared_existing and backup_json_path and os.path.isfile(backup_json_path):
            try:
                cur_count = int(api.GetPatternCount() or 0)
                if cur_count > 0:
                    clear_patterns_preserving_avatar(api)
                rb_ok = api.ImportPatternJSON(backup_json_path)
                rolled_back = rb_ok is not False
            except Exception as rb_exc:
                raise RuntimeError(
                    "ImportPatternJSON failed ({}) and rollback also failed ({}: {})".format(
                        import_error, type(rb_exc).__name__, rb_exc
                    )
                )
        raise RuntimeError(
            "ImportPatternJSON failed ({}); rolled_back={}".format(import_error, rolled_back)
        )

    sim_ok = None  # type: Optional[bool]
    steps = int(simulate_steps or 0)
    if steps > 0:
        if util is None:
            raise RuntimeError("simulate_steps={} requested but utility_api is unavailable".format(steps))
        sim_ret = util.Simulate(steps)
        sim_ok = bool(sim_ret) if sim_ret is not None else True

    return {
        "imported": True,
        "pattern_json_path": pattern_json_path,
        "cleared_existing_count": existing_count if cleared_existing else 0,
        "pattern_count": len(payload.get("PatternList") or []),
        "seam_group_count": len(payload.get("SeamLinePairGroupList") or []),
        "simulated_steps": steps,
        "simulate_ok": sim_ok,
    }


def resolve_engine_command(repo_root=None):
    # type: (Optional[str]) -> List[str]
    """
    Resolve external Python 3.12+ command prefix for `core_engine.pipeline`.

    Precedence:
      1. `CLO_AUTOSEW_PYTHON` environment variable
      2. `<repo_root>\\.venv\\Scripts\\python.exe` (or `.venv/bin/python`)
      3. `uv` (`shutil.which("uv")` or `C:\\Users\\HMH\\.local\\bin\\uv.exe`)
    """
    root = os.path.abspath(repo_root or _default_repo_root())

    env_py = os.environ.get("CLO_AUTOSEW_PYTHON")
    if env_py:
        env_py = env_py.strip()
        if os.path.isfile(env_py):
            return [env_py]
        which_env = shutil.which(env_py)
        if which_env:
            return [which_env]

    venv_win = os.path.join(root, ".venv", "Scripts", "python.exe")
    if os.path.isfile(venv_win):
        return [venv_win]

    venv_posix = os.path.join(root, ".venv", "bin", "python")
    if os.path.isfile(venv_posix):
        return [venv_posix]

    uv_exe = shutil.which("uv")
    if not uv_exe and os.path.isfile(DEFAULT_UV_PATH):
        uv_exe = DEFAULT_UV_PATH
    if not uv_exe:
        home_uv = os.path.join(os.path.expanduser("~"), ".local", "bin", "uv")
        if os.path.isfile(home_uv):
            uv_exe = home_uv

    if uv_exe:
        return [uv_exe, "run", "--project", root, "python"]

    raise FileNotFoundError(
        "Unable to resolve external Python engine runtime. Set CLO_AUTOSEW_PYTHON, "
        "create .venv under {}, or install uv.".format(root)
    )


def run_core_engine_subprocess(
    input_path,
    output_dir,
    repo_root=None,
    category="other",
    mock_vlm=False,
    vlm_provider=None,
    timeout_sec=120,
    seam_scorer=None,
    neural=False,
    auto_repair=True,
    ollama_env=None,
):
    # type: (str, str, Optional[str], str, bool, Optional[str], int, Optional[str], bool, bool, Optional[Dict[str, Any]]) -> str
    """
    Invoke `python -m core_engine.pipeline` in external Python 3.12+ without `shell=True`.
    Parses `<stem>_report.json` and returns the generated PatternJSON path.
    """
    root = os.path.abspath(repo_root or _default_repo_root())
    if not os.path.isfile(input_path):
        raise FileNotFoundError("Input pattern file not found: {}".format(input_path))

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    norm_vlm = (vlm_provider or "").strip().lower() or None
    norm_scorer = (seam_scorer or "").strip().lower() or None

    cmd_prefix = resolve_engine_command(repo_root=root)
    cmd = list(cmd_prefix) + [
        "-m",
        "core_engine.pipeline",
        "--input",
        os.path.abspath(input_path),
        "--output-dir",
        os.path.abspath(output_dir),
        "--category",
        str(category),
    ]
    if neural:
        cmd.append("--neural")
    if norm_vlm:
        cmd.extend(["--vlm-provider", str(norm_vlm)])
    elif mock_vlm:
        cmd.append("--mock-vlm")
    if norm_scorer:
        cmd.extend(["--seam-scorer", str(norm_scorer)])
    if not auto_repair:
        cmd.append("--no-auto-repair")

    env = os.environ.copy()
    if norm_vlm == "ollama" and isinstance(ollama_env, dict):
        key_map = (
            ("CLO_OLLAMA_BASE_URL", "ollama_base_url"),
            ("CLO_OLLAMA_MODEL", "ollama_model"),
            ("CLO_OLLAMA_KEEP_ALIVE", "ollama_keep_alive"),
        )
        for env_key, cfg_key in key_map:
            val = ollama_env.get(env_key)
            if val is None:
                val = ollama_env.get(cfg_key)
            if val is not None and str(val).strip() != "":
                env.setdefault(env_key, str(val).strip())

    effective_timeout = int(timeout_sec)
    if norm_vlm == "ollama" and effective_timeout == 120:
        effective_timeout = 180

    proc = subprocess.run(
        cmd,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=effective_timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "core_engine.pipeline failed (rc={}):\nSTDOUT:\n{}\nSTDERR:\n{}".format(
                proc.returncode, proc.stdout, proc.stderr
            )
        )

    stem = os.path.splitext(os.path.basename(input_path))[0]
    report_path = os.path.join(os.path.abspath(output_dir), "{}_report.json".format(stem))
    if not os.path.isfile(report_path):
        raise FileNotFoundError("Expected pipeline report missing: {}".format(report_path))

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    pattern_json_path = report.get("pattern_json_path")
    if not pattern_json_path or not os.path.isfile(pattern_json_path):
        fallback_path = os.path.join(
            os.path.abspath(output_dir), "{}_autosew_pattern.json".format(stem)
        )
        if os.path.isfile(fallback_path):
            pattern_json_path = fallback_path
        else:
            raise FileNotFoundError(
                "Generated PatternJSON missing from pipeline output: {}".format(pattern_json_path)
            )
    return pattern_json_path


def _load_report_extras(engine_input, work_dir):
    # type: (str, str) -> Dict[str, Any]
    stem = os.path.splitext(os.path.basename(engine_input))[0]
    report_path = os.path.join(work_dir, "{}_report.json".format(stem))
    if not os.path.isfile(report_path):
        return {}
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {
                "report_path": report_path,
                "confidence_triage": data.get("confidence_triage"),
                "diagnostic_png_path": data.get("diagnostic_png_path"),
                "physics_audit": data.get("physics_audit"),
                "neural_models_used": data.get("neural_models_used"),
            }
    except Exception:
        pass
    return {"report_path": report_path}


def one_click_auto_sew(
    repo_root=None,
    input_path=None,
    output_dir=None,
    category=None,
    simulate_steps=None,
    allow_append=False,
    mock_vlm=False,
    vlm_provider=None,
    timeout_sec=120,
    pattern_api=None,
    utility_api=None,
    seam_scorer=None,
    neural=None,
    auto_repair=None,
    config_path=None,
    mode=None,
):
    # type: (Optional[str], Optional[str], Optional[str], Optional[str], Optional[int], bool, bool, Optional[str], int, Optional[Any], Optional[Any], Optional[str], Optional[bool], Optional[bool], Optional[str], Optional[str]) -> Dict[str, Any]
    """
    Full CLO macro workflow:
      1. Backup export current scene (when patterns exist or `input_path` is None)
      2. Run external Python 3.12+ `core_engine.pipeline` via subprocess
      3. Import result via `import_engine_result` (with automatic rollback on failure)
      4. Optionally run `utility_api.Simulate(simulate_steps)` and notify user
    """
    root = os.path.abspath(repo_root or _default_repo_root())
    api = _resolve_pattern_api(pattern_api)
    util = _resolve_utility_api(utility_api)

    raw_cfg = _load_raw_autosew_config(repo_root=root, config_path=config_path)
    opts = resolve_bridge_options(
        repo_root=root,
        config_path=config_path,
        category=category,
        vlm_provider=vlm_provider,
        seam_scorer=seam_scorer,
        neural=neural,
        auto_repair=auto_repair,
        simulate_steps=simulate_steps,
        mode=mode,
    )

    eff_category = opts["category"]
    eff_mode = opts["mode"]
    eff_vlm = opts["vlm_provider"]
    eff_scorer = opts["seam_scorer"]
    eff_neural = bool(opts["neural"])
    eff_auto_repair = bool(opts["auto_repair"])

    if simulate_steps is not None:
        eff_simulate_steps = int(opts["simulate_steps"])
    elif (os.environ.get("CLO_AUTOSEW_SIMULATE_STEPS") or "").strip():
        eff_simulate_steps = int(opts["simulate_steps"])
    elif "simulate_steps" in raw_cfg and raw_cfg["simulate_steps"] is not None:
        eff_simulate_steps = int(opts["simulate_steps"])
    else:
        eff_simulate_steps = 0

    if mock_vlm and vlm_provider is None and mode is None and neural is None:
        eff_vlm = None

    ollama_env = None  # type: Optional[Dict[str, Any]]
    if eff_vlm == "ollama" or eff_mode == "ollama":
        ollama_env = {
            "CLO_OLLAMA_BASE_URL": opts.get("ollama_base_url"),
            "CLO_OLLAMA_MODEL": opts.get("ollama_model"),
            "CLO_OLLAMA_KEEP_ALIVE": opts.get("ollama_keep_alive"),
        }

    if output_dir is None:
        work_dir = tempfile.mkdtemp(prefix="clo_autosew_")
    else:
        work_dir = os.path.abspath(output_dir)
        if not os.path.exists(work_dir):
            os.makedirs(work_dir)

    existing_count = int(api.GetPatternCount() or 0)
    backup_json_path = None  # type: Optional[str]
    if existing_count > 0 or input_path is None:
        backup_json_path = os.path.join(work_dir, "scene_backup.json")
        export_scene_for_engine(backup_json_path, pattern_api=api)

    engine_input = os.path.abspath(input_path) if input_path is not None else backup_json_path
    if not engine_input:
        raise RuntimeError("No input_path provided and scene export failed")

    t0 = time.time()
    out_pattern_json = run_core_engine_subprocess(
        engine_input,
        work_dir,
        repo_root=root,
        category=eff_category,
        mock_vlm=mock_vlm,
        vlm_provider=eff_vlm,
        timeout_sec=timeout_sec,
        seam_scorer=eff_scorer,
        neural=eff_neural,
        auto_repair=eff_auto_repair,
        ollama_env=ollama_env,
    )

    extras = _load_report_extras(engine_input, work_dir)
    import_res = import_engine_result(
        out_pattern_json,
        pattern_api=api,
        utility_api=util,
        simulate_steps=eff_simulate_steps,
        allow_append=allow_append,
        backup_json_path=backup_json_path,
    )
    elapsed = round(time.time() - t0, 3)

    triage = extras.get("confidence_triage") or {}
    triage_line = ""
    if isinstance(triage, dict) and triage.get("seams"):
        st = triage["seams"]
        review_flag = " [REVIEW]" if triage.get("needs_manual_review") else " [OK]"
        triage_line = "\nSeam Triage H/M/L: {}/{}/{}{}".format(
            st.get("high", 0), st.get("medium", 0), st.get("low", 0), review_flag
        )

    neural_used = extras.get("neural_models_used") or {}
    physics_audit = extras.get("physics_audit") or {}
    mode_vlm_label = (
        neural_used.get("panel_classifier_provider")
        if isinstance(neural_used, dict) and neural_used.get("panel_classifier_provider")
        else (eff_vlm or ("mock" if mock_vlm else "rules"))
    )
    mode_scorer_label = (
        neural_used.get("seam_scorer")
        if isinstance(neural_used, dict) and neural_used.get("seam_scorer")
        else (eff_scorer or "rules")
    )
    mode_line = "\nMode: {}/{}".format(mode_vlm_label, mode_scorer_label)
    if isinstance(physics_audit, dict) and "after_score" in physics_audit:
        phys_status = "PASS" if physics_audit.get("passed") else "ISSUES"
        mode_line = "{} | Physics: {:.2f} [{}]".format(
            mode_line, float(physics_audit.get("after_score") or 0.0), phys_status
        )

    diag_line = ""
    if extras.get("diagnostic_png_path"):
        diag_line = "\nDiagnostic PNG: {}".format(extras["diagnostic_png_path"])

    summary_msg = (
        "CLO Auto-Sew Complete ({}s)\n"
        "Patterns: {}\n"
        "Seam Groups: {}\n"
        "Simulate Steps: {}{}{}{}\n"
        "Output: {}"
    ).format(
        elapsed,
        import_res.get("pattern_count"),
        import_res.get("seam_group_count"),
        import_res.get("simulated_steps"),
        mode_line,
        triage_line,
        diag_line,
        out_pattern_json,
    )
    _notify(util, summary_msg)

    return {
        "work_dir": work_dir,
        "input_path": engine_input,
        "backup_json_path": backup_json_path,
        "output_pattern_json_path": out_pattern_json,
        "report_path": extras.get("report_path"),
        "confidence_triage": extras.get("confidence_triage"),
        "physics_audit": extras.get("physics_audit"),
        "neural_models_used": extras.get("neural_models_used"),
        "diagnostic_png_path": extras.get("diagnostic_png_path"),
        "import_result": import_res,
        "elapsed_sec": elapsed,
    }
