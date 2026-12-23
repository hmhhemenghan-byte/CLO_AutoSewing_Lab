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


def _default_repo_root():
    # type: () -> str
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
):
    # type: (str, str, Optional[str], str, bool, Optional[str], int) -> str
    """
    Invoke `python -m core_engine.pipeline` in external Python 3.12+ without `shell=True`.
    Parses `<stem>_report.json` and returns the generated PatternJSON path.
    """
    root = os.path.abspath(repo_root or _default_repo_root())
    if not os.path.isfile(input_path):
        raise FileNotFoundError("Input pattern file not found: {}".format(input_path))

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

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
    if vlm_provider:
        cmd.extend(["--vlm-provider", str(vlm_provider)])
    elif mock_vlm:
        cmd.append("--mock-vlm")

    proc = subprocess.run(
        cmd,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=int(timeout_sec),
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
            }
    except Exception:
        pass
    return {"report_path": report_path}


def one_click_auto_sew(
    repo_root=None,
    input_path=None,
    output_dir=None,
    category="auto",
    simulate_steps=0,
    allow_append=False,
    mock_vlm=False,
    vlm_provider=None,
    timeout_sec=120,
    pattern_api=None,
    utility_api=None,
):
    # type: (Optional[str], Optional[str], Optional[str], str, int, bool, bool, Optional[str], int, Optional[Any], Optional[Any]) -> Dict[str, Any]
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
        category=category,
        mock_vlm=mock_vlm,
        vlm_provider=vlm_provider,
        timeout_sec=timeout_sec,
    )

    extras = _load_report_extras(engine_input, work_dir)
    import_res = import_engine_result(
        out_pattern_json,
        pattern_api=api,
        utility_api=util,
        simulate_steps=simulate_steps,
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
    diag_line = ""
    if extras.get("diagnostic_png_path"):
        diag_line = "\nDiagnostic PNG: {}".format(extras["diagnostic_png_path"])

    summary_msg = (
        "CLO Auto-Sew Complete ({}s)\n"
        "Patterns: {}\n"
        "Seam Groups: {}\n"
        "Simulate Steps: {}{}{}\n"
        "Output: {}"
    ).format(
        elapsed,
        import_res.get("pattern_count"),
        import_res.get("seam_group_count"),
        import_res.get("simulated_steps"),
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
        "diagnostic_png_path": extras.get("diagnostic_png_path"),
        "import_result": import_res,
        "elapsed_sec": elapsed,
    }
