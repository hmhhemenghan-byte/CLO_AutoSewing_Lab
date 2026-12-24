"""
Diagnostic health-check module (`autosew doctor`) for CLO_AutoSewing_Lab.

Checks:
  1. `clo_bridge`   (Python 3.7.9 AST + stdlib check, read-only CLO exe check,
                     engine command resolution, arrangement_list.json, config)
  2. `onnx_models`  (onnxruntime, seam_gnn.onnx, panel_role.onnx, metadata JSONs,
                     dummy CPU inference smoke test)
  3. `ollama`       (`GET <origin>/api/tags` with 2s timeout, configured model, CLI on PATH)
  4. `gpu`          (`torch`, CUDA availability, GPU device info & VRAM)
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request

import numpy as np

from core_engine.config import (
    AutosewConfig,
    get_repo_root,
    load_config,
    resolve_config_path,
)

DOCTOR_SCHEMA_VERSION = "1.0.0"
DEFAULT_CLO_EXECUTABLE = Path(
    r"H:\Program Files\CLO Standalone OnlineAuth\CLO_Standalone_OnlineAuth_x64.exe"
)

_ALLOWED_CLO_RUNTIME_MODULES = frozenset(
    {
        "pattern_api",
        "utility_api",
        "import_api",
        "export_api",
        "fabric_api",
        "rest_api",
        "ApiTypes",
    }
)

_POST_37_STDLIB_MODULES = frozenset(
    {
        "zoneinfo",
        "graphlib",
        "tomllib",
        "importlib.metadata",
        "idlelib",
    }
)

_PEP585_CONTAINERS = frozenset({"list", "dict", "set", "frozenset", "tuple", "type"})

OllamaProbeFn = Callable[[str, float], Dict[str, Any]]


def derive_ollama_origin(base_url: str) -> str:
    """Strip trailing `/` and `/v1` from `ollama_base_url` to derive Ollama origin."""
    cleaned = (base_url or "").strip().rstrip("/")
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


def _annotation_contains_pep585_or_604(node: Optional[ast.AST]) -> Optional[str]:
    if node is None:
        return None
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
            if sub.value.id in _PEP585_CONTAINERS:
                return f"PEP 585 subscript '{sub.value.id}[...]'"
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
            return "PEP 604 union 'X | Y'"
    return None


def _check_python37_compat(py_file: Path) -> List[str]:
    errors: List[str] = []
    try:
        src = py_file.read_text(encoding="utf-8")
    except Exception as exc:
        return [f"{py_file.name}: failed to read ({exc})"]

    try:
        tree = ast.parse(src, filename=str(py_file), feature_version=(3, 7))
        compile(tree, str(py_file), "exec")
    except SyntaxError as exc:
        return [f"{py_file.name}: Python 3.7 syntax error at line {exc.lineno}: {exc.msg}"]

    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    for node in ast.walk(tree):
        if isinstance(node, ast.NamedExpr):
            errors.append(f"{py_file.name}: walrus operator ':=' is forbidden in Python 3.7")
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            errors.append(f"{py_file.name}: match/case is forbidden in Python 3.7")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if getattr(node.args, "posonlyargs", []):
                errors.append(f"{py_file.name}: positional-only '/' is forbidden in Python 3.7")
            for ann in [node.returns] + [
                a.annotation for a in node.args.args + node.args.kwonlyargs
            ]:
                bad = _annotation_contains_pep585_or_604(ann)
                if bad:
                    errors.append(f"{py_file.name}: {bad} is forbidden in Python 3.7")
        elif isinstance(node, ast.AnnAssign):
            bad = _annotation_contains_pep585_or_604(node.annotation)
            if bad:
                errors.append(f"{py_file.name}: {bad} is forbidden in Python 3.7")
        elif isinstance(node, ast.ImportFrom) and node.module == "__future__":
            for alias in node.names:
                if alias.name == "annotations":
                    errors.append(
                        f"{py_file.name}: 'from __future__ import annotations' is forbidden"
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if alias.name in _POST_37_STDLIB_MODULES:
                    errors.append(f"{py_file.name}: Python 3.8+ stdlib module {alias.name!r}")
                elif (
                    stdlib_names
                    and top_mod not in stdlib_names
                    and alias.name not in _ALLOWED_CLO_RUNTIME_MODULES
                ):
                    errors.append(f"{py_file.name}: non-stdlib import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_mod = node.module.split(".")[0]
            if node.module in _POST_37_STDLIB_MODULES:
                errors.append(f"{py_file.name}: Python 3.8+ stdlib module {node.module!r}")
            elif (
                stdlib_names
                and top_mod not in stdlib_names
                and node.module not in _ALLOWED_CLO_RUNTIME_MODULES
            ):
                errors.append(f"{py_file.name}: non-stdlib import {node.module!r}")

    return errors


def _resolve_engine_command_standalone(repo_root: Path) -> List[str]:
    """
    Resolve external Python 3.12+ command prefix for `core_engine` without
    importing `clo_bridge` (preserving `core_engine` decoupling).
    """
    env_py = (os.environ.get("CLO_AUTOSEW_PYTHON") or "").strip()
    if env_py:
        if os.path.isfile(env_py):
            return [env_py]
        which_env = shutil.which(env_py)
        if which_env:
            return [which_env]

    venv_win = repo_root / ".venv" / "Scripts" / "python.exe"
    if venv_win.is_file():
        return [str(venv_win)]

    venv_posix = repo_root / ".venv" / "bin" / "python"
    if venv_posix.is_file():
        return [str(venv_posix)]

    uv_exe = shutil.which("uv")
    default_uv = Path(r"C:\Users\HMH\.local\bin\uv.exe")
    if not uv_exe and default_uv.is_file():
        uv_exe = str(default_uv)
    if not uv_exe:
        home_uv = Path.home() / ".local" / "bin" / "uv"
        if home_uv.is_file():
            uv_exe = str(home_uv)
    if uv_exe:
        return [uv_exe, "run", "--project", str(repo_root), "python"]

    raise FileNotFoundError(
        f"Unable to resolve external Python engine runtime under {repo_root}"
    )


def check_clo_bridge(
    *,
    repo_root: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    clo_executable_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Check clo_bridge Python 3.7 compatibility, read-only CLO exe, engine cmd, arrangement list, and config."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    bridge_dir = root / "clo_bridge"
    py_files = sorted(bridge_dir.glob("*.py")) if bridge_dir.is_dir() else []

    ast_errors: List[str] = []
    if not py_files:
        ast_errors.append(f"No Python files found under {bridge_dir}")
    else:
        for py_file in py_files:
            ast_errors.extend(_check_python37_compat(py_file))

    # Strictly read-only CLO executable check
    if clo_executable_path is not None:
        clo_exe = Path(clo_executable_path)
    else:
        env_clo = (os.environ.get("CLO_STANDALONE_EXE") or "").strip()
        clo_exe = Path(env_clo) if env_clo else DEFAULT_CLO_EXECUTABLE
    clo_exe_exists = clo_exe.is_file()

    # Engine command resolution (decoupled from importing clo_bridge)
    engine_cmd: Optional[List[str]] = None
    engine_cmd_error: Optional[str] = None
    try:
        engine_cmd = _resolve_engine_command_standalone(root)
    except Exception as exc:
        engine_cmd_error = f"{type(exc).__name__}: {exc}"

    # Arrangement list check
    arr_path = root / "phase0_output" / "arrangement_list.json"
    arr_exists = arr_path.is_file()
    arr_count = 0
    arr_error: Optional[str] = None
    if arr_exists:
        try:
            arr_data = json.loads(arr_path.read_text(encoding="utf-8"))
            if isinstance(arr_data, list):
                arr_count = len(arr_data)
            else:
                arr_error = "arrangement_list.json root is not a list"
        except Exception as exc:
            arr_error = f"{type(exc).__name__}: {exc}"

    # Config file check
    cfg_path = resolve_config_path(config_path, repo_root=root, for_write=False)
    cfg_exists = cfg_path.is_file()
    cfg_valid = True
    cfg_error: Optional[str] = None
    cfg_mode = "rules"
    try:
        cfg = load_config(cfg_path if cfg_exists else None, repo_root=root)
        cfg_mode = cfg.mode
    except Exception as exc:
        cfg_valid = False
        cfg_error = f"{type(exc).__name__}: {exc}"

    details: Dict[str, Any] = {
        "bridge_dir": str(bridge_dir),
        "checked_files": [p.name for p in py_files],
        "python37_compat_ok": len(ast_errors) == 0,
        "python37_errors": ast_errors,
        "clo_executable_path": str(clo_exe),
        "clo_executable_exists": clo_exe_exists,
        "engine_command": engine_cmd,
        "engine_command_error": engine_cmd_error,
        "arrangement_list_path": str(arr_path),
        "arrangement_list_exists": arr_exists,
        "arrangement_point_count": arr_count,
        "arrangement_list_error": arr_error,
        "config_path": str(cfg_path),
        "config_exists": cfg_exists,
        "config_valid": cfg_valid,
        "config_mode": cfg_mode,
        "config_error": cfg_error,
    }

    fail_reasons: List[str] = []
    warn_reasons: List[str] = []
    if ast_errors:
        fail_reasons.append(f"Python 3.7 compatibility failed ({len(ast_errors)} issue(s))")
    if engine_cmd_error:
        fail_reasons.append(f"engine command resolution failed ({engine_cmd_error})")
    if not cfg_valid:
        fail_reasons.append(f"invalid autosew_config.json ({cfg_error})")
    if arr_error:
        fail_reasons.append(f"invalid arrangement_list.json ({arr_error})")
    elif not arr_exists or arr_count == 0:
        warn_reasons.append("arrangement_list.json missing (using embedded snapshot)")
    if not clo_exe_exists:
        warn_reasons.append(f"CLO executable not found at {clo_exe}")

    if fail_reasons:
        status = "fail"
        message = "; ".join(fail_reasons + warn_reasons)
    elif warn_reasons:
        status = "warn"
        message = (
            f"clo_bridge OK ({len(py_files)} py3.7 files); warnings: " + "; ".join(warn_reasons)
        )
    else:
        status = "ok"
        message = (
            f"{len(py_files)} clo_bridge/*.py files py3.7-clean; CLO exe & "
            f"{arr_count} arrangement points verified"
        )

    return {
        "name": "clo_bridge",
        "status": status,
        "message": message,
        "details": details,
    }


def check_onnx_models(
    *,
    repo_root: Optional[Union[str, Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Check `onnxruntime` and ONNX models (`seam_gnn.onnx`, `panel_role.onnx`) with CPU smoke test."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    m_dir = Path(models_dir).resolve() if models_dir is not None else (root / "models")

    seam_path = m_dir / "seam_gnn.onnx"
    role_path = m_dir / "panel_role.onnx"
    labels_path = m_dir / "panel_role_labels.json"
    report_path = m_dir / "training_report.json"

    ort_available = False
    ort_version: Optional[str] = None
    ort_providers: List[str] = []
    ort_error: Optional[str] = None
    try:
        import onnxruntime as ort

        ort_available = True
        ort_version = getattr(ort, "__version__", None)
        ort_providers = list(ort.get_available_providers())
    except Exception as exc:
        ort_error = f"{type(exc).__name__}: {exc}"

    labels_count = 0
    labels_valid = False
    if labels_path.is_file():
        try:
            lbl_data = json.loads(labels_path.read_text(encoding="utf-8"))
            if isinstance(lbl_data, dict) and isinstance(lbl_data.get("labels"), list):
                labels_count = len(lbl_data["labels"])
                labels_valid = labels_count > 0
            elif isinstance(lbl_data, list):
                labels_count = len(lbl_data)
                labels_valid = labels_count > 0
        except Exception:
            labels_valid = False

    training_summary: Dict[str, Any] = {}
    report_valid = False
    if report_path.is_file():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(rep, dict):
                report_valid = True
                gnn_m = (rep.get("edge_seam_gnn") or {}).get("best_metrics") or {}
                role_m = (rep.get("panel_role_net") or {}).get("best_metrics") or {}
                training_summary = {
                    "seam_gnn_val_f1": gnn_m.get("val_f1"),
                    "panel_role_val_top1": role_m.get("val_top1_accuracy"),
                }
        except Exception:
            report_valid = False

    seam_smoke_ok = False
    seam_smoke_ms: Optional[float] = None
    role_smoke_ok = False
    role_smoke_ms: Optional[float] = None
    smoke_errors: List[str] = []

    if ort_available:
        import onnxruntime as ort

        if seam_path.is_file():
            try:
                t0 = time.perf_counter()
                sess = ort.InferenceSession(str(seam_path), providers=["CPUExecutionProvider"])
                inps = sess.get_inputs()
                out_name = sess.get_outputs()[0].name
                va = np.zeros((3, 24), dtype=np.float32)
                vb = np.zeros((4, 24), dtype=np.float32)
                out = sess.run([out_name], {inps[0].name: va, inps[1].name: vb})[0]
                arr = np.asarray(out, dtype=np.float64)
                if arr.shape != (3, 4):
                    raise ValueError(f"unexpected shape {arr.shape}, expected (3, 4)")
                if not bool(np.all(np.isfinite(arr))):
                    raise ValueError("non-finite values in seam_gnn output")
                if float(np.min(arr)) < -1e-4 or float(np.max(arr)) > 1.0 + 1e-4:
                    raise ValueError(f"output range [{np.min(arr)}, {np.max(arr)}] outside [0, 1]")
                seam_smoke_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                seam_smoke_ok = True
            except Exception as exc:
                smoke_errors.append(f"seam_gnn.onnx smoke failed: {exc}")

        if role_path.is_file():
            try:
                t0 = time.perf_counter()
                sess = ort.InferenceSession(str(role_path), providers=["CPUExecutionProvider"])
                inp_name = sess.get_inputs()[0].name
                out_name = sess.get_outputs()[0].name
                feats = np.zeros((2, 48), dtype=np.float32)
                out = sess.run([out_name], {inp_name: feats})[0]
                arr = np.asarray(out, dtype=np.float64)
                expected_cols = labels_count if labels_count > 0 else 15
                if arr.shape != (2, expected_cols):
                    raise ValueError(
                        f"unexpected shape {arr.shape}, expected {(2, expected_cols)}"
                    )
                if not bool(np.all(np.isfinite(arr))):
                    raise ValueError("non-finite values in panel_role output")
                role_smoke_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                role_smoke_ok = True
            except Exception as exc:
                smoke_errors.append(f"panel_role.onnx smoke failed: {exc}")

    details: Dict[str, Any] = {
        "models_dir": str(m_dir),
        "onnxruntime_available": ort_available,
        "onnxruntime_version": ort_version,
        "onnxruntime_providers": ort_providers,
        "onnxruntime_error": ort_error,
        "seam_gnn_exists": seam_path.is_file(),
        "seam_gnn_size_bytes": seam_path.stat().st_size if seam_path.is_file() else 0,
        "seam_gnn_smoke_ok": seam_smoke_ok,
        "seam_gnn_smoke_ms": seam_smoke_ms,
        "panel_role_exists": role_path.is_file(),
        "panel_role_size_bytes": role_path.stat().st_size if role_path.is_file() else 0,
        "panel_role_smoke_ok": role_smoke_ok,
        "panel_role_smoke_ms": role_smoke_ms,
        "panel_role_labels_exists": labels_path.is_file(),
        "panel_role_labels_count": labels_count,
        "training_report_exists": report_path.is_file(),
        "training_summary": training_summary,
        "smoke_errors": smoke_errors,
    }

    fail_reasons: List[str] = []
    warn_reasons: List[str] = []
    if not ort_available:
        fail_reasons.append(f"onnxruntime unavailable ({ort_error})")
    if not seam_path.is_file():
        fail_reasons.append(f"missing {seam_path.name}")
    if not role_path.is_file():
        fail_reasons.append(f"missing {role_path.name}")
    if smoke_errors:
        fail_reasons.extend(smoke_errors)
    if not labels_valid:
        warn_reasons.append("panel_role_labels.json missing or invalid")
    if not report_valid:
        warn_reasons.append("training_report.json missing or invalid")

    if fail_reasons:
        status = "fail"
        message = "; ".join(fail_reasons + warn_reasons)
    elif warn_reasons:
        status = "warn"
        message = "ONNX smoke OK; warnings: " + "; ".join(warn_reasons)
    else:
        status = "ok"
        message = (
            f"ONNXRuntime {ort_version} CPU smoke OK "
            f"(seam_gnn {seam_smoke_ms} ms, panel_role {role_smoke_ms} ms)"
        )

    return {
        "name": "onnx_models",
        "status": status,
        "message": message,
        "details": details,
    }


def _default_ollama_probe(url: str, timeout_sec: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=max(0.5, float(timeout_sec))) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Ollama /api/tags response must be a JSON object")
    return parsed


def _model_matches(configured_model: str, available_models: Sequence[str]) -> bool:
    target = configured_model.strip()
    if not target:
        return False
    for name in available_models:
        cand = name.strip()
        if cand == target:
            return True
        if ":" not in target and cand == f"{target}:latest":
            return True
        if target.endswith(":latest") and cand == target[: -len(":latest")]:
            return True
    return False


def check_ollama(
    *,
    config: Optional[AutosewConfig] = None,
    config_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Union[str, Path]] = None,
    timeout_sec: float = 2.0,
    probe_fn: Optional[OllamaProbeFn] = None,
) -> Dict[str, Any]:
    """Probe local Ollama server (`/api/tags`), check configured model and CLI on PATH."""
    cfg = config if config is not None else load_config(config_path, repo_root=repo_root)
    base_url = (os.environ.get("CLO_OLLAMA_BASE_URL") or "").strip() or cfg.ollama_base_url
    model_name = (os.environ.get("CLO_OLLAMA_MODEL") or "").strip() or cfg.ollama_model
    origin = derive_ollama_origin(base_url)
    tags_url = f"{origin}/api/tags" if origin else "/api/tags"
    ollama_cli = shutil.which("ollama")

    probe = probe_fn if probe_fn is not None else _default_ollama_probe
    reachable = False
    probe_error: Optional[str] = None
    available_models: List[str] = []

    try:
        payload = probe(tags_url, float(timeout_sec))
        reachable = True
        for item in payload.get("models") or []:
            if isinstance(item, Mapping):
                m_name = item.get("name") or item.get("model")
                if isinstance(m_name, str) and m_name.strip():
                    available_models.append(m_name.strip())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        probe_error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        probe_error = f"{type(exc).__name__}: {exc}"

    configured_model_present = _model_matches(model_name, available_models) if reachable else False

    details: Dict[str, Any] = {
        "ollama_base_url": base_url,
        "ollama_origin": origin,
        "tags_url": tags_url,
        "configured_model": model_name,
        "cli_path": ollama_cli,
        "reachable": reachable,
        "available_models": available_models,
        "configured_model_present": configured_model_present,
        "probe_error": probe_error,
    }

    if reachable and configured_model_present:
        status = "ok"
        message = f"Ollama reachable at {origin} with model {model_name}"
    elif reachable:
        status = "warn"
        message = (
            f"Ollama reachable at {origin}, but configured model {model_name!r} "
            f"not found (available: {len(available_models)})"
        )
    else:
        status = "warn"
        message = f"Ollama not reachable at {tags_url} ({probe_error or 'offline'})"

    return {
        "name": "ollama",
        "status": status,
        "message": message,
        "details": details,
    }


def check_gpu() -> Dict[str, Any]:
    """Check PyTorch CUDA availability, GPU device name, compute capability, and VRAM."""
    torch_available = False
    torch_version: Optional[str] = None
    cuda_available = False
    cuda_version: Optional[str] = None
    device_count = 0
    gpu_name: Optional[str] = None
    compute_capability: Optional[str] = None
    vram_total_mb: Optional[float] = None
    torch_error: Optional[str] = None

    try:
        import torch

        torch_available = True
        torch_version = getattr(torch, "__version__", None)
        cuda_version = getattr(torch.version, "cuda", None)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_count = int(torch.cuda.device_count())
            gpu_name = str(torch.cuda.get_device_name(0))
            cc = torch.cuda.get_device_capability(0)
            compute_capability = f"{cc[0]}.{cc[1]}"
            props = torch.cuda.get_device_properties(0)
            vram_total_mb = round(float(props.total_memory) / (1024.0 * 1024.0), 1)
    except Exception as exc:
        torch_error = f"{type(exc).__name__}: {exc}"

    details: Dict[str, Any] = {
        "torch_available": torch_available,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "device_count": device_count,
        "gpu_name": gpu_name,
        "compute_capability": compute_capability,
        "vram_total_mb": vram_total_mb,
        "torch_error": torch_error,
    }

    if cuda_available:
        status = "ok"
        message = (
            f"PyTorch {torch_version} CUDA {cuda_version}: "
            f"{gpu_name} (sm_{compute_capability}, {vram_total_mb} MB)"
        )
    elif torch_available:
        status = "warn"
        message = f"PyTorch {torch_version} installed without active CUDA (CPU fallback only)"
    else:
        status = "warn"
        message = f"PyTorch not available ({torch_error or 'not installed'}); CPU ONNX/rules still work"

    return {
        "name": "gpu",
        "status": status,
        "message": message,
        "details": details,
    }


def run_doctor(
    *,
    repo_root: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    clo_executable_path: Optional[Union[str, Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
    ollama_timeout_sec: float = 2.0,
    ollama_probe_fn: Optional[OllamaProbeFn] = None,
) -> Dict[str, Any]:
    """Run all diagnostic checks and return the §3.3 structured report."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    try:
        cfg = load_config(config_path, repo_root=root)
    except Exception:
        cfg = AutosewConfig()

    checks = [
        check_clo_bridge(
            repo_root=root,
            config_path=config_path,
            clo_executable_path=clo_executable_path,
        ),
        check_onnx_models(repo_root=root, models_dir=models_dir),
        check_ollama(
            config=cfg,
            config_path=config_path,
            repo_root=root,
            timeout_sec=ollama_timeout_sec,
            probe_fn=ollama_probe_fn,
        ),
        check_gpu(),
    ]

    summary = {"ok": 0, "warn": 0, "fail": 0}
    for chk in checks:
        st = chk.get("status", "fail")
        if st in summary:
            summary[st] += 1
        else:
            summary["fail"] += 1

    if summary["fail"] > 0:
        overall = "fail"
    elif summary["warn"] > 0:
        overall = "warn"
    else:
        overall = "ok"

    return {
        "schema_version": DOCTOR_SCHEMA_VERSION,
        "overall_status": overall,
        "summary": summary,
        "checks": checks,
    }


def doctor_exit_code(report: Mapping[str, Any], *, strict: bool = False) -> int:
    summary = report.get("summary") or {}
    if int(summary.get("fail", 0)) > 0:
        return 1
    if strict and int(summary.get("warn", 0)) > 0:
        return 1
    return 0


def format_doctor_report(report: Mapping[str, Any]) -> str:
    summary = report.get("summary") or {}
    lines = [
        f"CLO_AutoSewing_Lab Doctor (schema {report.get('schema_version', '1.0.0')})",
        f"Overall: {str(report.get('overall_status', 'unknown')).upper()} "
        f"(ok={summary.get('ok', 0)}, warn={summary.get('warn', 0)}, fail={summary.get('fail', 0)})",
        "",
    ]
    for chk in report.get("checks") or []:
        st = str(chk.get("status", "?")).upper()
        lines.append(f"[{st:4s}] {chk.get('name')}: {chk.get('message')}")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="core_engine.doctor",
        description="Run diagnostic checks for CLO_AutoSewing_Lab.",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any check reports 'warn' or 'fail'.",
    )
    parser.add_argument("--config", default=None, help="Optional path to autosew_config.json.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    report = run_doctor(config_path=args.config)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(report))
    return doctor_exit_code(report, strict=bool(args.strict))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CLO_EXECUTABLE",
    "DOCTOR_SCHEMA_VERSION",
    "check_clo_bridge",
    "check_gpu",
    "check_ollama",
    "check_onnx_models",
    "derive_ollama_origin",
    "doctor_exit_code",
    "format_doctor_report",
    "main",
    "run_doctor",
]
