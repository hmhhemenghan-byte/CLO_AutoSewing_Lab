"""
Self-contained release bundle builder & verifier for CLO_AutoSewing_Lab.

Usage:
    uv run python scripts/build_release.py [--output-dir dist] [--version 0.6.0] [--include-checkpoints] [--no-zip]
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import zipfile

DEFAULT_RELEASE_VERSION = "0.6.0"
PACKAGE_NAME = "CLO_AutoSewing_Lab"
READ_ONLY_CLO_INSTALL_DIR = Path(r"H:\Program Files\CLO Standalone OnlineAuth")

_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".venv",
        "venv",
        ".git",
        ".pytest_cache",
        "__pycache__",
        "clo_runs",
        "clo_live_sync",
        "dist",
    }
)
_EXCLUDED_REL_PREFIXES = (
    "data/datasets",
    "data/feedback",
)
_EXCLUDED_SUFFIXES = (".pyc", ".pyo")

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

_REQUIRED_ENTRYPOINTS = (
    "launch_autosew.bat",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "QUICKSTART_DESIGNER.md",
    "RELEASE_MANIFEST.json",
    "core_engine/__init__.py",
    "core_engine/cli.py",
    "core_engine/pipeline.py",
    "core_engine/batch.py",
    "core_engine/config.py",
    "core_engine/doctor.py",
    "web_ui/__init__.py",
    "web_ui/server.py",
    "web_ui/session_store.py",
    "web_ui/static/index.html",
    "clo_bridge/auto_sew_bridge.py",
    "clo_bridge/live_sync_bridge.py",
    "clo_bridge/run_auto_sew_in_clo.py",
    "clo_bridge/run_live_sync_in_clo.py",
    "clo_bridge/README.md",
    "models/panel_role.onnx",
    "models/panel_role_labels.json",
    "models/seam_gnn.onnx",
    "models/training_report.json",
    "data/arrangement_priors/default_avatar_roles.json",
    "docs/schemas/garment_assembly.schema.json",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _validate_version(version: str) -> str:
    cleaned = str(version or "").strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", cleaned):
        raise ValueError(f"Invalid release version string: {version!r}")
    if ".." in cleaned:
        raise ValueError(f"Invalid release version string: {version!r}")
    return cleaned


def _ensure_outside_read_only_clo(path: Path) -> None:
    norm_target = os.path.normcase(os.path.abspath(str(path)))
    norm_clo = os.path.normcase(os.path.abspath(str(READ_ONLY_CLO_INSTALL_DIR)))
    if norm_target == norm_clo or norm_target.startswith(norm_clo + os.sep):
        raise ValueError(
            f"Refusing to write inside read-only CLO installation directory: {path}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree_filtered(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Required source directory missing: {src_dir}")
    for root, dirs, files in os.walk(src_dir):
        root_path = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in _EXCLUDED_DIR_NAMES and not d.startswith(".pytest")
        )
        rel_dir = root_path.relative_to(src_dir)
        target_parent = dst_dir / rel_dir
        target_parent.mkdir(parents=True, exist_ok=True)
        for fname in sorted(files):
            if fname.endswith(_EXCLUDED_SUFFIXES):
                continue
            src_file = root_path / fname
            shutil.copy2(src_file, target_parent / fname)


def _copy_file_rel(repo_root: Path, bundle_dir: Path, rel_path: str, *, required: bool = True) -> bool:
    src = repo_root / rel_path
    if not src.is_file():
        if required:
            raise FileNotFoundError(f"Required release file missing: {src}")
        return False
    dst = bundle_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _render_quickstart_designer(version: str, include_checkpoints: bool) -> str:
    ckpt_note = (
        "This bundle includes base `.pt` training checkpoints under `models/` for offline incremental fine-tuning once PyTorch is installed."
        if include_checkpoints
        else "This bundle ships inference-ready `.onnx` models under `models/` (base `.pt` checkpoints are omitted unless built with `--include-checkpoints`)."
    )
    return f"""# {PACKAGE_NAME} v{version} — Designer Quickstart Guide

Welcome to **{PACKAGE_NAME} v{version}**, a decoupled 2D-to-3D garment auto-sewing, 3D arrangement, XPBD pre-drape verification, and live CLO 3D (`v2025.0.128`) synchronization toolkit.

{ckpt_note}

---

## 1. Inference-Only Setup (Recommended for Designers — No GPU / No PyTorch Required)

The core pipeline, ONNX neural models (`PanelRoleNet` + `EdgeSeamGNN`), 3D XPBD pre-drape verifier, Web UI v2, and CLO Live-Sync bridge run completely offline on CPU using `uv` and Python 3.12:

```powershell
# 1. Inside the extracted {PACKAGE_NAME}-{version} folder, create .venv & sync dependencies
uv sync --python 3.12

# 2. Install CLI commands (autosew / autosew-ui / autosew-batch / autosew-pipeline)
uv pip install --no-build-isolation --no-deps -e .

# 3. Verify installation health (clo_bridge Py3.7 AST check + ONNX CPU smoke test)
uv run autosew doctor
```

Double-click or run `launch_autosew.bat` (or `uv run autosew ui --open-browser`) to launch **Web UI v2** at `http://127.0.0.1:8765`.

> Note: Without `torch`, all inference (`rules` and `neural` ONNX modes), Web UI v2 editing, 3D pre-drape preview, batch processing, and CLO Live-Sync work normally. Only active-learning model retraining (`autosew retrain` / Web UI `Retrain Models`) requires `torch`.

---

## 2. Optional GPU Retraining Setup (`torch` in `.venv`)

If you want to fine-tune `EdgeSeamGNN` / `PanelRoleNet` from designer corrections saved in Web UI v2:

```powershell
# Install PyTorch (CUDA 12.8 example for RTX GPUs; or CPU wheel if no GPU)
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

# Verify GPU detection
uv run autosew doctor

# Run incremental fine-tuning from feedback
uv run autosew retrain --mode feedback --epochs 5
```

---

## 3. CLO 3D (`v2025.0.128`) Live-Sync Bridge Workflow

Use **Web UI v2** alongside an open CLO Standalone session without touching the CLO installation folder:

1. **Start Web UI v2**: Run `launch_autosew.bat` (or `uv run autosew ui --open-browser`).
2. **Analyze & Refine**: Upload or open a DXF / SVG / PDF / AI / CLO PatternJSON file, inspect the **2D Pattern** and **3D Pre-Drape** viewports, adjust panel roles/arrangement points or seam `[fStart, fEnd]` intervals, and run **Run Auto-Repair** if needed.
3. **Push to CLO 3D**: Click **`Push to CLO 3D`** in the Web UI top bar. This atomically writes `<job_id>.pattern.json` + `<job_id>.job.json` into `clo_live_sync/inbox/`.
4. **Consume inside CLO Standalone**:
   - Open your target scene (with an avatar loaded) in CLO 3D `v2025.0.128`.
   - Drag and drop `clo_bridge/run_live_sync_in_clo.py` into the CLO viewport (or run via `Edit > Python Script`).
   - The bridge backs up your current CLO scene to `clo_live_sync/backups/<job_id>_backup.json` (auto-rolling back on error), imports the updated patterns and seams, runs cloth simulation if requested, and writes `clo_live_sync/processed/<job_id>.ack.json`.

### Optional One-Click Macro Inside CLO 3D

To run Auto-Sew directly on the active CLO scene without opening Web UI v2 first, drag and drop `clo_bridge/run_auto_sew_in_clo.py` into CLO Standalone (configure defaults in `autosew_config.json` or via `autosew config set --mode neural`).

### Useful Live-Sync Environment Variables

- `CLO_AUTOSEW_BRIDGE_DIR`: Override default `<bundle>/clo_live_sync` folder.
- `CLO_AUTOSEW_BRIDGE_ONCE=1`: Process pending inbox jobs once and return immediately (default).
- `CLO_AUTOSEW_WATCH_SECONDS=15`: Poll the inbox continuously for N seconds before returning control to CLO UI.
"""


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


def _verify_clo_bridge_py37(bridge_dir: Path) -> List[str]:
    errors: List[str] = []
    py_files = sorted(bridge_dir.glob("*.py"))
    if not py_files:
        return [f"No Python files found in {bridge_dir}"]
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())

    with tempfile.TemporaryDirectory() as tmp_pyc_dir:
        tmp_dir_path = Path(tmp_pyc_dir)
        for py_file in py_files:
            src = py_file.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=str(py_file), feature_version=(3, 7))
                cfile = tmp_dir_path / f"{py_file.stem}.pyc"
                py_compile.compile(str(py_file), cfile=str(cfile), doraise=True)
            except Exception as exc:
                errors.append(f"{py_file.name}: compile/AST error: {exc}")
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.NamedExpr):
                    errors.append(f"{py_file.name}: walrus operator ':=' forbidden")
                elif hasattr(ast, "Match") and isinstance(node, ast.Match):
                    errors.append(f"{py_file.name}: match/case forbidden")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if getattr(node.args, "posonlyargs", []):
                        errors.append(f"{py_file.name}: positional-only '/' forbidden")
                    for ann in [node.returns] + [
                        a.annotation for a in node.args.args + node.args.kwonlyargs
                    ]:
                        bad = _annotation_contains_pep585_or_604(ann)
                        if bad:
                            errors.append(f"{py_file.name}: {bad} forbidden")
                elif isinstance(node, ast.AnnAssign):
                    bad = _annotation_contains_pep585_or_604(node.annotation)
                    if bad:
                        errors.append(f"{py_file.name}: {bad} forbidden")
                elif isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    for alias in node.names:
                        if alias.name == "annotations":
                            errors.append(
                                f"{py_file.name}: 'from __future__ import annotations' forbidden"
                            )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        top_mod = alias.name.split(".")[0]
                        if top_mod in ("core_engine", "web_ui", "auto_sew_bridge", "live_sync_bridge"):
                            errors.append(f"{py_file.name}: forbidden import {alias.name!r}")
                        elif alias.name in _POST_37_STDLIB_MODULES:
                            errors.append(f"{py_file.name}: Python 3.8+ stdlib {alias.name!r}")
                        elif (
                            stdlib_names
                            and top_mod not in stdlib_names
                            and alias.name not in _ALLOWED_CLO_RUNTIME_MODULES
                        ):
                            errors.append(f"{py_file.name}: non-stdlib import {alias.name!r}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_mod = node.module.split(".")[0]
                    if top_mod in ("core_engine", "web_ui", "auto_sew_bridge", "live_sync_bridge"):
                        errors.append(f"{py_file.name}: forbidden import {node.module!r}")
                    elif node.module in _POST_37_STDLIB_MODULES:
                        errors.append(f"{py_file.name}: Python 3.8+ stdlib {node.module!r}")
                    elif (
                        stdlib_names
                        and top_mod not in stdlib_names
                        and node.module not in _ALLOWED_CLO_RUNTIME_MODULES
                    ):
                        errors.append(f"{py_file.name}: non-stdlib import {node.module!r}")
    return errors


def verify_release_bundle(
    bundle_dir: Union[str, Path],
    *,
    zip_path: Optional[Union[str, Path]] = None,
    include_checkpoints: bool = False,
) -> Dict[str, Any]:
    """
    Verify packaged entrypoints, exclusions, JSON validity, ONNX presence,
    SHA-256 manifest integrity, Python 3.7.9 clo_bridge AST compliance, and zip integrity.
    """
    b_dir = Path(bundle_dir).resolve()
    if not b_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {b_dir}")

    # 1. Required entrypoints & ONNX files
    missing_entrypoints = [
        rel for rel in _REQUIRED_ENTRYPOINTS if not (b_dir / rel).is_file()
    ]
    if missing_entrypoints:
        raise RuntimeError(
            f"Release bundle missing required files: {missing_entrypoints}"
        )

    for onnx_rel in ("models/panel_role.onnx", "models/seam_gnn.onnx"):
        if (b_dir / onnx_rel).stat().st_size <= 0:
            raise RuntimeError(f"Packaged ONNX file is empty: {onnx_rel}")

    if include_checkpoints:
        # Note if checkpoints were requested but not present, fail only if missing when expected?
        # Keep strict check only on ONNX; record which checkpoints were packaged.
        pass

    # 2. Forbidden excluded files/directories check
    forbidden_found: List[str] = []
    for root, dirs, files in os.walk(b_dir):
        rel_root = Path(root).relative_to(b_dir).as_posix()
        for d in dirs:
            rel_d = f"{rel_root}/{d}" if rel_root != "." else d
            if d in _EXCLUDED_DIR_NAMES or rel_d.startswith(_EXCLUDED_REL_PREFIXES):
                forbidden_found.append(rel_d)
        for fn in files:
            rel_f = f"{rel_root}/{fn}" if rel_root != "." else fn
            if fn.endswith(_EXCLUDED_SUFFIXES) or rel_f.startswith(_EXCLUDED_REL_PREFIXES):
                forbidden_found.append(rel_f)
    if forbidden_found:
        raise RuntimeError(
            f"Release bundle contains excluded artifacts: {forbidden_found}"
        )

    # 3. JSON validity across all packaged .json files
    json_checked = 0
    for json_file in sorted(b_dir.rglob("*.json")):
        try:
            json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Invalid JSON in release bundle ({json_file.relative_to(b_dir)}): {exc}"
            ) from exc
        json_checked += 1

    # 4. Manifest SHA-256 verification
    manifest_path = b_dir / "RELEASE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_entries = manifest.get("files") or []
    manifest_map: Dict[str, Dict[str, Any]] = {
        entry["path"]: entry for entry in manifest_entries
    }
    actual_rel_paths = sorted(
        p.relative_to(b_dir).as_posix()
        for p in b_dir.rglob("*")
        if p.is_file() and p.name != "RELEASE_MANIFEST.json"
    )
    if sorted(manifest_map.keys()) != actual_rel_paths:
        raise RuntimeError("RELEASE_MANIFEST.json file list does not match bundle contents")

    for rel in actual_rel_paths:
        file_path = b_dir / rel
        entry = manifest_map[rel]
        if int(entry["size_bytes"]) != file_path.stat().st_size:
            raise RuntimeError(f"Size mismatch in manifest for {rel}")
        if entry["sha256"] != _sha256_file(file_path):
            raise RuntimeError(f"SHA-256 mismatch in manifest for {rel}")

    # 5. Python 3.7.9 AST & stdlib-only check on packaged clo_bridge/*.py
    ast_errors = _verify_clo_bridge_py37(b_dir / "clo_bridge")
    if ast_errors:
        raise RuntimeError(
            "Packaged clo_bridge Python 3.7.9 verification failed: " + "; ".join(ast_errors)
        )

    # 6. Zip integrity check
    zip_entries_count = 0
    if zip_path is not None:
        z_path = Path(zip_path).resolve()
        if not z_path.is_file():
            raise FileNotFoundError(f"Expected release zip missing: {z_path}")
        with zipfile.ZipFile(z_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupt zip member detected: {bad_member}")
            names = set(zf.namelist())
            zip_entries_count = len(names)
            prefix = f"{b_dir.name}/"
            expected_zip_names = {prefix + rel for rel in actual_rel_paths}
            expected_zip_names.add(prefix + "RELEASE_MANIFEST.json")
            missing_in_zip = sorted(expected_zip_names - names)
            if missing_in_zip:
                raise RuntimeError(
                    f"Release zip missing expected files: {missing_in_zip[:10]}"
                )

    packaged_checkpoints = sorted(
        p.name for p in (b_dir / "models").glob("*.pt") if p.is_file()
    )

    return {
        "verified": True,
        "entrypoints_checked": len(_REQUIRED_ENTRYPOINTS),
        "json_files_checked": json_checked,
        "manifest_files_verified": len(actual_rel_paths),
        "clo_bridge_py37_ok": True,
        "zip_verified": zip_path is not None,
        "zip_entries_count": zip_entries_count,
        "packaged_checkpoints": packaged_checkpoints,
    }


def build_release_bundle(
    *,
    repo_root: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = "dist",
    version: str = DEFAULT_RELEASE_VERSION,
    include_checkpoints: bool = False,
    create_zip: bool = True,
) -> Dict[str, Any]:
    """
    Build a self-contained distribution directory (and optional `.zip`) with
    `QUICKSTART_DESIGNER.md`, `RELEASE_MANIFEST.json`, and automated verification.
    """
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    ver = _validate_version(version)

    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path = out_path.resolve()
    _ensure_outside_read_only_clo(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    bundle_name = f"{PACKAGE_NAME}-{ver}"
    bundle_dir = out_path / bundle_name
    zip_path = out_path / f"{bundle_name}.zip"
    _ensure_outside_read_only_clo(bundle_dir)

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy core packages
    for pkg_dir in ("core_engine", "web_ui", "clo_bridge"):
        _copy_tree_filtered(root / pkg_dir, bundle_dir / pkg_dir)

    # 2. Copy models & metadata
    for model_rel in (
        "models/panel_role.onnx",
        "models/panel_role_labels.json",
        "models/seam_gnn.onnx",
        "models/training_report.json",
    ):
        _copy_file_rel(root, bundle_dir, model_rel, required=True)

    if include_checkpoints:
        for ckpt_rel in ("models/panel_role.pt", "models/seam_gnn.pt"):
            _copy_file_rel(root, bundle_dir, ckpt_rel, required=False)

    # 3. Copy priors, optional phase0 arrangement list, docs, and root entrypoints
    _copy_file_rel(
        root,
        bundle_dir,
        "data/arrangement_priors/default_avatar_roles.json",
        required=True,
    )
    _copy_file_rel(root, bundle_dir, "phase0_output/arrangement_list.json", required=False)

    for doc_rel in (
        "docs/schemas/garment_assembly.schema.json",
        "docs/RESEARCH_SUMMARY.md",
        "docs/AUTOSEW_AUDIT.md",
    ):
        _copy_file_rel(root, bundle_dir, doc_rel, required=True)

    for root_rel in ("pyproject.toml", "uv.lock", "launch_autosew.bat", "README.md"):
        _copy_file_rel(root, bundle_dir, root_rel, required=True)

    # 4. Generate QUICKSTART_DESIGNER.md
    quickstart_path = bundle_dir / "QUICKSTART_DESIGNER.md"
    quickstart_path.write_text(
        _render_quickstart_designer(ver, include_checkpoints=include_checkpoints),
        encoding="utf-8",
    )

    # 5. Generate RELEASE_MANIFEST.json with SHA-256 checksums for all packaged files
    manifest_files: List[Dict[str, Any]] = []
    total_bytes = 0
    for file_path in sorted(bundle_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(bundle_dir).as_posix()
        if rel == "RELEASE_MANIFEST.json":
            continue
        size = int(file_path.stat().st_size)
        total_bytes += size
        manifest_files.append(
            {
                "path": rel,
                "size_bytes": size,
                "sha256": _sha256_file(file_path),
            }
        )

    manifest_payload = {
        "schema_version": "1.0.0",
        "package_name": PACKAGE_NAME,
        "version": ver,
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "include_checkpoints": bool(include_checkpoints),
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "files": manifest_files,
    }
    manifest_path = bundle_dir / "RELEASE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 6. Create zip archive if requested
    final_zip_path: Optional[Path] = None
    if create_zip:
        tmp_zip = out_path / f".{bundle_name}.{os.getpid()}.zip.tmp"
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(bundle_dir.rglob("*")):
                    if not file_path.is_file():
                        continue
                    arcname = f"{bundle_name}/{file_path.relative_to(bundle_dir).as_posix()}"
                    zf.write(file_path, arcname=arcname)
            os.replace(tmp_zip, zip_path)
            final_zip_path = zip_path
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink()

    # 7. Built-in post-build self-verification
    verification = verify_release_bundle(
        bundle_dir,
        zip_path=final_zip_path,
        include_checkpoints=include_checkpoints,
    )

    return {
        "status": "ok",
        "version": ver,
        "bundle_dir": str(bundle_dir),
        "zip_path": str(final_zip_path) if final_zip_path is not None else None,
        "manifest_path": str(manifest_path),
        "quickstart_path": str(quickstart_path),
        "include_checkpoints": bool(include_checkpoints),
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "verification": verification,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_release.py",
        description="Build and verify a self-contained CLO_AutoSewing_Lab distribution bundle.",
    )
    parser.add_argument(
        "--output-dir",
        default="dist",
        help="Destination directory for release bundle and .zip (default: dist).",
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_RELEASE_VERSION,
        help=f"Release version string (default: {DEFAULT_RELEASE_VERSION}).",
    )
    parser.add_argument(
        "--include-checkpoints",
        action="store_true",
        help="Also include base PyTorch .pt checkpoints (panel_role.pt, seam_gnn.pt) if present.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Build directory bundle only without creating a .zip archive.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    result = build_release_bundle(
        output_dir=args.output_dir,
        version=args.version,
        include_checkpoints=bool(args.include_checkpoints),
        create_zip=not bool(args.no_zip),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
