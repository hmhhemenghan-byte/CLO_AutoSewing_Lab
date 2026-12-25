"""
Pure-stdlib ThreadingHTTPServer REST API & static web UI server for the
Phase 3 Local Interactive Visual Inspector & Human-in-the-Loop Garment Editor.

Usage:
    python -m web_ui.server --host 127.0.0.1 --port 8765 [--open-file <path>]
"""

from __future__ import annotations

import argparse
import base64
import binascii
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qs, unquote, urlparse

from core_engine.config import (
    get_repo_root,
    resolve_runtime_options,
)

try:
    from core_engine.ml.retrain import (
        DEFAULT_MODELS_DIR,
        RetrainInProgressError,
        RetrainJobManager,
        VALID_RETRAIN_MODES,
    )

    _RETRAIN_IMPORT_ERROR: Optional[str] = None
except ImportError as _retrain_exc:
    DEFAULT_MODELS_DIR = get_repo_root() / "models"
    RetrainInProgressError = RuntimeError  # type: ignore[misc, assignment]
    RetrainJobManager = None  # type: ignore[misc, assignment]
    VALID_RETRAIN_MODES = ("feedback", "full")
    _RETRAIN_IMPORT_ERROR = str(_retrain_exc)

from .session_store import (
    ALLOWED_CATEGORIES,
    ALLOWED_MODES,
    ALLOWED_SEAM_SCORERS,
    ALLOWED_VLM_PROVIDERS,
    MAX_UPLOAD_BYTES,
    BatchJobManager,
    PanelNotFoundError,
    SeamNotFoundError,
    SessionNotFoundError,
    SessionStore,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

# Allow slightly larger JSON envelope for base64 encoding overhead (~4/3x)
MAX_HTTP_BODY_BYTES = int(MAX_UPLOAD_BYTES * 1.45) + 65536


def _is_torch_available() -> bool:
    """Return True if PyTorch (`torch`) can actually be imported in this environment."""
    try:
        __import__("torch")
        return True
    except ImportError:
        return False


class WorkbenchHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a SessionStore, RetrainJobManager, BatchJobManager, and optional initial session."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        store: SessionStore,
        initial_session_id: Optional[str] = None,
        retrain_manager: Optional[Any] = None,
        batch_manager: Optional[BatchJobManager] = None,
    ) -> None:
        self.store: SessionStore = store
        self.initial_session_id: Optional[str] = initial_session_id
        if retrain_manager is not None:
            self.retrain_manager: Optional[Any] = retrain_manager
        elif RetrainJobManager is not None and _is_torch_available():
            self.retrain_manager = RetrainJobManager(
                feedback_jsonl_path=store.feedback_jsonl_path,
                models_dir=DEFAULT_MODELS_DIR,
            )
        else:
            self.retrain_manager = None
        self.batch_manager: BatchJobManager = (
            batch_manager if batch_manager is not None else BatchJobManager(store)
        )
        super().__init__(server_address, WorkbenchRequestHandler)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    """REST + static HTML handler with strict input validation and safe errors."""

    server: WorkbenchHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy per-request stderr logs during tests; override if needed
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: Any,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Cache-Control": "no-store"}
        if extra_headers:
            headers.update(extra_headers)
        self._send_bytes(status, raw, "application/json; charset=utf-8", headers)

    def _send_error_json(self, status: int, message: str, code: str) -> None:
        self._send_json(status, {"error": message, "code": code})

    def _read_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Negative Content-Length header")
        if length > MAX_HTTP_BODY_BYTES:
            raise ValueError(f"Request body exceeds maximum size ({MAX_HTTP_BODY_BYTES} bytes)")
        if length == 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError("Incomplete request body")
        return data

    def _read_json_object(self) -> Dict[str, Any]:
        raw = self._read_body()
        if not raw:
            raise ValueError("Request body must be a JSON object")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body is not valid UTF-8 JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Request JSON payload must be an object")
        return parsed

    def _read_optional_json_object(self) -> Dict[str, Any]:
        raw = self._read_body()
        if not raw or not raw.strip():
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body is not valid UTF-8 JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Request JSON payload must be an object")
        return parsed

    def _parse_query_bool(self, value: Optional[str], field_name: str, *, default: Optional[bool]) -> Optional[bool]:
        if value is None or not value.strip():
            return default
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean for query parameter {field_name!r}: {value!r}")

    def _path_segments(self, path: str) -> list[str]:
        return [unquote(seg) for seg in path.strip("/").split("/") if seg]

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path in ("/", "/index.html"):
                if not INDEX_HTML_PATH.is_file():
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND, "Web UI index.html not found", "ui_missing"
                    )
                    return
                html_bytes = INDEX_HTML_PATH.read_bytes()
                self._send_bytes(
                    HTTPStatus.OK,
                    html_bytes,
                    "text/html; charset=utf-8",
                    {"Cache-Control": "no-cache"},
                )
                return

            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "initial_session_id": self.server.initial_session_id,
                    },
                )
                return

            if path == "/api/arrangement-points":
                points = self.server.store.get_arrangement_points()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "count": len(points),
                        "names": [p["name"] for p in points],
                        "points": points,
                    },
                )
                return

            if path == "/api/config":
                cfg = self.server.store.get_config()
                self._send_json(HTTPStatus.OK, cfg.to_dict())
                return

            if path == "/api/ml/status":
                retrain_mgr = self.server.retrain_manager
                retrain_available = retrain_mgr is not None and _is_torch_available()
                models_dir = (
                    retrain_mgr.models_dir if retrain_mgr is not None else DEFAULT_MODELS_DIR
                )
                training_report: Optional[Dict[str, Any]] = None
                tr_path = models_dir / "training_report.json"
                if tr_path.is_file():
                    try:
                        training_report = json.loads(tr_path.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        training_report = None
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "retrain_available": retrain_available,
                        "retrain_unavailable_reason": (
                            None
                            if retrain_available
                            else (_RETRAIN_IMPORT_ERROR or "PyTorch (torch) is not installed")
                        ),
                        "feedback_record_count": self.server.store.get_feedback_count(),
                        "feedback_jsonl_path": str(self.server.store.feedback_jsonl_path),
                        "models": {
                            "models_dir": str(models_dir),
                            "seam_gnn_exists": (models_dir / "seam_gnn.onnx").is_file(),
                            "seam_gnn_feedback_exists": (
                                models_dir / "seam_gnn_feedback.onnx"
                            ).is_file(),
                            "panel_role_exists": (models_dir / "panel_role.onnx").is_file(),
                        },
                        "training_report": training_report,
                        "latest_job": retrain_mgr.get_latest_job() if retrain_mgr is not None else None,
                    },
                )
                return

            if path == "/api/clo-bridge/status":
                query = parse_qs(parsed.query)
                bridge_dir_arg = query.get("bridge_dir", [None])[0]
                if bridge_dir_arg is not None and not bridge_dir_arg.strip():
                    raise ValueError("bridge_dir query parameter must be non-empty when provided")
                status_payload = self.server.store.get_clo_bridge_status(
                    bridge_dir=bridge_dir_arg.strip() if bridge_dir_arg is not None else None
                )
                self._send_json(HTTPStatus.OK, status_payload)
                return

            if path == "/api/batch":
                self._send_json(
                    HTTPStatus.OK,
                    {"jobs": self.server.batch_manager.list_jobs()},
                )
                return

            if path == "/api/sessions":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "sessions": self.server.store.list_sessions(),
                        "initial_session_id": self.server.initial_session_id,
                    },
                )
                return

            segs = self._path_segments(path)
            if len(segs) == 3 and segs[0] == "api" and segs[1] == "batch":
                job_id = segs[2]
                job = self.server.batch_manager.get_job(job_id)
                if job is None:
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND,
                        f"Unknown batch job_id: {job_id!r}",
                        "not_found",
                    )
                    return
                self._send_json(HTTPStatus.OK, job)
                return

            if len(segs) == 4 and segs[0] == "api" and segs[1] == "ml" and segs[2] == "retrain":
                if self.server.retrain_manager is None or not _is_torch_available():
                    self._send_error_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "Retrain orchestrator unavailable because PyTorch is not installed",
                        "retrain_unavailable",
                    )
                    return
                job_id = segs[3]
                job = self.server.retrain_manager.get_job(job_id)
                if job is None:
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND,
                        f"Unknown retrain job_id: {job_id!r}",
                        "not_found",
                    )
                    return
                self._send_json(HTTPStatus.OK, job)
                return

            if len(segs) == 3 and segs[0] == "api" and segs[1] == "sessions":
                session = self.server.store.get_session(segs[2])
                self._send_json(HTTPStatus.OK, session.to_payload())
                return

            if (
                len(segs) == 4
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "preview-3d"
            ):
                query = parse_qs(parsed.query)
                num_steps = 24
                raw_steps = query.get("num_steps", [None])[0]
                if raw_steps is not None and raw_steps.strip():
                    try:
                        num_steps = int(raw_steps.strip())
                    except ValueError as exc:
                        raise ValueError("num_steps must be an integer in [0, 200]") from exc
                gravity_enabled = self._parse_query_bool(
                    query.get("gravity_enabled", [None])[0],
                    "gravity_enabled",
                    default=True,
                )
                preview = self.server.store.preview_3d(
                    segs[2],
                    num_steps=num_steps,
                    gravity_enabled=True if gravity_enabled is None else gravity_enabled,
                )
                self._send_json(HTTPStatus.OK, preview)
                return

            if (
                len(segs) == 5
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "export"
                and segs[4] == "clo-json"
            ):
                session = self.server.store.get_session(segs[2])
                clo_json = self.server.store.export_clo_json(segs[2])
                export_name = session.to_payload()["export_filename"]
                self._send_json(
                    HTTPStatus.OK,
                    clo_json,
                    {
                        "Content-Disposition": f'attachment; filename="{export_name}"',
                    },
                )
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Endpoint not found", "not_found")
        except (SessionNotFoundError, PanelNotFoundError, SeamNotFoundError) as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc), "not_found")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_input")
        except Exception:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Internal server error while handling request",
                "internal_error",
            )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        segs = self._path_segments(path)

        try:
            # POST /api/sessions/<id>/preview-3d
            if (
                len(segs) == 4
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "preview-3d"
            ):
                body = self._read_optional_json_object()
                allowed_keys = {"num_steps", "gravity_enabled"}
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported preview-3d options: {sorted(unknown)}")
                num_steps = body.get("num_steps", 24)
                gravity_enabled = body.get("gravity_enabled", True)
                preview = self.server.store.preview_3d(
                    segs[2],
                    num_steps=num_steps,
                    gravity_enabled=gravity_enabled,
                )
                self._send_json(HTTPStatus.OK, preview)
                return

            # POST /api/sessions/<id>/seams
            if (
                len(segs) == 4
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "seams"
            ):
                body = self._read_json_object()
                allowed_keys = {
                    "first",
                    "second",
                    "name",
                    "fold_angle",
                    "fold_strength",
                    "is_turned",
                }
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported add-seam fields: {sorted(unknown)}")
                if "first" not in body or "second" not in body:
                    raise ValueError("POST /api/sessions/<id>/seams requires 'first' and 'second'")

                session, created_seam_id = self.server.store.add_seam(
                    segs[2],
                    first=body["first"],
                    second=body["second"],
                    name=body.get("name"),
                    fold_angle=body.get("fold_angle", 180),
                    fold_strength=body.get("fold_strength", 5),
                    is_turned=body.get("is_turned", False),
                )
                payload = session.to_payload()
                payload["created_seam_id"] = created_seam_id
                self._send_json(HTTPStatus.CREATED, payload)
                return

            # POST /api/sessions/<id>/push-to-clo
            if (
                len(segs) == 4
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "push-to-clo"
            ):
                body = self._read_optional_json_object()
                allowed_keys = {"bridge_dir", "simulate_steps", "allow_append"}
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported push-to-clo options: {sorted(unknown)}")
                bdir_raw = body.get("bridge_dir")
                if bdir_raw is not None and not isinstance(bdir_raw, str):
                    raise ValueError("bridge_dir must be a string or null")
                result = self.server.store.push_session_to_clo(
                    segs[2],
                    bridge_dir=bdir_raw,
                    simulate_steps=body.get("simulate_steps", 50),
                    allow_append=body.get("allow_append", False),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            # POST /api/batch
            if path == "/api/batch":
                body = self._read_json_object()
                allowed_keys = {
                    "input_dir",
                    "output_dir",
                    "category",
                    "mode",
                    "vlm_provider",
                    "seam_scorer",
                    "neural",
                    "auto_repair",
                    "recursive",
                    "render_diagnostic",
                    "background",
                }
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported batch options: {sorted(unknown)}")
                if "input_dir" not in body or "output_dir" not in body:
                    raise ValueError("POST /api/batch requires 'input_dir' and 'output_dir'")

                category = body.get("category", "auto")
                if not isinstance(category, str):
                    raise ValueError("category must be a string")
                mode = body.get("mode")
                if mode is not None and not isinstance(mode, str):
                    raise ValueError("mode must be a string or null")
                vlm_provider = body.get("vlm_provider")
                if vlm_provider is not None and not isinstance(vlm_provider, str):
                    raise ValueError("vlm_provider must be a string or null")
                seam_scorer = body.get("seam_scorer")
                if seam_scorer is not None and not isinstance(seam_scorer, str):
                    raise ValueError("seam_scorer must be a string or null")
                neural = body.get("neural")
                if neural is not None and not isinstance(neural, bool):
                    raise ValueError("neural must be a boolean or null")

                background = body.get("background", False)
                if not isinstance(background, bool):
                    raise ValueError("background must be a boolean")

                job = self.server.batch_manager.start_job(
                    input_dir=body["input_dir"],
                    output_dir=body["output_dir"],
                    category=category,
                    mode=mode,
                    vlm_provider=vlm_provider,
                    seam_scorer=seam_scorer,
                    neural=neural,
                    auto_repair=body.get("auto_repair", True),
                    recursive=body.get("recursive", False),
                    render_diagnostic=body.get("render_diagnostic", False),
                    background=background,
                )
                status_code = HTTPStatus.ACCEPTED if background else HTTPStatus.OK
                self._send_json(status_code, job)
                return

            # POST /api/sessions/<id>/repair
            if (
                len(segs) == 4
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "repair"
            ):
                _ = self._read_optional_json_object()
                session = self.server.store.repair_session(segs[2])
                self._send_json(HTTPStatus.OK, session.to_payload())
                return

            # POST /api/sessions/<id>/feedback
            if (
                len(segs) == 4
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "feedback"
            ):
                session_id = segs[2]
                body = self._read_optional_json_object()
                notes = body.get("notes")
                if notes is not None:
                    if not isinstance(notes, str):
                        raise ValueError("notes must be a string or null")
                    if len(notes) > 2000:
                        raise ValueError("notes must be at most 2000 characters")
                record = self.server.store.record_session_feedback(session_id, notes=notes)
                total_records = self.server.store.get_feedback_count()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "session_id": session_id,
                        "record_id": record.record_id,
                        "source_name": record.source_name,
                        "panel_edits_count": len(record.panel_edits),
                        "added_seams_count": len(record.added_seams),
                        "removed_seams_count": len(record.removed_seams),
                        "flipped_seams_count": len(record.flipped_seams),
                        "kept_seams_count": len(record.kept_seams),
                        "labeled_pairs_count": len(record.labeled_pairs),
                        "total_feedback_records": total_records,
                    },
                )
                return

            # POST /api/ml/retrain
            if path == "/api/ml/retrain":
                body = self._read_optional_json_object()
                if self.server.retrain_manager is None or not _is_torch_available():
                    self._send_error_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "Retrain orchestrator unavailable because PyTorch is not installed",
                        "retrain_unavailable",
                    )
                    return
                allowed_keys = {"mode", "epochs", "background"}
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported retrain options: {sorted(unknown)}")

                retrain_mode = body.get("mode", "feedback")
                if not isinstance(retrain_mode, str) or retrain_mode.strip().lower() not in VALID_RETRAIN_MODES:
                    raise ValueError(
                        f"Invalid retrain mode {retrain_mode!r}; expected one of {VALID_RETRAIN_MODES}"
                    )

                epochs_raw = body.get("epochs", 5)
                if isinstance(epochs_raw, bool) or not isinstance(epochs_raw, int):
                    raise ValueError("epochs must be an integer in [1, 200]")
                if epochs_raw < 1 or epochs_raw > 200:
                    raise ValueError(f"epochs must be in [1, 200], got {epochs_raw}")

                background = body.get("background", True)
                if not isinstance(background, bool):
                    raise ValueError("background must be a boolean")

                try:
                    job = self.server.retrain_manager.start_job(
                        mode=retrain_mode.strip().lower(),
                        epochs=epochs_raw,
                        background=background,
                    )
                except RetrainInProgressError as exc:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "error": str(exc),
                            "code": "retrain_in_progress",
                            "job_id": exc.job_id,
                        },
                    )
                    return

                status_code = HTTPStatus.ACCEPTED if background else HTTPStatus.OK
                self._send_json(status_code, job)
                return

            if path != "/api/analyze":
                self._send_error_json(HTTPStatus.NOT_FOUND, "Endpoint not found", "not_found")
                return

            content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            query = parse_qs(parsed.query)

            if content_type == "application/json" or not content_type:
                body = self._read_json_object()
                category = body.get("category", "auto")
                if not isinstance(category, str):
                    raise ValueError("category must be a string")

                mode = body.get("mode")
                if mode is not None and not isinstance(mode, str):
                    raise ValueError("mode must be a string")
                vlm_provider = body.get("vlm_provider")
                if vlm_provider is not None and not isinstance(vlm_provider, str):
                    raise ValueError("vlm_provider must be a string")
                seam_scorer = body.get("seam_scorer")
                if seam_scorer is not None and not isinstance(seam_scorer, str):
                    raise ValueError("seam_scorer must be a string")
                neural = body.get("neural")
                if neural is not None and not isinstance(neural, bool):
                    raise ValueError("neural must be a boolean")
                auto_repair = body.get("auto_repair", True)
                if auto_repair is not None and not isinstance(auto_repair, bool):
                    raise ValueError("auto_repair must be a boolean")

                b64_data = (
                    body.get("content_base64")
                    if "content_base64" in body
                    else body.get("file_content_base64")
                )
                if b64_data is not None:
                    filename = body.get("filename")
                    if not isinstance(filename, str) or not filename.strip():
                        raise ValueError("filename is required when uploading content_base64")
                    if not isinstance(b64_data, str) or not b64_data.strip():
                        raise ValueError("content_base64 must be a non-empty base64 string")
                    try:
                        raw_bytes = base64.b64decode(b64_data.encode("ascii"), validate=True)
                    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
                        raise ValueError("Invalid base64 encoding in content_base64") from exc
                    session = self.server.store.create_from_bytes(
                        filename=filename,
                        raw_bytes=raw_bytes,
                        category=category,
                        vlm_provider=vlm_provider,
                        seam_scorer=seam_scorer,
                        neural=neural,
                        auto_repair=True if auto_repair is None else auto_repair,
                        mode=mode,
                    )
                elif "file_path" in body:
                    file_path = body.get("file_path")
                    if not isinstance(file_path, str) or not file_path.strip():
                        raise ValueError("file_path must be a non-empty string")
                    session = self.server.store.create_from_file(
                        file_path=file_path.strip(),
                        category=category,
                        vlm_provider=vlm_provider,
                        seam_scorer=seam_scorer,
                        neural=neural,
                        auto_repair=True if auto_repair is None else auto_repair,
                        mode=mode,
                    )
                else:
                    raise ValueError(
                        "POST /api/analyze requires either 'file_path' or ('filename' + 'content_base64')"
                    )
            else:
                # Raw binary upload with X-Filename / Filename header
                filename = (
                    self.headers.get("X-Filename")
                    or self.headers.get("Filename")
                    or (query.get("filename", [""])[0])
                )
                if not filename:
                    raise ValueError(
                        "Raw upload requires 'X-Filename' header or 'filename' query parameter"
                    )
                raw_bytes = self._read_body()
                category = (query.get("category", ["auto"])[0]) or "auto"
                mode = (query.get("mode", [None])[0]) or None
                vlm_provider = (query.get("vlm_provider", [None])[0]) or None
                seam_scorer = (query.get("seam_scorer", [None])[0]) or None
                neural = self._parse_query_bool(
                    query.get("neural", [None])[0], "neural", default=None
                )
                auto_repair = self._parse_query_bool(
                    query.get("auto_repair", [None])[0], "auto_repair", default=True
                )
                session = self.server.store.create_from_bytes(
                    filename=unquote(filename),
                    raw_bytes=raw_bytes,
                    category=category,
                    vlm_provider=vlm_provider,
                    seam_scorer=seam_scorer,
                    neural=neural,
                    auto_repair=True if auto_repair is None else auto_repair,
                    mode=mode,
                )

            self._send_json(HTTPStatus.OK, session.to_payload())
        except (SessionNotFoundError, PanelNotFoundError, SeamNotFoundError) as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc), "not_found")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_input")
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "file_not_found")
        except Exception:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Failed to analyze pattern file",
                "analysis_error",
            )

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/config":
                body = self._read_json_object()
                if not body:
                    raise ValueError("Config update payload must contain at least one field")
                updated = self.server.store.save_config_updates(body)
                self._send_json(HTTPStatus.OK, updated.to_dict())
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Endpoint not found", "not_found")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_input")
        except Exception:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Internal server error while updating configuration",
                "internal_error",
            )

    def do_PATCH(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        segs = self._path_segments(parsed.path)

        try:
            # PATCH /api/sessions/<id>/panels/<panel_id>
            if (
                len(segs) == 5
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "panels"
            ):
                session_id = segs[2]
                panel_id = segs[4]
                body = self._read_json_object()

                allowed_keys = {
                    "semantic_role",
                    "side",
                    "target_point_name",
                    "shape_style",
                    "orientation_deg",
                    "position_x",
                    "position_y",
                    "offset",
                }
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported panel update fields: {sorted(unknown)}")
                if not body:
                    raise ValueError("Panel update payload must contain at least one field")

                session = self.server.store.update_panel(
                    session_id,
                    panel_id,
                    semantic_role=body.get("semantic_role"),
                    side=body.get("side"),
                    target_point_name=body.get("target_point_name"),
                    shape_style=body.get("shape_style"),
                    orientation_deg=body.get("orientation_deg"),
                    position_x=body.get("position_x"),
                    position_y=body.get("position_y"),
                    offset=body.get("offset"),
                )
                self._send_json(HTTPStatus.OK, session.to_payload())
                return

            # PATCH /api/sessions/<id>/seams/<seam_id>
            if (
                len(segs) == 5
                and segs[0] == "api"
                and segs[1] == "sessions"
                and segs[3] == "seams"
            ):
                session_id = segs[2]
                seam_id = segs[4]
                body = self._read_json_object()

                allowed_keys = {
                    "first",
                    "second",
                    "flip_second_direction",
                    "flip_first_direction",
                    "fold_angle",
                    "fold_strength",
                    "is_turned",
                    "delete",
                }
                unknown = set(body.keys()) - allowed_keys
                if unknown:
                    raise ValueError(f"Unsupported seam update fields: {sorted(unknown)}")
                if not body:
                    raise ValueError("Seam update payload must contain at least one field")

                session = self.server.store.update_seam(
                    session_id,
                    seam_id,
                    flip_second_direction=body.get("flip_second_direction", False),
                    flip_first_direction=body.get("flip_first_direction", False),
                    fold_angle=body.get("fold_angle"),
                    fold_strength=body.get("fold_strength"),
                    is_turned=body.get("is_turned"),
                    delete=body.get("delete", False),
                    first=body.get("first"),
                    second=body.get("second"),
                )
                self._send_json(HTTPStatus.OK, session.to_payload())
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Endpoint not found", "not_found")
        except (SessionNotFoundError, PanelNotFoundError, SeamNotFoundError) as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc), "not_found")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_input")
        except Exception:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Internal server error while applying edit",
                "internal_error",
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    store: Optional[SessionStore] = None,
    *,
    storage_dir: Optional[Path] = None,
    arrangement_list_path: Optional[Path] = None,
    open_file: Optional[Path] = None,
    category: str = "auto",
    vlm_provider: Optional[str] = None,
    seam_scorer: Optional[str] = None,
    neural: Optional[bool] = None,
    auto_repair: bool = True,
    mode: Optional[str] = None,
    config_path: Optional[Union[str, Path]] = None,
    feedback_jsonl_path: Optional[Union[str, Path]] = None,
    retrain_manager: Optional[Any] = None,
    batch_manager: Optional[BatchJobManager] = None,
) -> WorkbenchHTTPServer:
    """Create a configured `WorkbenchHTTPServer` bound strictly to `host:port`."""
    resolved_store = (
        store
        if store is not None
        else SessionStore(
            storage_dir=storage_dir,
            arrangement_list_path=arrangement_list_path,
            feedback_jsonl_path=feedback_jsonl_path,
            config_path=config_path,
        )
    )
    initial_session_id: Optional[str] = None
    if open_file is not None:
        session = resolved_store.create_from_file(
            open_file,
            category=category,
            vlm_provider=vlm_provider,
            seam_scorer=seam_scorer,
            neural=neural,
            auto_repair=auto_repair,
            mode=mode,
        )
        initial_session_id = session.session_id
    return WorkbenchHTTPServer(
        (host, int(port)),
        store=resolved_store,
        initial_session_id=initial_session_id,
        retrain_manager=retrain_manager,
        batch_manager=batch_manager,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="web_ui.server",
        description="Run the CLO_AutoSewing_Lab Phase 3/5 Local Interactive Visual Inspector.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host address (default: config web_ui_host or 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="TCP port to listen on (default: config web_ui_port or 8765; use 0 for ephemeral port).",
    )
    parser.add_argument(
        "--open-file",
        default=None,
        help="Optional 2D pattern file (.dxf/.json/.svg/.pdf/.ai) to preload at startup.",
    )
    parser.add_argument(
        "--category",
        default=None,
        choices=ALLOWED_CATEGORIES,
        help="Garment category hint for --open-file (default: config or auto).",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=ALLOWED_MODES,
        help="Pipeline inference preset mode (rules | neural | ollama).",
    )
    parser.add_argument(
        "--vlm-provider",
        default=None,
        choices=ALLOWED_VLM_PROVIDERS,
        help="Classifier provider for --open-file (default: config or rules).",
    )
    parser.add_argument(
        "--seam-scorer",
        default=None,
        choices=ALLOWED_SEAM_SCORERS,
        help="Seam scoring backend (rules | sinkhorn | onnx).",
    )
    parser.add_argument(
        "--neural",
        action="store_true",
        default=None,
        help="Enable neural mode (PanelRoleNet + EdgeSeamGNN ONNX).",
    )
    parser.add_argument(
        "--no-auto-repair",
        dest="auto_repair",
        action="store_false",
        default=None,
        help="Disable automatic pre-drape 3D physics repair on initial load.",
    )
    parser.add_argument(
        "--storage-dir",
        default=None,
        help="Optional directory for persisted workbench sessions.",
    )
    parser.add_argument(
        "--arrangement-list",
        default=None,
        help="Optional path override to arrangement_list.json.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to autosew_config.json.",
    )
    parser.add_argument(
        "--feedback-jsonl",
        default=None,
        help="Optional path to feedback corrections JSONL file.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = get_repo_root()
    cfg_path: Optional[Path] = None
    if args.config:
        p = Path(args.config).expanduser()
        cfg_path = p.resolve() if p.is_absolute() else (repo_root / p).resolve()

    resolved = resolve_runtime_options(
        config_path=cfg_path,
        repo_root=repo_root,
        mode=args.mode,
        vlm_provider=args.vlm_provider,
        seam_scorer=args.seam_scorer,
        neural=args.neural,
        auto_repair=args.auto_repair,
        category=args.category,
    )
    host = args.host if args.host is not None else resolved["web_ui_host"]
    port = args.port if args.port is not None else resolved["web_ui_port"]

    server = create_server(
        host=host,
        port=port,
        storage_dir=Path(args.storage_dir) if args.storage_dir else None,
        arrangement_list_path=Path(args.arrangement_list) if args.arrangement_list else None,
        open_file=Path(args.open_file) if args.open_file else None,
        category=resolved["category"],
        vlm_provider=resolved["vlm_provider"],
        seam_scorer=resolved["seam_scorer"],
        neural=resolved["neural"],
        auto_repair=resolved["auto_repair"],
        mode=resolved["mode"],
        config_path=cfg_path,
        feedback_jsonl_path=args.feedback_jsonl,
    )
    url = server.base_url
    if server.initial_session_id:
        url = f"{url}/?session={server.initial_session_id}"
    print(f"CLO Auto-Sewing Workbench running at {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
