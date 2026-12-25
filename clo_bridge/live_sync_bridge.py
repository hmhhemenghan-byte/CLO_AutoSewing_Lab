# -*- coding: utf-8 -*-
"""
CLO 3D Live-Sync Folder-Watch Bridge (strictly Python 3.7.9 standard library only).

Shared file protocol under `<bridge_dir>` (default `<repo_root>/clo_live_sync`,
overridable via `CLO_AUTOSEW_BRIDGE_DIR`):
  - `inbox/<job_id>.pattern.json`     (written atomically first)
  - `inbox/<job_id>.job.json`         (written atomically second; commit marker)
  - `backups/<job_id>_backup.json`    (active CLO scene exported before import)
  - `processed/<job_id>.pattern.json` (archived pattern JSON after processing)
  - `processed/<job_id>.ack.json`     (job outcome acknowledgment)
  - `heartbeat.json`                  (written atomically on every watcher poll)
"""

import datetime
import errno
import importlib.util
import json
import os
import shutil
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

READ_ONLY_CLO_INSTALL_DIR = r"H:\Program Files\CLO Standalone OnlineAuth"
PROTOCOL_SCHEMA_VERSION = "1.0.0"

_BRIDGE_LOCKS_GUARD = threading.Lock()
_BRIDGE_LOCKS = {}  # type: Dict[str, threading.Lock]


def _get_bridge_lock(resolved_dir):
    # type: (str) -> threading.Lock
    key = os.path.normcase(os.path.abspath(resolved_dir))
    with _BRIDGE_LOCKS_GUARD:
        lock = _BRIDGE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _BRIDGE_LOCKS[key] = lock
        return lock


def _default_repo_root():
    # type: () -> str
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_auto_sew_bridge():
    # type: () -> Any
    bridge_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "auto_sew_bridge.py"
    )
    spec = importlib.util.spec_from_file_location("auto_sew_bridge", bridge_path)
    if spec is None or spec.loader is None:
        raise ImportError("Failed to create module spec for {}".format(bridge_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_inside_read_only_clo_dir(path_str):
    # type: (str) -> bool
    norm_target = os.path.normcase(os.path.abspath(path_str))
    norm_clo = os.path.normcase(os.path.abspath(READ_ONLY_CLO_INSTALL_DIR))
    return norm_target == norm_clo or norm_target.startswith(norm_clo + os.sep)


def resolve_bridge_dir(repo_root=None, bridge_dir=None):
    # type: (Optional[str], Optional[str]) -> str
    """
    Resolve live-sync bridge directory.

    Precedence:
      1. Explicit `bridge_dir` argument
      2. `CLO_AUTOSEW_BRIDGE_DIR` environment variable
      3. `<repo_root>/clo_live_sync`
    """
    if bridge_dir is not None and str(bridge_dir).strip():
        resolved = os.path.abspath(str(bridge_dir).strip())
    else:
        env_dir = (os.environ.get("CLO_AUTOSEW_BRIDGE_DIR") or "").strip()
        if env_dir:
            resolved = os.path.abspath(env_dir)
        else:
            root = os.path.abspath(repo_root or _default_repo_root())
            resolved = os.path.join(root, "clo_live_sync")

    if _is_inside_read_only_clo_dir(resolved):
        raise ValueError(
            "Refusing to place bridge directory inside read-only CLO install dir: {}".format(
                resolved
            )
        )
    return resolved


def _utc_now():
    # type: () -> datetime.datetime
    return datetime.datetime.now(datetime.timezone.utc)


def _utc_now_iso():
    # type: () -> str
    return _utc_now().strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _ensure_bridge_subdirs(resolved_dir):
    # type: (str) -> Tuple[str, str, str]
    inbox_dir = os.path.join(resolved_dir, "inbox")
    processed_dir = os.path.join(resolved_dir, "processed")
    backups_dir = os.path.join(resolved_dir, "backups")
    for path in (resolved_dir, inbox_dir, processed_dir, backups_dir):
        if not os.path.exists(path):
            os.makedirs(path)
    return inbox_dir, processed_dir, backups_dir


def _atomic_write_text(target_path, content):
    # type: (str, str) -> None
    parent = os.path.dirname(os.path.abspath(target_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent)
    tmp_path = "{}.{}.{}.tmp".format(target_path, os.getpid(), uuid.uuid4().hex[:8])
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_write_json(target_path, payload):
    # type: (str, Any) -> None
    _atomic_write_text(target_path, json.dumps(payload, indent=2, ensure_ascii=False))


def _validate_safe_basename(raw_value, field_name):
    # type: (Any, str) -> str
    if not isinstance(raw_value, str):
        raise ValueError("{} must be a string".format(field_name))
    if not raw_value or raw_value.strip() != raw_value:
        raise ValueError(
            "{} must be a non-empty basename without leading/trailing whitespace".format(
                field_name
            )
        )
    if raw_value in (".", ".."):
        raise ValueError("Invalid {}: {!r}".format(field_name, raw_value))
    if "/" in raw_value or "\\" in raw_value or ".." in raw_value or ":" in raw_value:
        raise ValueError(
            "Path separator or traversal rejected in {}: {!r}".format(
                field_name, raw_value
            )
        )
    if os.path.basename(raw_value) != raw_value:
        raise ValueError("{} must be a basename only: {!r}".format(field_name, raw_value))
    return raw_value


def _safe_remove(path_str):
    # type: (str) -> None
    try:
        if os.path.exists(path_str):
            os.remove(path_str)
    except OSError:
        pass


def _archive_file_to_processed(src_path, dest_path):
    # type: (str, str) -> None
    if not os.path.exists(src_path) or not os.path.isfile(src_path):
        return
    try:
        os.replace(src_path, dest_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.EXDEV and os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
            _safe_remove(src_path)
        elif not os.path.exists(src_path):
            return
        else:
            raise


def _read_previous_poll_count(heartbeat_path):
    # type: (str) -> int
    if not os.path.isfile(heartbeat_path):
        return 0
    try:
        with open(heartbeat_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("poll_count"), int):
            return int(data["poll_count"])
    except Exception:
        pass
    return 0


def _write_heartbeat(resolved_dir, status="watching", poll_count=None):
    # type: (str, str, Optional[int]) -> Dict[str, Any]
    heartbeat_path = os.path.join(resolved_dir, "heartbeat.json")
    if poll_count is None:
        eff_poll = _read_previous_poll_count(heartbeat_path) + 1
    else:
        eff_poll = int(poll_count)
    payload = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "pid": os.getpid(),
        "status": str(status),
        "updated_at_utc": _utc_now_iso(),
        "poll_count": eff_poll,
    }
    _atomic_write_json(heartbeat_path, payload)
    return payload


def enqueue_pattern_job(
    pattern_json_path,
    bridge_dir=None,
    session_id=None,
    source_name=None,
    simulate_steps=50,
    allow_append=False,
    repo_root=None,
):
    # type: (str, Optional[str], Optional[str], Optional[str], int, bool, Optional[str]) -> Dict[str, Any]
    """
    Validate a CLO PatternJSON file and enqueue it atomically into `<bridge_dir>/inbox/`.
    Writes `<job_id>.pattern.json` first, then `<job_id>.job.json` as the commit marker.
    """
    bridge_mod = _load_auto_sew_bridge()
    bridge_mod._validate_pattern_json_file(pattern_json_path)

    if isinstance(simulate_steps, bool) or not isinstance(simulate_steps, int):
        raise ValueError("simulate_steps must be an int, got {!r}".format(simulate_steps))
    if simulate_steps < 0 or simulate_steps > 10000:
        raise ValueError("simulate_steps must be in [0, 10000], got {}".format(simulate_steps))
    if not isinstance(allow_append, bool):
        raise ValueError("allow_append must be a bool, got {!r}".format(allow_append))

    resolved_dir = resolve_bridge_dir(repo_root=repo_root, bridge_dir=bridge_dir)
    inbox_dir, _, _ = _ensure_bridge_subdirs(resolved_dir)

    stamp = _utc_now().strftime("%Y%m%dT%H%M%S")
    job_id = "sync_{}_{}".format(stamp, uuid.uuid4().hex[:6])
    pattern_filename = "{}.pattern.json".format(job_id)
    job_filename = "{}.job.json".format(job_id)

    dest_pattern_path = os.path.join(inbox_dir, pattern_filename)
    dest_job_path = os.path.join(inbox_dir, job_filename)

    with open(pattern_json_path, "r", encoding="utf-8") as f:
        raw_pattern_text = f.read()
    _atomic_write_text(dest_pattern_path, raw_pattern_text)

    job_payload = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "job_id": job_id,
        "created_at_utc": _utc_now_iso(),
        "session_id": str(session_id) if session_id is not None else "cli",
        "source_name": (
            str(source_name)
            if source_name is not None
            else os.path.basename(pattern_json_path)
        ),
        "pattern_json_filename": pattern_filename,
        "simulate_steps": int(simulate_steps),
        "allow_append": bool(allow_append),
    }
    _atomic_write_json(dest_job_path, job_payload)

    return {
        "status": "queued",
        "job_id": job_id,
        "bridge_dir": resolved_dir,
        "pattern_json_path": dest_pattern_path,
        "job_json_path": dest_job_path,
        "job": job_payload,
    }


def _job_sort_key(inbox_dir, filename):
    # type: (str, str) -> Tuple[str, str]
    job_path = os.path.join(inbox_dir, filename)
    try:
        with open(job_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("created_at_utc"), str):
            return (data["created_at_utc"], filename)
    except Exception:
        pass
    return ("", filename)


def _write_ack(processed_dir, ack_stem, ack_payload):
    # type: (str, str, Dict[str, Any]) -> str
    safe_stem = _validate_safe_basename(ack_stem, "ack_stem")
    ack_path = os.path.join(processed_dir, "{}.ack.json".format(safe_stem))
    _atomic_write_json(ack_path, ack_payload)
    return ack_path


def process_bridge_inbox_once(
    bridge_dir=None,
    pattern_api=None,
    utility_api=None,
    poll_count=None,
    repo_root=None,
):
    # type: (Optional[str], Optional[Any], Optional[Any], Optional[int], Optional[str]) -> List[Dict[str, Any]]
    """
    Perform one deterministic pass over `<bridge_dir>/inbox/*.job.json`:
      - Updates `heartbeat.json`
      - Quarantines malformed `.job.json` or path-traversal `pattern_json_filename`
        (writes `failed` ack + deletes corrupt `.job.json` so queue never stalls)
      - Backs up active CLO scene to `backups/<job_id>_backup.json` before import
      - Calls `auto_sew_bridge.import_engine_result(..., backup_json_path=backup_path)`
      - Archives pattern JSON and writes `processed/<job_id>.ack.json`
    """
    bridge_mod = _load_auto_sew_bridge()
    resolved_dir = resolve_bridge_dir(repo_root=repo_root, bridge_dir=bridge_dir)
    acks = []  # type: List[Dict[str, Any]]

    with _get_bridge_lock(resolved_dir):
        inbox_dir, processed_dir, backups_dir = _ensure_bridge_subdirs(resolved_dir)
        _write_heartbeat(resolved_dir, status="watching", poll_count=poll_count)

        candidates = [
            name
            for name in os.listdir(inbox_dir)
            if name.endswith(".job.json") and os.path.isfile(os.path.join(inbox_dir, name))
        ]
        candidates.sort(key=lambda fn: _job_sort_key(inbox_dir, fn))

        if not candidates:
            return acks

        api = bridge_mod._resolve_pattern_api(pattern_api)
        util = bridge_mod._resolve_utility_api(utility_api)

        for job_filename in candidates:
            job_path = os.path.join(inbox_dir, job_filename)
            fallback_stem = job_filename[:-len(".job.json")] or "invalid_job"
            claim_path = os.path.join(
                inbox_dir,
                "{}.{}.{}.claiming".format(
                    fallback_stem, os.getpid(), uuid.uuid4().hex[:8]
                ),
            )
            try:
                os.replace(job_path, claim_path)
            except (FileNotFoundError, PermissionError, OSError):
                continue

            try:
                # 1. Read & parse claimed .job.json
                try:
                    with open(claim_path, "r", encoding="utf-8") as f:
                        job_data = json.load(f)
                    if not isinstance(job_data, dict):
                        raise ValueError("Job JSON root must be an object")
                except Exception as exc:
                    ack = {
                        "schema_version": PROTOCOL_SCHEMA_VERSION,
                        "job_id": fallback_stem,
                        "status": "failed",
                        "processed_at_utc": _utc_now_iso(),
                        "pattern_count": 0,
                        "seam_group_count": 0,
                        "simulated_steps": 0,
                        "error": "Malformed job JSON ({}): {}".format(
                            type(exc).__name__, exc
                        ),
                    }
                    _write_ack(processed_dir, fallback_stem, ack)
                    acks.append(ack)
                    continue

                # 2. Validate job_id and basename-only pattern_json_filename
                try:
                    job_id = _validate_safe_basename(job_data.get("job_id"), "job_id")
                except Exception as exc:
                    ack = {
                        "schema_version": PROTOCOL_SCHEMA_VERSION,
                        "job_id": fallback_stem,
                        "status": "failed",
                        "processed_at_utc": _utc_now_iso(),
                        "pattern_count": 0,
                        "seam_group_count": 0,
                        "simulated_steps": 0,
                        "error": "Invalid job_id: {}".format(exc),
                    }
                    _write_ack(processed_dir, fallback_stem, ack)
                    acks.append(ack)
                    continue

                try:
                    pattern_fn = _validate_safe_basename(
                        job_data.get("pattern_json_filename"), "pattern_json_filename"
                    )
                    inbox_pattern_path = os.path.join(inbox_dir, pattern_fn)
                    if os.path.dirname(os.path.abspath(inbox_pattern_path)) != os.path.abspath(
                        inbox_dir
                    ):
                        raise ValueError(
                            "pattern_json_filename escaped inbox directory: {!r}".format(
                                pattern_fn
                            )
                        )
                    if os.path.islink(inbox_pattern_path):
                        raise ValueError(
                            "Symbolic links are forbidden for pattern_json_filename: {!r}".format(
                                pattern_fn
                            )
                        )
                    if not os.path.isfile(inbox_pattern_path):
                        raise FileNotFoundError(
                            "Referenced pattern JSON missing in inbox: {}".format(
                                pattern_fn
                            )
                        )

                    raw_steps = job_data.get("simulate_steps", 0)
                    if isinstance(raw_steps, bool) or not isinstance(raw_steps, int):
                        raise ValueError(
                            "simulate_steps must be an int, got {!r}".format(raw_steps)
                        )
                    if raw_steps < 0 or raw_steps > 10000:
                        raise ValueError(
                            "simulate_steps must be in [0, 10000], got {}".format(
                                raw_steps
                            )
                        )

                    raw_append = job_data.get("allow_append", False)
                    if not isinstance(raw_append, bool):
                        raise ValueError(
                            "allow_append must be a bool, got {!r}".format(raw_append)
                        )
                except Exception as exc:
                    ack = {
                        "schema_version": PROTOCOL_SCHEMA_VERSION,
                        "job_id": job_id,
                        "status": "failed",
                        "processed_at_utc": _utc_now_iso(),
                        "pattern_count": 0,
                        "seam_group_count": 0,
                        "simulated_steps": 0,
                        "error": "Job validation failed ({}): {}".format(
                            type(exc).__name__, exc
                        ),
                    }
                    _write_ack(processed_dir, job_id, ack)
                    acks.append(ack)
                    continue

                # 3. Backup active CLO scene before clearing/importing
                backup_path = None  # type: Optional[str]
                archived_pattern_path = os.path.join(
                    processed_dir, "{}.pattern.json".format(job_id)
                )
                try:
                    existing_count = int(api.GetPatternCount() or 0)
                    if existing_count > 0:
                        backup_path = os.path.join(
                            backups_dir, "{}_backup.json".format(job_id)
                        )
                        bridge_mod.export_scene_for_engine(backup_path, pattern_api=api)

                    import_res = bridge_mod.import_engine_result(
                        inbox_pattern_path,
                        pattern_api=api,
                        utility_api=util,
                        simulate_steps=raw_steps,
                        allow_append=raw_append,
                        backup_json_path=backup_path,
                    )
                    _archive_file_to_processed(inbox_pattern_path, archived_pattern_path)

                    ack = {
                        "schema_version": PROTOCOL_SCHEMA_VERSION,
                        "job_id": job_id,
                        "status": "succeeded",
                        "processed_at_utc": _utc_now_iso(),
                        "pattern_count": int(import_res.get("pattern_count") or 0),
                        "seam_group_count": int(import_res.get("seam_group_count") or 0),
                        "simulated_steps": int(import_res.get("simulated_steps") or 0),
                        "error": None,
                    }
                    _write_ack(processed_dir, job_id, ack)
                    acks.append(ack)
                except Exception as exc:
                    _archive_file_to_processed(inbox_pattern_path, archived_pattern_path)
                    ack = {
                        "schema_version": PROTOCOL_SCHEMA_VERSION,
                        "job_id": job_id,
                        "status": "failed",
                        "processed_at_utc": _utc_now_iso(),
                        "pattern_count": 0,
                        "seam_group_count": 0,
                        "simulated_steps": 0,
                        "error": "{}: {}".format(type(exc).__name__, exc),
                    }
                    _write_ack(processed_dir, job_id, ack)
                    acks.append(ack)
            finally:
                _safe_remove(claim_path)

    return acks


def watch_bridge_inbox(
    bridge_dir=None,
    poll_interval_sec=0.5,
    max_iterations=None,
    stop_event=None,
    pattern_api=None,
    utility_api=None,
    repo_root=None,
):
    # type: (Optional[str], float, Optional[int], Optional[Any], Optional[Any], Optional[Any], Optional[str]) -> Dict[str, Any]
    """
    Poll `<bridge_dir>/inbox` until `max_iterations` is reached or `stop_event` is set.
    """
    resolved_dir = resolve_bridge_dir(repo_root=repo_root, bridge_dir=bridge_dir)
    interval = max(0.01, float(poll_interval_sec))
    iteration = 0
    all_acks = []  # type: List[Dict[str, Any]]

    while True:
        if stop_event is not None and stop_event.is_set():
            break
        if max_iterations is not None and iteration >= int(max_iterations):
            break

        iteration += 1
        acks = process_bridge_inbox_once(
            bridge_dir=resolved_dir,
            pattern_api=pattern_api,
            utility_api=utility_api,
            poll_count=iteration,
            repo_root=repo_root,
        )
        all_acks.extend(acks)

        if max_iterations is not None and iteration >= int(max_iterations):
            break
        if stop_event is not None:
            if stop_event.wait(interval):
                break
        else:
            time.sleep(interval)

    return {
        "bridge_dir": resolved_dir,
        "poll_count": iteration,
        "processed_count": len(all_acks),
        "acks": all_acks,
    }
