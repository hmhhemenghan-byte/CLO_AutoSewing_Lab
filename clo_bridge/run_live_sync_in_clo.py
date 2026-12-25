# -*- coding: utf-8 -*-
"""
Drag-and-drop / `Edit > Python Script` Live-Sync inbox runner inside CLO Standalone (v2025.0.128).

Environment variables (all optional):
  CLO_AUTOSEW_BRIDGE_DIR      Override bridge directory (default: <repo>/clo_live_sync)
  CLO_AUTOSEW_BRIDGE_ONCE     "1"/"true" to run one inbox pass and exit (default behavior
                              when CLO_AUTOSEW_WATCH_SECONDS is unset or <= 0)
  CLO_AUTOSEW_WATCH_SECONDS   Duration in seconds to poll inbox before returning to CLO UI
  CLO_AUTOSEW_POLL_INTERVAL   Poll interval in seconds (default: 0.5)

Compatibility:
  Strictly pure Python 3.7.9 standard library only.
"""

import importlib.util
import os
import sys
import threading
import traceback


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_live_sync_module(repo_root):
    mod_path = os.path.join(repo_root, "clo_bridge", "live_sync_bridge.py")
    spec = importlib.util.spec_from_file_location("live_sync_bridge", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError("Failed to create module spec for {}".format(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_bool_env(raw):
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "y", "on")


def _notify(utility_api, message):
    print(message)
    if utility_api is not None and hasattr(utility_api, "DisplayMessageBox"):
        try:
            utility_api.DisplayMessageBox(message)
        except Exception as exc:
            print("[DisplayMessageBox failed] {}: {}".format(type(exc).__name__, exc))
        return
    try:
        import utility_api as clo_utility_api  # type: ignore

        clo_utility_api.DisplayMessageBox(message)
    except Exception:
        pass


def main(pattern_api=None, utility_api=None):
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    bridge_dir_override = (os.environ.get("CLO_AUTOSEW_BRIDGE_DIR") or "").strip() or None
    force_once = _parse_bool_env(os.environ.get("CLO_AUTOSEW_BRIDGE_ONCE"))
    raw_watch_sec = (os.environ.get("CLO_AUTOSEW_WATCH_SECONDS") or "").strip()
    raw_poll_interval = (os.environ.get("CLO_AUTOSEW_POLL_INTERVAL") or "").strip()

    try:
        live_mod = _load_live_sync_module(root)
        resolved_dir = live_mod.resolve_bridge_dir(
            repo_root=root, bridge_dir=bridge_dir_override
        )

        watch_sec = float(raw_watch_sec) if raw_watch_sec else 0.0
        poll_interval = float(raw_poll_interval) if raw_poll_interval else 0.5

        if not force_once and watch_sec > 0.0:
            stop_event = threading.Event()
            timer = threading.Timer(watch_sec, stop_event.set)
            timer.daemon = True
            timer.start()
            try:
                watch_res = live_mod.watch_bridge_inbox(
                    bridge_dir=resolved_dir,
                    poll_interval_sec=poll_interval,
                    stop_event=stop_event,
                    pattern_api=pattern_api,
                    utility_api=utility_api,
                    repo_root=root,
                )
            finally:
                timer.cancel()
            acks = watch_res.get("acks") or []
            mode_label = "watch ({:.1f}s)".format(watch_sec)
        else:
            acks = live_mod.process_bridge_inbox_once(
                bridge_dir=resolved_dir,
                pattern_api=pattern_api,
                utility_api=utility_api,
                repo_root=root,
            )
            watch_res = {
                "bridge_dir": resolved_dir,
                "poll_count": 1,
                "processed_count": len(acks),
                "acks": acks,
            }
            mode_label = "once"

        succeeded = sum(1 for a in acks if a.get("status") == "succeeded")
        failed = sum(1 for a in acks if a.get("status") == "failed")
        summary_msg = (
            "CLO Live-Sync Complete ({})\n"
            "Bridge Dir: {}\n"
            "Processed: {} (succeeded={}, failed={})"
        ).format(mode_label, resolved_dir, len(acks), succeeded, failed)
        _notify(utility_api, summary_msg)
        return watch_res
    except Exception as exc:
        tb = traceback.format_exc()
        _notify(
            utility_api,
            "CLO Live-Sync Failed: {}: {}\n{}".format(type(exc).__name__, exc, tb),
        )
        raise


if __name__ == "__main__":
    main()
