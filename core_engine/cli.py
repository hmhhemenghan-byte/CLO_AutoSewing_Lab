"""
Unified CLI entrypoint (`autosew`) for CLO_AutoSewing_Lab.

Subcommands:
  - `autosew run`     : Run single-garment 2D-to-3D auto-sewing pipeline
  - `autosew batch`   : Run batch auto-sewing over a directory of patterns
  - `autosew ui`      : Launch the Local Interactive Visual Inspector web UI
  - `autosew doctor`  : Run environment, CLO bridge, ONNX, Ollama & GPU diagnostics
  - `autosew config`  : Show, set, or reset `autosew_config.json`
  - `autosew retrain` : Run active-learning feedback or full model retraining
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Dict, Optional, Sequence
import webbrowser

from core_engine.batch import run_batch_pipeline
from core_engine.config import (
    VALID_CATEGORIES,
    VALID_MODES,
    VALID_SEAM_SCORERS,
    VALID_VLM_PROVIDERS,
    apply_config_updates,
    get_repo_root,
    load_config,
    ollama_env_context,
    reset_config,
    resolve_feedback_path,
    resolve_runtime_options,
    save_config,
)
from core_engine.doctor import doctor_exit_code, format_doctor_report, run_doctor
from core_engine.pipeline import run_auto_sewing_pipeline


def _cmd_run(args: argparse.Namespace) -> int:
    raw_input = args.input or (os.environ.get("CLO_AUTOSEW_INPUT_PATH") or "").strip()
    if not raw_input:
        raise ValueError("Missing required --input path (or CLO_AUTOSEW_INPUT_PATH)")

    in_path = Path(raw_input)
    raw_out = args.output_dir or (os.environ.get("CLO_AUTOSEW_OUTPUT_DIR") or "").strip() or None
    out_dir = Path(raw_out) if raw_out else in_path.parent

    vlm_arg = args.vlm_provider
    if vlm_arg is None and args.mock_vlm and args.mode is None and args.neural is None:
        vlm_arg = "mock"

    resolved = resolve_runtime_options(
        config_path=args.config,
        mode=args.mode,
        vlm_provider=vlm_arg,
        seam_scorer=args.seam_scorer,
        neural=args.neural,
        auto_repair=args.auto_repair,
        category=args.category,
        render_diagnostic=args.render_diagnostic,
    )

    with ollama_env_context(
        resolved["config"],
        enabled=(resolved["vlm_provider"] == "ollama"),
    ):
        result = run_auto_sewing_pipeline(
            in_path,
            output_dir=out_dir,
            garment_category=resolved["category"],
            vlm_provider=resolved["vlm_provider"],
            seam_scorer=resolved["seam_scorer"],
            arrangement_list_path=args.arrangement_list,
            render_diagnostic=resolved["render_diagnostic"],
            auto_repair=resolved["auto_repair"],
        )

    print(
        json.dumps(
            {
                "status": "ok",
                "mode": resolved["mode"],
                "vlm_provider": resolved["vlm_provider"],
                "seam_scorer": resolved["seam_scorer"],
                "pattern_json_path": str(result.pattern_json_path),
                "assembly_json_path": str(result.assembly_json_path),
                "report_path": str(result.report_path),
                "diagnostic_png_path": (
                    str(result.diagnostic_png_path) if result.diagnostic_png_path else None
                ),
                "panel_count": result.report["panel_count"],
                "seam_group_count": result.report["seam_group_count"],
                "confidence_triage": result.report["confidence_triage"],
                "neural_models_used": result.report["neural_models_used"],
                "physics_audit": {
                    "enabled": result.report["physics_audit"]["enabled"],
                    "before_score": result.report["physics_audit"]["before_score"],
                    "after_score": result.report["physics_audit"]["after_score"],
                    "passed": result.report["physics_audit"]["passed"],
                    "repairs_applied_count": len(result.report["physics_audit"]["repairs_applied"]),
                },
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    resolved = resolve_runtime_options(
        config_path=args.config,
        mode=args.mode,
        vlm_provider=args.vlm_provider,
        seam_scorer=args.seam_scorer,
        neural=args.neural,
        auto_repair=args.auto_repair,
        category=args.category,
        render_diagnostic=args.render_diagnostic,
    )

    with ollama_env_context(
        resolved["config"],
        enabled=(resolved["vlm_provider"] == "ollama"),
    ):
        summary = run_batch_pipeline(
            args.input_dir,
            args.output_dir,
            garment_category=resolved["category"],
            vlm_provider=resolved["vlm_provider"],
            seam_scorer=resolved["seam_scorer"],
            recursive=bool(args.recursive),
            render_diagnostic=resolved["render_diagnostic"],
            auto_repair=resolved["auto_repair"],
            arrangement_list_path=args.arrangement_list,
        )

    print(
        json.dumps(
            {
                "status": "ok",
                "mode": resolved["mode"],
                "vlm_provider": resolved["vlm_provider"],
                "seam_scorer": resolved["seam_scorer"],
                "auto_repair": resolved["auto_repair"],
                "total_files": summary["total_files"],
                "succeeded": summary["succeeded"],
                "failed": summary["failed"],
                "needs_manual_review_count": summary["needs_manual_review_count"],
                "summary_json_path": summary["summary_json_path"],
                "summary_md_path": summary["summary_md_path"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if summary["failed"] == 0 else 1


def _cmd_ui(args: argparse.Namespace) -> int:
    from web_ui.server import create_server

    resolved = resolve_runtime_options(
        config_path=args.config,
        mode=args.mode,
        vlm_provider=args.vlm_provider,
        seam_scorer=args.seam_scorer,
        neural=args.neural,
        auto_repair=args.auto_repair,
        category=args.category,
    )
    host = args.host if args.host is not None else resolved["web_ui_host"]
    port = args.port if args.port is not None else resolved["web_ui_port"]

    kwargs: Dict[str, Any] = {
        "host": host,
        "port": port,
        "storage_dir": Path(args.storage_dir) if args.storage_dir else None,
        "arrangement_list_path": Path(args.arrangement_list) if args.arrangement_list else None,
        "open_file": Path(args.open_file) if args.open_file else None,
        "category": resolved["category"],
        "vlm_provider": resolved["vlm_provider"],
    }

    sig_params = inspect.signature(create_server).parameters
    accepts_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    optional_kwargs = {
        "mode": resolved["mode"],
        "seam_scorer": resolved["seam_scorer"],
        "neural": resolved["neural"],
        "auto_repair": resolved["auto_repair"],
        "config_path": Path(args.config) if args.config else None,
        "feedback_jsonl_path": None if args.storage_dir else resolve_feedback_path(args.config),
    }
    for key, val in optional_kwargs.items():
        if (accepts_var_kwargs or key in sig_params) and val is not None:
            kwargs[key] = val

    server = create_server(**kwargs)
    url = server.base_url
    if server.initial_session_id:
        url = f"{url}/?session={server.initial_session_id}"
    print(f"CLO Auto-Sewing Workbench running at {url}")
    if args.open_browser:
        timer = threading.Timer(0.3, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(config_path=args.config)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(report))
    return doctor_exit_code(report, strict=bool(args.strict))


def _cmd_config(args: argparse.Namespace) -> int:
    subcmd = args.config_action
    if subcmd == "show":
        cfg = load_config(args.config)
        print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if subcmd == "reset":
        cfg, _ = reset_config(args.config)
        print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if subcmd == "set":
        cfg = load_config(args.config)
        updates: Dict[str, Any] = {}
        mapping = (
            ("mode", args.mode),
            ("category", args.category),
            ("vlm_provider", args.vlm_provider),
            ("seam_scorer", args.seam_scorer),
            ("neural", args.neural),
            ("auto_repair", args.auto_repair),
            ("simulate_steps", args.simulate_steps),
            ("render_diagnostic", args.render_diagnostic),
            ("ollama_base_url", args.ollama_base_url),
            ("ollama_model", args.ollama_model),
            ("web_ui_host", args.web_ui_host),
            ("web_ui_port", args.web_ui_port),
            ("feedback_jsonl_path", args.feedback_jsonl_path),
        )
        for key, val in mapping:
            if val is not None:
                updates[key] = val

        if args.clear_ollama_keep_alive:
            updates["ollama_keep_alive"] = None
        elif args.ollama_keep_alive is not None:
            updates["ollama_keep_alive"] = args.ollama_keep_alive

        if not updates:
            raise ValueError("autosew config set requires at least one configuration option")

        updated = apply_config_updates(cfg, updates)
        save_config(updated, config_path=args.config)
        print(json.dumps(updated.to_dict(), ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown config action: {subcmd!r}")


def _cmd_retrain(args: argparse.Namespace) -> int:
    try:
        from core_engine.ml.retrain import retrain_from_feedback
    except ImportError as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": f"Retrain module unavailable: {exc}",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1

    feedback_path = (
        Path(args.feedback_jsonl)
        if args.feedback_jsonl
        else resolve_feedback_path(args.config)
    )
    models_dir = (
        Path(args.models_dir) if args.models_dir else (get_repo_root() / "models")
    )
    output_models_dir = Path(args.output_models_dir) if args.output_models_dir else None

    result = retrain_from_feedback(
        feedback_jsonl_path=feedback_path,
        models_dir=models_dir,
        output_models_dir=output_models_dir,
        mode=args.mode,
        epochs=int(args.epochs),
        lr=float(args.lr),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in ("succeeded", "skipped", "ok") else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autosew",
        description="CLO_AutoSewing_Lab CLI: 2D-to-3D garment auto-sewing, diagnostics, and Web UI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # autosew run
    p_run = sub.add_parser("run", help="Run single-garment auto-sewing pipeline.")
    p_run.add_argument("--input", default=None, help="Path to 2D pattern file (.json/.dxf/.svg/.pdf/.ai).")
    p_run.add_argument("--output-dir", default=None, help="Output directory (default: input parent).")
    p_run.add_argument("--category", default=None, choices=VALID_CATEGORIES)
    p_run.add_argument("--mode", default=None, choices=VALID_MODES)
    p_run.add_argument("--vlm-provider", default=None, choices=VALID_VLM_PROVIDERS)
    p_run.add_argument("--seam-scorer", default=None, choices=VALID_SEAM_SCORERS)
    p_run.add_argument("--neural", action="store_true", default=None)
    p_run.add_argument("--mock-vlm", action="store_true")
    p_run.add_argument("--no-diagnostic", dest="render_diagnostic", action="store_false", default=None)
    p_run.add_argument("--no-auto-repair", dest="auto_repair", action="store_false", default=None)
    p_run.add_argument("--arrangement-list", default=None)
    p_run.add_argument("--config", default=None, help="Path to autosew_config.json.")

    # autosew batch
    p_batch = sub.add_parser("batch", help="Batch-process a directory of 2D patterns.")
    p_batch.add_argument("--input-dir", required=True)
    p_batch.add_argument("--output-dir", required=True)
    p_batch.add_argument("--category", default=None, choices=VALID_CATEGORIES)
    p_batch.add_argument("--mode", default=None, choices=VALID_MODES)
    p_batch.add_argument("--vlm-provider", default=None, choices=VALID_VLM_PROVIDERS)
    p_batch.add_argument("--seam-scorer", default=None, choices=VALID_SEAM_SCORERS)
    p_batch.add_argument("--neural", action="store_true", default=None)
    p_batch.add_argument("--recursive", action="store_true")
    p_batch.add_argument("--no-diagnostic", dest="render_diagnostic", action="store_false", default=None)
    p_batch.add_argument("--no-auto-repair", dest="auto_repair", action="store_false", default=None)
    p_batch.add_argument("--arrangement-list", default=None)
    p_batch.add_argument("--config", default=None, help="Path to autosew_config.json.")

    # autosew ui
    p_ui = sub.add_parser("ui", help="Start the local interactive Web UI workbench.")
    p_ui.add_argument("--host", default=None)
    p_ui.add_argument("--port", type=int, default=None)
    p_ui.add_argument("--open-file", default=None)
    p_ui.add_argument("--category", default=None, choices=VALID_CATEGORIES)
    p_ui.add_argument("--mode", default=None, choices=VALID_MODES)
    p_ui.add_argument("--vlm-provider", default=None, choices=VALID_VLM_PROVIDERS)
    p_ui.add_argument("--seam-scorer", default=None, choices=VALID_SEAM_SCORERS)
    p_ui.add_argument("--neural", action="store_true", default=None)
    p_ui.add_argument("--no-auto-repair", dest="auto_repair", action="store_false", default=None)
    p_ui.add_argument("--storage-dir", default=None)
    p_ui.add_argument("--arrangement-list", default=None)
    p_ui.add_argument("--config", default=None, help="Path to autosew_config.json.")
    p_ui.add_argument("--open-browser", action="store_true", help="Open Web UI URL in default browser.")

    # autosew doctor
    p_doc = sub.add_parser("doctor", help="Run environment, CLO bridge, ONNX, Ollama, and GPU checks.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_doc.add_argument("--strict", action="store_true", help="Treat warnings as failures (exit 1).")
    p_doc.add_argument("--config", default=None, help="Path to autosew_config.json.")

    # autosew config
    p_cfg = sub.add_parser("config", help="Manage persistent autosew_config.json.")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)

    p_cfg_show = cfg_sub.add_parser("show", help="Print effective configuration as JSON.")
    p_cfg_show.add_argument("--config", default=None)
    p_cfg_show.add_argument("--json", action="store_true", help="Output JSON (default).")

    p_cfg_reset = cfg_sub.add_parser("reset", help="Reset configuration file to defaults.")
    p_cfg_reset.add_argument("--config", default=None)

    p_cfg_set = cfg_sub.add_parser("set", help="Update and persist configuration options.")
    p_cfg_set.add_argument("--config", default=None)
    p_cfg_set.add_argument("--mode", default=None, choices=VALID_MODES)
    p_cfg_set.add_argument("--category", default=None, choices=VALID_CATEGORIES)
    p_cfg_set.add_argument("--vlm-provider", default=None, choices=VALID_VLM_PROVIDERS)
    p_cfg_set.add_argument("--seam-scorer", default=None, choices=VALID_SEAM_SCORERS)
    p_cfg_set.add_argument("--neural", dest="neural", action="store_true", default=None)
    p_cfg_set.add_argument("--no-neural", dest="neural", action="store_false", default=None)
    p_cfg_set.add_argument("--auto-repair", dest="auto_repair", action="store_true", default=None)
    p_cfg_set.add_argument("--no-auto-repair", dest="auto_repair", action="store_false", default=None)
    p_cfg_set.add_argument("--simulate-steps", type=int, default=None)
    p_cfg_set.add_argument(
        "--render-diagnostic", dest="render_diagnostic", action="store_true", default=None
    )
    p_cfg_set.add_argument(
        "--no-render-diagnostic", dest="render_diagnostic", action="store_false", default=None
    )
    p_cfg_set.add_argument("--ollama-base-url", default=None)
    p_cfg_set.add_argument("--ollama-model", default=None)
    p_cfg_set.add_argument("--ollama-keep-alive", default=None)
    p_cfg_set.add_argument("--clear-ollama-keep-alive", action="store_true")
    p_cfg_set.add_argument("--web-ui-host", default=None)
    p_cfg_set.add_argument("--web-ui-port", type=int, default=None)
    p_cfg_set.add_argument("--feedback-jsonl-path", default=None)

    # autosew retrain
    p_ret = sub.add_parser("retrain", help="Retrain models from designer feedback or full dataset.")
    p_ret.add_argument("--mode", default="feedback", choices=("feedback", "full"))
    p_ret.add_argument("--epochs", type=int, default=5)
    p_ret.add_argument("--lr", type=float, default=5e-4)
    p_ret.add_argument("--feedback-jsonl", default=None)
    p_ret.add_argument("--models-dir", default=None)
    p_ret.add_argument("--output-models-dir", default=None)
    p_ret.add_argument("--config", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "run": _cmd_run,
        "batch": _cmd_batch,
        "ui": _cmd_ui,
        "doctor": _cmd_doctor,
        "config": _cmd_config,
        "retrain": _cmd_retrain,
    }
    handler = dispatch.get(args.command)
    if handler is None:
        parser.error(f"Unknown command: {args.command}")
        return 2
    try:
        return handler(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
