"""
Tests for Milestone M1: Productization, Config (`autosew_config.json`),
`autosew doctor`, Unified CLI (`core_engine.cli`), `core_engine.batch` `--no-auto-repair`,
console scripts in `.venv/Scripts`, and Windows launcher `launch_autosew.bat`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict

import pytest

from core_engine import cli
from core_engine.batch import run_batch_pipeline
from core_engine.config import (
    CONFIG_SCHEMA_VERSION,
    MUTABLE_WEB_CONFIG_KEYS,
    AutosewConfig,
    apply_config_updates,
    build_ollama_env_overrides,
    load_config,
    ollama_env_context,
    reset_config,
    resolve_config_path,
    resolve_mode_settings,
    resolve_runtime_options,
    save_config,
)
from core_engine.doctor import (
    check_ollama,
    check_onnx_models,
    derive_ollama_origin,
    doctor_exit_code,
    run_doctor,
)
from tests.fixtures import build_top_dxf

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_autosew_config_schema_validation_and_mode_sync(tmp_path: Path) -> None:
    cfg = AutosewConfig()
    assert cfg.schema_version == CONFIG_SCHEMA_VERSION
    assert cfg.mode == "rules"
    assert cfg.vlm_provider == "rules"
    assert cfg.seam_scorer == "rules"
    assert cfg.neural is False
    assert cfg.auto_repair is True

    # Hand-authored partial JSON with mode="neural" derives neural/onnx/True
    partial_neural = AutosewConfig.from_dict({"mode": "neural"})
    assert partial_neural.mode == "neural"
    assert partial_neural.vlm_provider == "neural"
    assert partial_neural.seam_scorer == "onnx"
    assert partial_neural.neural is True

    # Hand-authored partial JSON with mode="ollama" and explicit seam_scorer="onnx"
    ollama_onnx = AutosewConfig.from_dict({"mode": "ollama", "seam_scorer": "onnx"})
    assert ollama_onnx.mode == "ollama"
    assert ollama_onnx.vlm_provider == "ollama"
    assert ollama_onnx.seam_scorer == "onnx"
    assert ollama_onnx.neural is False

    # resolve_mode_settings: neural=True without vlm/scorer derives neural mode
    res = resolve_mode_settings(neural=True)
    assert res == {
        "mode": "neural",
        "vlm_provider": "neural",
        "seam_scorer": "onnx",
        "neural": True,
    }

    # Synchronization on update
    updated = apply_config_updates(cfg, {"mode": "neural"})
    assert (updated.mode, updated.vlm_provider, updated.seam_scorer, updated.neural) == (
        "neural",
        "neural",
        "onnx",
        True,
    )
    updated2 = apply_config_updates(updated, {"mode": "rules"})
    assert (updated2.mode, updated2.vlm_provider, updated2.seam_scorer, updated2.neural) == (
        "rules",
        "rules",
        "rules",
        False,
    )

    # Validation rejections
    with pytest.raises(ValueError, match="Unsupported configuration keys"):
        AutosewConfig.from_dict({"unknown_key": 123})
    with pytest.raises(ValueError, match="Invalid mode"):
        AutosewConfig(mode="bogus")
    with pytest.raises(ValueError, match="simulate_steps must be an integer"):
        AutosewConfig(simulate_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="web_ui_port must be in"):
        AutosewConfig(web_ui_port=70000)
    with pytest.raises(ValueError, match="ollama_base_url"):
        AutosewConfig(ollama_base_url="ftp://localhost:11434")
    with pytest.raises(ValueError, match="Unsupported configuration keys"):
        apply_config_updates(cfg, {"feedback_jsonl_path": "x.jsonl"}, allowed_keys=set(MUTABLE_WEB_CONFIG_KEYS))


def test_config_path_resolution_save_load_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("CLO_AUTOSEW_CONFIG", raising=False)

    # Missing config returns defaults without creating a file
    missing_cfg = load_config(repo_root=fake_repo)
    assert missing_cfg.mode == "rules"
    assert not (fake_repo / "autosew_config.json").exists()

    # Home fallback when repo config is absent
    home_cfg_path = fake_home / ".clo_autosew" / "autosew_config.json"
    save_config(AutosewConfig(mode="ollama", vlm_provider="ollama"), config_path=home_cfg_path)
    resolved_home = resolve_config_path(repo_root=fake_repo)
    assert resolved_home == home_cfg_path.resolve()
    assert load_config(repo_root=fake_repo).mode == "ollama"

    # Repo-root config overrides home fallback
    repo_cfg_path = fake_repo / "autosew_config.json"
    save_config(
        AutosewConfig.from_dict({"mode": "neural", "ollama_keep_alive": "10m"}),
        config_path=repo_cfg_path,
    )
    assert resolve_config_path(repo_root=fake_repo) == repo_cfg_path.resolve()
    assert load_config(repo_root=fake_repo).mode == "neural"

    # Explicit CLO_AUTOSEW_CONFIG overrides repo-root
    env_cfg_path = tmp_path / "env_override.json"
    save_config(AutosewConfig.from_dict({"mode": "ollama"}), config_path=env_cfg_path)
    monkeypatch.setenv("CLO_AUTOSEW_CONFIG", str(env_cfg_path))
    assert resolve_config_path(repo_root=fake_repo) == env_cfg_path.resolve()

    # Precedence: CLI args > env > config > defaults
    eff = resolve_runtime_options(
        repo_root=fake_repo,
        environ={
            "CLO_AUTOSEW_MODE": "rules",
            "CLO_AUTOSEW_CATEGORY": "top",
        },
        seam_scorer="onnx",
    )
    assert eff["mode"] == "rules"
    assert eff["vlm_provider"] == "rules"
    assert eff["seam_scorer"] == "onnx"
    assert eff["category"] == "top"

    # (b) CLO_AUTOSEW_NEURAL=0 disables neural mode from a mode="neural" config
    save_config(AutosewConfig.from_dict({"mode": "neural"}), config_path=env_cfg_path)
    eff_no_neural = resolve_runtime_options(
        repo_root=fake_repo,
        environ={"CLO_AUTOSEW_NEURAL": "0"},
    )
    assert eff_no_neural["mode"] == "rules"
    assert eff_no_neural["vlm_provider"] == "rules"
    assert eff_no_neural["seam_scorer"] == "rules"
    assert eff_no_neural["neural"] is False

    # (a) Raw JSON load_config with mode!="rules" and "rules"/false schema defaults
    raw_neural_path = tmp_path / "raw_neural_defaults.json"
    raw_neural_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "mode": "neural",
                "vlm_provider": "rules",
                "seam_scorer": "rules",
                "neural": False,
            }
        ),
        encoding="utf-8",
    )
    loaded_raw_neural = load_config(raw_neural_path)
    assert loaded_raw_neural.mode == "neural"
    assert loaded_raw_neural.vlm_provider == "neural"
    assert loaded_raw_neural.seam_scorer == "onnx"
    assert loaded_raw_neural.neural is True

    raw_ollama_path = tmp_path / "raw_ollama_defaults.json"
    raw_ollama_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "mode": "ollama",
                "vlm_provider": "rules",
                "seam_scorer": "rules",
                "neural": False,
            }
        ),
        encoding="utf-8",
    )
    loaded_raw_ollama = load_config(raw_ollama_path)
    assert loaded_raw_ollama.mode == "ollama"
    assert loaded_raw_ollama.vlm_provider == "ollama"
    assert loaded_raw_ollama.seam_scorer == "rules"
    assert loaded_raw_ollama.neural is False

    # reset_config restores defaults
    reset_cfg, reset_path = reset_config(config_path=env_cfg_path)
    assert reset_path == env_cfg_path.resolve()
    assert reset_cfg.mode == "rules"
    assert json.loads(env_cfg_path.read_text(encoding="utf-8"))["mode"] == "rules"


def test_ollama_env_forwarding_respects_existing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AutosewConfig(
        mode="ollama",
        vlm_provider="ollama",
        ollama_base_url="http://127.0.0.1:22434/v1",
        ollama_model="qwen2.5vl:7b",
        ollama_keep_alive=None,
    )
    monkeypatch.delenv("CLO_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_KEEP_ALIVE", raising=False)

    # keep_alive=None must omit CLO_OLLAMA_KEEP_ALIVE
    ov = build_ollama_env_overrides(cfg)
    assert ov == {
        "CLO_OLLAMA_BASE_URL": "http://127.0.0.1:22434/v1",
        "CLO_OLLAMA_MODEL": "qwen2.5vl:7b",
    }

    # Existing env vars must NOT be overwritten
    cfg_ka = AutosewConfig(
        mode="ollama",
        vlm_provider="ollama",
        ollama_base_url="http://127.0.0.1:22434/v1",
        ollama_model="custom-vl:7b",
        ollama_keep_alive="5m",
    )
    monkeypatch.setenv("CLO_OLLAMA_MODEL", "already-set:1b")
    with ollama_env_context(cfg_ka, enabled=True) as applied:
        assert "CLO_OLLAMA_MODEL" not in applied
        assert os.environ["CLO_OLLAMA_MODEL"] == "already-set:1b"
        assert os.environ["CLO_OLLAMA_BASE_URL"] == "http://127.0.0.1:22434/v1"
        assert os.environ["CLO_OLLAMA_KEEP_ALIVE"] == "5m"
    assert "CLO_OLLAMA_BASE_URL" not in os.environ
    assert "CLO_OLLAMA_KEEP_ALIVE" not in os.environ
    assert os.environ["CLO_OLLAMA_MODEL"] == "already-set:1b"


def test_doctor_contract_and_checks(tmp_path: Path) -> None:
    assert derive_ollama_origin("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434"
    assert derive_ollama_origin("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434"
    assert derive_ollama_origin("http://localhost:11434/") == "http://localhost:11434"

    # Mocked Ollama probe scenarios
    seen_urls = []

    def _ok_probe(url: str, timeout: float) -> Dict[str, Any]:
        seen_urls.append((url, timeout))
        return {"models": [{"name": "qwen2.5vl:7b"}]}

    res_ok = check_ollama(
        config=AutosewConfig(ollama_base_url="http://127.0.0.1:11434/v1", ollama_model="qwen2.5vl:7b"),
        probe_fn=_ok_probe,
    )
    assert res_ok["status"] == "ok"
    assert seen_urls == [("http://127.0.0.1:11434/api/tags", 2.0)]

    res_missing_model = check_ollama(
        config=AutosewConfig(ollama_model="missing:99b"),
        probe_fn=lambda u, t: {"models": [{"name": "qwen2.5vl:7b"}]},
    )
    assert res_missing_model["status"] == "warn"

    def _offline_probe(url: str, timeout: float) -> Dict[str, Any]:
        raise OSError("connection refused")

    res_offline = check_ollama(probe_fn=_offline_probe)
    assert res_offline["status"] == "warn"

    # Full run_doctor contract verification (with deterministic offline ollama probe)
    report = run_doctor(repo_root=REPO_ROOT, ollama_probe_fn=_ok_probe)
    assert report["schema_version"] == "1.0.0"
    assert report["overall_status"] in ("ok", "warn")
    assert set(report["summary"].keys()) == {"ok", "warn", "fail"}
    assert [c["name"] for c in report["checks"]] == [
        "clo_bridge",
        "onnx_models",
        "ollama",
        "gpu",
    ]
    assert report["checks"][0]["status"] == "ok"
    assert report["checks"][1]["status"] == "ok"
    assert report["checks"][1]["details"]["seam_gnn_smoke_ok"] is True
    assert report["checks"][1]["details"]["panel_role_smoke_ok"] is True
    assert doctor_exit_code(report, strict=False) == 0

    # Strict mode exits 1 when any warn exists
    warn_report = run_doctor(repo_root=REPO_ROOT, ollama_probe_fn=_offline_probe)
    assert warn_report["summary"]["warn"] >= 1
    assert doctor_exit_code(warn_report, strict=False) == 0
    assert doctor_exit_code(warn_report, strict=True) == 1

    # Missing models dir triggers fail on onnx_models
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    bad_onnx = check_onnx_models(repo_root=REPO_ROOT, models_dir=empty_models)
    assert bad_onnx["status"] == "fail"


def test_cli_config_run_batch_ui_and_retrain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "autosew_config.json"
    monkeypatch.setenv("CLO_AUTOSEW_CONFIG", str(cfg_path))

    # 1. config set / show / reset
    assert cli.main(["config", "set", "--mode", "neural"]) == 0
    out_set = json.loads(capsys.readouterr().out)
    assert out_set["mode"] == "neural"
    assert out_set["vlm_provider"] == "neural"
    assert out_set["seam_scorer"] == "onnx"
    assert out_set["neural"] is True

    assert cli.main(["config", "show"]) == 0
    out_show = json.loads(capsys.readouterr().out)
    assert out_show["mode"] == "neural"

    # 2. `autosew run` picks up config defaults when flags omitted, and allows explicit override
    dxf_path = build_top_dxf(tmp_path / "cli_top.dxf")
    out_run_cfg = tmp_path / "run_from_cfg"
    assert cli.main(["run", "--input", str(dxf_path), "--output-dir", str(out_run_cfg)]) == 0
    run_payload = json.loads(capsys.readouterr().out)
    assert run_payload["vlm_provider"] == "neural"
    assert run_payload["seam_scorer"] == "onnx"
    assert run_payload["neural_models_used"]["seam_gnn_onnx_used"] is True

    out_run_override = tmp_path / "run_override"
    assert (
        cli.main(
            [
                "run",
                "--input",
                str(dxf_path),
                "--output-dir",
                str(out_run_override),
                "--mode",
                "rules",
                "--no-auto-repair",
            ]
        )
        == 0
    )
    override_payload = json.loads(capsys.readouterr().out)
    assert override_payload["mode"] == "rules"
    assert override_payload["vlm_provider"] == "rules"
    assert override_payload["seam_scorer"] == "rules"
    assert override_payload["physics_audit"]["enabled"] is False

    # 3. `autosew batch` + `core_engine.batch` --no-auto-repair parity
    assert cli.main(["config", "reset"]) == 0
    capsys.readouterr()

    batch_in = tmp_path / "batch_in"
    batch_in.mkdir()
    build_top_dxf(batch_in / "top_a.dxf")
    batch_out = tmp_path / "batch_out"
    assert (
        cli.main(
            [
                "batch",
                "--input-dir",
                str(batch_in),
                "--output-dir",
                str(batch_out),
                "--no-auto-repair",
                "--no-diagnostic",
            ]
        )
        == 0
    )
    batch_res = json.loads(capsys.readouterr().out)
    assert batch_res["auto_repair"] is False
    assert batch_res["succeeded"] == 1
    rep_json = json.loads(
        (batch_out / "top_a" / "top_a_report.json").read_text(encoding="utf-8")
    )
    assert rep_json["physics_audit"]["enabled"] is False

    # Direct library call preserves default auto_repair=True
    batch_out_default = tmp_path / "batch_out_default"
    summary_default = run_batch_pipeline(batch_in, batch_out_default, render_diagnostic=False)
    assert summary_default["auto_repair"] is True

    # 4. `autosew ui` lazy import + config default forwarding (mock server)
    #    and ensuring CLO_OLLAMA_* is NOT locked in os.environ across serve_forever()
    captured_ui_kwargs: Dict[str, Any] = {}
    env_during_serve: Dict[str, Any] = {}

    class _MockServer:
        base_url = "http://127.0.0.1:18765"
        initial_session_id = None

        def serve_forever(self) -> None:
            env_during_serve["CLO_OLLAMA_BASE_URL"] = os.environ.get("CLO_OLLAMA_BASE_URL")
            env_during_serve["CLO_OLLAMA_MODEL"] = os.environ.get("CLO_OLLAMA_MODEL")
            return

        def shutdown(self) -> None:
            return

        def server_close(self) -> None:
            return

    import web_ui.server as web_server_mod

    def _fake_create_server(**kwargs: Any) -> _MockServer:
        captured_ui_kwargs.update(kwargs)
        return _MockServer()

    monkeypatch.delenv("CLO_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("CLO_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(web_server_mod, "create_server", _fake_create_server)
    assert cli.main(["config", "set", "--mode", "ollama", "--web-ui-port", "18765"]) == 0
    capsys.readouterr()
    ui_storage = tmp_path / "ui_storage"
    assert cli.main(["ui", "--storage-dir", str(ui_storage)]) == 0
    capsys.readouterr()
    assert captured_ui_kwargs["port"] == 18765
    assert captured_ui_kwargs["mode"] == "ollama"
    assert captured_ui_kwargs["vlm_provider"] == "ollama"
    assert "feedback_jsonl_path" not in captured_ui_kwargs
    assert env_during_serve["CLO_OLLAMA_BASE_URL"] is None
    assert env_during_serve["CLO_OLLAMA_MODEL"] is None

    # 5. `autosew retrain` with empty feedback returns skipped cleanly
    empty_fb = tmp_path / "empty_feedback.jsonl"
    assert (
        cli.main(
            [
                "retrain",
                "--mode",
                "feedback",
                "--feedback-jsonl",
                str(empty_fb),
                "--output-models-dir",
                str(tmp_path / "retrain_out"),
            ]
        )
        == 0
    )
    retrain_out = json.loads(capsys.readouterr().out)
    assert retrain_out["status"] == "skipped"
    assert retrain_out["reason"] == "no_feedback_pairs"

    # 6. `autosew doctor --json`
    assert cli.main(["doctor", "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["schema_version"] == "1.0.0"
    assert len(doc_out["checks"]) == 4


def test_installed_console_scripts_and_windows_launcher(tmp_path: Path) -> None:
    scripts_dir = REPO_ROOT / ".venv" / "Scripts"
    expected_scripts = (
        "autosew.exe",
        "autosew-ui.exe",
        "autosew-batch.exe",
        "autosew-pipeline.exe",
    )
    for exe_name in expected_scripts:
        exe_path = scripts_dir / exe_name
        assert exe_path.is_file(), f"Missing console script: {exe_path}"
        proc = subprocess.run(
            [str(exe_path), "--help"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"{exe_name} --help failed: {proc.stderr}"

    # Verify autosew.exe doctor --json from external CWD
    doc_proc = subprocess.run(
        [str(scripts_dir / "autosew.exe"), "doctor", "--json"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert doc_proc.returncode == 0, doc_proc.stderr
    doc_data = json.loads(doc_proc.stdout)
    assert doc_data["schema_version"] == "1.0.0"

    # Verify launch_autosew.bat preserves caller CWD and propagates exit codes
    launcher = REPO_ROOT / "launch_autosew.bat"
    assert launcher.is_file()

    help_proc = subprocess.run(
        ["cmd", "/c", str(launcher), "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "CLO_AutoSewing_Lab Windows Launcher" in help_proc.stdout

    # Relative path run from caller CWD inside tmp_path
    build_top_dxf(tmp_path / "rel_top.dxf")
    rel_out = tmp_path / "rel_out"
    run_proc = subprocess.run(
        [
            "cmd",
            "/c",
            str(launcher),
            "run",
            "--input",
            "rel_top.dxf",
            "--output-dir",
            "rel_out",
            "--no-diagnostic",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert (rel_out / "rel_top_autosew_pattern.json").is_file()

    # Non-zero exit code propagation
    bad_proc = subprocess.run(
        ["cmd", "/c", str(launcher), "unknown_subcommand_xyz"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert bad_proc.returncode != 0
