"""
Phase 3 cross-module integration tests:
  - `core_engine.pipeline` pre-drape 3D physics auto-repair hook & `--no-auto-repair` CLI flag
  - `web_ui.session_store` live `physics_audit` surfacing & `FeedbackStore` correction logging
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core_engine.ml import FeedbackStore
from core_engine.pipeline import main as pipeline_main, run_auto_sewing_pipeline
from tests.fixtures import build_top_dxf
from web_ui import SessionStore


def test_pipeline_physics_audit_auto_repair_and_cli_flag(tmp_path: Path) -> None:
    dxf_path = build_top_dxf(tmp_path / "phase3_top.dxf")

    out_enabled = run_auto_sewing_pipeline(
        dxf_path,
        output_dir=tmp_path / "out_repair_on",
        garment_category="top",
        render_diagnostic=False,
        auto_repair=True,
    )
    pa_on = out_enabled.report["physics_audit"]
    assert pa_on["enabled"] is True
    assert 0.0 <= pa_on["before_score"] <= 1.0
    assert 0.0 <= pa_on["after_score"] <= 1.0
    assert pa_on["after_score"] >= pa_on["before_score"]
    assert isinstance(pa_on["passed"], bool)
    assert isinstance(pa_on["repairs_applied"], list)
    assert isinstance(pa_on["remaining_issues"], list)

    out_disabled = run_auto_sewing_pipeline(
        dxf_path,
        output_dir=tmp_path / "out_repair_off",
        garment_category="top",
        render_diagnostic=False,
        auto_repair=False,
    )
    pa_off = out_disabled.report["physics_audit"]
    assert pa_off["enabled"] is False
    assert pa_off["before_score"] == pa_off["after_score"]
    assert pa_off["repairs_applied"] == []

    # CLI flag --no-auto-repair end-to-end
    cli_out_dir = tmp_path / "out_cli_no_repair"
    rc = pipeline_main(
        [
            "--input",
            str(dxf_path),
            "--output-dir",
            str(cli_out_dir),
            "--category",
            "top",
            "--no-diagnostic",
            "--no-auto-repair",
        ]
    )
    assert rc == 0
    report_json = json.loads((cli_out_dir / "phase3_top_report.json").read_text(encoding="utf-8"))
    assert report_json["physics_audit"]["enabled"] is False
    assert report_json["physics_audit"]["repairs_applied"] == []


def test_session_store_physics_audit_and_feedback_store_hook(tmp_path: Path) -> None:
    dxf_path = build_top_dxf(tmp_path / "workbench_top.dxf")
    fb_jsonl = tmp_path / "feedback" / "corrections.jsonl"
    fb_store = FeedbackStore(jsonl_path=fb_jsonl)

    store = SessionStore(
        storage_dir=tmp_path / "sessions",
        feedback_store=fb_store,
    )
    session = store.create_from_file(dxf_path, category="top")
    payload = session.to_payload()

    assert "physics_audit" in payload
    assert payload["physics_audit"]["enabled"] is True
    assert "after_score" in payload["physics_audit"]

    # Apply human-in-the-loop panel & seam edits
    first_panel_id = payload["view"]["panels"][0]["panel_id"]
    first_seam_id = payload["view"]["seams"][0]["seam_id"]

    store.update_panel(
        session.session_id,
        first_panel_id,
        target_point_name="Shoulder_L",
        orientation_deg=180,
    )
    store.update_seam(
        session.session_id,
        first_seam_id,
        flip_second_direction=True,
    )

    updated_payload = store.get_session(session.session_id).to_payload()
    assert "physics_audit" in updated_payload
    assert isinstance(updated_payload["physics_audit"]["remaining_issues"], list)

    # Record designer correction diff into FeedbackStore and export training .npz
    rec = store.record_session_feedback(
        session.session_id,
        notes="Phase 3 integration smoke test",
    )
    assert rec.source_name == "workbench_top.dxf"
    assert len(rec.panel_edits) >= 1
    assert len(rec.flipped_seams) >= 1
    assert fb_jsonl.is_file()

    reloaded = fb_store.load_records()
    assert len(reloaded) == 1
    assert reloaded[0].record_id == rec.record_id

    npz_path = tmp_path / "feedback" / "train_pairs.npz"
    stats = fb_store.export_training_npz(npz_path)
    assert stats["num_records"] == 1
    assert stats["total_pairs"] > 0
    with np.load(npz_path) as data:
        assert data["X_pairs"].shape[0] == stats["total_pairs"]
        assert data["X_edge_a"].shape == (stats["total_pairs"], 24)
        assert data["y_labels"].shape == (stats["total_pairs"],)
