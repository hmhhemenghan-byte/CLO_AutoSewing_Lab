"""Phase 2 tests for PyMuPDF PDF/AI vector backend, batch CLI, and CLO drag-and-drop launcher."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from clo_bridge import run_auto_sew_in_clo
from core_engine.batch import run_batch_pipeline
from core_engine.ingest import PdfAiVectorBackend, ingest_pattern
from core_engine.pipeline import run_auto_sewing_pipeline
from tests.fixtures.garment_builders import load_curved_unseen_pattern_json

MM_TO_PT = 72.0 / 25.4


def _draw_two_panel_pdf(target_path: Path) -> None:
    """Create a real vector PDF (or PDF-compatible .ai) with Front & Back torso panels + Bezier curve + labels."""
    doc = pymupdf.open()
    page = doc.new_page(width=1200 * MM_TO_PT, height=700 * MM_TO_PT)

    def _pt(x_mm: float, y_up_mm: float) -> pymupdf.Point:
        return pymupdf.Point(x_mm * MM_TO_PT, (700.0 - y_up_mm) * MM_TO_PT)

    # Panel 1: Front bodice (400 x 500 mm) with curved neckline
    sh = page.new_shape()
    sh.draw_line(_pt(50, 100), _pt(450, 100))
    sh.draw_line(_pt(450, 100), _pt(450, 600))
    sh.draw_line(_pt(450, 600), _pt(330, 600))
    sh.draw_bezier(_pt(330, 600), _pt(290, 500), _pt(210, 500), _pt(170, 600))
    sh.draw_line(_pt(170, 600), _pt(50, 600))
    sh.draw_line(_pt(50, 600), _pt(50, 100))
    sh.finish(color=(0, 0, 0), width=1.0, closePath=True)

    # Internal vertical grainline inside Front
    sh.draw_line(_pt(250, 200), _pt(250, 420))
    sh.finish(color=(0, 0.5, 0), width=0.5, closePath=False)

    # Short side notch tick near Front right edge
    sh.draw_line(_pt(444, 350), _pt(450, 350))
    sh.finish(color=(1, 0, 0), width=0.5, closePath=False)

    # Panel 2: Back bodice (400 x 500 mm) with shallower curved neckline
    sh.draw_line(_pt(550, 100), _pt(950, 100))
    sh.draw_line(_pt(950, 100), _pt(950, 600))
    sh.draw_line(_pt(950, 600), _pt(830, 600))
    sh.draw_bezier(_pt(830, 600), _pt(790, 565), _pt(710, 565), _pt(670, 600))
    sh.draw_line(_pt(670, 600), _pt(550, 600))
    sh.draw_line(_pt(550, 600), _pt(550, 100))
    sh.finish(color=(0, 0, 0), width=1.0, closePath=True)

    # Short side notch tick near Back left edge
    sh.draw_line(_pt(550, 350), _pt(556, 350))
    sh.finish(color=(1, 0, 0), width=0.5, closePath=False)
    sh.commit()

    page.insert_text(_pt(220, 320), "Front", fontsize=18)
    page.insert_text(_pt(720, 320), "Back", fontsize=18)

    doc.save(str(target_path))
    doc.close()


def test_pdf_ai_backend_extracts_panels_curves_notches_and_runs_e2e(tmp_path: Path):
    pdf_file = tmp_path / "bodice.pdf"
    ai_file = tmp_path / "bodice.ai"
    _draw_two_panel_pdf(pdf_file)
    _draw_two_panel_pdf(ai_file)

    for src in (pdf_file, ai_file):
        groups = PdfAiVectorBackend().extract_shapes(src)
        assert len(groups) == 2
        names = {g.name for g in groups}
        assert "Front" in names and "Back" in names
        assert sum(len(g.notches) for g in groups) >= 2
        assert any(p.kind == "cubic_bezier" for g in groups for p in g.primitives)

        # Verify seamless auto-detection in ingest_pattern
        ing = ingest_pattern(src, garment_category="top")
        assert ing.assembly.metadata.source_format == "ai_pdf"
        assert len(ing.assembly.panels) == 2

        # Run full pipeline end-to-end
        out_dir = tmp_path / f"out_{src.suffix.lstrip('.')}"
        pipe_out = run_auto_sewing_pipeline(src, output_dir=out_dir, garment_category="top")
        assert pipe_out.report["panel_count"] == 2
        assert pipe_out.report["seam_group_count"] >= 2
        assert pipe_out.diagnostic_png_path is not None and pipe_out.diagnostic_png_path.is_file()
        assert pipe_out.pattern_json_path is not None and pipe_out.pattern_json_path.is_file()
        assert "confidence_triage" in pipe_out.report


def test_legacy_non_pdf_ai_file_raises_clear_error(tmp_path: Path):
    bad_ai = tmp_path / "legacy_postscript.ai"
    bad_ai.write_text("%!PS-Adobe-3.0\n%%Title: Legacy\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PDF-compatible"):
        PdfAiVectorBackend().extract_shapes(bad_ai)


def test_batch_pipeline_mixed_formats_and_error_isolation(tmp_path: Path):
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()

    # 1. Valid PatternJSON
    p_json = in_dir / "shirt.json"
    p_json.write_text(json.dumps(load_curved_unseen_pattern_json()), encoding="utf-8")

    # 2. Valid PDF
    _draw_two_panel_pdf(in_dir / "vest.pdf")

    # 3. Corrupt JSON (must be isolated, not crash batch)
    (in_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    # 4. Report file that must be skipped automatically
    (in_dir / "old_report.json").write_text("{}", encoding="utf-8")

    summary = run_batch_pipeline(in_dir, out_dir, garment_category="top")
    assert summary["total_files"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert Path(summary["summary_json_path"]).is_file()
    assert Path(summary["summary_md_path"]).is_file()
    md_text = Path(summary["summary_md_path"]).read_text(encoding="utf-8")
    assert "shirt.json" in md_text
    assert "vest.pdf" in md_text
    assert "broken.json" in md_text
    assert "old_report.json" not in md_text


def test_run_auto_sew_in_clo_py37_compat_and_mock_main(tmp_path: Path, monkeypatch):
    launcher_path = Path(__file__).resolve().parents[1] / "clo_bridge" / "run_auto_sew_in_clo.py"
    source = launcher_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(launcher_path), feature_version=(3, 7))

    # Verify stdlib-only imports
    tree = ast.parse(source, filename=str(launcher_path))
    allowed_roots = {"importlib", "os", "sys", "time", "traceback", "utility_api"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed_roots

    # Mock CLO APIs and run main() end-to-end against real subprocess core_engine
    sample_data = load_curved_unseen_pattern_json()
    state = {"data": sample_data, "imported": None, "sim_steps": 0, "messages": []}

    class MockPatternAPI:
        @staticmethod
        def GetPatternCount():
            return len(state["data"]["PatternList"])

        @staticmethod
        def ExportPatternJSON(path):
            Path(path).write_text(json.dumps(state["data"]), encoding="utf-8")
            return True

        @staticmethod
        def DeletePatternPiece(idx):
            pass

        @staticmethod
        def ImportPatternJSON(path):
            state["imported"] = json.loads(Path(path).read_text(encoding="utf-8"))
            return True

    class MockUtilityAPI:
        @staticmethod
        def Simulate(steps):
            state["sim_steps"] = steps
            return True

        @staticmethod
        def DisplayMessageBox(msg):
            state["messages"].append(msg)

    out_dir = tmp_path / "clo_launcher_run"
    monkeypatch.setenv("CLO_AUTOSEW_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("CLO_AUTOSEW_CATEGORY", "top")
    monkeypatch.setenv("CLO_AUTOSEW_SIMULATE_STEPS", "25")
    monkeypatch.setenv("CLO_AUTOSEW_VLM_PROVIDER", "rules")

    result = run_auto_sew_in_clo.main(pattern_api=MockPatternAPI(), utility_api=MockUtilityAPI())
    assert state["imported"] is not None
    assert state["sim_steps"] == 25
    assert result["diagnostic_png_path"] is not None and Path(result["diagnostic_png_path"]).is_file()
    assert result["confidence_triage"] is not None
    assert any("CLO Auto-Sew Complete" in m for m in state["messages"])
