"""
Phase 5 Milestone M2 tests (`tests/test_phase5_neural_mn.py`):
- AutoSew Eq. 6 symmetrization (`P' = 0.5*(P + P^T)`), `tau_multi = 0.40` decoding,
  and composite 1:N / 2:1 recovery on synthetic, `gcd_specs.jsonl`, and merged GCD fixtures
- `dp_match_intervals(..., pair_cost_fn=..., w_neural=0.45)` & `predict_neural_split_points`
  including explicit `wraps_origin=True` unwrapping across `1.0 / 0.0`
- `features_24d._default_intervals_for_panel` smooth `< 3` interval fallback
- `calibrate_seam_confidence` monotonicity, range `[0.0, 0.99]`, and triage bands
- End-to-end neuro-symbolic fusion in `SeamMatcher` & `run_auto_sewing_pipeline` on
  unsplit `top`, `pants`, `dress`, and obfuscated-role garments (`after_score >= 0.75`)
- `retrain_from_feedback` & `RetrainJobManager` graph reconstruction, isolated ONNX
  export/validation, production weight protection, and single-flight concurrency guard
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import pytest

from core_engine.geometry.curves import build_panel_contour
from core_engine.geometry.features import extract_panel_anchors
from core_engine.geometry.segmentation import (
    BoundaryInterval,
    dp_match_intervals,
    predict_neural_split_points,
    segment_panel_boundaries,
)
from core_engine.ingest import ingest_pattern
from core_engine.ir import (
    AssemblyContext,
    AssemblyMetadata,
    CurveSpan,
    EdgeSegment,
    FoldSpec,
    GarmentAssembly,
    NormalizedInterval,
    Notch2D,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
    Vertex2D,
)
from core_engine.ml import (
    DEFAULT_MULTI_EDGE_THRESHOLD,
    DEFAULT_PRIMARY_THRESHOLD,
    EdgeFeatureVector,
    FEATURE_NAMES_24D,
    FeedbackStore,
    NeuralSeamMatcher,
    RetrainInProgressError,
    RetrainJobManager,
    SeamScorer,
    calibrate_seam_confidence,
    extract_interval_features_24d,
    reconstruct_panel_pair_graphs_from_records,
    retrain_from_feedback,
    symmetrize_probability_matrix,
)
from core_engine.ml.train.gcd_loader import (
    DEFAULT_GCD_DATASET_PATH,
    extract_sample_features,
    load_gcd_specs_jsonl,
)
from core_engine.pipeline import run_auto_sewing_pipeline
from core_engine.semantics import SeamMatcher, apply_semantics_and_matching
from tests.fixtures.garment_builders import (
    build_dress_dxf,
    build_pants_dxf,
    build_top_dxf,
)


def _synth_edge(
    panel_id: str,
    idx: int,
    length_mm: float,
    start_p: float,
    end_p: float,
    curv: float = 0.0,
) -> EdgeFeatureVector:
    vec = np.zeros(24, dtype=np.float64)
    vec[0] = length_mm
    vec[1] = math.log1p(length_mm)
    vec[2] = min(1.0, length_mm / 1000.0)
    vec[3] = length_mm
    vec[4] = 1.0
    vec[11] = curv
    return EdgeFeatureVector(
        panel_id=panel_id,
        interval_index=idx,
        start_param=start_p,
        end_param=end_p,
        vector=vec,
        feature_names=FEATURE_NAMES_24D,
    )


def _assert_non_overlapping_outer_intervals(context: AssemblyContext) -> None:
    by_panel: Dict[str, List[Tuple[float, float]]] = {}
    for sp in context.seam_intervals:
        sp.validate()
        for iv in (sp.first, sp.second):
            if iv.is_internal:
                continue
            lo = min(iv.start_param, iv.end_param)
            hi = max(iv.start_param, iv.end_param)
            for prev_lo, prev_hi in by_panel.get(iv.panel_id, []):
                ov = max(0.0, min(hi, prev_hi) - max(lo, prev_lo))
                assert ov <= 0.01, (
                    f"Overlapping intervals on {iv.panel_id}: "
                    f"[{lo:.4f}, {hi:.4f}] vs [{prev_lo:.4f}, {prev_hi:.4f}] (ov={ov:.4f})"
                )
            by_panel.setdefault(iv.panel_id, []).append((lo, hi))


# ---------------------------------------------------------------------------
# 1. Eq. 6 Symmetrization, Multi-Edge Decoding & 1:1 Backward Compatibility
# ---------------------------------------------------------------------------

def test_eq6_symmetrization_and_multi_edge_decoding():
    assert DEFAULT_MULTI_EDGE_THRESHOLD == pytest.approx(0.40)
    assert DEFAULT_PRIMARY_THRESHOLD == pytest.approx(0.35)

    # Edges: unsplit sleeve cap (400mm), two armhole halves (200mm each), and 1 unmatched hem (500mm)
    edges = [
        _synth_edge("sleeve", 0, 400.0, 0.0, 0.5),
        _synth_edge("front", 0, 200.0, 0.2, 0.4),
        _synth_edge("back", 0, 200.0, 0.6, 0.8),
        _synth_edge("front", 1, 500.0, 0.0, 0.2),
    ]

    # Asymmetric raw matrix P (including self-diagonal noise that must be zeroed)
    raw = np.array(
        [
            [0.99, 0.52, 0.36, 0.05],
            [0.44, 0.10, 0.02, 0.01],
            [0.48, 0.02, 0.10, 0.01],
            [0.03, 0.01, 0.01, 0.50],
        ],
        dtype=np.float64,
    )
    sym = symmetrize_probability_matrix(raw)
    assert np.allclose(sym, sym.T)
    assert np.allclose(np.diag(sym), 0.0)
    assert sym[0, 1] == pytest.approx(0.48)
    assert sym[0, 2] == pytest.approx(0.42)

    class _MockSplitScorer(SeamScorer):
        def score_pair_matrix(self, ea, eb):
            out = np.zeros((len(ea), len(eb)), dtype=np.float64)
            for i, a in enumerate(ea):
                for j, b in enumerate(eb):
                    la, lb = float(a.vector[0]), float(b.vector[0])
                    diff = abs(la - lb) / max(la, lb, 1.0)
                    out[i, j] = max(0.0, 0.88 - 2.0 * diff)
            return out

    matcher = NeuralSeamMatcher(scorer=_MockSplitScorer())
    decoded = matcher.decode_eq6_candidates(
        probs_matrix=raw,
        edges=edges,
        recover_composites=True,
    )
    dec_sleeve = decoded["decoded_edges"][0]
    assert dec_sleeve.is_multi_edge is True
    assert dec_sleeve.is_composite_unsplit is True
    assert set(dec_sleeve.partner_indices) == {1, 2}
    assert decoded["decoded_edges"][3].partner_indices == []  # Hem stays dustbinned!
    assert len(decoded["composite_groups"]) == 1
    assert decoded["composite_groups"][0]["mean_rescore_prob"] >= 0.75


def test_eq6_gcd_specs_and_merged_2to1_recovery(tmp_path: Path):
    if not DEFAULT_GCD_DATASET_PATH.is_file():
        pytest.skip("gcd_specs.jsonl not present")

    samples = load_gcd_specs_jsonl(DEFAULT_GCD_DATASET_PATH, max_samples=5)
    assert len(samples) >= 2
    sample = next((s for s in samples if len(s.assembly.panels) >= 4 and len(s.stitches) >= 4), samples[0])
    extract_sample_features(sample)

    matcher = NeuralSeamMatcher()
    # 1. score_assembly preserves strict 1:1 non-overlapping contract
    cands_11 = matcher.score_assembly(sample.assembly, sample.context, threshold=0.35)
    seen_11 = set()
    for c in cands_11:
        assert (c.panel_a, c.interval_index_a) not in seen_11
        assert (c.panel_b, c.interval_index_b) not in seen_11
        seen_11.add((c.panel_a, c.interval_index_a))
        seen_11.add((c.panel_b, c.interval_index_b))

    # 2. decode_eq6_candidates runs cleanly on real GCD garment
    dec_gcd = matcher.decode_eq6_candidates(sample.assembly, sample.context)
    assert dec_gcd["sym_matrix"].shape[0] == len(dec_gcd["edges"])
    assert np.allclose(dec_gcd["sym_matrix"], dec_gcd["sym_matrix"].T)
    assert len(dec_gcd["candidates"]) >= 2

    # 3. Synthetic merged/unsplit 2-to-1 GCD-style garment:
    #    1-piece curved sleeve cap (393mm) + front armhole (196.6mm) + back armhole (196.6mm)
    top_dxf = build_top_dxf(tmp_path / "gcd_merged_top.dxf")
    ing = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing.assembly, ing.context, run_seam_matching=False)
    dec_top = matcher.decode_eq6_candidates(ing.assembly, ing.context)
    assert len(dec_top["composite_groups"]) >= 2
    multi_nodes = [d for d in dec_top["decoded_edges"] if d.is_multi_edge]
    assert len(multi_nodes) >= 2


# ---------------------------------------------------------------------------
# 2. DP Neural Cost, predict_neural_split_points & Smooth Contour Fallback
# ---------------------------------------------------------------------------

def test_dp_match_intervals_neural_cost_and_predict_split_points():
    # 1. Zero change when pair_cost_fn is None
    a_ivs = [
        BoundaryInterval("A", 0.0, 0.4, 200.0, 0.0),
        BoundaryInterval("A", 0.4, 0.8, 200.0, 0.0),
    ]
    b_ivs = [
        BoundaryInterval("B", 0.0, 0.4, 200.0, 0.0),
        BoundaryInterval("B", 0.4, 0.8, 200.0, 0.0),
    ]
    res_base = dp_match_intervals(a_ivs, b_ivs)
    res_none = dp_match_intervals(a_ivs, b_ivs, pair_cost_fn=None)
    assert [(x.start_param, y.start_param, c) for x, y, c in res_base] == [
        (x.start_param, y.start_param, c) for x, y, c in res_none
    ]

    # Neural cost guides merged vs split decision
    def _prefer_merge_cost(sa: Sequence[BoundaryInterval], sb: Sequence[BoundaryInterval]) -> float:
        return 0.05 if len(sa) == 2 and len(sb) == 2 else 3.0

    res_guided = dp_match_intervals(a_ivs, b_ivs, pair_cost_fn=_prefer_merge_cost, w_neural=0.45)
    assert len(res_guided) == 1
    assert res_guided[0][0].start_param == pytest.approx(0.0)
    assert res_guided[0][0].end_param == pytest.approx(0.8)

    # 2. predict_neural_split_points: anchor snapping within 15mm + permutation scoring for K=2
    pts = [(0.0, 0.0), (400.0, 0.0), (400.0, 200.0), (0.0, 200.0)]
    verts = [Vertex2D(x, y, 0) for x, y in pts]
    segs = [
        EdgeSegment(0, 0, 1, 400.0),
        EdgeSegment(1, 1, 2, 200.0),
        EdgeSegment(2, 2, 3, 400.0),
        EdgeSegment(3, 3, 0, 200.0),
    ]
    spans = [CurveSpan(i, "straight", [pts[i], pts[(i + 1) % 4]]) for i in range(4)]
    panel = PanelIR("comp", "comp", vertices=verts, segments=segs, notches=[Notch2D(172.0, 0.0)])
    ctx = AssemblyContext(panel_curves={"comp": spans})
    contour = build_panel_contour(panel, spans)
    anchors = extract_panel_anchors(panel, ctx)
    # Bottom edge is param [0.0, 1/3] = 400mm; notch at x=172 is param 172/1200 = 0.14333 (8mm from 180mm split)
    comp_iv = BoundaryInterval("comp", 0.0, 1.0 / 3.0, 400.0, 0.0, notch_params=[172.0 / 1200.0])
    t_short = BoundaryInterval("T1", 0.0, 0.2, 180.0, 0.0, notch_params=[0.2])
    t_long = BoundaryInterval("T2", 0.2, 0.5, 220.0, 0.0, notch_params=[])

    def _pair_score(sub_iv: BoundaryInterval, tgt_iv: BoundaryInterval) -> float:
        len_ok = abs(sub_iv.length_mm - tgt_iv.length_mm) < 15.0
        # Reward sub_iv ending at the notch when paired with t_short (which has a notch)
        notch_ok = (len(tgt_iv.notch_params) > 0) and (abs(sub_iv.end_param - 172.0 / 1200.0) < 1e-4)
        if len_ok and notch_ok:
            return 0.98
        return 0.70 if len_ok else 0.10

    splits = predict_neural_split_points(
        comp_iv, [t_long, t_short], contour, anchors, pair_score_fn=_pair_score
    )
    assert len(splits) == 2
    assert not any(s.wraps_origin for s in splits)
    # Snapped to notch at 172/1200 = 0.14333 (since [t_short, t_long] maximizes pair_score_fn)
    assert splits[0].end_param == pytest.approx(172.0 / 1200.0, abs=1e-4)
    assert splits[1].start_param == pytest.approx(172.0 / 1200.0, abs=1e-4)
    assert splits[0].end_param <= splits[1].start_param + 1e-9

    # 3. Explicit wraps_origin=True unwrapping & splitting across 1.0 / 0.0
    # Contour perimeter = 1200mm; wrap interval [0.85, 0.15] -> span=0.30 (360mm)
    # Targets [220mm, 140mm] -> split at 0.85 + (220/360)*0.30 = 1.0333 -> 0.0333!
    # First sub-interval [0.85 -> 0.0333] crosses 1.0/0.0 so splits at 1.0/0.0 into [0.85, 1.0] and [0.0, 0.0333],
    # followed by [0.0333, 0.15]!
    wrap_iv = BoundaryInterval("comp", 0.85, 0.15, 360.0, 0.0, is_closed_loop=False)
    assert wrap_iv.wraps_origin is True
    wrap_splits = predict_neural_split_points(
        wrap_iv,
        [BoundaryInterval("A", 0.0, 0.2, 220.0, 0.0), BoundaryInterval("B", 0.2, 0.4, 140.0, 0.0)],
        contour,
        [],
    )
    assert len(wrap_splits) == 3
    for idx_s, s_iv in enumerate(wrap_splits):
        assert s_iv.wraps_origin is False
        assert 0.0 <= s_iv.start_param < s_iv.end_param <= 1.0
        if idx_s > 0:
            # Non-overlapping (next start either >= prev end or wraps cleanly at 1.0 -> 0.0)
            prev = wrap_splits[idx_s - 1]
            assert (s_iv.start_param >= prev.end_param - 1e-6) or (
                prev.end_param == pytest.approx(1.0) and s_iv.start_param == pytest.approx(0.0)
            )
    assert sum(s.length_mm for s in wrap_splits) == pytest.approx(360.0, abs=1.0)


def test_features_24d_smooth_oval_contour_fallback():
    thetas = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    oval_pts = [(120.0 * math.cos(t), 50.0 * math.sin(t)) for t in thetas]
    verts = [Vertex2D(oval_pts[0][0], oval_pts[0][1], 2)]
    segs = [EdgeSegment(0, 0, 0, 560.0)]
    spans = [CurveSpan(0, "spline", oval_pts + [oval_pts[0]])]
    oval = PanelIR("smooth_collar", "smooth_collar", vertices=verts, segments=segs)
    ctx = AssemblyContext(panel_curves={"smooth_collar": spans})

    feats = extract_interval_features_24d(oval, ctx)
    assert len(feats) >= 2


# ---------------------------------------------------------------------------
# 3. Neural Confidence Calibration
# ---------------------------------------------------------------------------

def test_calibrate_seam_confidence_invariants_and_bands():
    assert calibrate_seam_confidence(0.0) == 0.0
    assert calibrate_seam_confidence(1.0, dustbin_slack=0.0, semantic_match=True) <= 0.99

    # Monotonic in effective probability
    probs = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 0.95]
    cals = [calibrate_seam_confidence(p, dustbin_slack=0.15) for p in probs]
    for a, b in zip(cals, cals[1:]):
        assert 0.0 <= a <= b <= 0.99

    # Multi-edge Sinkhorn raw ~0.45 with rescore >= 0.55 & semantic match -> HIGH (>= 0.80)
    c_multi_high = calibrate_seam_confidence(
        0.45,
        dustbin_slack=0.12,
        rescore_prob=0.68,
        length_ratio_diff=0.06,
        semantic_match=True,
        is_multi_edge=True,
    )
    assert 0.78 <= c_multi_high <= 0.99
    assert c_multi_high >= 0.80

    # Borderline match -> MEDIUM [0.60, 0.79]
    c_med = calibrate_seam_confidence(0.41, dustbin_slack=0.25, length_ratio_diff=0.10)
    assert 0.60 <= c_med < 0.80

    # Weak match -> LOW (< 0.60)
    c_low = calibrate_seam_confidence(0.20, dustbin_slack=0.70, length_ratio_diff=0.40)
    assert 0.0 <= c_low < 0.60


# ---------------------------------------------------------------------------
# 4. End-to-End Neuro-Symbolic Fusion on Top, Pants, Dress & Obfuscated Roles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "builder_fn,filename,min_seams,min_multi_groups",
    [
        (build_top_dxf, "unsplit_top.dxf", 12, 3),
        (build_pants_dxf, "unsplit_pants.dxf", 10, 1),
        (build_dress_dxf, "structured_dress.dxf", 16, 1),
    ],
)
def test_neuro_symbolic_pipeline_top_pants_dress(
    tmp_path: Path,
    builder_fn,
    filename: str,
    min_seams: int,
    min_multi_groups: int,
):
    dxf_path = builder_fn(tmp_path / filename)
    out = run_auto_sewing_pipeline(
        dxf_path,
        output_dir=tmp_path / f"out_{filename}",
        garment_category="auto",
        vlm_provider="neural",
        seam_scorer="onnx",
        render_diagnostic=False,
        auto_repair=True,
    )
    rep = out.report
    nm = rep["neural_models_used"]
    assert nm["panel_role_onnx_used"] is True
    assert nm["seam_gnn_onnx_used"] is True
    assert nm["neuro_symbolic_fusion"] is True
    assert nm["multi_edge_groups"] >= min_multi_groups

    assert rep["seam_count"] >= min_seams
    assert rep["physics_audit"]["after_score"] >= 0.75

    seam_triage = rep["confidence_triage"]["seams"]
    assert seam_triage["low"] == 0
    assert seam_triage["high"] > seam_triage["medium"]

    _assert_non_overlapping_outer_intervals(out.context)


def test_neuro_symbolic_dress_dart_masking_and_lining_isolation(tmp_path: Path):
    dress_dxf = build_dress_dxf(tmp_path / "dress_check.dxf")
    out = run_auto_sewing_pipeline(
        dress_dxf,
        garment_category="auto",
        vlm_provider="neural",
        seam_scorer="onnx",
        render_diagnostic=False,
    )
    # 1. Both boundary and internal darts emitted with FoldSpec(angle=0)
    boundary_darts = [
        (s, iv)
        for s, iv in zip(out.assembly.seams, out.context.seam_intervals)
        if s.panel_a == s.panel_b and s.seam_type == "outline_outline" and "dart" in (iv.name or "")
    ]
    internal_darts = [
        (s, iv)
        for s, iv in zip(out.assembly.seams, out.context.seam_intervals)
        if s.panel_a == s.panel_b and s.seam_type == "inner_inner"
    ]
    assert len(boundary_darts) == 1
    assert len(internal_darts) == 1
    assert boundary_darts[0][1].fold == FoldSpec(angle=0, strength=5, is_turned=False)
    assert internal_darts[0][1].fold == FoldSpec(angle=0, strength=5, is_turned=False)

    # 2. Strict shell vs lining isolation (never cross-stitch lining_front <-> Bodice_Back etc.)
    for s in out.assembly.seams:
        pair = {s.panel_a, s.panel_b}
        assert pair not in (
            {"Lining_Front", "Bodice_Back"},
            {"Lining_Back", "Bodice_Front"},
            {"Lining_Front", "Skirt_Front"},
            {"Lining_Back", "Skirt_Back"},
            {"Lining_Front", "Collar"},
            {"Lining_Back", "Collar"},
        )

    # 3. No outer seam overlaps dart legs
    _assert_non_overlapping_outer_intervals(out.context)


def test_neuro_symbolic_obfuscated_roles_relies_on_neural_scores(tmp_path: Path):
    top_dxf = build_top_dxf(tmp_path / "obf_top.dxf")
    ing = ingest_pattern(top_dxf, garment_category="other")
    for idx, p in enumerate(ing.assembly.panels):
        p.name = f"X_{idx}"
        p.semantic_role = "other"
        p.side = "unknown"

    matcher = NeuralSeamMatcher()
    emitted = SeamMatcher().match_assembly(
        ing.assembly,
        ing.context,
        neural_matcher=matcher,
        seam_scorer_mode="onnx",
    )
    assert len(emitted) >= 6
    _assert_non_overlapping_outer_intervals(ing.context)


# ---------------------------------------------------------------------------
# 5. Active-Learning Feedback Retrain Orchestrator & Production Protection
# ---------------------------------------------------------------------------

def _record_sample_feedback(store: FeedbackStore, tmp_path: Path) -> None:
    top_dxf = build_top_dxf(tmp_path / "fb_top.dxf")
    ing_before = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing_before.assembly, ing_before.context)

    ing_after = ingest_pattern(top_dxf, garment_category="top")
    apply_semantics_and_matching(ing_after.assembly, ing_after.context)
    # Simulate designer removing one seam & flipping one seam direction
    if len(ing_after.assembly.seams) >= 2:
        flipped_id = ing_after.assembly.seams[0].seam_id
        ing_after.assembly.seams[0].direction_b = not ing_after.assembly.seams[0].direction_b
        for sip in ing_after.context.seam_intervals:
            if sip.seam_id == flipped_id:
                sip.second.direction = not sip.second.direction
                sip.second.start_param, sip.second.end_param = (
                    sip.second.end_param,
                    sip.second.start_param,
                )
                break
        removed_id = ing_after.assembly.seams[-1].seam_id
        ing_after.assembly.seams = ing_after.assembly.seams[:-1]
        ing_after.context.seam_intervals = [
            sip for sip in ing_after.context.seam_intervals if sip.seam_id != removed_id
        ]

    store.record_correction(
        ing_before.assembly,
        ing_after.assembly,
        ing_before.context,
        ing_after.context,
        source_name="fb_top.dxf",
        notes="test designer feedback",
    )


def test_retrain_from_feedback_isolated_export_and_production_protection(tmp_path: Path):
    fb_jsonl = tmp_path / "feedback" / "corrections.jsonl"

    # 1. Empty feedback store skips cleanly
    empty_res = retrain_from_feedback(
        feedback_jsonl_path=fb_jsonl,
        output_models_dir=tmp_path / "out_empty",
    )
    assert empty_res["status"] == "skipped"
    assert empty_res["reason"] == "no_feedback_pairs"

    # 2. Record realistic correction & verify panel-pair cyclic graph reconstruction
    store = FeedbackStore(fb_jsonl)
    _record_sample_feedback(store, tmp_path)
    records = store.load_records()
    assert len(records) == 1
    graphs = reconstruct_panel_pair_graphs_from_records(records)
    assert len(graphs) >= 2
    for g in graphs:
        assert g["va"].ndim == 2 and g["va"].shape[1] == 24
        assert g["vb"].ndim == 2 and g["vb"].shape[1] == 24
        assert g["gt"].shape == (g["va"].shape[0], g["vb"].shape[0])
        assert g["valid_pair"].shape == g["gt"].shape
        assert bool(np.any(g["valid_pair"]))

    # 3. Isolated export to tmp_path writes & validates seam_gnn.onnx cleanly
    iso_dir = tmp_path / "isolated_models"
    res_iso = retrain_from_feedback(
        feedback_jsonl_path=fb_jsonl,
        output_models_dir=iso_dir,
        epochs=2,
    )
    assert res_iso["status"] == "succeeded"
    assert res_iso["npz_stats"]["total_pairs"] > 0
    assert res_iso["num_graphs"] == len(graphs)
    iso_onnx = iso_dir / "seam_gnn.onnx"
    assert iso_onnx.is_file()
    sess = ort.InferenceSession(str(iso_onnx), providers=["CPUExecutionProvider"])
    out = sess.run(
        [sess.get_outputs()[0].name],
        {
            sess.get_inputs()[0].name: np.ones((4, 24), dtype=np.float32),
            sess.get_inputs()[1].name: np.ones((5, 24), dtype=np.float32),
        },
    )[0]
    assert out.shape == (4, 5)
    assert bool(np.all(np.isfinite(out)))

    # 4. Production protection: when output_models_dir is None and no seam_gnn.pt exists,
    #    seam_gnn.onnx is NEVER overwritten; writes to seam_gnn_feedback.onnx instead!
    fake_prod_dir = tmp_path / "prod_models"
    fake_prod_dir.mkdir(parents=True, exist_ok=True)
    prod_onnx = fake_prod_dir / "seam_gnn.onnx"
    sentinel_bytes = b"ORIGINAL_PRODUCTION_SEAM_GNN_ONNX_SENTINEL"
    prod_onnx.write_bytes(sentinel_bytes)
    orig_hash = hashlib.sha256(prod_onnx.read_bytes()).hexdigest()

    res_prot = retrain_from_feedback(
        feedback_jsonl_path=fb_jsonl,
        models_dir=fake_prod_dir,
        output_models_dir=None,
        epochs=2,
    )
    assert res_prot["status"] == "succeeded"
    assert res_prot["production_protected"] is True
    assert hashlib.sha256(prod_onnx.read_bytes()).hexdigest() == orig_hash
    assert (fake_prod_dir / "seam_gnn_feedback.onnx").is_file()

    # 5. Single-flight RetrainJobManager raises RetrainInProgressError when already running
    mgr = RetrainJobManager(
        feedback_jsonl_path=fb_jsonl,
        output_models_dir=tmp_path / "mgr_models",
    )
    gate = threading.Event()
    started = threading.Event()

    import core_engine.ml.retrain as retrain_mod

    orig_fn = retrain_mod.retrain_from_feedback

    def _slow_retrain(**kwargs):
        started.set()
        gate.wait(timeout=5.0)
        return orig_fn(**kwargs)

    retrain_mod.retrain_from_feedback = _slow_retrain
    try:
        j1 = mgr.start_job(mode="feedback", epochs=1, background=True)
        assert started.wait(timeout=3.0)
        with pytest.raises(RetrainInProgressError):
            mgr.start_job(mode="feedback", epochs=1, background=True)
        gate.set()
        for _ in range(100):
            cur = mgr.get_job(j1["job_id"])
            if cur and cur["status"] in ("succeeded", "failed", "skipped"):
                break
            time.sleep(0.05)
        assert mgr.get_job(j1["job_id"])["status"] == "succeeded"
    finally:
        retrain_mod.retrain_from_feedback = orig_fn
