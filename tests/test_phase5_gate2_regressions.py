"""
Gate 2 Challenge regression tests for reproducible bugs in Phase 5 R2:
  1. `predict_neural_split_points` overflows `composite_iv.end_param` on tiny
     intervals (`span < K * 1e-5`).
  2. `_match_neuro_symbolic` Phase A emits invalid self-seams on 2-piece
     waistbands (`wb_front` <-> `wb_front`, `wb_back` <-> `wb_back`) instead of
     stitching `wb_front` <-> `wb_back` when multiple waistband panels exist.
"""

from __future__ import annotations

import copy

from core_engine.geometry.curves import build_panel_contour
from core_engine.geometry.features import extract_panel_anchors
from core_engine.geometry.segmentation import (
    BoundaryInterval,
    predict_neural_split_points,
)
from core_engine.ir import (
    AssemblyContext,
    EdgeSegment,
    PanelIR,
    Vertex2D,
)
from core_engine.ml.neural_matcher import NeuralSeamMatcher
from core_engine.ml.train.gcd_loader import (
    DEFAULT_GCD_DATASET_PATH,
    load_gcd_specs_jsonl,
)
from core_engine.semantics import SeamMatcher, apply_semantics_and_matching


def test_predict_neural_split_points_tiny_interval_stays_within_bounds() -> None:
    panel = PanelIR(
        panel_id="tiny_panel",
        name="tiny_panel",
        semantic_role="sleeve_left",
        side="left",
        vertices=[
            Vertex2D(0.0, 0.0),
            Vertex2D(200.0, 0.0),
            Vertex2D(200.0, 100.0),
            Vertex2D(0.0, 100.0),
        ],
        segments=[
            EdgeSegment(0, 0, 1, 200.0),
            EdgeSegment(1, 1, 2, 100.0),
            EdgeSegment(2, 2, 3, 200.0),
            EdgeSegment(3, 3, 0, 100.0),
        ],
    )
    contour = build_panel_contour(panel)
    anchors = extract_panel_anchors(panel, AssemblyContext())

    tiny_iv = BoundaryInterval(
        panel_id="tiny_panel",
        start_param=0.10,
        end_param=0.10002,
        length_mm=contour.interval_length_mm(0.10, 0.10002),
        mean_curvature=0.0,
        is_closed_loop=False,
    )
    targets = [
        BoundaryInterval(f"t{i}", 0.0, 0.2, length_mm=50.0, mean_curvature=0.0)
        for i in range(4)
    ]

    subs = predict_neural_split_points(
        tiny_iv,
        targets,
        contour,
        anchors,
        pair_score_fn=lambda _a, _b: 0.5,
    )
    assert len(subs) >= 1
    for sub in subs:
        assert not sub.wraps_origin
        assert sub.start_param >= tiny_iv.start_param - 1e-9
        assert sub.end_param <= tiny_iv.end_param + 1e-9, (
            f"Split sub-interval {sub.start_param}..{sub.end_param} exceeded "
            f"composite_iv.end_param={tiny_iv.end_param}"
        )


def test_neuro_symbolic_two_piece_waistband_does_not_self_stitch() -> None:
    if not DEFAULT_GCD_DATASET_PATH.is_file():
        return

    samples = load_gcd_specs_jsonl(DEFAULT_GCD_DATASET_PATH, max_samples=10)
    two_wb_samples = [
        s
        for s in samples
        if sum(1 for p in s.assembly.panels if p.semantic_role == "waistband") >= 2
    ]
    assert len(two_wb_samples) >= 1, "Expected 2-piece waistband samples in gcd_specs.jsonl"

    matcher = NeuralSeamMatcher()
    all_self_seams = []
    for sample in two_wb_samples:
        asm = copy.deepcopy(sample.assembly)
        ctx = copy.deepcopy(sample.context)
        apply_semantics_and_matching(asm, ctx, run_seam_matching=False)
        SeamMatcher().match_assembly(
            asm,
            ctx,
            neural_matcher=matcher,
            seam_scorer_mode="onnx",
        )

        wb_ids = {p.panel_id for p in asm.panels if p.semantic_role == "waistband"}
        wb_self_seams = [
            (sample.garment_id, sip.seam_id, sip.first.panel_id)
            for sip in ctx.seam_intervals
            if sip.first.panel_id in wb_ids and sip.first.panel_id == sip.second.panel_id
        ]
        all_self_seams.extend(wb_self_seams)

    assert all_self_seams == [], (
        f"Multi-panel waistband should not emit self-seams, got: {all_self_seams}"
    )
