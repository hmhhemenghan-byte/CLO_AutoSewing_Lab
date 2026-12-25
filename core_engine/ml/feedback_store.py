"""
Active-learning designer correction logger and Tier-2 ML training dataset
exporter (`FeedbackRecord`, `FeedbackStore`).
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import uuid

import numpy as np

from core_engine.geometry.curves import ContourParam, build_panel_contour
from core_engine.ir import (
    AssemblyContext,
    GarmentAssembly,
    PanelIR,
    SeamIntervalPair,
    SeamPair,
)

from .features_24d import (
    FEATURE_NAMES_24D,
    PAIR_FEATURE_NAMES,
    EdgeFeatureVector,
    build_pair_feature_matrix,
    extract_interval_features_24d,
)
from .neural_classifier import extract_assembly_panel_role_features

FEEDBACK_SCHEMA_VERSION = "1.0.0"

_EndpointKey = Tuple[str, int, Optional[int], Optional[Tuple[float, float]]]
_CanonicalSeamKey = Tuple[_EndpointKey, _EndpointKey]


@dataclass
class FeedbackRecord:
    """Lossless JSON-serializable record of a single designer correction session."""

    record_id: str
    timestamp_utc: str
    source_name: str
    notes: Optional[str] = None
    panel_edits: List[Dict[str, Any]] = field(default_factory=list)
    added_seams: List[Dict[str, Any]] = field(default_factory=list)
    removed_seams: List[Dict[str, Any]] = field(default_factory=list)
    flipped_seams: List[Dict[str, Any]] = field(default_factory=list)
    kept_seams: List[Dict[str, Any]] = field(default_factory=list)
    edge_features: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    labeled_pairs: List[Dict[str, Any]] = field(default_factory=list)
    panel_role_features: Dict[str, List[float]] = field(default_factory=dict)
    schema_version: str = FEEDBACK_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "timestamp_utc": self.timestamp_utc,
            "source_name": self.source_name,
            "notes": self.notes,
            "panel_edits": list(self.panel_edits),
            "added_seams": list(self.added_seams),
            "removed_seams": list(self.removed_seams),
            "flipped_seams": list(self.flipped_seams),
            "kept_seams": list(self.kept_seams),
            "edge_features": {
                pid: list(items) for pid, items in self.edge_features.items()
            },
            "labeled_pairs": list(self.labeled_pairs),
            "panel_role_features": {
                pid: [float(x) for x in vec]
                for pid, vec in self.panel_role_features.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FeedbackRecord":
        if not isinstance(raw, Mapping):
            raise ValueError(f"FeedbackRecord expects a mapping, got {type(raw).__name__}")
        record_id = raw.get("record_id")
        timestamp_utc = raw.get("timestamp_utc")
        source_name = raw.get("source_name")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("FeedbackRecord.record_id must be a non-empty string")
        if not isinstance(timestamp_utc, str) or not timestamp_utc:
            raise ValueError("FeedbackRecord.timestamp_utc must be a non-empty string")
        if not isinstance(source_name, str) or not source_name:
            raise ValueError("FeedbackRecord.source_name must be a non-empty string")

        notes = raw.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise ValueError("FeedbackRecord.notes must be a string or None")

        edge_features_raw = raw.get("edge_features", {})
        if not isinstance(edge_features_raw, Mapping):
            raise ValueError("FeedbackRecord.edge_features must be a mapping")

        # Validate every serialized edge feature vector on load
        validated_edges: Dict[str, List[Dict[str, Any]]] = {}
        for pid, items in edge_features_raw.items():
            if not isinstance(items, list):
                raise ValueError(f"FeedbackRecord.edge_features[{pid!r}] must be a list")
            validated_edges[str(pid)] = [EdgeFeatureVector.from_dict(it).to_dict() for it in items]

        prf_raw = raw.get("panel_role_features", {})
        if prf_raw is None:
            prf_raw = {}
        if not isinstance(prf_raw, Mapping):
            raise ValueError("FeedbackRecord.panel_role_features must be a mapping")
        validated_prf: Dict[str, List[float]] = {}
        for pid, vec in prf_raw.items():
            if not isinstance(vec, list):
                raise ValueError(f"FeedbackRecord.panel_role_features[{pid!r}] must be a list")
            validated_prf[str(pid)] = [float(x) for x in vec]

        return cls(
            schema_version=str(raw.get("schema_version", FEEDBACK_SCHEMA_VERSION)),
            record_id=record_id,
            timestamp_utc=timestamp_utc,
            source_name=source_name,
            notes=notes,
            panel_edits=list(raw.get("panel_edits", [])),
            added_seams=list(raw.get("added_seams", [])),
            removed_seams=list(raw.get("removed_seams", [])),
            flipped_seams=list(raw.get("flipped_seams", [])),
            kept_seams=list(raw.get("kept_seams", [])),
            edge_features=validated_edges,
            labeled_pairs=list(raw.get("labeled_pairs", [])),
            panel_role_features=validated_prf,
        )


def _endpoint_sort_tuple(ep: _EndpointKey) -> Tuple[str, int, int, float, float]:
    span = ep[3] if ep[3] is not None else (-1.0, -1.0)
    return (ep[0], ep[1], -1 if ep[2] is None else ep[2], span[0], span[1])


def _canonical_seam_representation(
    seam: SeamPair,
    sip: Optional[SeamIntervalPair] = None,
) -> Tuple[_CanonicalSeamKey, Tuple[bool, bool]]:
    """
    Canonicalize a `SeamPair` into an order-independent endpoint pair key and
    its aligned `(dir_first, dir_second)` tuple. When a companion
    `SeamIntervalPair` is present, its direction-invariant rounded parametric
    span is included so multiple sub-intervals on one segment never collide.
    """
    span_a: Optional[Tuple[float, float]] = None
    span_b: Optional[Tuple[float, float]] = None
    if sip is not None:
        if sip.first.panel_id == seam.panel_a:
            span_a = (
                round(min(sip.first.start_param, sip.first.end_param), 4),
                round(max(sip.first.start_param, sip.first.end_param), 4),
            )
        if sip.second.panel_id == seam.panel_b:
            span_b = (
                round(min(sip.second.start_param, sip.second.end_param), 4),
                round(max(sip.second.start_param, sip.second.end_param), 4),
            )

    ep_a: _EndpointKey = (seam.panel_a, int(seam.segment_a), seam.inner_shape_a, span_a)
    ep_b: _EndpointKey = (seam.panel_b, int(seam.segment_b), seam.inner_shape_b, span_b)
    if _endpoint_sort_tuple(ep_a) <= _endpoint_sort_tuple(ep_b):
        return ((ep_a, ep_b), (bool(seam.direction_a), bool(seam.direction_b)))
    return ((ep_b, ep_a), (bool(seam.direction_b), bool(seam.direction_a)))


def _diff_panels(
    before_assembly: GarmentAssembly,
    after_assembly: GarmentAssembly,
) -> List[Dict[str, Any]]:
    before_map: Dict[str, PanelIR] = {p.panel_id: p for p in before_assembly.panels}
    after_map: Dict[str, PanelIR] = {p.panel_id: p for p in after_assembly.panels}
    all_ids = sorted(set(before_map.keys()) | set(after_map.keys()))

    edits: List[Dict[str, Any]] = []
    for pid in all_ids:
        bp = before_map.get(pid)
        ap = after_map.get(pid)
        if bp is None and ap is not None:
            edits.append(
                {
                    "panel_id": pid,
                    "change_type": "panel_added",
                    "after_role": ap.semantic_role,
                    "after_side": ap.side,
                    "after_arrangement": ap.arrangement.to_dict() if ap.arrangement else None,
                }
            )
            continue
        if ap is None and bp is not None:
            edits.append(
                {
                    "panel_id": pid,
                    "change_type": "panel_removed",
                    "before_role": bp.semantic_role,
                    "before_side": bp.side,
                    "before_arrangement": bp.arrangement.to_dict() if bp.arrangement else None,
                }
            )
            continue

        assert bp is not None and ap is not None
        before_arr = bp.arrangement.to_dict() if bp.arrangement is not None else None
        after_arr = ap.arrangement.to_dict() if ap.arrangement is not None else None
        changed_fields: List[str] = []
        if bp.semantic_role != ap.semantic_role:
            changed_fields.append("semantic_role")
        if bp.side != ap.side:
            changed_fields.append("side")
        if before_arr != after_arr:
            changed_fields.append("arrangement")

        if changed_fields:
            edits.append(
                {
                    "panel_id": pid,
                    "change_type": "panel_modified",
                    "changed_fields": changed_fields,
                    "before_role": bp.semantic_role,
                    "after_role": ap.semantic_role,
                    "before_side": bp.side,
                    "after_side": ap.side,
                    "before_arrangement": before_arr,
                    "after_arrangement": after_arr,
                }
            )

    return edits


def _diff_seams(
    before_assembly: GarmentAssembly,
    after_assembly: GarmentAssembly,
    before_sip: Mapping[str, SeamIntervalPair],
    after_sip: Mapping[str, SeamIntervalPair],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """Return `(added_seams, removed_seams, flipped_seams, kept_seams)`."""
    before_by_key: Dict[_CanonicalSeamKey, Tuple[SeamPair, Tuple[bool, bool]]] = {}
    for s in before_assembly.seams:
        key, dirs = _canonical_seam_representation(s, before_sip.get(s.seam_id))
        before_by_key[key] = (s, dirs)

    after_by_key: Dict[_CanonicalSeamKey, Tuple[SeamPair, Tuple[bool, bool]]] = {}
    for s in after_assembly.seams:
        key, dirs = _canonical_seam_representation(s, after_sip.get(s.seam_id))
        after_by_key[key] = (s, dirs)

    added: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    flipped: List[Dict[str, Any]] = []
    kept: List[Dict[str, Any]] = []

    for key, (after_seam, after_dirs) in after_by_key.items():
        if key not in before_by_key:
            added.append(after_seam.to_dict())
        else:
            before_seam, before_dirs = before_by_key[key]
            if before_dirs != after_dirs:
                flipped.append(
                    {
                        "seam_id": after_seam.seam_id,
                        "before": before_seam.to_dict(),
                        "after": after_seam.to_dict(),
                        "before_directions": list(before_dirs),
                        "after_directions": list(after_dirs),
                    }
                )
            else:
                kept.append(after_seam.to_dict())

    for key, (before_seam, _before_dirs) in before_by_key.items():
        if key not in after_by_key:
            removed.append(before_seam.to_dict())

    return (added, removed, flipped, kept)


def _interval_overlap(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> float:
    return max(0.0, min(a_hi, b_hi) - max(a_lo, b_lo))


def _resolve_seam_endpoint_span(
    seam: SeamPair,
    is_first: bool,
    seam_interval_map: Mapping[str, SeamIntervalPair],
    contours: Mapping[str, ContourParam],
) -> Optional[Tuple[str, float, float]]:
    panel_id = seam.panel_a if is_first else seam.panel_b
    seg_idx = seam.segment_a if is_first else seam.segment_b

    sip = seam_interval_map.get(seam.seam_id)
    if sip is not None:
        iv = sip.first if is_first else sip.second
        if iv.panel_id == panel_id and not iv.is_internal:
            lo = min(iv.start_param, iv.end_param)
            hi = max(iv.start_param, iv.end_param)
            return (panel_id, lo, hi)

    contour = contours.get(panel_id)
    if contour is not None and seg_idx in contour.segment_param_ranges:
        s_p, e_p = contour.segment_param_range(seg_idx)
        return (panel_id, min(s_p, e_p), max(s_p, e_p))

    return None


def _match_interval_index(
    edges: Sequence[EdgeFeatureVector],
    target_lo: float,
    target_hi: float,
) -> Optional[int]:
    if not edges:
        return None
    best_idx: Optional[int] = None
    best_score = -1.0
    target_mid = 0.5 * (target_lo + target_hi)

    for edge in edges:
        e_lo = min(edge.start_param, edge.end_param)
        e_hi = max(edge.start_param, edge.end_param)
        ov = _interval_overlap(e_lo, e_hi, target_lo, target_hi)
        if ov > 1e-6:
            union = max(e_hi, target_hi) - min(e_lo, target_lo)
            score = ov / max(union, 1e-9)
        else:
            e_mid = 0.5 * (e_lo + e_hi)
            score = -abs(e_mid - target_mid)
        if score > best_score:
            best_score = score
            best_idx = edge.interval_index

    return best_idx


class FeedbackStore:
    """
    JSONL-backed active-learning store for designer corrections and `.npz`
    pairwise training dataset export.
    """

    def __init__(
        self,
        jsonl_path: Union[str, Path] = Path("data/feedback/corrections.jsonl"),
        *,
        max_contrastive_negatives_per_positive: int = 3,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.max_contrastive_negatives_per_positive = max(
            0, int(max_contrastive_negatives_per_positive)
        )

    def record_correction(
        self,
        before_assembly: GarmentAssembly,
        after_assembly: GarmentAssembly,
        before_context: Optional[AssemblyContext],
        after_context: Optional[AssemblyContext],
        *,
        source_name: str,
        notes: Optional[str] = None,
    ) -> FeedbackRecord:
        """
        Diff initial (`before_*`) vs human-corrected (`after_*`) garment assemblies,
        extract 24-D interval features, build positive/negative training pairs,
        and append one lossless JSON line to `self.jsonl_path`.
        """
        if not source_name or not isinstance(source_name, str):
            raise ValueError("source_name must be a non-empty string")

        before_assembly.validate()
        after_assembly.validate()
        b_ctx = before_context if before_context is not None else AssemblyContext()
        a_ctx = after_context if after_context is not None else AssemblyContext()

        before_sip = {sip.seam_id: sip for sip in b_ctx.seam_intervals}
        after_sip = {sip.seam_id: sip for sip in a_ctx.seam_intervals}

        panel_edits = _diff_panels(before_assembly, after_assembly)
        added_seams, removed_seams, flipped_seams, kept_seams = _diff_seams(
            before_assembly, after_assembly, before_sip, after_sip
        )

        # Build contours and 24-D features for all panels
        all_panels: Dict[str, Tuple[PanelIR, AssemblyContext]] = {}
        for p in before_assembly.panels:
            all_panels[p.panel_id] = (p, b_ctx)
        for p in after_assembly.panels:
            all_panels[p.panel_id] = (p, a_ctx)

        contours: Dict[str, ContourParam] = {}
        edge_vecs_by_panel: Dict[str, List[EdgeFeatureVector]] = {}
        serialized_edges: Dict[str, List[Dict[str, Any]]] = {}

        for pid in sorted(all_panels.keys()):
            panel, ctx = all_panels[pid]
            spans = ctx.panel_curves.get(pid)
            contours[pid] = build_panel_contour(panel, spans)
            vecs = extract_interval_features_24d(panel, ctx)
            edge_vecs_by_panel[pid] = vecs
            serialized_edges[pid] = [v.to_dict() for v in vecs]

        labeled_pairs: List[Dict[str, Any]] = []
        positive_edge_keys: Set[Tuple[Tuple[str, int], Tuple[str, int]]] = set()
        seen_pair_keys: Set[Tuple[Tuple[str, int], Tuple[str, int]]] = set()

        def _register_seam_pair(
            seam_obj: SeamPair,
            sip_map: Mapping[str, SeamIntervalPair],
            label: int,
            origin: str,
        ) -> None:
            if seam_obj.seam_type != "outline_outline":
                return
            span_a = _resolve_seam_endpoint_span(seam_obj, True, sip_map, contours)
            span_b = _resolve_seam_endpoint_span(seam_obj, False, sip_map, contours)
            if span_a is None or span_b is None:
                return
            pid_a, lo_a, hi_a = span_a
            pid_b, lo_b, hi_b = span_b
            iv_a = _match_interval_index(edge_vecs_by_panel.get(pid_a, []), lo_a, hi_a)
            iv_b = _match_interval_index(edge_vecs_by_panel.get(pid_b, []), lo_b, hi_b)
            if iv_a is None or iv_b is None:
                return
            ea_key = (pid_a, iv_a)
            eb_key = (pid_b, iv_b)
            canon = (ea_key, eb_key) if ea_key <= eb_key else (eb_key, ea_key)
            if canon in seen_pair_keys:
                return
            seen_pair_keys.add(canon)
            if label == 1:
                positive_edge_keys.add(canon)
            labeled_pairs.append(
                {
                    "panel_a": pid_a,
                    "interval_a": int(iv_a),
                    "panel_b": pid_b,
                    "interval_b": int(iv_b),
                    "label": int(label),
                    "origin": origin,
                    "seam_id": seam_obj.seam_id,
                }
            )

        # Positive labels from human-validated after_assembly seams
        after_seam_by_id = {s.seam_id: s for s in after_assembly.seams}
        before_seam_by_id = {s.seam_id: s for s in before_assembly.seams}

        for item in added_seams:
            s = after_seam_by_id.get(item["seam_id"], SeamPair.from_dict(item))
            _register_seam_pair(s, after_sip, 1, "added")
        for item in flipped_seams:
            s = SeamPair.from_dict(item["after"])
            _register_seam_pair(s, after_sip, 1, "flipped")
        for item in kept_seams:
            s = after_seam_by_id.get(item["seam_id"], SeamPair.from_dict(item))
            _register_seam_pair(s, after_sip, 1, "kept")

        # Hard negatives from designer-deleted seams
        for item in removed_seams:
            s = before_seam_by_id.get(item["seam_id"], SeamPair.from_dict(item))
            _register_seam_pair(s, before_sip, 0, "removed")

        # Contrastive negatives: deterministic non-sewn inter-panel edge pairs
        # Only generated when the garment has at least 1 supervised seam label
        # (so role-only feedback records without seams do not fabricate negative seams).
        num_pos = sum(1 for lp in labeled_pairs if lp["label"] == 1)
        num_hard_neg = sum(1 for lp in labeled_pairs if lp["label"] == 0)
        if num_pos > 0 or num_hard_neg > 0:
            target_neg = max(1, num_pos) * self.max_contrastive_negatives_per_positive
            needed_contrastive = max(0, target_neg - num_hard_neg)
        else:
            needed_contrastive = 0

        if needed_contrastive > 0:
            panel_ids = sorted(edge_vecs_by_panel.keys())
            added_neg = 0
            for idx_a in range(len(panel_ids)):
                if added_neg >= needed_contrastive:
                    break
                pid_a = panel_ids[idx_a]
                for idx_b in range(idx_a + 1, len(panel_ids)):
                    if added_neg >= needed_contrastive:
                        break
                    pid_b = panel_ids[idx_b]
                    for ea in edge_vecs_by_panel[pid_a]:
                        if added_neg >= needed_contrastive:
                            break
                        for eb in edge_vecs_by_panel[pid_b]:
                            if added_neg >= needed_contrastive:
                                break
                            ea_key = (pid_a, ea.interval_index)
                            eb_key = (pid_b, eb.interval_index)
                            canon = (ea_key, eb_key) if ea_key <= eb_key else (eb_key, ea_key)
                            if canon in positive_edge_keys or canon in seen_pair_keys:
                                continue
                            seen_pair_keys.add(canon)
                            labeled_pairs.append(
                                {
                                    "panel_a": pid_a,
                                    "interval_a": int(ea.interval_index),
                                    "panel_b": pid_b,
                                    "interval_b": int(eb.interval_index),
                                    "label": 0,
                                    "origin": "contrastive_unmatched",
                                    "seam_id": None,
                                }
                            )
                            added_neg += 1

        role_feat_matrix = extract_assembly_panel_role_features(after_assembly, a_ctx)
        panel_role_features: Dict[str, List[float]] = {
            panel.panel_id: [float(x) for x in role_feat_matrix[idx]]
            for idx, panel in enumerate(after_assembly.panels)
            if idx < len(role_feat_matrix)
        }

        record = FeedbackRecord(
            record_id=uuid.uuid4().hex,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            source_name=source_name,
            notes=notes,
            panel_edits=panel_edits,
            added_seams=added_seams,
            removed_seams=removed_seams,
            flipped_seams=flipped_seams,
            kept_seams=kept_seams,
            edge_features=serialized_edges,
            labeled_pairs=labeled_pairs,
            panel_role_features=panel_role_features,
        )

        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        return record

    def load_records(self) -> List[FeedbackRecord]:
        """Load and validate all `FeedbackRecord` entries from `self.jsonl_path`."""
        if not self.jsonl_path.is_file():
            return []

        records: List[FeedbackRecord] = []
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON in {self.jsonl_path} at line {line_no}: {exc}"
                    ) from exc
                records.append(FeedbackRecord.from_dict(data))
        return records

    def export_training_npz(self, output_npz_path: Union[str, Path]) -> Dict[str, int]:
        """
        Export all logged positive/negative seam pairs as a compressed `.npz`
        dataset containing:
        - `X_pairs`: float32 `(N, D_pair)` pairwise compatibility features
        - `X_edge_a`: float32 `(N, 24)` edge A 24-D geometric features
        - `X_edge_b`: float32 `(N, 24)` edge B 24-D geometric features
        - `y_labels`: int64 `(N,)` binary labels (`1` = true seam, `0` = non-seam)
        - `feature_names_24d`: `(24,)` string array
        - `pair_feature_names`: `(D_pair,)` string array
        """
        records = self.load_records()
        out_path = Path(output_npz_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        pair_rows: List[np.ndarray] = []
        edge_a_rows: List[np.ndarray] = []
        edge_b_rows: List[np.ndarray] = []
        labels: List[int] = []

        for rec in records:
            edge_lookup: Dict[Tuple[str, int], EdgeFeatureVector] = {}
            for pid, items in rec.edge_features.items():
                for item in items:
                    efv = EdgeFeatureVector.from_dict(item)
                    edge_lookup[(pid, efv.interval_index)] = efv

            for lp in rec.labeled_pairs:
                key_a = (str(lp["panel_a"]), int(lp["interval_a"]))
                key_b = (str(lp["panel_b"]), int(lp["interval_b"]))
                ea = edge_lookup.get(key_a)
                eb = edge_lookup.get(key_b)
                if ea is None or eb is None:
                    continue
                pair_vec = build_pair_feature_matrix([ea], [eb])[0, 0]
                pair_rows.append(pair_vec.astype(np.float32))
                edge_a_rows.append(ea.vector.astype(np.float32))
                edge_b_rows.append(eb.vector.astype(np.float32))
                labels.append(1 if int(lp["label"]) != 0 else 0)

        d_pair = len(PAIR_FEATURE_NAMES)
        d_edge = len(FEATURE_NAMES_24D)

        if pair_rows:
            x_pairs = np.stack(pair_rows, axis=0).astype(np.float32)
            x_edge_a = np.stack(edge_a_rows, axis=0).astype(np.float32)
            x_edge_b = np.stack(edge_b_rows, axis=0).astype(np.float32)
            y_labels = np.asarray(labels, dtype=np.int64)
        else:
            x_pairs = np.zeros((0, d_pair), dtype=np.float32)
            x_edge_a = np.zeros((0, d_edge), dtype=np.float32)
            x_edge_b = np.zeros((0, d_edge), dtype=np.float32)
            y_labels = np.zeros((0,), dtype=np.int64)

        np.savez_compressed(
            out_path,
            X_pairs=x_pairs,
            X_edge_a=x_edge_a,
            X_edge_b=x_edge_b,
            y_labels=y_labels,
            feature_names_24d=np.asarray(FEATURE_NAMES_24D),
            pair_feature_names=np.asarray(PAIR_FEATURE_NAMES),
        )

        pos_count = int(np.sum(y_labels == 1))
        neg_count = int(np.sum(y_labels == 0))
        return {
            "num_records": len(records),
            "total_pairs": int(len(y_labels)),
            "positive_pairs": pos_count,
            "negative_pairs": neg_count,
            "feature_dim": d_pair,
        }
