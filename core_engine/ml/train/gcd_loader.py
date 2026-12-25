"""
GarmentCodeData v2 `_specification.json` loader, Hugging Face Parquet HTTP-range
streamer, canonical CLO panel-role mapper, parametric multi-category garment
generator, and training sample extractor (`core_engine.ml.train.gcd_loader`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import random
import re
import struct
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import urllib.request

import numpy as np

from core_engine.geometry.curves import build_panel_contour, sample_curve_span
from core_engine.geometry.segmentation import BoundaryInterval
from core_engine.ir import (
    AssemblyContext,
    AssemblyMetadata,
    CurveSpan,
    EdgeSegment,
    GarmentAssembly,
    InternalShape2D,
    Notch2D,
    PanelIR,
    SeamPair,
    Vertex2D,
)
from core_engine.ml.features_24d import (
    EdgeFeatureVector,
    extract_interval_features_24d,
)
from core_engine.ml.neural_classifier import (
    CANONICAL_PANEL_ROLES,
    ROLE_TO_INDEX,
    extract_assembly_panel_role_features,
)

DEFAULT_GCD_DATASET_PATH: Path = (
    Path(__file__).resolve().parents[3] / "data" / "datasets" / "gcd_specs.jsonl"
)

HF_GCD_PARQUET_BASE_URL = (
    "https://huggingface.co/datasets/chibifire/datasource-garmentcodedata-v2-parquet"
    "/resolve/main/default_body"
)


@dataclass
class ParsedGarmentSample:
    """Parsed garment assembly paired with ground-truth seam & role supervision."""

    garment_id: str
    source: str  # "garmentcodedata_v2" | "parametric_clo"
    assembly: GarmentAssembly
    context: AssemblyContext
    panel_roles: Dict[str, str]
    # Ground-truth stitches as (panel_a, edge_idx_a, panel_b, edge_idx_b)
    stitches: List[Tuple[str, int, str, int]]
    # Pre-extracted per-panel edge features and panel role descriptors (populated lazily)
    edge_features: Dict[str, List[EdgeFeatureVector]] = field(default_factory=dict)
    panel_role_matrix: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Seekable HTTP Range Reader for remote Parquet metadata / column-pruned reads
# ---------------------------------------------------------------------------

class HttpRangeFile(io.RawIOBase):
    """
    Minimal seekable read-only file-like object backed by HTTP `Range` requests
    so `pyarrow.parquet.ParquetFile` can read Parquet footers and selected
    columns/row-groups without downloading the entire multi-GB file to disk.
    """

    def __init__(self, url: str, *, timeout: int = 60, chunk_cache_bytes: int = 262144) -> None:
        self.url = url
        self.timeout = int(timeout)
        self._pos = 0
        self._size = self._probe_size()
        self._cache_start = 0
        self._cache_data = b""
        self._chunk_cache_bytes = max(65536, int(chunk_cache_bytes))

    def _probe_size(self) -> int:
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.url,
                    method="HEAD",
                    headers={"User-Agent": "CLO_AutoSewing_Lab/0.4"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    cl = resp.headers.get("Content-Length")
                    if cl is not None:
                        return int(cl)
                req = urllib.request.Request(
                    self.url,
                    headers={"Range": "bytes=0-0", "User-Agent": "CLO_AutoSewing_Lab/0.4"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        return int(cr.rsplit("/", 1)[-1])
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Could not determine remote file size for {self.url}: {last_exc}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self._size, int(new_pos)))
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={
                        "Range": f"bytes={start}-{end_inclusive}",
                        "User-Agent": "CLO_AutoSewing_Lab/0.4",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Range fetch failed for {self.url} [{start}-{end_inclusive}]: {last_exc}")

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            if size == 0:
                return b""
            end = min(self._size - 1, self._pos + size - 1)

        # Serve from small sliding cache if completely covered
        cache_end = self._cache_start + len(self._cache_data)
        if self._pos >= self._cache_start and (end + 1) <= cache_end:
            rel_s = self._pos - self._cache_start
            rel_e = rel_s + (end - self._pos + 1)
            out = self._cache_data[rel_s:rel_e]
            self._pos = end + 1
            return out

        want_len = end - self._pos + 1
        fetch_end = end
        if want_len < self._chunk_cache_bytes:
            fetch_end = min(self._size - 1, self._pos + self._chunk_cache_bytes - 1)

        buf = self._fetch_range(self._pos, fetch_end)
        self._cache_start = self._pos
        self._cache_data = buf
        out = buf[:want_len]
        self._pos += len(out)
        return out

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


# ---------------------------------------------------------------------------
# GarmentCodeData v2 Panel Role Mapping
# ---------------------------------------------------------------------------

def _tokenize_panel_name(name: str) -> List[str]:
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", cleaned) if t]


def map_gcd_panel_to_canonical_role(
    panel_name: str,
    *,
    translation: Optional[Sequence[float]] = None,
    label: Optional[str] = None,
    all_panel_names: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """
    Map a GarmentCodeData v2 panel name + 3D translation `[tx, ty, tz]` + label
    to `(canonical_role, side)` where `canonical_role in CANONICAL_PANEL_ROLES`.

    Note: GarmentCodeData's `label` field is a coarse body-region tag (`"body"`,
    `"leg"`, `"arm"`) shared by skirts and pants alike, so `panel_name` always
    takes priority and `label` is only consulted as a final fallback.
    """
    low = panel_name.strip().lower()
    tokens = _tokenize_panel_name(panel_name)
    tok_set = set(tokens)
    label_low = (label or "").strip().lower()

    tx = float(translation[0]) if translation and len(translation) >= 1 else 0.0
    ty = float(translation[1]) if translation and len(translation) >= 2 else 0.0
    tz = float(translation[2]) if translation and len(translation) >= 3 else 0.0

    # Side hints from panel name first, then 3D translation X (+X = left, -X = right)
    has_left = (
        bool(tok_set & {"left", "l", "lt", "lfront", "lback", "lsleeve", "lcuff"})
        or low.startswith("l_")
        or "_l_" in low
        or low.endswith("_l")
        or bool(re.match(r"^l(front|back|sleeve|cuff|pant|leg)", low))
    )
    has_right = (
        bool(tok_set & {"right", "r", "rt", "rfront", "rback", "rsleeve", "rcuff"})
        or low.startswith("r_")
        or "_r_" in low
        or low.endswith("_r")
        or bool(re.match(r"^r(front|back|sleeve|cuff|pant|leg)", low))
    )
    if has_left and not has_right:
        side = "left"
    elif has_right and not has_left:
        side = "right"
    elif abs(tx) > 1.0:
        side = "left" if tx > 0.0 else "right"
    else:
        side = "center"

    # Front / back hints from panel name first, then 3D translation Z (+Z = front, -Z = back)
    has_front = (
        bool(tok_set & {"front", "f", "fr", "ftorso", "lfront", "rfront"})
        or "_f_" in low
        or low.endswith("_f")
        or "front" in low
    )
    has_back = (
        bool(tok_set & {"back", "b", "bk", "btorso", "lback", "rback"})
        or "_b_" in low
        or low.endswith("_b")
        or "back" in low
    )
    if has_front and not has_back:
        fb = "front"
    elif has_back and not has_front:
        fb = "back"
    elif abs(tz) > 0.5:
        fb = "front" if tz >= 0.0 else "back"
    else:
        fb = "front"

    # 1. Hoods / pockets / straps / pant ankle ruffles -> other (keep collar & cuff clean)
    if any(k in low for k in ("hood", "pocket", "strap", "loop")):
        return ("other", side)
    if "cuff" in low and ("pant" in low or "skirt" in low):
        return ("other", side)

    # 2. Sleeve cuffs
    if "cuff" in low or "wristband" in low:
        lr = side if side in ("left", "right") else ("left" if tx >= 0 else "right")
        return (f"cuff_{lr}", lr)

    # 3. Collar / Lapel / Neckband / Stand
    if any(k in low for k in ("collar", "lapel", "neck", "turtleneck", "stand")):
        return ("collar", "center")

    # 4. Waistband / Belt
    if any(k in low for k in ("waistband", "belt", "wb_", "_wb")) or low in ("wb", "wb_front", "wb_back"):
        return ("waistband", "center")

    # 5. Sleeves
    if any(k in low for k in ("sleeve", "slv", "sl_", "arm")):
        lr = side if side in ("left", "right") else ("left" if tx >= 0 else "right")
        return (f"sleeve_{lr}", lr)

    # 6. Skirts (check before pants so `skirt_front` w/ label="leg" stays skirt!)
    if any(k in low for k in ("skirt", "godet", "flare", "pencil", "sun", "tier", "sk_")):
        return (f"skirt_{fb}", "center")

    # 7. Pants / Trousers / Legs
    if (
        any(k in low for k in ("pant", "trouser", "leg", "short", "jean"))
        or bool(re.match(r"^[lr](front|back)$", low))
    ):
        lr = side if side in ("left", "right") else ("left" if tx >= 0 else "right")
        return (f"pant_{fb}_{lr}", lr)

    # 8. Bodice / Torso / Top / Shirt / Jacket / Coat / Upper
    if any(k in low for k in ("bodice", "torso", "ftorso", "btorso", "top", "shirt", "jacket", "coat", "vest", "up_", "upper", "chest")):
        return (f"bodice_{fb}", "center")

    # 9. Generic `front` / `back` disambiguated by label & assembly context
    if label_low == "arm":
        lr = side if side in ("left", "right") else ("left" if tx >= 0 else "right")
        return (f"sleeve_{lr}", lr)
    if has_front or has_back:
        all_low = " ".join((n.lower() for n in (all_panel_names or ())))
        if label_low == "leg" or ("skirt" in all_low and not any(k in all_low for k in ("bodice", "torso", "top", "sleeve"))):
            return (f"skirt_{fb}", "center")
        if ty > 0.0 and ty < 80.0 and not any(k in all_low for k in ("sleeve", "collar", "bodice", "torso")):
            return (f"skirt_{fb}", "center")
        return (f"bodice_{fb}", "center")

    return ("other", side)


# ---------------------------------------------------------------------------
# GarmentCodeData v2 `_specification.json` Geometry Parser
# ---------------------------------------------------------------------------

def _rel_to_abs_2d(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    rel: Sequence[float],
) -> Tuple[float, float]:
    """Convert GarmentCodeData relative curvature `[t, h]` to absolute 2D coordinates."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    t = float(rel[0])
    h = float(rel[1])
    # Perpendicular vector rotated 90 deg CCW: (-dy, dx)
    cx = p0[0] + t * dx - h * dy
    cy = p0[1] + t * dy + h * dx
    return (cx, cy)


def _sample_gcd_circle_arc(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    radius: float,
    large_arc: bool,
    right: bool,
    samples: int = 17,
) -> List[Tuple[float, float]]:
    """Sample a circular arc between `p0` and `p1` (SVG/GarmentCode circle convention)."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    chord = math.hypot(dx, dy)
    if chord <= 1e-6:
        return [p0, p1]
    r = max(abs(float(radius)), 0.5 * chord + 1e-4)
    mid_x = 0.5 * (p0[0] + p1[0])
    mid_y = 0.5 * (p0[1] + p1[1])
    h = math.sqrt(max(0.0, r * r - 0.25 * chord * chord))
    # Unit normal perpendicular to p0->p1
    nx = -dy / chord
    ny = dx / chord

    # Two candidate circle centers
    c1 = (mid_x + h * nx, mid_y + h * ny)
    c2 = (mid_x - h * nx, mid_y - h * ny)

    def _arc_points(center: Tuple[float, float], ccw: bool) -> Tuple[List[Tuple[float, float]], float]:
        a0 = math.atan2(p0[1] - center[1], p0[0] - center[0])
        a1 = math.atan2(p1[1] - center[1], p1[0] - center[0])
        if ccw:
            sweep = (a1 - a0) % (2.0 * math.pi)
        else:
            sweep = -((a0 - a1) % (2.0 * math.pi))
        angles = np.linspace(a0, a0 + sweep, max(3, int(samples)))
        pts = [
            (center[0] + r * math.cos(float(a)), center[1] + r * math.sin(float(a)))
            for a in angles
        ]
        pts[0] = p0
        pts[-1] = p1
        return pts, abs(sweep)

    # Choose center & sweep matching (large_arc, right)
    ccw = not bool(right)
    pts1, sw1 = _arc_points(c1, ccw)
    pts2, sw2 = _arc_points(c2, ccw)
    if bool(large_arc):
        return pts1 if sw1 >= sw2 else pts2
    return pts1 if sw1 <= sw2 else pts2


def _build_gcd_curve_span(
    seg_idx: int,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    curvature: Any,
    *,
    curvature_coords: str,
    scale_to_mm: float,
) -> CurveSpan:
    if curvature is None:
        return CurveSpan(seg_idx, "straight", [p0, p1])

    is_rel = str(curvature_coords).lower() == "relative"

    # Legacy GarmentCode quadratic format: [cx, cy]
    if isinstance(curvature, (list, tuple)) and len(curvature) == 2 and all(
        isinstance(v, (int, float)) for v in curvature
    ):
        ctrl = (
            _rel_to_abs_2d(p0, p1, curvature)
            if is_rel
            else (float(curvature[0]) * scale_to_mm, float(curvature[1]) * scale_to_mm)
        )
        return CurveSpan(seg_idx, "bezier", [p0, ctrl, p1])

    # GarmentCodeData v2 dict format: {"type": "quadratic"|"cubic"|"circle", "params": ...}
    if isinstance(curvature, Mapping):
        ctype = str(curvature.get("type", "")).lower()
        params = curvature.get("params")
        if ctype == "quadratic" and isinstance(params, (list, tuple)):
            # params can be [cx, cy] or [[cx, cy]]
            pt = params[0] if (len(params) == 1 and isinstance(params[0], (list, tuple))) else params
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                ctrl = (
                    _rel_to_abs_2d(p0, p1, pt)
                    if is_rel
                    else (float(pt[0]) * scale_to_mm, float(pt[1]) * scale_to_mm)
                )
                return CurveSpan(seg_idx, "bezier", [p0, ctrl, p1])
        elif ctype == "cubic" and isinstance(params, (list, tuple)) and len(params) >= 2:
            c1_raw, c2_raw = params[0], params[1]
            if isinstance(c1_raw, (list, tuple)) and isinstance(c2_raw, (list, tuple)):
                c1 = (
                    _rel_to_abs_2d(p0, p1, c1_raw)
                    if is_rel
                    else (float(c1_raw[0]) * scale_to_mm, float(c1_raw[1]) * scale_to_mm)
                )
                c2 = (
                    _rel_to_abs_2d(p0, p1, c2_raw)
                    if is_rel
                    else (float(c2_raw[0]) * scale_to_mm, float(c2_raw[1]) * scale_to_mm)
                )
                return CurveSpan(seg_idx, "bezier", [p0, c1, c2, p1])
        elif ctype == "circle" and isinstance(params, (list, tuple)) and len(params) >= 3:
            radius_raw = float(params[0])
            large_arc = bool(params[1])
            right = bool(params[2])
            radius_mm = radius_raw * scale_to_mm
            arc_pts = _sample_gcd_circle_arc(p0, p1, radius_mm, large_arc, right, samples=17)
            return CurveSpan(seg_idx, "polyline", arc_pts)

    return CurveSpan(seg_idx, "straight", [p0, p1])


def _infer_category_from_panel_roles(roles: Iterable[str]) -> str:
    rset = set(roles)
    if any(r.startswith("pant_") for r in rset):
        return "bottom"
    has_top = any(r.startswith("bodice_") or r.startswith("sleeve_") for r in rset)
    has_skirt = any(r.startswith("skirt_") for r in rset)
    if has_top and has_skirt:
        return "dress"
    if has_skirt:
        return "bottom"
    if has_top or "collar" in rset or "cuff_left" in rset or "cuff_right" in rset:
        return "top"
    return "other"


def parse_gcd_specification(
    spec_data: Union[Mapping[str, Any], str, bytes],
    *,
    garment_id: str = "gcd_sample",
    source: str = "garmentcodedata_v2",
) -> Optional[ParsedGarmentSample]:
    """
    Parse a GarmentCodeData v2 `_specification.json` object into a validated
    `(GarmentAssembly, AssemblyContext)` plus exact edge-level stitches and
    canonical CLO panel role labels.
    """
    if isinstance(spec_data, (bytes, bytearray)):
        spec = json.loads(spec_data.decode("utf-8"))
    elif isinstance(spec_data, str):
        spec = json.loads(spec_data)
    else:
        spec = spec_data

    if not isinstance(spec, Mapping):
        return None
    pattern = spec.get("pattern")
    if not isinstance(pattern, Mapping):
        return None
    raw_panels = pattern.get("panels")
    if not isinstance(raw_panels, Mapping) or not raw_panels:
        return None

    props = spec.get("properties") if isinstance(spec.get("properties"), Mapping) else {}
    units_in_meter = float(props.get("units_in_meter", 100.0) or 100.0)
    scale_to_mm = 1000.0 / max(units_in_meter, 1e-6)  # default 10.0 (cm -> mm)
    curvature_coords = str(props.get("curvature_coords", "relative") or "relative")

    panel_order = pattern.get("panel_order")
    if isinstance(panel_order, list) and panel_order:
        ordered_names = [str(n) for n in panel_order if str(n) in raw_panels]
        for k in raw_panels.keys():
            if str(k) not in ordered_names:
                ordered_names.append(str(k))
    else:
        ordered_names = [str(k) for k in raw_panels.keys()]

    panels: List[PanelIR] = []
    panel_curves: Dict[str, List[CurveSpan]] = {}
    panel_roles: Dict[str, str] = {}
    valid_edge_counts: Dict[str, int] = {}

    for pname in ordered_names:
        pdata = raw_panels.get(pname)
        if not isinstance(pdata, Mapping):
            continue
        raw_verts = pdata.get("vertices")
        raw_edges = pdata.get("edges")
        if not isinstance(raw_verts, list) or not isinstance(raw_edges, list):
            continue
        if len(raw_verts) < 3 or len(raw_edges) < 3:
            continue

        verts_mm: List[Tuple[float, float]] = []
        ok_verts = True
        for v in raw_verts:
            if not isinstance(v, (list, tuple)) or len(v) < 2:
                ok_verts = False
                break
            vx, vy = float(v[0]) * scale_to_mm, float(v[1]) * scale_to_mm
            if not (math.isfinite(vx) and math.isfinite(vy)):
                ok_verts = False
                break
            verts_mm.append((vx, vy))
        if not ok_verts:
            continue

        vertices = [Vertex2D(x=x, y=y, vertex_type=0) for x, y in verts_mm]
        segments: List[EdgeSegment] = []
        spans: List[CurveSpan] = []

        ok_edges = True
        for e_idx, edge in enumerate(raw_edges):
            if not isinstance(edge, Mapping):
                ok_edges = False
                break
            ep = edge.get("endpoints")
            if not isinstance(ep, (list, tuple)) or len(ep) < 2:
                ok_edges = False
                break
            v0, v1 = int(ep[0]), int(ep[1])
            if not (0 <= v0 < len(verts_mm) and 0 <= v1 < len(verts_mm)):
                ok_edges = False
                break
            p0, p1 = verts_mm[v0], verts_mm[v1]
            span = _build_gcd_curve_span(
                e_idx,
                p0,
                p1,
                edge.get("curvature"),
                curvature_coords=curvature_coords,
                scale_to_mm=scale_to_mm,
            )
            sampled = sample_curve_span(span, samples_per_span=16)
            if len(sampled) >= 2:
                diffs = np.diff(sampled, axis=0)
                arc_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            else:
                arc_len = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))

            spans.append(span)
            segments.append(
                EdgeSegment(
                    segment_index=e_idx,
                    start_vertex=v0,
                    end_vertex=v1,
                    arc_length_mm=max(0.0, arc_len),
                )
            )
        if not ok_edges or not segments:
            continue

        role, side = map_gcd_panel_to_canonical_role(
            pname,
            translation=pdata.get("translation"),
            label=pdata.get("label"),
            all_panel_names=ordered_names,
        )
        panel_ir = PanelIR(
            panel_id=pname,
            name=pname,
            semantic_role=role,
            side=side,
            vertices=vertices,
            segments=segments,
        )
        panels.append(panel_ir)
        panel_curves[pname] = spans
        panel_roles[pname] = role
        valid_edge_counts[pname] = len(segments)

    if len(panels) < 1:
        return None

    # Parse ground-truth stitches
    stitches: List[Tuple[str, int, str, int]] = []
    seams: List[SeamPair] = []
    raw_stitches = pattern.get("stitches") or []
    seam_idx = 0
    for st in raw_stitches:
        if not isinstance(st, (list, tuple)) or len(st) < 2:
            continue
        s0, s1 = st[0], st[1]
        if not isinstance(s0, Mapping) or not isinstance(s1, Mapping):
            continue
        pa = str(s0.get("panel", ""))
        pb = str(s1.get("panel", ""))
        if pa not in valid_edge_counts or pb not in valid_edge_counts:
            continue
        try:
            ea = int(s0["edge"])
            eb = int(s1["edge"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= ea < valid_edge_counts[pa] and 0 <= eb < valid_edge_counts[pb]):
            continue
        if pa == pb and ea == eb:
            continue

        stitches.append((pa, ea, pb, eb))
        seam_idx += 1
        seams.append(
            SeamPair(
                seam_id=f"gcd_seam_{seam_idx:03d}",
                panel_a=pa,
                segment_a=ea,
                panel_b=pb,
                segment_b=eb,
                direction_a=True,
                direction_b=False,
                seam_type="outline_outline",
                confidence=1.0,
                evidence=["gcd_ground_truth"],
            )
        )

    cat = _infer_category_from_panel_roles(panel_roles.values())
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(
            source_format="dxf",
            garment_category=cat,
            units="mm",
            notes=f"source={source};id={garment_id}",
        ),
        panels=panels,
        seams=seams,
    )
    context = AssemblyContext(panel_curves=panel_curves)
    return ParsedGarmentSample(
        garment_id=garment_id,
        source=source,
        assembly=assembly,
        context=context,
        panel_roles=panel_roles,
        stitches=stitches,
    )


def extract_sample_features(sample: ParsedGarmentSample) -> ParsedGarmentSample:
    """
    Populate `sample.edge_features` (exact 1:1 edge-indexed 24-D vectors) and
    `sample.panel_role_matrix` (`(N_panels, 48)` pure-geometry descriptors).
    """
    edge_features: Dict[str, List[EdgeFeatureVector]] = {}
    for panel in sample.assembly.panels:
        spans = sample.context.panel_curves.get(panel.panel_id)
        contour = build_panel_contour(panel, spans, samples_per_span=20)
        outer_segs = [s for s in panel.segments if not s.is_internal]
        ivs: List[BoundaryInterval] = []
        for seg in outer_segs:
            if seg.segment_index in contour.segment_param_ranges:
                s_p, e_p = contour.segment_param_ranges[seg.segment_index]
            else:
                s_p, e_p = 0.0, 0.0
            ivs.append(
                BoundaryInterval(
                    panel_id=panel.panel_id,
                    start_param=s_p,
                    end_param=e_p,
                    length_mm=contour.interval_length_mm(s_p, e_p) if e_p > s_p else seg.arc_length_mm,
                    mean_curvature=contour.mean_signed_curvature(s_p, e_p) if e_p > s_p else 0.0,
                )
            )
        edge_features[panel.panel_id] = extract_interval_features_24d(
            panel, sample.context, ivs, num_samples=25
        )
    sample.edge_features = edge_features
    sample.panel_role_matrix = extract_assembly_panel_role_features(
        sample.assembly, sample.context
    )
    return sample


# ---------------------------------------------------------------------------
# Hugging Face GarmentCodeData v2 Parquet Streamer (Spec-Only, Zero .ply Disk)
# ---------------------------------------------------------------------------

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _http_range_get_with_retry(
    url: str,
    start: int,
    end_inclusive: int,
    *,
    timeout: int = 60,
    retries: int = 4,
) -> bytes:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end_inclusive}",
                    "User-Agent": "CLO_AutoSewing_Lab/0.4",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"HTTP range fetch failed [{start}-{end_inclusive}]: {last_exc}")


def _stream_specs_from_parquet_dict_page(
    batch_idx: int,
    *,
    max_bytes_per_batch: int = 128 * 1024 * 1024,
    chunk_size_bytes: int = 16 * 1024 * 1024,
    max_specs_per_batch: int = 200,
    timeout: int = 60,
) -> Tuple[int, List[Tuple[str, Dict[str, Any]]], Optional[str]]:
    """
    Stream-decompress the ZSTD `RLE_DICTIONARY` page of `default_body/batch-XX.parquet`
    directly over HTTP Range Requests in retry-safe 16 MB chunks, extracting ONLY
    `kind == 'specification'` JSON objects while discarding `.ply` meshes in-memory.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    batch_name = f"batch-{batch_idx:02d}.parquet"
    url = f"{HF_GCD_PARQUET_BASE_URL}/{batch_name}"
    try:
        http_f = HttpRangeFile(url, timeout=timeout)
        pf = pq.ParquetFile(http_f)
        rg0 = pf.metadata.row_group(0)
        data_col_idx = None
        for c_i in range(rg0.num_columns):
            if rg0.column(c_i).path_in_schema == "data":
                data_col_idx = c_i
                break
        if data_col_idx is None:
            return (batch_idx, [], f"{batch_name}: missing data column")

        col_meta = rg0.column(data_col_idx)
        dict_off = col_meta.dictionary_page_offset
        data_off = col_meta.data_page_offset
        if dict_off is None or dict_off < 0:
            return (batch_idx, [], f"{batch_name}: no dictionary page")

        meta_tbl = pf.read_row_group(0, columns=["element", "kind"])
        spec_elems = [
            str(e)
            for e, k in zip(meta_tbl["element"].to_pylist(), meta_tbl["kind"].to_pylist())
            if k == "specification"
        ]

        hdr_bytes = _http_range_get_with_retry(
            url, int(dict_off), int(dict_off) + 255, timeout=timeout
        )
        magic_rel = hdr_bytes.find(_ZSTD_MAGIC)
        if magic_rel < 0:
            return (batch_idx, [], f"{batch_name}: ZSTD magic not found in dict header")

        zstd_start = int(dict_off) + magic_rel
        zstd_end = min(
            int(data_off) - 1 if (data_off and data_off > zstd_start) else zstd_start + max_bytes_per_batch - 1,
            zstd_start + max_bytes_per_batch - 1,
        )

        # Fetch compressed ZSTD dictionary page in retry-safe 16 MB range chunks
        comp_parts: List[bytes] = []
        cur = zstd_start
        while cur <= zstd_end:
            c_end = min(zstd_end, cur + chunk_size_bytes - 1)
            comp_parts.append(_http_range_get_with_retry(url, cur, c_end, timeout=timeout))
            cur = c_end + 1
        comp_bytes = b"".join(comp_parts)

        # Stream-decompress ZSTD frame (handles both full and truncated ranges cleanly)
        chunks: List[bytes] = []
        with pa.CompressedInputStream(pa.BufferReader(comp_bytes), "zstd") as zstream:
            try:
                while True:
                    c = zstream.read(2 * 1024 * 1024)
                    if not c:
                        break
                    chunks.append(c)
            except Exception:
                pass
        raw = b"".join(chunks)

        specs_out: List[Tuple[str, Dict[str, Any]]] = []
        pos = 0
        raw_len = len(raw)
        while pos + 4 <= raw_len and len(specs_out) < max_specs_per_batch:
            val_len = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
            if pos + val_len > raw_len:
                break
            if 100 <= val_len <= 500_000 and raw[pos : pos + 1] == b"{":
                val = raw[pos : pos + val_len]
                if b'"pattern"' in val[:2048] and b'"panels"' in val[:2048]:
                    try:
                        obj = json.loads(val.decode("utf-8"))
                        if isinstance(obj, Mapping) and "pattern" in obj and "panels" in obj["pattern"]:
                            s_idx = len(specs_out)
                            gid = (
                                spec_elems[s_idx]
                                if s_idx < len(spec_elems)
                                else f"gcd_b{batch_idx:02d}_{s_idx:04d}"
                            )
                            specs_out.append((gid, dict(obj)))
                    except Exception:
                        pass
            pos += val_len

        return (batch_idx, specs_out, None)
    except Exception as exc:
        return (batch_idx, [], f"{batch_name}: {type(exc).__name__}: {exc}")


def fetch_gcd_specs_jsonl(
    output_path: Union[str, Path] = DEFAULT_GCD_DATASET_PATH,
    *,
    target_garments: int = 2000,
    batch_indices: Sequence[int] = tuple(range(20)),
    max_workers: int = 3,
    max_bytes_per_batch: int = 96 * 1024 * 1024,
    timeout: int = 60,
    verbose: bool = True,
    append_existing: bool = False,
) -> Dict[str, Any]:
    """
    Extract ONLY `kind == 'specification'` JSON rows from
    `chibifire/datasource-garmentcodedata-v2-parquet` (`default_body/batch-XX.parquet`)
    by streaming ZSTD Parquet dictionary pages concurrently over HTTP Range Requests
    (zero multi-GB `.ply` meshes written to disk!).

    Writes one JSON line per garment to `output_path` and returns acquisition stats.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: Set[str] = set()
    extracted = 0
    if append_existing and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    gid = str(rec.get("id", ""))
                    if gid:
                        seen_ids.add(gid)
                        extracted += 1
                except Exception:
                    continue

    if extracted >= target_garments:
        return {
            "output_path": str(out_path),
            "extracted_count": extracted,
            "batches_used": [],
            "errors": [],
        }

    batches_used: List[str] = []
    errors: List[str] = []

    needed = max(1, target_garments - extracted)
    per_batch_cap = max(140, int(math.ceil(needed / max(1, len(batch_indices)))) + 40)

    file_mode = "a" if (append_existing and out_path.is_file()) else "w"
    with out_path.open(file_mode, encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            futures = {
                pool.submit(
                    _stream_specs_from_parquet_dict_page,
                    b_idx,
                    max_bytes_per_batch=max_bytes_per_batch,
                    max_specs_per_batch=per_batch_cap,
                    timeout=timeout,
                ): b_idx
                for b_idx in batch_indices
            }
            for fut in as_completed(futures):
                b_idx, specs, err = fut.result()
                batch_name = f"batch-{b_idx:02d}.parquet"
                if err is not None:
                    errors.append(err)
                    if verbose:
                        print(f"[gcd_loader] WARNING {err}", flush=True)
                    continue
                batches_used.append(batch_name)
                added = 0
                for gid, spec_obj in specs:
                    if extracted >= target_garments:
                        break
                    if gid in seen_ids:
                        continue
                    seen_ids.add(gid)
                    fout.write(
                        json.dumps(
                            {
                                "id": gid,
                                "batch": b_idx,
                                "source": "garmentcodedata_v2",
                                "spec": spec_obj,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    extracted += 1
                    added += 1
                fout.flush()
                if verbose:
                    print(
                        f"[gcd_loader] {batch_name}: +{added} specs (total={extracted}/{target_garments})",
                        flush=True,
                    )

    batches_used.sort()
    return {
        "output_path": str(out_path),
        "extracted_count": extracted,
        "batches_used": batches_used,
        "errors": errors,
    }


def load_gcd_specs_jsonl(
    jsonl_path: Union[str, Path] = DEFAULT_GCD_DATASET_PATH,
    *,
    max_samples: Optional[int] = None,
) -> List[ParsedGarmentSample]:
    """Load and parse GarmentCodeData v2 specs from a local JSONL file."""
    path = Path(jsonl_path)
    if not path.is_file():
        return []
    samples: List[ParsedGarmentSample] = []
    with path.open("r", encoding="utf-8") as fin:
        for line_idx, line in enumerate(fin):
            if max_samples is not None and len(samples) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                gid = str(rec.get("id", f"gcd_{line_idx:05d}"))
                src = str(rec.get("source", "garmentcodedata_v2"))
                spec = rec.get("spec", rec)
                parsed = parse_gcd_specification(spec, garment_id=gid, source=src)
                if parsed is not None:
                    samples.append(parsed)
            except Exception:
                continue
    return samples


# ---------------------------------------------------------------------------
# Parametric Multi-Category CLO Garment Generator (Augmentation / Fallback)
# ---------------------------------------------------------------------------

def _make_panel_from_spans(
    panel_id: str,
    role: str,
    side: str,
    edge_defs: Sequence[Tuple[str, List[Tuple[float, float]]]],
    *,
    notches: Optional[Sequence[Tuple[float, float]]] = None,
    internal_shapes: Optional[List[InternalShape2D]] = None,
) -> Tuple[PanelIR, List[CurveSpan], List[InternalShape2D]]:
    verts_xy = [pts[0] for _, pts in edge_defs]
    vertices = [Vertex2D(x=float(x), y=float(y), vertex_type=0) for x, y in verts_xy]
    segments: List[EdgeSegment] = []
    spans: List[CurveSpan] = []
    n = len(edge_defs)
    for i, (kind, pts) in enumerate(edge_defs):
        span = CurveSpan(i, kind, [(float(x), float(y)) for x, y in pts])
        sampled = sample_curve_span(span, samples_per_span=16)
        diffs = np.diff(sampled, axis=0)
        arc_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if len(diffs) > 0 else 0.0
        spans.append(span)
        segments.append(
            EdgeSegment(
                segment_index=i,
                start_vertex=i,
                end_vertex=(i + 1) % n,
                arc_length_mm=arc_len,
            )
        )
    notch_objs = [Notch2D(x=float(nx), y=float(ny), notch_type="single") for nx, ny in (notches or ())]
    panel = PanelIR(
        panel_id=panel_id,
        name=panel_id,
        semantic_role=role,
        side=side,
        vertices=vertices,
        segments=segments,
        notches=notch_objs,
    )
    return panel, spans, list(internal_shapes or [])


def _build_parametric_top(rng: random.Random, idx: int, include_cuffs: bool) -> ParsedGarmentSample:
    scale = rng.uniform(0.84, 1.18)
    w = rng.uniform(200.0, 260.0) * scale
    h = rng.uniform(430.0, 560.0) * scale
    underarm_y = h - rng.uniform(180.0, 225.0) * scale
    sh_x = w * rng.uniform(0.66, 0.76)
    sh_y = h - rng.uniform(18.0, 35.0) * scale
    neck_x = w * rng.uniform(0.30, 0.40)
    f_neck_d = rng.uniform(75.0, 125.0) * scale
    b_neck_d = rng.uniform(20.0, 42.0) * scale

    def _bodice_defs(neck_d: float) -> List[Tuple[str, List[Tuple[float, float]]]]:
        return [
            ("straight", [(-w, 0.0), (w, 0.0)]),  # 0: hem
            ("straight", [(w, 0.0), (w, underarm_y)]),  # 1: right side
            ("bezier", [(w, underarm_y), (sh_x + 12.0 * scale, underarm_y + 22.0 * scale), (sh_x + 4.0 * scale, sh_y - 65.0 * scale), (sh_x, sh_y)]),  # 2: right armhole
            ("straight", [(sh_x, sh_y), (neck_x, h)]),  # 3: right shoulder
            ("bezier", [(neck_x, h), (neck_x * 0.5, h - neck_d), (-neck_x * 0.5, h - neck_d), (-neck_x, h)]),  # 4: neckline
            ("straight", [(-neck_x, h), (-sh_x, sh_y)]),  # 5: left shoulder
            ("bezier", [(-sh_x, sh_y), (-sh_x - 4.0 * scale, sh_y - 65.0 * scale), (-sh_x - 12.0 * scale, underarm_y + 22.0 * scale), (-w, underarm_y)]),  # 6: left armhole
            ("straight", [(-w, underarm_y), (-w, 0.0)]),  # 7: left side
        ]

    f_panel, f_spans, f_int = _make_panel_from_spans(
        "bodice_front", "bodice_front", "center", _bodice_defs(f_neck_d),
        notches=[(w, underarm_y * 0.45), (-w, underarm_y * 0.45)],
    )
    b_panel, b_spans, b_int = _make_panel_from_spans(
        "bodice_back", "bodice_back", "center", _bodice_defs(b_neck_d),
        notches=[(w, underarm_y * 0.45), (-w, underarm_y * 0.45)],
    )

    sl_len = rng.uniform(220.0, 560.0) * scale
    sl_top_w = rng.uniform(140.0, 175.0) * scale
    sl_bot_w = rng.uniform(85.0, 125.0) * scale
    cap_h = rng.uniform(115.0, 165.0) * scale
    asym = rng.uniform(6.0, 16.0) * scale

    def _sleeve_defs(sign: float) -> List[Tuple[str, List[Tuple[float, float]]]]:
        return [
            ("straight", [(-sl_bot_w, 0.0), (sl_bot_w, 0.0)]),  # 0: wrist/hem
            ("straight", [(sl_bot_w, 0.0), (sl_top_w + sign * asym, sl_len)]),  # 1: underarm right
            ("bezier", [(sl_top_w + sign * asym, sl_len), (sl_top_w * 0.55, sl_len + cap_h), (-sl_top_w * 0.55, sl_len + cap_h), (-sl_top_w + sign * asym, sl_len)]),  # 2: sleeve cap
            ("straight", [(-sl_top_w + sign * asym, sl_len), (-sl_bot_w, 0.0)]),  # 3: underarm left
        ]

    sl_l, sl_l_spans, _ = _make_panel_from_spans("sleeve_left", "sleeve_left", "left", _sleeve_defs(+1.0), notches=[(0.0, sl_len + cap_h * 0.72)])
    sl_r, sl_r_spans, _ = _make_panel_from_spans("sleeve_right", "sleeve_right", "right", _sleeve_defs(-1.0), notches=[(0.0, sl_len + cap_h * 0.72)])

    col_w = rng.uniform(320.0, 440.0) * scale
    col_h = rng.uniform(48.0, 82.0) * scale
    col_p, col_spans, _ = _make_panel_from_spans(
        "collar", "collar", "center",
        [
            ("straight", [(0.0, 0.0), (col_w, 0.0)]),
            ("straight", [(col_w, 0.0), (col_w, col_h)]),
            ("straight", [(col_w, col_h), (0.0, col_h)]),
            ("straight", [(0.0, col_h), (0.0, 0.0)]),
        ],
    )

    panels = [f_panel, b_panel, sl_l, sl_r, col_p]
    curves = {
        "bodice_front": f_spans,
        "bodice_back": b_spans,
        "sleeve_left": sl_l_spans,
        "sleeve_right": sl_r_spans,
        "collar": col_spans,
    }
    stitches: List[Tuple[str, int, str, int]] = [
        ("bodice_front", 1, "bodice_back", 7),
        ("bodice_front", 7, "bodice_back", 1),
        ("bodice_front", 3, "bodice_back", 5),
        ("bodice_front", 5, "bodice_back", 3),
        ("sleeve_left", 1, "sleeve_left", 3),
        ("sleeve_right", 1, "sleeve_right", 3),
        ("bodice_front", 2, "sleeve_left", 2),
        ("bodice_back", 6, "sleeve_left", 2),
        ("bodice_front", 6, "sleeve_right", 2),
        ("bodice_back", 2, "sleeve_right", 2),
        ("collar", 0, "bodice_front", 4),
        ("collar", 0, "bodice_back", 4),
    ]

    if include_cuffs:
        cw = sl_bot_w * 2.0
        ch = rng.uniform(45.0, 75.0) * scale
        for cname, cside, sname, shift in (("cuff_left", "left", "sleeve_left", 4.0), ("cuff_right", "right", "sleeve_right", -4.0)):
            cp, csp, _ = _make_panel_from_spans(
                cname, cname, cside,
                [
                    ("straight", [(0.0, 0.0), (cw, 0.0)]),
                    ("straight", [(cw, 0.0), (cw + shift, ch)]),
                    ("straight", [(cw + shift, ch), (shift, ch)]),
                    ("straight", [(shift, ch), (0.0, 0.0)]),
                ],
            )
            panels.append(cp)
            curves[cname] = csp
            stitches.append((cname, 2, sname, 0))
            stitches.append((cname, 1, cname, 3))

    roles = {p.panel_id: p.semantic_role for p in panels}
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="top", units="mm"),
        panels=panels,
    )
    return ParsedGarmentSample(
        garment_id=f"param_top_{idx:04d}",
        source="parametric_clo",
        assembly=assembly,
        context=AssemblyContext(panel_curves=curves),
        panel_roles=roles,
        stitches=stitches,
    )


def _build_parametric_pants(rng: random.Random, idx: int) -> ParsedGarmentSample:
    scale = rng.uniform(0.85, 1.15)
    f_hip = rng.uniform(200.0, 245.0) * scale
    b_hip = f_hip * rng.uniform(1.12, 1.24)
    f_crotch = rng.uniform(45.0, 68.0) * scale
    b_crotch = rng.uniform(82.0, 112.0) * scale
    f_waist_y = rng.uniform(880.0, 960.0) * scale
    b_waist_y = f_waist_y + rng.uniform(22.0, 42.0) * scale
    crotch_y = f_waist_y * rng.uniform(0.68, 0.74)
    f_ankle = rng.uniform(120.0, 165.0) * scale
    b_ankle = f_ankle * rng.uniform(1.06, 1.16)

    def _leg_defs(is_back: bool, is_right: bool) -> List[Tuple[str, List[Tuple[float, float]]]]:
        hip_w = b_hip if is_back else f_hip
        cext = b_crotch if is_back else f_crotch
        wy = b_waist_y if is_back else f_waist_y
        aw = b_ankle if is_back else f_ankle
        left_defs: List[Tuple[str, List[Tuple[float, float]]]] = [
            ("straight", [(0.0, 0.0), (aw, 0.0)]),  # 0: hem
            ("straight", [(aw, 0.0), (hip_w + cext, crotch_y)]),  # 1: inseam
            ("bezier", [(hip_w + cext, crotch_y), (hip_w - 14.0 * scale, crotch_y + 12.0 * scale), (hip_w - 18.0 * scale, crotch_y + 135.0 * scale), (hip_w - 12.0 * scale, wy)]),  # 2: crotch rise
            ("straight", [(hip_w - 12.0 * scale, wy), (0.0, wy)]),  # 3: waist
            ("straight", [(0.0, wy), (0.0, 0.0)]),  # 4: outseam
        ]
        if not is_right:
            return left_defs
        mir = [(k, [(320.0 * scale - x, y) for x, y in pts]) for k, pts in left_defs]
        return [(k, list(reversed(pts))) for k, pts in reversed(mir)]

    p_fl, c_fl, _ = _make_panel_from_spans("pant_front_left", "pant_front_left", "left", _leg_defs(False, False), notches=[(0.0, crotch_y * 0.65)])
    p_fr, c_fr, _ = _make_panel_from_spans("pant_front_right", "pant_front_right", "right", _leg_defs(False, True), notches=[(320.0 * scale, crotch_y * 0.65)])
    p_bl, c_bl, _ = _make_panel_from_spans("pant_back_left", "pant_back_left", "left", _leg_defs(True, False), notches=[(0.0, crotch_y * 0.65)])
    p_br, c_br, _ = _make_panel_from_spans("pant_back_right", "pant_back_right", "right", _leg_defs(True, True), notches=[(320.0 * scale, crotch_y * 0.65)])

    wb_w = (f_hip + b_hip) * 2.0
    wb_h = rng.uniform(45.0, 72.0) * scale
    wb, c_wb, _ = _make_panel_from_spans(
        "waistband", "waistband", "center",
        [
            ("straight", [(0.0, 0.0), (wb_w, 0.0)]),
            ("straight", [(wb_w, 0.0), (wb_w, wb_h)]),
            ("straight", [(wb_w, wb_h), (0.0, wb_h)]),
            ("straight", [(0.0, wb_h), (0.0, 0.0)]),
        ],
    )

    panels = [p_fl, p_fr, p_bl, p_br, wb]
    curves = {
        "pant_front_left": c_fl,
        "pant_front_right": c_fr,
        "pant_back_left": c_bl,
        "pant_back_right": c_br,
        "waistband": c_wb,
    }
    # For mirrored right legs, edge indices are reversed: 0=outseam, 1=waist, 2=crotch_rise, 3=inseam, 4=hem
    stitches = [
        ("pant_front_left", 4, "pant_back_left", 4),      # left outseam
        ("pant_front_left", 1, "pant_back_left", 1),      # left inseam
        ("pant_front_right", 0, "pant_back_right", 0),    # right outseam
        ("pant_front_right", 3, "pant_back_right", 3),    # right inseam
        ("pant_front_left", 2, "pant_front_right", 2),    # front crotch rise
        ("pant_back_left", 2, "pant_back_right", 2),      # back crotch rise
        ("waistband", 1, "waistband", 3),
        ("waistband", 0, "pant_front_left", 3),
        ("waistband", 0, "pant_front_right", 1),
        ("waistband", 0, "pant_back_left", 3),
        ("waistband", 0, "pant_back_right", 1),
    ]
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="bottom", units="mm"),
        panels=panels,
    )
    return ParsedGarmentSample(
        garment_id=f"param_pants_{idx:04d}",
        source="parametric_clo",
        assembly=assembly,
        context=AssemblyContext(panel_curves=curves),
        panel_roles={p.panel_id: p.semantic_role for p in panels},
        stitches=stitches,
    )


def _build_parametric_skirt(rng: random.Random, idx: int) -> ParsedGarmentSample:
    scale = rng.uniform(0.85, 1.18)
    waist_h = rng.uniform(155.0, 210.0) * scale
    flare = rng.uniform(1.10, 1.65)
    hem_h = waist_h * flare
    length = rng.uniform(420.0, 760.0) * scale

    def _sk_defs(w_top: float, w_bot: float) -> List[Tuple[str, List[Tuple[float, float]]]]:
        return [
            ("straight", [(-w_bot, 0.0), (w_bot, 0.0)]),  # 0: hem
            ("straight", [(w_bot, 0.0), (w_top, length)]),  # 1: side right
            ("straight", [(w_top, length), (-w_top, length)]),  # 2: waist
            ("straight", [(-w_top, length), (-w_bot, 0.0)]),  # 3: side left
        ]

    sf, c_sf, _ = _make_panel_from_spans("skirt_front", "skirt_front", "center", _sk_defs(waist_h, hem_h))
    sb, c_sb, _ = _make_panel_from_spans("skirt_back", "skirt_back", "center", _sk_defs(waist_h * 0.98, hem_h * 0.99))

    wb_w = waist_h * 4.0
    wb_h = rng.uniform(42.0, 68.0) * scale
    wb, c_wb, _ = _make_panel_from_spans(
        "waistband", "waistband", "center",
        [
            ("straight", [(0.0, 0.0), (wb_w, 0.0)]),
            ("straight", [(wb_w, 0.0), (wb_w, wb_h)]),
            ("straight", [(wb_w, wb_h), (0.0, wb_h)]),
            ("straight", [(0.0, wb_h), (0.0, 0.0)]),
        ],
    )
    panels = [sf, sb, wb]
    curves = {"skirt_front": c_sf, "skirt_back": c_sb, "waistband": c_wb}
    stitches = [
        ("skirt_front", 1, "skirt_back", 3),
        ("skirt_front", 3, "skirt_back", 1),
        ("waistband", 0, "skirt_front", 2),
        ("waistband", 0, "skirt_back", 2),
        ("waistband", 1, "waistband", 3),
    ]
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="bottom", units="mm"),
        panels=panels,
    )
    return ParsedGarmentSample(
        garment_id=f"param_skirt_{idx:04d}",
        source="parametric_clo",
        assembly=assembly,
        context=AssemblyContext(panel_curves=curves),
        panel_roles={p.panel_id: p.semantic_role for p in panels},
        stitches=stitches,
    )


def _build_parametric_dress(rng: random.Random, idx: int) -> ParsedGarmentSample:
    top = _build_parametric_top(rng, idx, include_cuffs=(idx % 2 == 0))
    skirt = _build_parametric_skirt(rng, idx)
    # Combine bodice + sleeves + collar + skirt (drop redundant waistband half the time)
    panels = list(top.assembly.panels) + [p for p in skirt.assembly.panels if p.panel_id != "waistband"]
    curves = {**top.context.panel_curves, "skirt_front": skirt.context.panel_curves["skirt_front"], "skirt_back": skirt.context.panel_curves["skirt_back"]}
    stitches = list(top.stitches) + [
        ("skirt_front", 1, "skirt_back", 3),
        ("skirt_front", 3, "skirt_back", 1),
        ("bodice_front", 0, "skirt_front", 2),
        ("bodice_back", 0, "skirt_back", 2),
    ]
    assembly = GarmentAssembly(
        metadata=AssemblyMetadata(source_format="dxf", garment_category="dress", units="mm"),
        panels=panels,
    )
    return ParsedGarmentSample(
        garment_id=f"param_dress_{idx:04d}",
        source="parametric_clo",
        assembly=assembly,
        context=AssemblyContext(panel_curves=curves),
        panel_roles={p.panel_id: p.semantic_role for p in panels},
        stitches=stitches,
    )


def _segment_end_tangent(span: CurveSpan, at_start: bool) -> Optional[Tuple[float, float]]:
    pts = sample_curve_span(span, samples_per_span=8)
    if len(pts) < 2:
        return None
    if at_start:
        dx = float(pts[1][0] - pts[0][0])
        dy = float(pts[1][1] - pts[0][1])
    else:
        dx = float(pts[-1][0] - pts[-2][0])
        dy = float(pts[-1][1] - pts[-2][1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        return None
    return (dx / norm, dy / norm)


def _merge_adjacent_panel_edges(
    panel: PanelIR,
    spans: Sequence[CurveSpan],
    i: int,
    j: int,
) -> Optional[Tuple[PanelIR, List[CurveSpan], Dict[int, int]]]:
    """
    Merge adjacent outer edges `i` and `j` (where `j == (i + 1) % n`) on `panel`,
    dropping the shared interior vertex and remapping remaining vertex & segment indices.
    """
    n = len(panel.segments)
    if n < 4 or len(spans) != n:
        return None
    if any(s.is_internal for s in panel.segments):
        return None
    seg_i = panel.segments[i]
    seg_j = panel.segments[j]
    if seg_i.end_vertex != seg_j.start_vertex:
        return None
    v_mid = seg_i.end_vertex
    if not (0 <= v_mid < len(panel.vertices)):
        return None

    # Ensure no other segment references v_mid
    for k, seg in enumerate(panel.segments):
        if k in (i, j):
            continue
        if seg.start_vertex == v_mid or seg.end_vertex == v_mid:
            return None

    old_to_new_vert: Dict[int, int] = {}
    new_vertices: List[Vertex2D] = []
    for old_idx, v in enumerate(panel.vertices):
        if old_idx == v_mid:
            continue
        old_to_new_vert[old_idx] = len(new_vertices)
        new_vertices.append(
            Vertex2D(
                x=v.x,
                y=v.y,
                vertex_type=v.vertex_type,
                is_sewing_split_point=v.is_sewing_split_point,
            )
        )

    # Sample both spans and concatenate into one smooth polyline CurveSpan
    pts_i = sample_curve_span(spans[i], samples_per_span=12)
    pts_j = sample_curve_span(spans[j], samples_per_span=12)
    merged_pts: List[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in pts_i]
    for p in pts_j[1:]:
        merged_pts.append((float(p[0]), float(p[1])))
    if len(merged_pts) < 2:
        return None

    merged_arc = max(0.0, float(seg_i.arc_length_mm) + float(seg_j.arc_length_mm))
    new_start_v = old_to_new_vert[seg_i.start_vertex]
    new_end_v = old_to_new_vert[seg_j.end_vertex]

    old_to_new_seg: Dict[int, int] = {}
    new_segments: List[EdgeSegment] = []
    new_spans: List[CurveSpan] = []

    if j == i + 1:
        order: List[Tuple[str, int]] = []
        for k in range(n):
            if k < i:
                order.append(("orig", k))
            elif k == i:
                order.append(("merged", i))
            elif k == j:
                continue
            else:
                order.append(("orig", k))
    elif i == n - 1 and j == 0:
        order = [("merged", i)] + [("orig", k) for k in range(1, n - 1)]
    else:
        return None

    for new_idx, (kind, orig_idx) in enumerate(order):
        if kind == "merged":
            old_to_new_seg[i] = new_idx
            old_to_new_seg[j] = new_idx
            new_segments.append(
                EdgeSegment(
                    segment_index=new_idx,
                    start_vertex=new_start_v,
                    end_vertex=new_end_v,
                    arc_length_mm=merged_arc,
                    is_internal=False,
                )
            )
            new_spans.append(CurveSpan(new_idx, "polyline", merged_pts))
        else:
            old_to_new_seg[orig_idx] = new_idx
            s_old = panel.segments[orig_idx]
            sp_old = spans[orig_idx]
            new_segments.append(
                EdgeSegment(
                    segment_index=new_idx,
                    start_vertex=old_to_new_vert[s_old.start_vertex],
                    end_vertex=old_to_new_vert[s_old.end_vertex],
                    arc_length_mm=s_old.arc_length_mm,
                    is_internal=False,
                )
            )
            new_spans.append(
                CurveSpan(new_idx, sp_old.kind, list(sp_old.points))
            )

    new_panel = PanelIR(
        panel_id=panel.panel_id,
        name=panel.name,
        semantic_role=panel.semantic_role,
        side=panel.side,
        vertices=new_vertices,
        segments=new_segments,
        notches=[
            Notch2D(x=nt.x, y=nt.y, notch_type=nt.notch_type, segment_index=None)
            for nt in panel.notches
        ],
        grainline=panel.grainline,
        arrangement=panel.arrangement,
    )
    return new_panel, new_spans, old_to_new_seg


def augment_multi_edge_merge(
    samples: Sequence[ParsedGarmentSample],
    *,
    fraction: float = 0.35,
    seed: int = 42,
) -> List[ParsedGarmentSample]:
    """
    M-E.GarmentCodeData-inspired multi-edge merge augmentation.

    Deterministically selects `fraction` of garments, merges adjacent smooth
    or shared-partner boundary segments on 1-2 panels per garment, drops the
    interior vertex cleanly, remaps `stitches` onto the composite edge index
    when arc-length compatible (filtering inconsistent merges), and re-extracts
    24-D edge + 48-D panel features (`source="me_gcd_merged"`).
    """
    if not samples or fraction <= 0.0:
        return []

    rng = random.Random(int(seed))
    n_target = min(len(samples), max(1, int(round(len(samples) * float(fraction)))))
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    augmented: List[ParsedGarmentSample] = []

    for g_idx in indices:
        if len(augmented) >= n_target:
            break
        src_sample = samples[g_idx]

        # Build stitch partner lookup per (panel_id, edge_idx)
        edge_partners: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {}
        for pa, ea, pb, eb in src_sample.stitches:
            edge_partners.setdefault((pa, ea), set()).add((pb, eb))
            edge_partners.setdefault((pb, eb), set()).add((pa, ea))

        # Rank candidate panels and adjacent edge pairs (i, j)
        panel_candidates: List[Tuple[int, str, int, int]] = []
        for panel in src_sample.assembly.panels:
            n_seg = len(panel.segments)
            spans = src_sample.context.panel_curves.get(panel.panel_id)
            if n_seg < 4 or not spans or len(spans) != n_seg:
                continue
            if any(s.is_internal for s in panel.segments):
                continue

            best_pair: Optional[Tuple[float, int, int]] = None
            for i in range(n_seg):
                j = (i + 1) % n_seg
                si = panel.segments[i]
                sj = panel.segments[j]
                if si.end_vertex != sj.start_vertex:
                    continue
                t1 = _segment_end_tangent(spans[i], at_start=False)
                t2 = _segment_end_tangent(spans[j], at_start=True)
                if t1 is None or t2 is None:
                    continue
                cos_ang = t1[0] * t2[0] + t1[1] * t2[1]
                # Require smooth or moderate bend (avoid sharp > 105 deg corners)
                if cos_ang < -0.25:
                    continue

                pi_partners = edge_partners.get((panel.panel_id, i), set())
                pj_partners = edge_partners.get((panel.panel_id, j), set())
                shared_partner = bool(pi_partners & pj_partners)
                both_unstitched = (not pi_partners) and (not pj_partners)
                # Prefer shared-partner 2-to-1 merges, then unstitched merges
                if shared_partner:
                    score = cos_ang + 3.0
                elif both_unstitched:
                    score = cos_ang + 1.5
                else:
                    score = cos_ang - 0.5
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, i, j)

            if best_pair is not None:
                panel_candidates.append(
                    (int(round(best_pair[0] * 1000)), panel.panel_id, best_pair[1], best_pair[2])
                )

        if not panel_candidates:
            continue

        # Merge up to 2 panels per garment for realistic multi-edge diversity
        panel_candidates.sort(key=lambda x: x[0], reverse=True)
        n_merge_panels = 1 if len(panel_candidates) == 1 else rng.choice([1, 2])
        chosen = {pid: (i, j) for _, pid, i, j in panel_candidates[:n_merge_panels]}

        new_panels: List[PanelIR] = []
        new_curves: Dict[str, List[CurveSpan]] = {}
        seg_remap: Dict[str, Dict[int, int]] = {}
        merged_edges_set: Set[Tuple[str, int]] = set()
        panel_seg_lengths: Dict[str, List[float]] = {}
        did_merge = False

        for panel in src_sample.assembly.panels:
            pid = panel.panel_id
            orig_spans = src_sample.context.panel_curves.get(pid, [])
            if pid in chosen:
                ei, ej = chosen[pid]
                merged_res = _merge_adjacent_panel_edges(panel, orig_spans, ei, ej)
                if merged_res is not None:
                    new_p, new_sp, rmap = merged_res
                    new_panels.append(new_p)
                    new_curves[pid] = new_sp
                    seg_remap[pid] = rmap
                    merged_edges_set.add((pid, rmap[ei]))
                    panel_seg_lengths[pid] = [s.arc_length_mm for s in new_p.segments]
                    did_merge = True
                    continue

            # Deep copy unmerged panel & curves
            new_p = PanelIR.from_dict(panel.to_dict())
            new_panels.append(new_p)
            new_curves[pid] = [CurveSpan(sp.segment_index, sp.kind, list(sp.points)) for sp in orig_spans]
            seg_remap[pid] = {s.segment_index: s.segment_index for s in new_p.segments}
            panel_seg_lengths[pid] = [s.arc_length_mm for s in new_p.segments]

        if not did_merge:
            continue

        # Remap stitches cleanly and check arc-length consistency
        remapped_stitches: List[Tuple[str, int, str, int]] = []
        seen_stitch_keys: Set[Tuple[Tuple[str, int], Tuple[str, int]]] = set()
        new_seams: List[SeamPair] = []
        has_inconsistent_merge_stitch = False

        for pa, ea, pb, eb in src_sample.stitches:
            if pa not in seg_remap or pb not in seg_remap:
                continue
            if ea not in seg_remap[pa] or eb not in seg_remap[pb]:
                continue
            na = seg_remap[pa][ea]
            nb = seg_remap[pb][eb]
            if pa == pb and na == nb:
                continue
            la = panel_seg_lengths[pa][na]
            lb = panel_seg_lengths[pb][nb]
            touches_merged = ((pa, na) in merged_edges_set) or ((pb, nb) in merged_edges_set)
            if touches_merged:
                diff_ratio = abs(la - lb) / max(la, lb, 1.0)
                if diff_ratio > 0.25:
                    has_inconsistent_merge_stitch = True
                    continue

            ka, kb = (pa, na), (pb, nb)
            canon = (ka, kb) if ka <= kb else (kb, ka)
            if canon in seen_stitch_keys:
                continue
            seen_stitch_keys.add(canon)
            remapped_stitches.append((pa, na, pb, nb))
            new_seams.append(
                SeamPair(
                    seam_id=f"me_seam_{len(new_seams) + 1:03d}",
                    panel_a=pa,
                    segment_a=na,
                    panel_b=pb,
                    segment_b=nb,
                    direction_a=True,
                    direction_b=False,
                    seam_type="outline_outline",
                    confidence=1.0,
                    evidence=["me_gcd_merged"],
                )
            )

        consistency_flag = "consistent" if not has_inconsistent_merge_stitch else "partial_inconsistent"
        assembly = GarmentAssembly(
            metadata=AssemblyMetadata(
                source_format=src_sample.assembly.metadata.source_format,
                garment_category=src_sample.assembly.metadata.garment_category,
                units=src_sample.assembly.metadata.units,
                notes=f"source=me_gcd_merged;base={src_sample.garment_id};seam_consistency={consistency_flag}",
            ),
            panels=new_panels,
            seams=new_seams,
        )
        aug_sample = ParsedGarmentSample(
            garment_id=f"{src_sample.garment_id}__me_merged",
            source="me_gcd_merged",
            assembly=assembly,
            context=AssemblyContext(panel_curves=new_curves),
            panel_roles=dict(src_sample.panel_roles),
            stitches=remapped_stitches,
        )
        extract_sample_features(aug_sample)
        augmented.append(aug_sample)

    return augmented


def generate_parametric_garments(
    count: int = 400,
    *,
    seed: int = 42,
) -> List[ParsedGarmentSample]:
    """
    Generate diverse parametric CLO-style garments across tops (w/ and w/o cuffs),
    pants, skirts, and dresses with exact ground-truth stitches and canonical roles.
    """
    rng = random.Random(seed)
    out: List[ParsedGarmentSample] = []
    for i in range(count):
        mod = i % 4
        if mod == 0:
            out.append(_build_parametric_top(rng, i, include_cuffs=(i % 8 == 0)))
        elif mod == 1:
            out.append(_build_parametric_pants(rng, i))
        elif mod == 2:
            out.append(_build_parametric_skirt(rng, i))
        else:
            out.append(_build_parametric_dress(rng, i))
    return out


__all__ = [
    "DEFAULT_GCD_DATASET_PATH",
    "HF_GCD_PARQUET_BASE_URL",
    "HttpRangeFile",
    "ParsedGarmentSample",
    "augment_multi_edge_merge",
    "extract_sample_features",
    "fetch_gcd_specs_jsonl",
    "generate_parametric_garments",
    "load_gcd_specs_jsonl",
    "map_gcd_panel_to_canonical_role",
    "parse_gcd_specification",
]
