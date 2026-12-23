"""
Programmatic AAMA/ASTM DXF fixture builders (`ezdxf`) for:
  1. Top (front/back bodice + left/right sleeves + collar)
  2. Bottom Pants (front/back left & right legs + waistband)
  3. Bottom Skirt (front/back skirt + waistband)
  4. Dress / Complex Structured (bodice front w/ boundary dart + bodice back w/ internal dart + skirt + collar + lining)
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ezdxf

Point2D = Tuple[float, float]


def _add_cubic_spline(
    container: Any,
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    layer: str = "1",
    steps: int = 8,
) -> None:
    """Add an exact cubic curve sampled into an ezdxf SPLINE entity."""
    fit_pts: List[Point2D] = []
    for i in range(steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        fit_pts.append((x, y))
    container.add_spline(fit_pts, dxfattribs={"layer": layer})


def _add_piece_block(
    doc: ezdxf.document.Drawing,
    block_name: str,
    insert_xy: Point2D,
    edges: Sequence[Tuple[str, List[Point2D]]],
    *,
    notches: Optional[Sequence[Point2D]] = None,
    grainline: Optional[Tuple[Point2D, Point2D]] = None,
    internal_shapes: Optional[Sequence[Tuple[List[Point2D], bool]]] = None,
) -> None:
    blk = doc.blocks.new(name=block_name)
    for kind, pts in edges:
        if kind == "line":
            blk.add_line(pts[0], pts[1], dxfattribs={"layer": "1"})
        elif kind == "cubic":
            _add_cubic_spline(blk, pts[0], pts[1], pts[2], pts[3], layer="1")
        else:
            raise ValueError(f"Unsupported edge kind {kind!r}")

    if notches:
        for nx, ny in notches:
            blk.add_point((nx, ny), dxfattribs={"layer": "4"})

    if grainline:
        blk.add_line(grainline[0], grainline[1], dxfattribs={"layer": "7"})

    if internal_shapes:
        for i_pts, closed in internal_shapes:
            blk.add_lwpolyline(i_pts, close=closed, dxfattribs={"layer": "8"})

    blk.add_text(
        f"PIECE NAME: {block_name}",
        dxfattribs={"layer": "15", "height": 12.0, "insert": (0.0, 20.0)},
    )
    doc.modelspace().add_blockref(block_name, insert_xy)


def _bodice_edges(
    *,
    is_front: bool = True,
    total_height: float = 460.0,
    scale: float = 1.0,
    with_boundary_dart: bool = False,
) -> List[Tuple[str, List[Point2D]]]:
    w = 220.0 * scale
    h = total_height * scale
    underarm_y = h - 200.0 * scale
    shoulder_x = 155.0 * scale
    shoulder_y = h - 25.0 * scale
    neck_x = 75.0 * scale
    neck_top_y = h
    neck_depth = (95.0 if is_front else 32.0) * scale

    edges: List[Tuple[str, List[Point2D]]] = []
    if with_boundary_dart:
        edges.append(("line", [(-w, 0.0), (-15.0 * scale, 0.0)]))
        edges.append(("line", [(-15.0 * scale, 0.0), (0.0, 90.0 * scale)]))
        edges.append(("line", [(0.0, 90.0 * scale), (15.0 * scale, 0.0)]))
        edges.append(("line", [(15.0 * scale, 0.0), (w, 0.0)]))
    else:
        edges.append(("line", [(-w, 0.0), (w, 0.0)]))

    edges.extend(
        [
            ("line", [(w, 0.0), (w, underarm_y)]),
            (
                "cubic",
                [
                    (w, underarm_y),
                    (165.0 * scale, underarm_y + 25.0 * scale),
                    (155.0 * scale, shoulder_y - 70.0 * scale),
                    (shoulder_x, shoulder_y),
                ],
            ),
            ("line", [(shoulder_x, shoulder_y), (neck_x, neck_top_y)]),
            (
                "cubic",
                [
                    (neck_x, neck_top_y),
                    (40.0 * scale, neck_top_y - neck_depth),
                    (-40.0 * scale, neck_top_y - neck_depth),
                    (-neck_x, neck_top_y),
                ],
            ),
            ("line", [(-neck_x, neck_top_y), (-shoulder_x, shoulder_y)]),
            (
                "cubic",
                [
                    (-shoulder_x, shoulder_y),
                    (-155.0 * scale, shoulder_y - 70.0 * scale),
                    (-165.0 * scale, underarm_y + 25.0 * scale),
                    (-w, underarm_y),
                ],
            ),
            ("line", [(-w, underarm_y), (-w, 0.0)]),
        ]
    )
    return edges


def _sleeve_edges(asym_x: float = 0.0) -> List[Tuple[str, List[Point2D]]]:
    return [
        ("line", [(-105.0, 0.0), (105.0, 0.0)]),
        ("line", [(105.0, 0.0), (155.0 + asym_x, 320.0)]),
        ("cubic", [(155.0 + asym_x, 320.0), (90.0, 480.0), (-90.0, 480.0), (-155.0 + asym_x, 320.0)]),
        ("line", [(-155.0 + asym_x, 320.0), (-105.0, 0.0)]),
    ]


def _rect_edges(w: float, h: float) -> List[Tuple[str, List[Point2D]]]:
    return [
        ("line", [(0.0, 0.0), (w, 0.0)]),
        ("line", [(w, 0.0), (w, h)]),
        ("line", [(w, h), (0.0, h)]),
        ("line", [(0.0, h), (0.0, 0.0)]),
    ]


def _pant_edges(*, is_back: bool = False, is_right: bool = False) -> List[Tuple[str, List[Point2D]]]:
    crotch_ext = 95.0 if is_back else 55.0
    hip_w = 260.0 if is_back else 220.0
    waist_y = 950.0 if is_back else 920.0
    ankle_w = 150.0 if is_back else 135.0
    crotch_y = 660.0

    left_edges: List[Tuple[str, List[Point2D]]] = [
        ("line", [(0.0, 0.0), (ankle_w, 0.0)]),
        ("line", [(ankle_w, 0.0), (hip_w + crotch_ext, crotch_y)]),
        (
            "cubic",
            [
                (hip_w + crotch_ext, crotch_y),
                (hip_w - 15.0, crotch_y + 10.0),
                (hip_w - 20.0, crotch_y + 140.0),
                (hip_w - 15.0, waist_y),
            ],
        ),
        ("line", [(hip_w - 15.0, waist_y), (0.0, waist_y)]),
        ("line", [(0.0, waist_y), (0.0, 0.0)]),
    ]
    if not is_right:
        return left_edges

    mirrored: List[Tuple[str, List[Point2D]]] = [
        (k, [(300.0 - x, y) for x, y in pts]) for k, pts in left_edges
    ]
    return [(k, list(reversed(pts))) for k, pts in reversed(mirrored)]


def _skirt_edges(*, scale: float = 1.0) -> List[Tuple[str, List[Point2D]]]:
    waist_half = 175.0 * scale
    hem_half = 260.0 * scale
    h = 540.0 * scale
    return [
        ("line", [(-hem_half, 0.0), (hem_half, 0.0)]),
        ("line", [(hem_half, 0.0), (waist_half, h)]),
        ("line", [(waist_half, h), (-waist_half, h)]),
        ("line", [(-waist_half, h), (-hem_half, 0.0)]),
    ]


def build_top_dxf(path: Path) -> Path:
    """Create an AAMA DXF for a Top (front/back bodice + sleeves + collar)."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4

    _add_piece_block(
        doc,
        "Front_Bodice",
        (0.0, 0.0),
        _bodice_edges(is_front=True),
        notches=[(220.0, 130.0), (-220.0, 130.0)],
        grainline=((0.0, 60.0), (0.0, 360.0)),
    )

    _add_piece_block(
        doc,
        "Back_Bodice",
        (600.0, 0.0),
        _bodice_edges(is_front=False),
        notches=[(220.0, 130.0), (-220.0, 130.0)],
        grainline=((0.0, 60.0), (0.0, 360.0)),
    )
    _add_piece_block(
        doc,
        "Sleeve_Left",
        (1200.0, 0.0),
        _sleeve_edges(asym_x=8.0),
        notches=[(0.0, 440.0)],
        grainline=((0.0, 40.0), (0.0, 360.0)),
    )
    _add_piece_block(
        doc,
        "Sleeve_Right",
        (1650.0, 0.0),
        _sleeve_edges(asym_x=-8.0),
        notches=[(0.0, 440.0)],
        grainline=((0.0, 40.0), (0.0, 360.0)),
    )
    _add_piece_block(
        doc,
        "Collar",
        (2100.0, 0.0),
        _rect_edges(340.0, 65.0),
        grainline=((40.0, 32.5), (300.0, 32.5)),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path


def build_pants_dxf(path: Path) -> Path:
    """Create an AAMA DXF for Bottom Pants (4 leg panels + waistband)."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4

    _add_piece_block(
        doc,
        "Pant_Front_Left",
        (0.0, 0.0),
        _pant_edges(is_back=False, is_right=False),
        notches=[(0.0, 450.0)],
        grainline=((90.0, 100.0), (90.0, 820.0)),
    )
    _add_piece_block(
        doc,
        "Pant_Front_Right",
        (450.0, 0.0),
        _pant_edges(is_back=False, is_right=True),
        notches=[(300.0, 450.0)],
        grainline=((210.0, 100.0), (210.0, 820.0)),
    )
    _add_piece_block(
        doc,
        "Pant_Back_Left",
        (950.0, 0.0),
        _pant_edges(is_back=True, is_right=False),
        notches=[(0.0, 450.0)],
        grainline=((110.0, 100.0), (110.0, 850.0)),
    )
    _add_piece_block(
        doc,
        "Pant_Back_Right",
        (1450.0, 0.0),
        _pant_edges(is_back=True, is_right=True),
        notches=[(300.0, 450.0)],
        grainline=((190.0, 100.0), (190.0, 850.0)),
    )
    _add_piece_block(
        doc,
        "Waistband",
        (1950.0, 0.0),
        _rect_edges(900.0, 60.0),
        grainline=((100.0, 30.0), (800.0, 30.0)),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path


def build_skirt_dxf(path: Path) -> Path:
    """Create an AAMA DXF for a Skirt (front + back + waistband)."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4

    _add_piece_block(
        doc,
        "Skirt_Front",
        (0.0, 0.0),
        _skirt_edges(),
        grainline=((0.0, 60.0), (0.0, 480.0)),
    )
    _add_piece_block(
        doc,
        "Skirt_Back",
        (650.0, 0.0),
        _skirt_edges(),
        grainline=((0.0, 60.0), (0.0, 480.0)),
    )
    _add_piece_block(
        doc,
        "Waistband",
        (1300.0, 0.0),
        _rect_edges(700.0, 55.0),
        grainline=((80.0, 27.5), (620.0, 27.5)),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path


def build_dress_dxf(path: Path) -> Path:
    """
    Create an AAMA DXF for a structured Dress (bodice front w/ boundary V-dart,
    bodice back w/ Layer 8 internal dart, skirt front & back, collar, lining front & back).
    """
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4

    _add_piece_block(
        doc,
        "Bodice_Front",
        (0.0, 0.0),
        _bodice_edges(is_front=True, total_height=430.0, with_boundary_dart=True),
        notches=[(220.0, 120.0), (-220.0, 120.0)],
        grainline=((0.0, 120.0), (0.0, 340.0)),
    )
    _add_piece_block(
        doc,
        "Bodice_Back",
        (600.0, 0.0),
        _bodice_edges(is_front=False, total_height=430.0, with_boundary_dart=False),
        notches=[(220.0, 120.0), (-220.0, 120.0)],
        grainline=((0.0, 120.0), (0.0, 340.0)),
        internal_shapes=[
            ([(80.0, 250.0), (95.0, 140.0), (110.0, 250.0)], True),
        ],
    )
    _add_piece_block(
        doc,
        "Skirt_Front",
        (1200.0, 0.0),
        _skirt_edges(),
        grainline=((0.0, 60.0), (0.0, 480.0)),
    )
    _add_piece_block(
        doc,
        "Skirt_Back",
        (1850.0, 0.0),
        _skirt_edges(),
        grainline=((0.0, 60.0), (0.0, 480.0)),
    )
    _add_piece_block(
        doc,
        "Collar",
        (2500.0, 0.0),
        _rect_edges(340.0, 60.0),
        grainline=((40.0, 30.0), (300.0, 30.0)),
    )
    _add_piece_block(
        doc,
        "Lining_Front",
        (0.0, 700.0),
        _bodice_edges(is_front=True, total_height=430.0, scale=0.96),
        grainline=((0.0, 60.0), (0.0, 330.0)),
    )
    _add_piece_block(
        doc,
        "Lining_Back",
        (600.0, 700.0),
        _bodice_edges(is_front=False, total_height=430.0, scale=0.96),
        grainline=((0.0, 60.0), (0.0, 330.0)),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path


def load_curved_unseen_pattern_json() -> Dict[str, Any]:
    json_path = Path(__file__).resolve().parent / "curved_unseen_garment.json"
    return json.loads(json_path.read_text(encoding="utf-8"))
