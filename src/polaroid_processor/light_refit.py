"""Size repair of a light-background outline with one side far off (tape, handwriting, torn emulsion).

The batch says how large the print is. When the outline misses that size along one axis and exactly
one of its sides fits its edge points badly, the print edge is expected at the opposite side plus the
batch size. :func:`light.edge_points` looks for it there, and the side moves only onto an edge found
close to that line, like the holder's rim refit. Without one, the side stays as detected.

A moved side is a proposal: the scan stays in review (see ``pipeline.evaluate``).

Limits: a side placed wrongly but cleanly (a straight tape edge across the whole print) has good
edge statistics, so nothing says which side is wrong and nothing is moved. A curled print can be
shorter in the scan than the batch size; its edge is then not near the expected line, and nothing
is moved either.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from . import light
from .detection import quad_size

_OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
_AXIS = {"left": 0, "right": 0, "top": 1, "bottom": 1}  # index into (width, height) that the side bounds

SIZE_GUARD = 0.05  # the opposite side may differ this much from the batch: else it is another format
SEARCH_BACK_MM = 3.5  # the edge search starts this far inside the expected line, on the frame
ABOUT_MM = 0.6  # a real edge lies this close to the expected line, at both ends
MAX_TILT_DEG = 0.5  # ... and this close to parallel with the opposite side
MIN_SHARE = 0.5  # ... with at least this share of the edge points on one line
MIN_ON_LINE = 10


def bad_sides(edges: Dict[str, dict], px_mm: float, mad_mm: float, bow_mm: float, min_share: float) -> list:
    """Sides whose edge points do not make a straight line (the review rules' own limits)."""
    out = []
    for side, st in edges.items():
        n = st.get("n_points") or 0
        if (st["mad_px"] / px_mm > mad_mm or abs(st.get("bow_px") or 0.0) / px_mm > bow_mm
                or (n and st.get("n_inliers", n) / n < min_share)):
            out.append(side)
    return out


def far_off_side(quad: np.ndarray, edges: Dict[str, dict], ref_size: Tuple[float, float], px_mm: float,
                 outlier_mm: float, mad_mm: float, bow_mm: float, min_share: float) -> Optional[str]:
    """The one side to place again, or None: exactly one side fits badly, the print misses the batch
    size along the axis that side bounds, and the opposite side has about the batch length."""
    bad = bad_sides(edges, px_mm, mad_mm, bow_mm, min_share)
    if len(bad) != 1:
        return None
    side = bad[0]
    axis = _AXIS[side]
    if abs(quad_size(quad)[axis] - ref_size[axis]) <= outlier_mm * px_mm:
        return None
    a, b = light._SIDE_CORNERS[_OPPOSITE[side]]
    if abs(float(np.linalg.norm(quad[b] - quad[a])) / ref_size[1 - axis] - 1) > SIZE_GUARD:
        return None
    return side


def _along(quad: np.ndarray, side: str) -> Tuple[np.ndarray, np.ndarray]:
    """(unit direction, unit outward normal) of a side."""
    a, b = light._SIDE_CORNERS[side]
    t = (quad[b] - quad[a]) / np.linalg.norm(quad[b] - quad[a])
    n = np.array([-t[1], t[0]])
    if np.dot((quad[a] + quad[b]) / 2 - quad.mean(0), n) < 0:
        n = -n
    return t, n


def _with_side(quad: np.ndarray, side: str, line: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """``quad`` with ``side`` on ``line`` (point, direction); the neighbouring sides keep their lines."""
    out = quad.copy()
    for i in light._SIDE_CORNERS[side]:
        other = next(s for s, c in light._SIDE_CORNERS.items() if i in c and s != side)
        u, v = light._SIDE_CORNERS[other]
        out[i] = light._intersect(line, (quad[u], (quad[v] - quad[u]) / np.linalg.norm(quad[v] - quad[u])))
    return out


def expected_outline(quad: np.ndarray, side: str, ref_size: Tuple[float, float]) -> np.ndarray:
    """``side`` parallel to the opposite side, the batch size away from it."""
    opp = _OPPOSITE[side]
    t, n = _along(quad, opp)
    return _with_side(quad, side, (quad[light._SIDE_CORNERS[opp][0]] - n * ref_size[_AXIS[side]], t))


def real_edge(rgb: np.ndarray, expected: np.ndarray, side: str, px_mm: float) -> Optional[np.ndarray]:
    """``expected`` with ``side`` on the print edge found near it, or None."""
    t, n = _along(expected, side)
    corners = list(light._SIDE_CORNERS[side])
    inside = expected.copy()
    inside[corners] -= n * SEARCH_BACK_MM * px_mm
    lum = cv2.GaussianBlur(light._luminance(rgb), (0, 0), 1.0)
    p = replace(light.LightParams(), max_mm=SEARCH_BACK_MM + 3.0)
    pts = light.edge_points(lum, inside, px_mm, p)[side]
    fit = light._fit_line(pts) if len(pts) >= MIN_ON_LINE else None
    if fit is None:
        return None
    c, d, keep, _ = fit
    if keep.sum() < max(MIN_ON_LINE, MIN_SHARE * len(pts)):
        return None
    if abs(t[0] * d[1] - t[1] * d[0]) > np.sin(np.deg2rad(MAX_TILT_DEG)):
        return None
    found = _with_side(expected, side, (c, d))
    if np.abs((found[corners] - expected[corners]) @ n).max() > ABOUT_MM * px_mm:
        return None
    return found


def repair(rgb: np.ndarray, quad: np.ndarray, side: str, ref_size: Tuple[float, float],
           px_mm: float) -> Optional[Tuple[np.ndarray, dict]]:
    """(new quad, refit info) with ``side`` on the print edge at about the batch size, or None."""
    new = real_edge(rgb, expected_outline(quad, side, ref_size), side, px_mm)
    if new is None:
        return None
    corners = list(light._SIDE_CORNERS[side])
    shift = float(((new[corners] - quad[corners]) @ _along(quad, side)[1]).mean())  # outward positive
    return new, {"side": side, "shift_px": round(shift, 1), "proposal": True, "source": "batch size, real edge"}
