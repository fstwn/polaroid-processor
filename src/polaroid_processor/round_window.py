"""White-framed print with a round photo window, on bright paper (flatbed scans of round-frame prints).

The light-background detector (:mod:`light`) takes the four straight sides of the photo window as its
start. A round window has none: on a pale photo the strongest "window" line is then the print's own
edge, or the grain of the paper beside it, and the edge search starts outside the print. Here the
window is found as a circle, and only that first step differs:

1. circle candidates (Hough) on a small image, rated by their support: the share of directions whose
   strongest radial colour step lies on the circle;
2. it counts as a round window only when the support is high and the frame fills the corners of the
   square around the circle (:func:`find_round_window`). Everything else stays on the square-window path;
3. the square around the circle stands in for the photo window, and :func:`light.edge_points` finds
   the print edge from there, as on the square-window path. A second pass turns the square with the
   print, so that the segments run along the edges;
4. the result is taken only when it has the proportions of a round-frame print around that
   circle (:func:`detect_white_frame`); otherwise the square-window path decides. A circle is
   preferred even where that path would find the print, so that every round print has its sides
   on the same line (the inner start of the bright rim along a flatbed scan's sides).

The frame, the paper and its grain are not told apart here: with the window in the right place,
the plateau test of :func:`light.edge_points` ends at the print edge.

Limits:

- The window of a round-frame 600 print (about 77 mm) sets the mm scale of the search. A Go print
  with a round window (Go Round Frame film) would be routed here too, with a wrong mm scale. Untested.
- Untested on camera shots of round-frame prints.

Coordinates are full-resolution pixels, continuous, pixel ``i`` spanning ``[i, i+1)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .light import LightDetectionError, LightParams, _fit_line, _luminance, _quad, detect_light, edge_points, side_stats


@dataclass(frozen=True)
class RoundParams:
    analysis_long_edge: int = 600  # long edge of the image that finds the circle
    radius: tuple = (0.2, 0.48)  # window radius, share of the image's short edge
    candidates: int = 20  # Hough candidates rated per image (gray and blue each)
    refine: int = 3  # best candidates whose centre and radius are refined (2 px, then 1 px steps)
    step: float = 6.0  # min radial colour step (Sobel, 8 bit) that counts for a direction
    min_support: float = 0.6  # share of directions with the step on the circle (round: 0.9+, square: below 0.35)
    corner_at: float = 1.22  # the frame test samples this far out (radii) in the four diagonals
    corner_size: float = 0.05  # half size of those patches (radii)
    corner_level: float = 0.8  # each patch at least this share of the paper level
    corner_spread: float = 30.0  # ... and smooth: 10th to 90th percentile at most this (8 bit)
    window_mm: float = 77.0  # diameter of the round window; only sets the mm scale of the search
    turn: float = 0.2  # second pass when the print is turned by more than this (degrees)
    # the gate: only an outline with the proportions of a round-frame print is taken
    # (22 round-frame prints measure aspect 0.819 to 0.821 and short side / diameter 1.132 to 1.143)
    aspect: tuple = (0.78, 0.85)  # short / long side of a print
    size_to_window: tuple = (1.05, 1.25)  # short side / window diameter: 88 / 77 = 1.14


_ANGLES = np.deg2rad(np.arange(360))


def _support(grads, cx: float, cy: float, r: float, p: RoundParams) -> float:
    """Share of directions whose strongest radial step near the circle lies on it."""
    ca, sa = np.cos(_ANGLES)[None, :], np.sin(_ANGLES)[None, :]
    rad = np.arange(0.94 * r, 1.06 * r, 0.5)
    x = (cx + rad[:, None] * ca).astype(np.float32)
    y = (cy + rad[:, None] * sa).astype(np.float32)
    best = 0
    for gx, gy in grads:  # per colour channel: a pale photo often differs from the frame in one only
        radial = cv2.remap(gx, x, y, cv2.INTER_LINEAR) * ca + cv2.remap(gy, x, y, cv2.INTER_LINEAR) * sa
        best = np.maximum(best, np.abs(radial))
    k = best.argmax(axis=0)
    near = np.abs(rad[k] - r) <= max(1.0, 0.012 * r)
    return float((near & (best[k, np.arange(len(_ANGLES))] > p.step)).mean())


def _frame_in_corners(small: np.ndarray, cx: float, cy: float, r: float, p: RoundParams) -> bool:
    """True when the four diagonal patches just outside the circle are bright and smooth: frame."""
    low = small.min(axis=2).astype(np.float32)
    h, w = low.shape
    b = max(2, int(0.02 * min(h, w)))
    paper = float(np.median(np.concatenate([low[:b].ravel(), low[-b:].ravel(), low[:, :b].ravel(),
                                            low[:, -b:].ravel()])))
    q = max(2, int(p.corner_size * r))
    for angle in (45, 135, 225, 315):
        x = int(cx + p.corner_at * r * np.cos(np.deg2rad(angle)))
        y = int(cy + p.corner_at * r * np.sin(np.deg2rad(angle)))
        if not (q <= x < w - q and q <= y < h - q):
            return False
        patch = low[y - q:y + q + 1, x - q:x + q + 1]
        if np.median(patch) < p.corner_level * paper or np.subtract(*np.percentile(patch, [90, 10])) > p.corner_spread:
            return False
    return True


def find_round_window(rgb: np.ndarray, p: RoundParams = RoundParams()) -> Optional[Tuple[float, float, float]]:
    """The routing decision: centre and radius (full resolution) of a round photo window in a frame,
    or None (square window, or unclear: the square-window path)."""
    if rgb.dtype == np.uint16:
        rgb = (rgb >> 8).astype(np.uint8)
    h, w = rgb.shape[:2]
    f = max(1.0, max(h, w) / p.analysis_long_edge)
    small = cv2.resize(np.ascontiguousarray(rgb[..., :3]), (int(round(w / f)), int(round(h / f))),
                       interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), 1.0)
    grads = [(cv2.Sobel(blur[..., i], cv2.CV_32F, 1, 0), cv2.Sobel(blur[..., i], cv2.CV_32F, 0, 1)) for i in range(3)]
    short = min(blur.shape[:2])
    found = []
    for img, param1, param2 in ((cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY), 30, 15), (blur[..., 2], 20, 10)):
        circles = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=1.5, minDist=short / 20, param1=param1, param2=param2,
                                   minRadius=int(p.radius[0] * short), maxRadius=int(p.radius[1] * short))
        if circles is not None:
            found += [tuple(float(v) for v in c) for c in circles[0][:p.candidates]]
    if not found:
        return None
    found.sort(key=lambda c: -_support(grads, *c, p))
    def around(circles, d: float):
        steps = (-d, 0.0, d)
        return max(((_support(grads, x + dx, y + dy, rr + dr, p), x + dx, y + dy, rr + dr)
                    for x, y, rr in circles for dx in steps for dy in steps for dr in steps))

    support, cx, cy, r = around([around(found[:p.refine], 2.0)[1:]], 1.0)
    if support < p.min_support or not _frame_in_corners(small, cx, cy, r, p):
        return None
    sx, sy = w / small.shape[1], h / small.shape[0]
    return cx * sx, cy * sy, r * (sx + sy) / 2


def _square(cx: float, cy: float, r: float, angle: float) -> np.ndarray:
    """The square (tl, tr, br, bl) around the circle, turned by ``angle`` (radians, clockwise on screen)."""
    u = np.array([np.cos(angle), np.sin(angle)]) * r
    v = np.array([-u[1], u[0]])
    c = np.array([cx, cy])
    return np.array([c - u - v, c + u - v, c + u + v, c - u + v])


def _outline_around(rgb: np.ndarray, circle: Tuple[float, float, float], p: RoundParams):
    """(quad, per-side stats, points) of the print around a round window. Raises
    :class:`light.LightDetectionError` when a side gives too few edge points."""
    cx, cy, r = circle
    lp = LightParams()
    lum = cv2.GaussianBlur(_luminance(rgb), (0, 0), 1.0)
    px_mm = 2 * r / p.window_mm

    def outline(angle: float):
        pts = edge_points(lum, _square(cx, cy, r, angle), px_mm, lp)
        lines, stats = {}, {}
        for side, sp in pts.items():
            fit = _fit_line(sp) if len(sp) >= lp.min_points else None
            if fit is None:
                raise LightDetectionError(f"round window: too few edge points ({side}: {len(sp)})")
            lines[side] = fit[:2]
            stats[side] = side_stats(sp, fit, np.array([cx, cy]))
        return _quad(lines), stats, pts

    quad, stats, pts = outline(0.0)
    top, bottom = quad[1] - quad[0], quad[2] - quad[3]
    angle = float(np.arctan2(top[1] + bottom[1], top[0] + bottom[0]))
    return outline(angle) if abs(np.degrees(angle)) > p.turn else (quad, stats, pts)


def _plausible(quad: np.ndarray, r: float, p: RoundParams) -> bool:
    """True when ``quad`` has the proportions of a round-frame print around a window of radius ``r``."""
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    short, long_ = sorted(((sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2))
    return (p.aspect[0] <= short / long_ <= p.aspect[1]
            and p.size_to_window[0] <= short / (2 * r) <= p.size_to_window[1])


def detect_white_frame(rgb: np.ndarray, p: RoundParams = RoundParams()):
    """Outline of a white-framed print: around its round window when it has one, else
    :func:`light.detect_light`.

    The square-window path also decides when the outline around a found circle does not have the
    proportions of a round-frame print: the circle was then something in the photo, or the search
    went astray."""
    circle = find_round_window(rgb, p)
    if circle is not None:
        try:
            round_ = _outline_around(rgb, circle, p)
        except LightDetectionError:
            pass
        else:
            if _plausible(round_[0], circle[2], p):
                return round_
    return detect_light(rgb)
