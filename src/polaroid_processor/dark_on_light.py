"""Print with a dark frame on bright paper (flatbed scans of black-frame prints).

The light-background detector (:mod:`light`) looks for the photo window and a flat white frame;
a black, speckled frame gives neither. Here the whole print is simply a dark shape on bright
paper:

1. the paper level is the median luminance of the image border;
2. the print is the largest region clearly darker than the paper, its holes (the photo) filled;
3. it counts as a dark frame only when the shape has a print's proportions and the band just
   inside every side is dark (:func:`frame_levels`). A white-framed print fails this: its dark
   region is the photo, which is square or round. Everything else stays on the light path;
4. per side, edge points at full resolution: the 50 % crossing between the frame level and the
   paper level just outside (the paper next to a print is often shaded, so the level is local);
5. a robust line per side, the corners skipped; the corners are the line intersections.

Limits:

- Only the aspect window (0.78 to 0.85) keeps a white-framed print with a dark rectangular photo of
  that ratio off this path. Spectra / Image prints (photo about 92 x 73 mm, 0.79) or a hand-cut mount
  would be routed here, and the photo edge returned as the outline. These formats are unsupported; the
  size check flags them when the scale does not come from that one scan alone.
- The mm scale of the search is the rough short side over 88 mm, so a black-frame Go on paper
  (53.5 mm) gets bands about 1.64 times too wide. Untested.

Coordinates are full-resolution pixels, continuous, pixel ``i`` spanning ``[i, i+1)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np

from .light import SIDES, _SIDE_CORNERS, LightDetectionError, _fit_line, _luminance, _quad, side_stats


@dataclass(frozen=True)
class DarkParams:
    analysis_long_edge: int = 1000  # long edge of the image that finds the dark shape
    border_share: float = 0.02  # outer band of the image that gives the paper level
    dark_share: float = 0.5  # darker than this share of the paper level: dark (print, frame)
    open_share: float = 0.008  # morphological opening, share of the long edge (pencil marks, dust)
    min_area: float = 0.15  # the dark shape covers at least this share of the image
    min_fill: float = 0.96  # shape area / its minimum-area rectangle (a rectangle with round corners)
    aspect: tuple = (0.78, 0.85)  # short / long side of a print (600 0.82, Go 0.81); a window is 1.0
    # frame colour: median of the band this far inside each side (shares of the short side), over the
    # side without its corners, at most dark_share of the paper level
    frame_band: tuple = (0.012, 0.04)
    short_mm: float = 88.0  # short side of a 600 print; only sets the mm scale of the search
    seg_mm: float = 4.0  # edge points: segment length along a side
    end_skip: float = 0.08  # share of each side ignored at the ends
    search_mm: float = 2.0  # edge search reaches this far outside and inside the rough line
    frame_mm: tuple = (0.6, 1.6)  # frame level: this far inside the rough line
    paper_mm: tuple = (0.5, 1.2)  # paper level: this far outside the rough line
    min_contrast: float = 40.0  # min paper - frame level (8 bit)
    crossing: float = 0.5  # crossing level between frame and paper
    min_points: int = 6


def paper_level(lum: np.ndarray, p: DarkParams = DarkParams()) -> float:
    """Median luminance of the image border."""
    h, w = lum.shape
    b = max(2, int(p.border_share * min(h, w)))
    band = np.concatenate([lum[:b].ravel(), lum[-b:].ravel(), lum[:, :b].ravel(), lum[:, -b:].ravel()])
    return float(np.median(band))


def _order(box: np.ndarray) -> np.ndarray:
    """Corners of a rectangle as tl, tr, br, bl."""
    s, d = box.sum(axis=1), box[:, 1] - box[:, 0]
    return np.array([box[np.argmin(s)], box[np.argmin(d)], box[np.argmax(s)], box[np.argmax(d)]], float)


def _outward(quad: np.ndarray, side: str):
    """Start, end, length, unit direction and outward unit normal of ``side`` of ``quad``."""
    a, b = _SIDE_CORNERS[side]
    p0, p1 = quad[a], quad[b]
    length = float(np.linalg.norm(p1 - p0))
    t = (p1 - p0) / length
    n = np.array([-t[1], t[0]])
    if np.dot((p0 + p1) / 2 - quad.mean(axis=0), n) < 0:
        n = -n
    return p0, p1, length, t, n


def dark_shape(lum: np.ndarray, paper: float, p: DarkParams = DarkParams()) -> Optional[np.ndarray]:
    """Rough quad of the largest dark region, when it is a print-shaped rectangle inside the image.
    ``lum`` is the analysis image; the quad is in its continuous coordinates."""
    h, w = lum.shape
    mask = (lum < p.dark_share * paper).astype(np.uint8)
    k = max(3, int(p.open_share * max(h, w)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:  # cut by the scan border
        return None
    rect = cv2.minAreaRect(c)
    rw, rh = rect[1]
    # the contour runs through the outer pixel centres: one pixel larger as an area
    rw, rh = rw + 1, rh + 1
    area = cv2.contourArea(c) + cv2.arcLength(c, True) / 2
    if rw * rh < p.min_area * h * w or area < p.min_fill * rw * rh:
        return None
    if not p.aspect[0] <= min(rw, rh) / max(rw, rh) <= p.aspect[1]:
        return None
    box = cv2.boxPoints((rect[0], (rw, rh), rect[2]))
    return _order(box + 0.5)  # pixel centre -> continuous


def frame_levels(lum: np.ndarray, quad: np.ndarray, p: DarkParams = DarkParams()) -> Dict[str, float]:
    """Per side, the median luminance of the band just inside ``quad``."""
    short = min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0]))
    depth = np.linspace(p.frame_band[0], p.frame_band[1], 8) * short
    out = {}
    for side in SIDES:
        p0, _, length, t, n = _outward(quad, side)
        s = np.linspace(p.end_skip * length, (1 - p.end_skip) * length, 200)
        pts = p0 + s[:, None, None] * t - depth[None, :, None] * n
        x, y = (pts[..., 0] - 0.5).astype(np.float32), (pts[..., 1] - 0.5).astype(np.float32)
        out[side] = float(np.median(cv2.remap(lum, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
    return out


def dark_frame_outline(rgb: np.ndarray, p: DarkParams = DarkParams()) -> Optional[np.ndarray]:
    """The routing decision: the rough outline (full resolution) of a print whose frame is clearly
    darker than the paper, or None (white or unclear frame: the light path)."""
    lum = _luminance(rgb)
    h, w = lum.shape
    f = max(1.0, max(h, w) / p.analysis_long_edge)
    small = cv2.resize(lum, (int(round(w / f)), int(round(h / f))), interpolation=cv2.INTER_AREA)
    paper = paper_level(small, p)
    quad = dark_shape(small, paper, p)
    if quad is None or max(frame_levels(small, quad, p).values()) > p.dark_share * paper:
        return None
    return quad * [w / small.shape[1], h / small.shape[0]]


def edge_points(lum: np.ndarray, rough: np.ndarray, p: DarkParams = DarkParams()) -> Dict[str, np.ndarray]:
    """Per side, print edge points: per segment along the side (its median profile), the crossing
    between the frame level and the local paper level, walking outward from the frame."""
    px_mm = min(np.linalg.norm(rough[1] - rough[0]), np.linalg.norm(rough[3] - rough[0])) / p.short_mm
    out = {}
    for side in SIDES:
        p0, _, length, t, n = _outward(rough, side)
        d = np.arange(-p.search_mm * px_mm, p.search_mm * px_mm + 1, 1.0)  # inside first
        seg = max(8, int(p.seg_mm * px_mm))
        inside = (d >= -p.frame_mm[1] * px_mm) & (d <= -p.frame_mm[0] * px_mm)
        outside = (d >= p.paper_mm[0] * px_mm) & (d <= p.paper_mm[1] * px_mm)
        pts = []
        for s0 in np.arange(p.end_skip * length, (1 - p.end_skip) * length - seg, seg / 2):
            S, D = np.meshgrid(s0 + np.arange(seg), d)
            x = (p0[0] + S * t[0] + D * n[0] - 0.5).astype(np.float32)
            y = (p0[1] + S * t[1] + D * n[1] - 0.5).astype(np.float32)
            prof = np.median(cv2.remap(lum, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), axis=1)
            level0, level1 = float(np.median(prof[inside])), float(np.median(prof[outside]))
            if level1 - level0 < p.min_contrast:
                continue
            lev = level0 + p.crossing * (level1 - level0)
            start = int(np.argmax(inside))  # innermost frame sample
            above = np.flatnonzero(prof[start:] >= lev)
            if not above.size or above[0] == 0:
                continue
            j = start + int(above[0])
            pos = d[j - 1] + (lev - prof[j - 1]) / max(1e-9, float(prof[j] - prof[j - 1]))
            pts.append(p0 + (s0 + (seg - 1) / 2) * t + pos * n)
        out[side] = np.array(pts, float).reshape(-1, 2)
    return out


def detect_dark_frame(rgb: np.ndarray, p: DarkParams = DarkParams()):
    """Returns (quad, per-side stats, points) like :func:`light.detect_light`, or None when the
    frame is not dark. Raises :class:`light.LightDetectionError` when a dark frame gives no outline."""
    rough = dark_frame_outline(rgb, p)
    if rough is None:
        return None
    lum = cv2.GaussianBlur(_luminance(rgb), (0, 0), 1.0)
    pts = edge_points(lum, rough, p)
    lines, stats = {}, {}
    centre = rough.mean(axis=0)
    for side, sp in pts.items():
        fit = _fit_line(sp) if len(sp) >= p.min_points else None
        if fit is None:
            raise LightDetectionError(f"dark frame: too few edge points ({side}: {len(sp)})")
        lines[side] = fit[:2]
        stats[side] = side_stats(sp, fit, centre)
    return _quad(lines), stats, pts
