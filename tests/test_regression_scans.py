"""Regression against hand-reviewed corners of real scans.

- tests/data/labels.json: scans from the former input/ folder, now under $POLAROID_SAMPLES (keys keep
  the input/-relative path); the detector was tuned on these. Acceptance target
  from docs/SCOPE.md is every corner within 0.2 mm; the detector meets 0.1 mm since the edge
  bias fix (2026-10-18).
- tests/data/labels_holdout.json: scans from the user's library ($POLAROID_LIBRARY) that were
  never used for tuning; checked against the 0.2 mm target. Never tune parameters on them.
- tests/data/labels_samples.json: Go prints and printed 600 frames in the holder, and camera
  shots on white paper ($POLAROID_SAMPLES); each label carries its tolerance (tol_mm).
- tests/data/labels_flatbed.json: flatbed scans of 600 prints on white paper ($POLAROID_FLATBED),
  the user's corrected and hand-cropped outlines. Checked at the side midpoints, not at the
  corners; tolerance per label (tol_mm). The outline checked is the one a batch run proposes:
  detection, then the size repair with the print size of the batch (from baseline_flatbed.json).
- tests/data/baseline_flatbed.json: the other scans of that batch with the detector's quads; a
  no-worse set that may move at most tol_mm.

Each test is skipped when its scans are not present.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from polaroid_processor import detect, load_rgb
from polaroid_processor.detection import quad_size
from polaroid_processor.formats import POLAROID_600
from polaroid_processor.pipeline import ReviewRules, size_refit
from polaroid_processor.scale import Scale

LABELS = Path(__file__).parent / "data" / "labels.json"
HOLDOUT = Path(__file__).parent / "data" / "labels_holdout.json"
SAMPLES = Path(__file__).parent / "data" / "labels_samples.json"
SAMPLES_ROOT = Path(os.environ.get("POLAROID_SAMPLES", "E:/POLAROID_PROCESSOR_SAMPLES"))
LIBRARY = Path(os.environ.get("POLAROID_LIBRARY", "D:/11_pictures/Pictures"))
FLATBED = Path(__file__).parent / "data" / "labels_flatbed.json"
FLATBED_BASELINE = Path(__file__).parent / "data" / "baseline_flatbed.json"
FLATBED_ROOT = Path(os.environ.get("POLAROID_FLATBED", "E:/03_POLAROID_PROCESSING/999999_Polaroids_Misc_2010er"))
TOL_MM = 0.1
HOLDOUT_TOL_MM = 0.2
# input/ folders whose scans also live in the library with identical pixels (checked 2026-10-18)
LIBRARY_COPIES = {"SICK_D3": "05_roller_roids/250729_SICKalps_L2_D3", "260325_Samsoe": "02_polaroid/260226_Polaroids_Samsoe"}


def _scan_path(rel: str) -> Path:
    path = SAMPLES_ROOT / rel  # the input/ folders moved there on 2026-11-02
    folder, _, name = rel.partition("/")
    if not path.exists() and folder in LIBRARY_COPIES:
        path = LIBRARY / LIBRARY_COPIES[folder] / name
    return path


def _labels(path: Path = LABELS):
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted(data.get("scans", {}).items())


def _corner_errors_mm(path: Path, label: dict) -> np.ndarray:
    truth = np.array(label["quad"], dtype=float)
    px_per_mm = label.get("px_per_mm") or np.linalg.norm(truth[1] - truth[0]) / POLAROID_600.width_mm
    det = detect(load_rgb(str(path)))
    return np.linalg.norm(det.quad - truth, axis=1) / px_per_mm


@pytest.mark.scans
@pytest.mark.parametrize("rel,label", _labels() or [pytest.param(None, None, marks=pytest.mark.skip("no labels"))])
def test_corners_match_labels(rel, label, request):
    path = _scan_path(rel)
    if not path.exists():
        pytest.skip(f"{rel} not present")
    if label.get("known_failure"):
        request.applymarker(pytest.mark.xfail(reason=f"known detector failure: {label['known_failure']}"))
    err_mm = _corner_errors_mm(path, label)
    assert err_mm.max() <= TOL_MM, f"{rel}: corner errors (mm) {np.round(err_mm, 3).tolist()}"


NO_LABELS = [pytest.param(None, None, marks=pytest.mark.skip("no labels"))]


@pytest.mark.scans
@pytest.mark.parametrize("rel,label", _labels(HOLDOUT) or NO_LABELS)
def test_corners_match_holdout_labels(rel, label, request):
    path = LIBRARY / rel
    if not path.exists():
        pytest.skip(f"{rel} not present (set POLAROID_LIBRARY)")
    if label.get("known_failure"):
        request.applymarker(pytest.mark.xfail(reason=f"known detector failure: {label['known_failure']}"))
    err_mm = _corner_errors_mm(path, label)
    assert err_mm.max() <= HOLDOUT_TOL_MM, f"{rel}: corner errors (mm) {np.round(err_mm, 3).tolist()}"


@pytest.mark.scans
@pytest.mark.parametrize("rel,label", _labels(SAMPLES) or NO_LABELS)
def test_corners_match_sample_labels(rel, label, request):
    path = SAMPLES_ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not present (set POLAROID_SAMPLES)")
    if label.get("known_failure"):
        request.applymarker(pytest.mark.xfail(reason=f"known detector failure: {label['known_failure']}"))
    err_mm = _corner_errors_mm(path, label)
    assert err_mm.max() <= label["tol_mm"], f"{rel}: corner errors (mm) {np.round(err_mm, 3).tolist()}"


@lru_cache(maxsize=None)
def _flatbed_batch_size() -> tuple:
    """Median print size (width, height) in px of the batch: what a batch run repairs against."""
    return tuple(np.median([quad_size(np.array(b["quad"], float)) for _, b in _labels(FLATBED_BASELINE)], axis=0))


def _flatbed_outline(path: Path, px_per_mm: float) -> np.ndarray:
    rgb = load_rgb(str(path))
    entry = {"detection": detect(rgb).to_dict()}
    repaired = size_refit(entry, Scale(px_per_mm, "batch-median"), _flatbed_batch_size(), ReviewRules(), lambda: rgb)
    return np.array(repaired[0] if repaired else entry["detection"]["quad"], dtype=float)


def _side_shifts_mm(path: Path, label: dict) -> np.ndarray:
    """Signed distance (top, right, bottom, left; outward positive) from the midpoint of each side
    of the label to the midpoint of the detected side, measured square to the labelled side."""
    truth = np.array(label["quad"], dtype=float)
    quad = _flatbed_outline(path, label["px_per_mm"])
    mid = (truth + np.roll(truth, -1, axis=0)) / 2
    along = np.roll(truth, -1, axis=0) - truth
    normal = np.stack([along[:, 1], -along[:, 0]], axis=1) / np.linalg.norm(along, axis=1, keepdims=True)
    normal *= np.sign(((mid - truth.mean(0)) * normal).sum(1, keepdims=True))
    moved = (quad + np.roll(quad, -1, axis=0)) / 2 - mid
    return (moved * normal).sum(1) / label["px_per_mm"]


@pytest.mark.scans
@pytest.mark.parametrize("rel,label", _labels(FLATBED) or NO_LABELS)
def test_sides_match_flatbed_labels(rel, label, request):
    """Compares side midpoints, not corners: the hand-placed lines are turned by up to about
    0.24 deg against the visible edges, so the corners carry that rotation error and the
    midpoints do not."""
    path = FLATBED_ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not present (set POLAROID_FLATBED)")
    if label.get("known_failure"):
        request.applymarker(pytest.mark.xfail(reason=f"known detector failure: {label['known_failure']}"))
    off_mm = _side_shifts_mm(path, label)
    assert np.abs(off_mm).max() <= label["tol_mm"], f"{rel}: side shifts (mm) {np.round(off_mm, 3).tolist()}"


@pytest.mark.scans
@pytest.mark.parametrize("rel,base", _labels(FLATBED_BASELINE) or NO_LABELS)
def test_flatbed_scans_do_not_move(rel, base):
    path = FLATBED_ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not present (set POLAROID_FLATBED)")
    moved_mm = _corner_errors_mm(path, base)
    assert moved_mm.max() <= base["tol_mm"], f"{rel}: corners moved (mm) {np.round(moved_mm, 3).tolist()}"


@pytest.mark.scans
def test_rim_refit_in_a_batch_matches_the_label():
    """D3_29 (2): the holder rim runs parallel to the bottom edge, so detection alone is 0.5 mm
    too tall (known_failure above); in a batch the size proves it and the side is moved."""
    from polaroid_processor.api import make_settings, process
    folder = LIBRARY / LIBRARY_COPIES["SICK_D3"]
    name = "250928_SICKalps_L2_D3_29 (2).tif"
    if not (folder / name).exists():
        pytest.skip("SICK_D3 library folder not present")
    label = dict(_labels())["SICK_D3/" + name]
    records = []
    process([str(folder)], None, make_settings(dry_run=True), emit=records.append)
    rec = [r for r in records if r.get("type") == "result" and r["file"] == name][0]
    assert rec["status"] == "ok" and any(w.startswith("rim_refit:bottom") for w in rec["warnings"]), rec["warnings"]
    err = np.linalg.norm(np.array(rec["quad"]) - np.array(label["quad"]), axis=1) / rec["scale"]["px_per_mm"]
    assert err.max() <= TOL_MM, err
