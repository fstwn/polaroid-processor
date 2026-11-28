"""White-framed print with a round photo window on bright, grained paper (flatbed scan): synthetic scans
with known corners, and which scans use the round-window outline."""
import cv2
import numpy as np
import pytest

from polaroid_processor import detect, light, round_window
from polaroid_processor.round_window import detect_white_frame, find_round_window

PX = 12.0  # px per mm
PRINT = (88.0, 107.0)
CENTRE = (44.0, 45.8)  # window centre from the print's top left corner (mm)
DIAMETER = 77.0
PALE = (231, 223, 201)  # a blank, cream photo
DARK = (60, 70, 110)


def paper_scan(photo=PALE, angle_deg: float = 1.2, round_window: bool = True, seed: int = 0, disc=None, grain_sd: float = 14.0):
    """Return (rgb, true quad): grained paper, a shadow band right of the print, a flat white frame and
    a photo in a round (or square) window. ``disc`` = (radius mm, colour): a circle inside the photo."""
    rng = np.random.default_rng(seed)
    w, h = int(100 * PX), int(120 * PX)
    ss = 4  # supersampled masks for anti-aliased edges
    grain = cv2.GaussianBlur(rng.normal(0, grain_sd, (h, w)).astype(np.float32), (0, 0), 0.8)
    img = np.repeat((238.0 + grain)[..., None], 3, axis=2)
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    centre = np.array([w / 2 + 3.3, h / 2 - 2.1])

    def place(local_mm):
        return (np.asarray(local_mm, float) - np.array(PRINT) / 2) * PX @ rot.T + centre

    def mask(q):
        m = np.zeros((h * ss, w * ss), np.uint8)
        cv2.fillPoly(m, [np.round(q * ss - 0.5).astype(np.int32).reshape(-1, 1, 2)], 255)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255

    quad = place([[0, 0], [PRINT[0], 0], [PRINT[0], PRINT[1]], [0, PRINT[1]]])
    pm = mask(quad)
    band = cv2.GaussianBlur(mask(quad + [2.5 * PX, 0.4 * PX])[..., 0], (0, 0), 0.5 * PX)[..., None]
    img -= 28 * band * (1 - pm)
    frame = 228.0 + cv2.GaussianBlur(rng.normal(0, 0.8, (h, w)).astype(np.float32), (0, 0), 1.0)
    img = img * (1 - pm) + frame[..., None] * pm
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    if round_window:
        win = place(np.stack([CENTRE[0] + DIAMETER / 2 * np.cos(t), CENTRE[1] + DIAMETER / 2 * np.sin(t)], -1))
    else:
        win = place([[5.5, 6.0], [82.5, 6.0], [82.5, 85.0], [5.5, 85.0]])
    wm = mask(win)
    picture = np.array(photo, np.float32) + frame[..., None] - 228.0
    img = img * (1 - wm) + picture * wm
    if disc:
        radius, colour = disc
        dm = mask(place(np.stack([CENTRE[0] + radius * np.cos(t), CENTRE[1] + radius * np.sin(t)], -1)))
        img = img * (1 - dm) + (np.array(colour, np.float32) + frame[..., None] - 228.0) * dm
    return np.clip(img, 0, 255).astype(np.uint8), quad


def side_shifts_mm(truth, quad):
    """Distance from the midpoint of each true side to the midpoint of the found side, square to the side."""
    along = np.roll(truth, -1, axis=0) - truth
    normal = np.stack([along[:, 1], -along[:, 0]], axis=1) / np.linalg.norm(along, axis=1, keepdims=True)
    moved = (quad + np.roll(quad, -1, axis=0) - truth - np.roll(truth, -1, axis=0)) / 2
    return (moved * normal).sum(axis=1) / PX


@pytest.mark.parametrize("angle", [0.0, 1.2, -2.5])
def test_pale_round_window_print_is_found(angle):
    rgb, truth = paper_scan(angle_deg=angle)
    det = detect(rgb)
    assert det.background == "light"
    assert np.abs(side_shifts_mm(truth, det.quad)).max() < 0.3


def test_pale_round_window_defeats_the_square_window_method():
    rgb, truth = paper_scan()
    try:
        quad, _, _ = light.detect_light(rgb)
    except light.LightDetectionError:
        return
    assert np.abs(side_shifts_mm(truth, quad)).max() > 1.0


def test_circle_is_found():
    rgb, truth = paper_scan()
    cx, cy, r = find_round_window(rgb)
    assert abs(2 * r / PX - DIAMETER) < 1.5
    top_left = truth[0]
    assert abs(np.linalg.norm(np.array([cx, cy]) - top_left) / PX - np.hypot(*CENTRE)) < 1.5


def test_round_window_outline_is_used_even_where_the_square_window_method_would_work(monkeypatch):
    """A dark round window can be found by its tangents; the round outline is taken all the same, so
    that all round prints have their sides on the same line."""
    rgb, truth = paper_scan(photo=DARK)
    monkeypatch.setattr(round_window, "detect_light", lambda *a, **k: pytest.fail("not needed"))
    assert np.abs(side_shifts_mm(truth, detect_white_frame(rgb)[0])).max() < 0.3


def test_square_window_method_decides_when_the_circle_gives_no_outline(monkeypatch):
    rgb, _ = paper_scan(photo=DARK)
    fallback = (np.zeros((4, 2)), {}, {})

    def fail(*a, **k):
        raise light.LightDetectionError("round window: too few edge points (top: 0)")

    monkeypatch.setattr(round_window, "_outline_around", fail)
    monkeypatch.setattr(round_window, "detect_light", lambda *a, **k: fallback)
    assert detect_white_frame(rgb) is fallback


def test_square_window_stays_on_the_square_window_path():
    rgb, _ = paper_scan(photo=DARK, round_window=False)
    assert find_round_window(rgb) is None
    assert np.array_equal(detect_white_frame(rgb)[0], light.detect_light(rgb)[0])


def test_big_circle_in_a_square_photo_keeps_the_square_window_outline():
    """A plate or the sun in a pale square photo passes the circle test. The outline around it is the
    photo window (square, and far larger than the circle), so it must not replace the print outline."""
    rgb, truth = paper_scan(photo=(196, 196, 196), round_window=False, disc=(24.0, (212, 208, 196)), grain_sd=4.0)
    assert find_round_window(rgb) is not None  # premise: the disc is taken for a round window
    square = light.detect_light(rgb)[0]
    assert np.abs(side_shifts_mm(truth, square)).max() < 0.3  # premise: the square-window path is right here
    assert np.array_equal(detect_white_frame(rgb)[0], square)


def test_implausible_window_fails_before_the_edge_search(monkeypatch):
    rgb, _ = paper_scan(photo=DARK, round_window=False)
    wild = np.array([[-2e5, 40.0], [900.0, 40.0], [1000.0, 900.0], [-6e4, 700.0]])  # nearly parallel sides crossed
    monkeypatch.setattr(light, "photo_window", lambda *a, **k: wild)
    monkeypatch.setattr(light, "edge_points", lambda *a, **k: pytest.fail("the edge search must not run"))
    with pytest.raises(light.LightDetectionError, match="implausible"):
        light.detect_light(rgb)
