"""Black-frame print on bright paper (flatbed scan): synthetic scans with known corners, and which
scans the frame-colour decision sends to this method."""
import cv2
import numpy as np
import pytest

from polaroid_processor import detect
from polaroid_processor.dark_on_light import dark_frame_outline
from polaroid_processor.light import is_light_background

PX = 16.0  # px per mm
PRINT = (88.0, 107.0)
SQUARE = (79.0, 79.0, 4.5, 6.0)  # window width, height, left and top frame (mm)


def flatbed_scan(angle_deg: float = 1.2, seed: int = 0, frame: float = 45.0, photo: float = 170.0,
                 round_window: bool = False, shadow: bool = True, shift_mm=(0.0, 0.0)):
    """Return (rgb, true quad): grainy paper, a speckled frame of luminance ``frame`` around a photo
    of mean luminance ``photo``, and a soft shadow band on the paper right of and below the print."""
    rng = np.random.default_rng(seed)
    w, h = int(100 * PX), int(120 * PX)
    ss = 4  # supersampled masks for anti-aliased edges
    grain = cv2.GaussianBlur(rng.normal(0, 4.0, (h, w)).astype(np.float32), (0, 0), 1.0)
    img = np.full((h, w), 235.0, np.float32) + grain
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    centre = np.array([w / 2 + 3.3, h / 2 - 2.1]) + np.array(shift_mm) * PX

    def place(local_mm):
        return (np.asarray(local_mm, float) - np.array(PRINT) / 2) * PX @ rot.T + centre

    def rect(x0, y0, x1, y1):
        return place([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    def mask(q):
        m = np.zeros((h * ss, w * ss), np.uint8)
        cv2.fillPoly(m, [np.round(q * ss - 0.5).astype(np.int32).reshape(-1, 1, 2)], 255)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    quad = rect(0, 0, *PRINT)
    pm = mask(quad)
    if shadow:  # the print lies on the paper: a grey band about 1 mm wide, 35 levels at the edge
        band = cv2.GaussianBlur(mask(quad + [0.7 * PX, 0.5 * PX]), (0, 0), 0.4 * PX)
        img -= 35 * band * (1 - pm)
    layer = frame + rng.normal(0, 4.0, (h, w)).astype(np.float32)
    specks = rng.random((h, w)) < 0.01
    layer[specks] = rng.uniform(frame, min(250.0, frame + 150), int(specks.sum()))
    img = img * (1 - pm) + layer * pm
    ww, wh, left, top = SQUARE
    if round_window:
        t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        win = place(np.stack([left + ww / 2 + ww / 2 * np.cos(t), top + wh / 2 + ww / 2 * np.sin(t)], -1))
    else:
        win = rect(left, top, left + ww, top + wh)
    picture = cv2.GaussianBlur(rng.uniform(photo - 25, photo + 25, (h // 16, w // 16)).astype(np.float32), (0, 0), 1.0)
    picture = cv2.resize(picture, (w, h), interpolation=cv2.INTER_CUBIC)
    wm = mask(win)
    img = img * (1 - wm) + picture * wm
    rgb = np.clip(np.repeat(img[..., None], 3, axis=2), 0, 255).astype(np.uint8)
    return rgb, quad


@pytest.mark.parametrize("angle,seed,photo,round_window,shadow", [
    (1.2, 0, 170.0, False, True),
    (-0.7, 1, 225.0, True, True),  # a round window as bright as the paper
    (3.5, 2, 40.0, False, False),  # a photo as dark as the frame
])
def test_black_frame_print_on_paper_is_found(angle, seed, photo, round_window, shadow):
    rgb, truth = flatbed_scan(angle, seed, photo=photo, round_window=round_window, shadow=shadow)
    assert is_light_background(rgb)
    det = detect(rgb)
    assert det.background == "light"
    err_mm = np.linalg.norm(det.quad - truth, axis=1).max() / PX
    assert err_mm < 0.15, (det.quad, truth)
    assert set(det.edges) == {"top", "right", "bottom", "left"}
    for st in det.edges.values():
        assert st.n_inliers >= 0.9 * st.n_points >= 6 and st.mad_px / PX < 0.1


def test_16_bit_scan():
    rgb, truth = flatbed_scan()
    det = detect(rgb.astype(np.uint16) * 257)
    assert np.linalg.norm(det.quad - truth, axis=1).max() / PX < 0.15


def test_routing_takes_a_black_frame():
    rgb, truth = flatbed_scan()
    rough = dark_frame_outline(rgb)
    assert rough is not None
    assert np.linalg.norm(rough - truth, axis=1).max() / PX < 1.0


@pytest.mark.parametrize("kwargs", [
    dict(frame=225.0, photo=40.0),  # white frame, dark square photo: the dark shape is the photo
    dict(frame=225.0, photo=40.0, round_window=True),  # ... dark round photo
    dict(frame=225.0, photo=170.0),
    dict(frame=150.0, photo=40.0),  # a frame darker than the paper, but not clearly
], ids=["white-dark-square", "white-dark-round", "white-light", "grey-frame"])
def test_routing_leaves_other_frames_on_the_light_path(kwargs):
    rgb, _ = flatbed_scan(**kwargs)
    assert dark_frame_outline(rgb) is None


def test_routing_leaves_a_print_cut_by_the_scan_border():
    rgb, _ = flatbed_scan(shift_mm=(12.0, 0.0))
    assert dark_frame_outline(rgb) is None
