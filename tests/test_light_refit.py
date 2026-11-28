"""Size repair of a light-background outline with one side far off: which side, where it goes, and that
the scan stays in review."""
import numpy as np
import pytest

from polaroid_processor import light_refit
from polaroid_processor.pipeline import ReviewRules, Settings, apply_refit, evaluate, size_refit
from polaroid_processor.scale import Scale

from test_light_background import PRINT, PX, paper_shot

REF = (PRINT[0] * PX, PRINT[1] * PX)
SIDES = ("top", "right", "bottom", "left")


def stats(*bad):
    return {s: {"n_points": 30, "n_inliers": 30, "mad_px": (1.0 if s in bad else 0.02) * PX, "bow_px": 0.0,
                "max_px": 1.0} for s in SIDES}


def cut_top(truth, left_mm=1.2, right_mm=2.4):
    """``truth`` with the top moved into the print and turned, as along a strip of tape."""
    quad = truth.copy()
    for corner, down, depth in ((0, 3, left_mm), (1, 2, right_mm)):
        along = truth[down] - truth[corner]
        quad[corner] += along / np.linalg.norm(along) * depth * PX
    return quad


def entry(quad, edges, background="light"):
    return {"detection": {"quad": np.round(quad, 2).tolist(), "edges": edges, "background": background}}


def off_mm(truth, quad, side):
    a, b = {"top": (0, 1), "bottom": (3, 2)}[side]
    t = (truth[b] - truth[a]) / np.linalg.norm(truth[b] - truth[a])
    n = np.array([-t[1], t[0]])
    return abs(float(((quad[a] + quad[b]) / 2 - (truth[a] + truth[b]) / 2) @ n)) / PX


def repair(rgb, quad, edges=None, ref=REF, load=None):
    e = entry(quad, edges or stats("top"))
    return e, size_refit(e, Scale(PX, "ppi"), ref, ReviewRules(), load or (lambda: rgb))


def not_loaded():
    raise AssertionError("nothing to repair: the scan must not be loaded")


def test_cut_top_goes_to_the_print_edge():
    rgb, truth = paper_shot()
    _, found = repair(rgb, cut_top(truth))
    quad, info = found
    assert info["side"] == "top" and info["source"] == "batch size, real edge" and info["proposal"]
    assert off_mm(truth, quad, "top") < 0.2
    assert info["shift_px"] / PX == pytest.approx(1.8, abs=0.2)  # outward
    np.testing.assert_allclose(quad[2:], cut_top(truth)[2:], atol=0.01)  # the opposite side stays


@pytest.mark.parametrize("batch_off_mm", [-4.0, 4.0], ids=["print taller than the batch", "print shorter"])
def test_without_an_edge_at_the_batch_size_the_side_stays(batch_off_mm):
    """A curled print is shorter in the scan: the edge is not where the batch size says."""
    rgb, truth = paper_shot()
    e, found = repair(rgb, cut_top(truth), ref=(REF[0], REF[1] + batch_off_mm * PX))
    assert found is None and "refit" not in e["detection"]
    status, warnings, _ = evaluate(e, Scale(PX, "ppi"), ReviewRules(), REF)
    assert status == "needs_review"
    assert not any(w.startswith(("size_repair", "hint:check")) for w in warnings), warnings


def test_a_blank_scan_moves_nothing():
    rgb, truth = paper_shot()
    assert repair(rgb, cut_top(truth), load=lambda: np.full_like(rgb, 220))[1] is None


@pytest.mark.parametrize("edges", [stats(), stats("top", "left")], ids=["no bad side", "two bad sides"])
def test_only_exactly_one_bad_side_is_moved(edges):
    rgb, truth = paper_shot()
    assert repair(rgb, cut_top(truth), edges, load=not_loaded)[1] is None


def test_a_print_of_the_batch_size_is_not_repaired():
    rgb, truth = paper_shot()
    assert repair(rgb, truth, load=not_loaded)[1] is None


def test_another_print_size_is_not_repaired():
    rgb, truth = paper_shot()
    go = (53.5 * PX, 65.8 * PX)
    assert repair(rgb, cut_top(truth), ref=go, load=not_loaded)[1] is None


def test_too_few_edge_points_on_one_line_count_as_bad():
    edges = stats()
    edges["top"]["n_inliers"] = 10
    assert light_refit.bad_sides(edges, PX, 0.3, 0.4, 0.6) == ["top"]


def test_the_repaired_scan_stays_in_review_with_a_hint():
    rgb, truth = paper_shot()
    rules, scale = ReviewRules(), Scale(PX, "ppi")
    e, (quad, info) = repair(rgb, cut_top(truth))
    detected = e["detection"]["quad"]
    assert evaluate(e, scale, rules, REF)[0] == "needs_review"
    apply_refit(e, quad, info, rgb, PX, Settings())  # flatten "auto": a light outline is still not traced
    assert e["detection"]["quad_detected"] == detected and "curves" not in e["detection"]
    status, warnings, _ = evaluate(e, scale, rules, REF)
    assert status == "needs_review"  # never ok on its own, though size and the other sides are fine
    assert any(w.startswith("size_repair:top:+1.") for w in warnings), warnings
    assert any(w.startswith("hint:check the top side") for w in warnings), warnings
    assert not any(w.startswith(("edge_noisy:top", "size_outlier", "not_parallel", "rim_refit")) for w in warnings), warnings
    assert size_refit(e, scale, REF, rules, not_loaded) is None  # once only
    e["override"] = {"quad": e["detection"]["quad"], "author": "human"}
    assert evaluate(e, scale, rules, REF)[0] == "ok"
