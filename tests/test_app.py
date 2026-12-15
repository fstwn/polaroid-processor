"""The v2 app: detect-only runs, crop previews, project list and counts, progress and cancel."""
import io
import json
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest
import tifffile
from PIL import Image

from polaroid_processor import api
from polaroid_processor.app import AppState, make_server
from polaroid_processor.app.project import project_summary
from polaroid_processor.cli import main
from polaroid_processor.manifest import Manifest
from polaroid_processor.preview import preview_key

from synth import PX_PER_MM, make_scan

PPI = PX_PER_MM * 25.4


@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    """Two synthetic scans plus a blank one that cannot be detected."""
    d = tmp_path_factory.mktemp("app_scans")
    for i, frame in enumerate(["white", "gold"]):
        rgb, _ = make_scan(frame, 0.3 * i, seed=60 + i)
        tifffile.imwrite(str(d / f"a_{frame}.tif"), rgb, photometric="rgb")
    tifffile.imwrite(str(d / "a_blank.tif"), np.zeros((500, 400, 3), np.uint8), photometric="rgb")
    return d


@pytest.fixture
def src(scans, tmp_path):
    """A fresh copy of the input folder, so a test can add scans."""
    d = tmp_path / "scans"
    shutil.copytree(scans, d)
    return d


def settings(**kw):
    return api.make_settings(ppi=PPI, workers=1, **kw)


def test_detect_only_stores_detections_and_previews(src, tmp_path):
    out = tmp_path / "out"
    summary = api.process([str(src)], str(out), settings(export=False, previews=True))
    assert summary["exported"] == 0 and summary["counts"].get("failed") == 1 and not summary["cancelled"]
    m = Manifest(str(out))
    assert sorted(m.scans) == ["a_blank.tif", "a_gold.tif", "a_white.tif"]
    for key in ("a_white.tif", "a_gold.tif"):
        e = m.get(key)
        assert e["detection"]["quad"] and e["status"] in ("ok", "needs_review") and not e.get("outputs")
        pv = e["preview"]
        with Image.open(m.abs(pv["file"])) as im:
            w, h = im.size
        assert pv["size"] == [w, h] and abs(max(w, h) - 600) <= 1
        assert abs(w / h - 88 / 107) < 0.02          # straightened: the print's aspect, upright
        assert pv["key"] == preview_key(np.array(e["detection"]["quad"]), e["detection"].get("curves"), False, 0.1, "auto")
    assert m.get("a_blank.tif")["status"] == "failed" and "preview" not in m.get("a_blank.tif")
    assert sorted(p.name for p in out.iterdir() if p.suffix == ".tif") == []   # nothing exported
    assert sorted(p.name for p in (out / "_previews").iterdir()) == ["a_gold.jpg", "a_white.jpg"]
    detected_at = m.get("a_white.tif")["detected_at"]

    # a later export reuses the stored detections
    summary = api.process([str(src)], str(out), settings(no_derivatives=True))
    assert summary["exported"] == 2
    m = Manifest(str(out))
    assert m.get("a_white.tif")["detected_at"] == detected_at
    assert all(m.abs(p).exists() for p in m.get("a_white.tif")["outputs"].values())


def test_manifest_save_survives_a_reader(src, tmp_path):
    """The app reads the manifest while a run saves it; Windows refuses the swap under an open reader."""
    for i in range(3):
        shutil.copy(src / "a_white.tif", src / f"b_{i}.tif")
    out = tmp_path / "out"
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                if (out / "polaroid-manifest.json").exists():
                    with open(out / "polaroid-manifest.json", "rb") as f:
                        f.read()
                        time.sleep(0.03)          # holds the file open
                time.sleep(0.01)
            except OSError:
                pass                              # the reader may lose against the swap; the writer must not

    t = threading.Thread(target=reader)
    t.start()
    try:
        api.process([str(src)], str(out), settings(export=False))
    finally:
        stop.set()
        t.join()
    assert len(Manifest(str(out)).scans) == 6


def test_default_run_writes_no_previews(src, tmp_path):
    out = tmp_path / "out"
    api.process([str(src)], str(out), settings(no_derivatives=True))
    assert not (out / "_previews").exists() and "preview" not in Manifest(str(out)).get("a_white.tif")


def test_cancel_stops_new_scans_and_a_rerun_resumes(src, tmp_path):
    for i in range(7):
        shutil.copy(src / "a_white.tif", src / f"b_{i}.tif")
    out = tmp_path / "out"
    flag, seen = threading.Event(), []
    summary = api.process([str(src)], str(out), settings(export=False, previews=True),
                          progress=lambda k, what: (seen.append(k), flag.set() if what == "detected" else None), cancel=flag.is_set,
                          on_jobs=lambda n: seen.append(n))
    assert seen[0] == 10 and summary["cancelled"]
    done = [k for k, e in Manifest(str(out)).items() if e.get("detection")]
    assert 1 <= len(done) < 9
    stamp = {k: Manifest(str(out)).get(k)["detected_at"] for k in done}
    summary = api.process([str(src)], str(out), settings(export=False, previews=True), on_jobs=lambda n: seen.append(n))
    assert seen[-1] == 10 - len(done)               # the scans without a detection (the blank one is tried again)
    assert not summary["cancelled"]
    m = Manifest(str(out))
    assert sum(1 for _, e in m.items() if e.get("detection")) == 9
    assert all(m.get(k)["detected_at"] == t for k, t in stamp.items())      # not detected again


# --------------------------------------------------------------------------- the HTTP side
class AppClient:
    def __init__(self, tmp_path, picked=None):
        self.picked = picked
        self.state = AppState(tmp_path / "config" / "app.json", picker=lambda title, initial: self.picked)
        self.srv = make_server(self.state, 0)
        self.port = self.srv.server_address[1]
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()

    def request(self, path, body=None, headers=None, method=None):
        h = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def json(self, path, body=None, **kw):
        status, _, raw = self.request(path, body, **kw)
        return status, json.loads(raw)

    def wait(self, pred, timeout=180):
        end = time.time() + timeout
        while time.time() < end:
            _, prog = self.json("/api/project/progress")
            if pred(prog):
                return prog
            time.sleep(0.2)
        raise AssertionError(f"timeout; last progress {prog}")

    def close(self):
        self.state.shutdown()
        self.srv.shutdown()
        self.srv.server_close()
        self.t.join(timeout=5)


@pytest.fixture
def app(tmp_path):
    c = AppClient(tmp_path)
    yield c
    c.close()


def finished(prog):
    return prog["run"] and prog["run"]["state"] == "finished" and prog["previews_pending"] == 0


def test_page_and_static(app):
    status, headers, raw = app.request("/")
    assert status == 200 and headers["Content-Type"].startswith("text/html") and b"Polaroid" in raw
    for name, ctype in (("app.js", "javascript"), ("app.css", "css")):
        status, headers, _ = app.request(f"/static/{name}")
        assert status == 200 and ctype in headers["Content-Type"]
    assert app.request("/static/..%5Capp.py")[0] == 404 and app.request("/static/nope.js")[0] == 404


def test_rejects_foreign_host_and_origin(app):
    assert app.request("/api/home", headers={"Host": "evil.example"})[0] == 403
    assert app.request("/api/home", headers={"Origin": "http://evil.example"})[0] == 403
    assert app.request("/api/project/close", {}, headers={"Content-Type": "text/plain"})[0] == 400


def test_home_is_empty_and_browse_uses_the_dialog(app, src):
    status, home = app.json("/api/home")
    assert status == 200 and home["projects"] == [] and home["recent_inputs"] == [] and home["current"] is None
    app.picked = str(src)
    assert app.json("/api/browse", {})[1] == {"path": str(src)}
    app.picked = None                  # dialog cancelled
    assert app.json("/api/browse", {})[1] == {"path": None}


def test_the_home_page_lists_every_project(tmp_path):
    state = AppState(tmp_path / "app.json")
    outs = [str(tmp_path / f"out_{i}") for i in range(100)]
    for out in outs:
        state.store.touch_project(None, out)
    assert [p["output"] for p in state.home()["projects"]] == outs[::-1]      # newest first, none dropped
    state.store.forget_project(outs[0])
    assert [p["output"] for p in state.home()["projects"]] == outs[:0:-1]


def test_open_validates(app, src, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    for body in ({}, {"input": str(tmp_path / "missing")}, {"input": str(empty)},
                 {"input": str(src), "output": str(src)}, {"output": str(empty)}):
        status, data = app.json("/api/project/open", body)
        assert status == 400 and "error" in data, body
    assert app.json("/api/project")[1] == {"project": None}
    assert app.request("/api/project/progress")[0] == 400
    assert not (tmp_path / "scans_processed").exists()      # nothing is created before the run


def test_project_detect_run_fills_the_grid(app, src, tmp_path):
    status, proj = app.json("/api/project/open", {"input": str(src)})
    out = tmp_path / "scans_processed"
    assert status == 200 and proj["output"] == str(out) and proj["input"] == str(src)
    _, prog = app.json("/api/project/progress")
    assert prog["run"] is None and prog["can_run"] and prog["previews_pending"] == 0
    assert prog["counts"]["pending"] == 3 and prog["counts"]["total"] == 3
    assert app.json("/api/project/cancel", {})[0] == 400        # nothing runs

    assert app.json("/api/project/detect", {})[0] == 200
    assert app.json("/api/project/detect", {})[0] == 400        # one run at a time
    prog = app.wait(finished)
    assert prog["run"]["total"] == 3 and prog["run"]["done"] == 3 and prog["run"]["errors"] == 1
    c = prog["counts"]
    assert c["failed"] == 1 and c["ok"] + c["needs_review"] == 2 and c["pending"] == 0 and c["exported"] == 0

    _, data = app.json("/api/project/scans")
    assert [s["key"] for s in data["scans"]] == ["a_blank.tif", "a_gold.tif", "a_white.tif"]
    blank, gold, white = data["scans"]
    assert blank["status"] == "failed" and blank["preview"] is None and blank["error"]
    for s in (gold, white):
        assert s["status"] in ("ok", "needs_review") and not s["stale"] and not s["exported"]
        status, headers, raw = app.request(s["preview"]["url"])
        assert status == 200 and headers["Content-Type"] == "image/jpeg"
        with Image.open(io.BytesIO(raw)) as im:
            assert list(im.size) == s["preview"]["size"]
    assert app.request("/api/project/preview/a_blank.tif.jpg")[0] == 404
    assert app.request("/api/project/preview/..%5Cpolaroid-manifest.json.jpg")[0] == 404

    # a second run only tries the failed scan again; the home page shows the counts
    assert app.json("/api/project/detect", {})[0] == 200
    assert app.wait(lambda p: p["run"]["state"] == "finished")["run"]["total"] == 1
    _, home = app.json("/api/home")
    (p,) = home["projects"]
    assert p["output"] == str(out) and p["open"] and p["counts"]["failed"] == 1 and p["counts"]["total"] == 3
    assert home["recent_inputs"] == [str(src)]
    assert sorted(f.name for f in src.iterdir()) == ["a_blank.tif", "a_gold.tif", "a_white.tif"]   # input untouched
    assert app.json("/api/project/close", {})[0] == 200 and app.json("/api/project")[1] == {"project": None}


def test_cancel_through_the_api(app, src, tmp_path):
    for i in range(7):
        shutil.copy(src / "a_white.tif", src / f"b_{i}.tif")
    app.json("/api/project/open", {"input": str(src)})
    assert app.json("/api/project/detect", {})[0] == 200
    app.wait(lambda p: p["run"]["done"] >= 1)
    status, run = app.json("/api/project/cancel", {})
    assert status == 200 and run["state"] in ("cancelling", "cancelled", "finished")
    prog = app.wait(lambda p: p["run"]["state"] != "cancelling" and p["run"]["state"] != "running")
    if prog["run"]["state"] == "cancelled":
        assert prog["run"]["done"] < prog["run"]["total"]
    n_done = prog["counts"]["ok"] + prog["counts"]["needs_review"] + prog["counts"]["detected"]
    # a new run goes on with the rest
    assert app.json("/api/project/detect", {})[0] == 200
    prog = app.wait(finished)
    assert prog["run"]["total"] == 10 - n_done
    assert prog["counts"]["pending"] == 0 and prog["counts"]["detected"] == 0 and prog["counts"]["failed"] == 1


def test_stale_preview_is_made_again_after_a_fix(app, src, tmp_path):
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/detect", {})
    app.wait(finished)
    before = {s["key"]: s for s in app.json("/api/project/scans")[1]["scans"]}["a_white.tif"]
    api.fix_scan(app.state.project.output, "a_white.tif", shifts={"left": [8.0]})
    _, mid = app.json("/api/project/scans")
    assert {s["key"]: s for s in mid["scans"]}["a_white.tif"]["stale"]
    app.wait(lambda p: p["previews_pending"] == 0 and p["run"]["state"] == "finished")
    after = {s["key"]: s for s in app.json("/api/project/scans")[1]["scans"]}["a_white.tif"]
    assert not after["stale"] and after["preview"]["url"] != before["preview"]["url"]
    assert after["preview"]["size"][0] > before["preview"]["size"][0]       # 8 px wider on the left


def test_the_card_record_says_who_chose_the_item(app, src):
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/detect", {})
    app.wait(finished)
    out = app.state.project.output
    cards = lambda: {s["key"]: s for s in app.json("/api/project/scans")[1]["scans"]}
    api.fix_scan(out, "a_white.tif", item="600", author="human")
    api.fix_scan(out, "a_gold.tif", item="600", author="claude", agent=True)
    c = cards()
    assert (c["a_white.tif"]["item"], c["a_white.tif"]["item_by"]) == ("600", "human")
    assert (c["a_gold.tif"]["item"], c["a_gold.tif"]["item_by"]) == ("600", "agent")
    assert "item" not in c["a_blank.tif"] and "item_by" not in c["a_blank.tif"]      # no item: no field
    # a human's accept confirms the outline; the kind is still the one the agent chose
    api.fix_scan(out, "a_gold.tif", accept=True, author="human")
    assert cards()["a_gold.tif"]["item_by"] == "agent"
    # an item stored without the record of who counts as a human's
    m = Manifest(out)
    m.get("a_gold.tif")["item_fix"].pop("by_human")
    m.save()
    assert cards()["a_gold.tif"]["item_by"] == "human"


def test_open_an_output_folder_made_by_the_cli(app, src, tmp_path):
    out = tmp_path / "cli_out"
    assert main(["process", str(src), "-o", str(out), "--ppi", str(PPI), "--no-derivatives", "-j", "1", "-q"]) == 1
    status, proj = app.json("/api/project/open", {"output": str(out)})
    assert status == 200 and proj["input"] == str(src) and proj["output"] == str(out)
    _, prog = app.json("/api/project/progress")
    assert prog["counts"]["exported"] == 2 and prog["counts"]["failed"] == 1 and prog["counts"]["pending"] == 0
    assert prog["previews_pending"] == 2                   # no previews yet: made in the background
    prog = app.wait(lambda p: p["previews_pending"] == 0)
    assert {s["key"]: s["preview"] is not None for s in app.json("/api/project/scans")[1]["scans"]} == {
        "a_blank.tif": False, "a_gold.tif": True, "a_white.tif": True}
    # a project folder that belongs to another input folder is refused
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(src / "a_white.tif", other / "a_white.tif")
    status, data = app.json("/api/project/open", {"input": str(other), "output": str(out)})
    assert status == 400 and "already holds" in data["error"]
    # forgetting drops it from the list but not from disk
    assert app.json("/api/project/forget", {"output": str(out)})[0] == 200
    assert app.json("/api/home")[1]["projects"] == [] and (out / "polaroid-manifest.json").exists()


def test_project_summary_of_a_missing_project(tmp_path):
    info = project_summary(str(tmp_path / "gone_in"), str(tmp_path / "gone_out"))
    assert not info["has_manifest"] and not info["input_exists"] and not info["output_exists"]
    assert info["counts"]["total"] == 0


# --------------------------------------------------------------------------- the home page: picture and state
def home_project(app):
    (p,) = app.json("/api/home")[1]["projects"]
    return p


def test_home_gives_the_first_preview_in_grid_order_as_the_projects_picture(app, src, tmp_path):
    app.json("/api/project/open", {"input": str(src)})
    p = home_project(app)
    assert "cover" not in p and p["exported_scans"] == 0 and not p["several_inputs"]      # not detected yet: no picture
    app.json("/api/project/detect", {})
    app.wait(finished)
    p = home_project(app)
    assert p["cover"].startswith("/api/home/cover?output=")
    # a_blank sorts first and has no preview: the picture is a_gold's
    cards = {s["key"]: s for s in app.json("/api/project/scans")[1]["scans"]}
    status, headers, raw = app.request(p["cover"])
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    assert raw == app.request(cards["a_gold.tif"]["preview"]["url"])[2] != app.request(cards["a_white.tif"]["preview"]["url"])[2]
    # also when the project is closed and its input folder is gone
    app.json("/api/project/close", {})
    away = tmp_path / "away"
    src.rename(away)
    p = home_project(app)
    assert not p["input_exists"] and app.request(p["cover"])[2] == raw


def test_the_picture_is_served_only_for_projects_on_the_list(app, src, tmp_path):
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/detect", {})
    app.wait(finished)
    url = home_project(app)["cover"]
    assert app.request(url)[0] == 200
    assert app.request("/api/home/cover")[0] == 404
    assert app.request("/api/home/cover?output=" + str(tmp_path / "elsewhere").replace("\\", "/"))[0] == 404
    assert app.request(url, headers={"Host": "evil.example"})[0] == 403
    app.json("/api/project/close", {})
    app.json("/api/project/forget", {"output": str(tmp_path / "scans_processed")})
    assert app.request(url)[0] == 404


def test_a_preview_outside_the_preview_folder_is_never_the_picture(app, src, tmp_path):
    out = tmp_path / "scans_processed"
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/close", {})
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"not for the page")
    m = Manifest(str(out))
    m.data["settings"] = {}
    m.entry("a_white.tif")["preview"] = {"file": str(secret), "key": "1"}
    m.save()
    assert "cover" not in home_project(app)


def test_home_counts_exports_of_scans_that_did_not_fail_and_sees_several_input_folders(src, tmp_path):
    out = tmp_path / "out"
    m = Manifest(str(out))
    for key, status, outputs, folder in (("a.tif", "ok", True, src), ("b.tif", "needs_review", False, src),
                                         ("c.tif", "failed", True, tmp_path / "other")):
        e = m.entry(key)
        e.update(status=status, input=str(folder / key), outputs={"tiff": key} if outputs else {})
    m.save()
    info = project_summary(None, str(out))
    assert info["exported_scans"] == 1 and info["counts"]["exported"] == 2 and info["several_inputs"] and info["cover"] is None


# --------------------------------------------------------------------------- the home page: the export state
def export_of(app, p):
    return app.json("/api/home/export?output=" + urllib.parse.quote(p["output"], safe=""))


def exported_project(app, src, tmp_path):
    """The two detectable scans exported, the project closed."""
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/detect", {})
    app.wait(finished)
    p = home_project(app)
    assert p["export_stamp"] is None and p["exported_scans"] == 0 and p["busy"] is False      # nothing to ask for
    app.json("/api/project/export", {})
    app.wait(lambda g: g["run"]["mode"] == "export" and finished(g))
    grid = app.json("/api/project/scans")[1]["counts"]
    app.json("/api/project/close", {})
    return home_project(app), grid


def test_the_export_state_is_a_request_of_its_own_and_agrees_with_the_grid(app, src, tmp_path, monkeypatch):
    p, grid = exported_project(app, src, tmp_path)
    assert p["export_stamp"] and p["exported_scans"] == 2 and "export_sources" not in p
    status, a = export_of(app, p)
    assert status == 200 and a == {"stamp": p["export_stamp"], "exported": 2, "stale": 0, "missing": 0, "scale_error": None}
    assert grid["to_export"] == grid["to_retag"] == grid["to_headers"] == 0
    # asked again: answered from the cache; /api/home never works the state out
    from polaroid_processor.app import project as module

    def never(*a):
        raise AssertionError("the export plan was worked out")

    monkeypatch.setattr(module, "export_plan", never)
    assert export_of(app, p)[1] == a
    module._SUMMARY.clear()      # /api/home builds its summary again, without the export plan
    assert home_project(app)["export_stamp"] == p["export_stamp"]


def test_a_changed_outline_metadata_or_a_removed_file_change_the_stamp_and_the_answer(app, src, tmp_path):
    p, _ = exported_project(app, src, tmp_path)
    out = tmp_path / "scans_processed"
    export_of(app, p)
    seen = {p["export_stamp"]}

    def look():
        time.sleep(0.05)                                      # file times differ
        p = home_project(app)
        assert p["export_stamp"] not in seen
        seen.add(p["export_stamp"])
        status, a = export_of(app, p)
        assert status == 200 and a["stamp"] == p["export_stamp"]
        return a

    api.fix_scan(str(out), "a_white.tif", shifts={"left": [8.0]}, export=False)
    a = look()
    assert (a["exported"], a["stale"], a["missing"]) == (2, 1, 0)

    m = Manifest(str(out))
    m.data["settings"]["metadata"] = {"title": "T {stem}"}
    m.save()
    assert look()["stale"] == 2                               # the other one needs new text headers

    exports = Manifest(str(out)).get("a_gold.tif")["outputs"]
    deep = next(v for v in exports.values() if "/" in v.replace("\\", "/"))      # a derivative, in a folder of its own
    (out / deep).unlink()
    a = look()
    assert (a["exported"], a["missing"]) == (1, 1)


def test_the_export_route_serves_listed_projects_and_waits_for_a_run(app, src, tmp_path):
    p, _ = exported_project(app, src, tmp_path)
    assert app.request("/api/home/export")[0] == 404
    assert app.request("/api/home/export?output=" + str(tmp_path / "elsewhere").replace("\\", "/"))[0] == 404
    app.json("/api/project/open", {"output": p["output"]})
    run = fake_running(app.state.project)
    assert home_project(app)["busy"] is True and export_of(app, p)[1] == {"busy": True}
    app.json("/api/project/close", {})                        # left, still stopping
    assert home_project(app)["busy"] is True
    run.state = "cancelled"
    assert home_project(app)["busy"] is False
    from polaroid_processor.lock import RunLock
    with RunLock(p["output"], who="cli"):                     # a run of another process
        assert home_project(app)["busy"] is True and export_of(app, p)[1] == {"busy": True}
    assert export_of(app, p)[1]["exported"] == 2


def test_a_scale_that_cannot_be_worked_out_gives_no_export_state(app, src, tmp_path):
    p, _ = exported_project(app, src, tmp_path)
    m = Manifest(p["output"])
    m.data["settings"].update(ppi=None, profile="nobody", profiles_file=str(tmp_path / "profiles.yaml"))
    m.save()
    time.sleep(0.05)
    p = home_project(app)
    a = export_of(app, p)[1]
    assert "nobody" in a["scale_error"] and a["exported"] == a["stale"] == 0
    # the profile arrives in its file: the stamp changes with it
    (tmp_path / "profiles.yaml").write_text(f"profiles:\n  nobody: {PPI}\n", encoding="utf-8")
    q = home_project(app)
    assert q["export_stamp"] != p["export_stamp"] and export_of(app, q)[1]["scale_error"] is None


# --------------------------------------------------------------------------- review follow-ups
def fake_running(project):
    """Make a project look as if a run is going (no thread behind it)."""
    from polaroid_processor.app.project import Run
    project.run = Run()
    return project.run


def test_close_and_reopen_during_a_run(app, src, tmp_path):
    app.json("/api/project/open", {"input": str(src)})
    run = fake_running(app.state.project)
    status, data = app.json("/api/project/close", {})
    assert status == 200 and data["stopping"] and run.cancel.is_set()
    out = str(tmp_path / "scans_processed")
    status, data = app.json("/api/project/open", {"input": str(src)})
    assert status == 400 and "still stopping" in data["error"]
    assert app.json("/api/project/open", {"output": out})[0] == 400
    other = tmp_path / "elsewhere"
    assert app.json("/api/project/open", {"input": str(src), "output": str(other)})[0] == 200   # other folder is fine
    app.json("/api/project/close", {})
    run.state = "cancelled"                      # the run thread ends
    status, data = app.json("/api/project/open", {"input": str(src)})
    assert status == 200 and app.json("/api/project/close", {})[1]["stopping"] is False


# --------------------------------------------------------------------------- a project left while Detect runs
def test_a_project_left_right_after_detect_started_keeps_its_input(app, src, tmp_path):
    """Leaving cancels the run. The manifest then holds no scan with an input yet; opening the project again by its
    output folder must not forget the input folder."""
    out = str(tmp_path / "scans_processed")
    app.json("/api/project/open", {"input": str(src)})
    assert app.json("/api/project/detect", {})[0] == 200
    app.json("/api/project/close", {})
    end = time.time() + 60
    while True:                                    # until the cancelled run has ended
        status, proj = app.json("/api/project/open", {"output": out})
        if status == 200 or "still stopping" not in proj["error"] or time.time() > end:
            break
        time.sleep(0.2)
    assert status == 200, proj
    assert proj["input"] == str(src)
    assert app.json("/api/home")[1]["projects"][0]["input"] == str(src)


def empty_manifest(out):
    """What a run cancelled before its first scan leaves behind: a manifest without scans."""
    m = Manifest(str(out))
    m.data["settings"] = {}
    m.save()


def test_a_manifest_without_inputs_falls_back_to_the_stored_input(app, src, tmp_path):
    out = tmp_path / "scans_processed"
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/close", {})
    empty_manifest(out)
    status, proj = app.json("/api/project/open", {"output": str(out)})
    assert status == 200 and proj["input"] == str(src)
    assert app.json("/api/project/progress")[1]["can_run"]
    app.json("/api/project/close", {})
    status, added = app.json("/api/project/add", {"output": str(out)})
    assert status == 200 and added["input"] == str(src)
    assert app.json("/api/home")[1]["projects"][0]["input"] == str(src)


def test_a_manifest_with_scans_from_several_folders_gets_no_stored_input(app, src, tmp_path):
    out = tmp_path / "scans_processed"
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/close", {})
    m = Manifest(str(out))
    m.data["settings"] = {}
    for key, folder in (("a_white.tif", src), ("b.tif", tmp_path / "other")):
        m.entry(key)["input"] = str(folder / key)
    m.save()
    status, proj = app.json("/api/project/open", {"output": str(out)})
    assert status == 200 and proj["input"] is None
    assert not app.json("/api/project/progress")[1]["can_run"]


def test_a_known_input_is_never_replaced_by_none(app, src, tmp_path):
    """The stored input folder is gone for a while (a drive not connected): the project opens without one, and the
    store keeps it for when it is back."""
    out = tmp_path / "scans_processed"
    app.json("/api/project/open", {"input": str(src)})
    app.json("/api/project/close", {})
    empty_manifest(out)
    away = tmp_path / "away"
    src.rename(away)
    status, proj = app.json("/api/project/open", {"output": str(out)})
    assert status == 200 and proj["input"] is None
    assert app.json("/api/home")[1]["projects"][0]["input"] == str(src)
    app.json("/api/project/close", {})
    away.rename(src)
    assert app.json("/api/project/open", {"output": str(out)})[1]["input"] == str(src)


def test_preview_keeper_waits_for_the_run(src, tmp_path):
    from polaroid_processor.app.project import Project
    out = tmp_path / "out"
    api.process([str(src)], str(out), settings(no_derivatives=True))     # exported, no previews
    p = Project(str(src), str(out))
    run = fake_running(p)
    p.kick_previews()
    p.progress()
    assert p._keeper is None and not (out / "_previews").exists()
    run.state = "finished"
    p.kick_previews()
    p._keeper.join(timeout=120)
    assert sorted(f.name for f in (out / "_previews").iterdir()) == ["a_gold.jpg", "a_white.jpg"]
    p.close()
    p.kick_previews()
    assert not p._keeper.is_alive()


def test_closed_project_does_not_start_again(src, tmp_path):
    from polaroid_processor.app.project import Project
    p = Project(str(src), str(tmp_path / "out"))
    assert p.close()
    with pytest.raises(api.UsageError):
        p.start_detect()


def test_failing_preview_does_not_fail_the_scan(src, tmp_path, monkeypatch):
    from polaroid_processor import pipeline
    out = tmp_path / "out"
    out.mkdir()

    def boom(*a, **k):
        raise RuntimeError("no preview today")

    monkeypatch.setattr(pipeline, "write_preview", boom)
    s = settings(export=False, previews=True)
    res = pipeline._job({"key": "a_white.tif", "path": str(src / "a_white.tif"), "detect": True, "detection": None,
                         "override": None, "export": False, "scale": PX_PER_MM, "detect_params": s.detect_params,
                         "export_settings": pipeline._export_settings(s, out),
                         "preview": {"dir": str(out / "_previews"), "margin_mm": 0.1, "flatten": "auto"}})
    assert "error" not in res and res["detection"]["quad"] and "preview" not in res


def run_with_fake_process(project, monkeypatch, cancelled, done=2):
    def fake(inputs, output, settings, progress=None, cancel=None, on_jobs=None, on_phase=None, **kw):
        on_jobs(2)
        for k in range(done):
            progress(f"s{k}.tif", "detected")
        on_phase("checking sizes")
        time.sleep(0.2)
        return {"cancelled": cancelled}

    monkeypatch.setattr(api, "process", fake)
    project.start_detect()


def test_cancel_at_the_end_of_a_run_does_not_stick(src, tmp_path, monkeypatch):
    from polaroid_processor.app.project import Project
    p = Project(str(src), str(tmp_path / "out"))
    run_with_fake_process(p, monkeypatch, cancelled=True, done=2)       # everything was done: not "cancelled"
    while True:
        try:
            p.cancel()
        except api.UsageError:
            break
        time.sleep(0.01)
    p._thread.join(timeout=10)
    assert p.run.state == "finished" and p.run.record()["phase"] is None and p.run.ended
    run_with_fake_process(p, monkeypatch, cancelled=True, done=1)        # dropped scans: "cancelled"
    p.cancel()
    p._thread.join(timeout=10)
    assert p.run.state == "cancelled"
    assert not p.running


def test_open_refuses_an_output_inside_the_input(app, src):
    status, data = app.json("/api/project/open", {"input": str(src), "output": str(src / "out")})
    assert status == 400 and "inside the input folder" in data["error"]


def test_phases_are_reported(src, tmp_path):
    phases = []
    api.process([str(src)], str(tmp_path / "out"), settings(export=False), on_phase=phases.append)
    assert phases[0] == "checking sizes"
