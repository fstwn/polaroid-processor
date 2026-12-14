"""``--frame-ancestor``: one loopback page may show the app in a frame. And the fixed export format."""
import http.server
import importlib
import json
import threading
import time
import urllib.request

import numpy as np
import pytest

import polaroid_processor
from polaroid_processor import api, pipeline
from polaroid_processor.app import AppState, make_server
from polaroid_processor.app import __main__ as app_main
from polaroid_processor.app.server import frame_ancestor_origins, serve
from polaroid_processor.cli import main
from polaroid_processor.manifest import Manifest
from polaroid_processor.review.server import ReviewApp
from polaroid_processor.review.server import make_server as make_review_server
from polaroid_processor.scale import Scale

from test_app import AppClient, app  # noqa: F401

launch_mod = importlib.import_module("polaroid_processor.app.launch")   # (the package re-exports the function launch)

GIVEN = "http://localhost:5173"
TWINS = ["http://127.0.0.1:5173", "http://localhost:5173"]
FRAMED_CSP = "frame-ancestors 'self' http://127.0.0.1:5173 http://localhost:5173"
BAD = ["https://127.0.0.1:5173", "http://192.168.0.2:5173", "http://127.0.0.2:5173", "http://example.com:5173",
       "http://[::1]:5173", "http://127.0.0.1:5173/", "http://127.0.0.1:5173/dash", "http://127.0.0.1:5173?a=1",
       "http://user@127.0.0.1:5173", "http://127.0.0.1:0", "http://127.0.0.1:65536", "http://127.0.0.1",
       "http://127.0.0.1:", "http://127.0.0.1:05173", "http://127.0.0.1:*", "http://*:5173", "*", "",
       "127.0.0.1:5173", "http://127.0.0.1:5173\n", "http://127.0.0.1:5173 http://evil.example"]


class FramedClient(AppClient):
    def __init__(self, tmp_path, origin=GIVEN):
        self.picked = None
        self.state = AppState(tmp_path / "config" / "framed.json", picker=lambda title, initial: None)
        self.srv = make_server(self.state, 0, frame_ancestor=origin)
        self.port = self.srv.server_address[1]
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()


@pytest.fixture
def framed(tmp_path):
    c = FramedClient(tmp_path)
    yield c
    c.close()


@pytest.fixture
def served(monkeypatch):
    """`launch` without a real server: the arguments of `serve` are recorded, and no app is asked for."""
    calls = []
    def fake_serve(state, port, **kw):
        kw.pop("prepare")()
        calls.append({"port": port, **kw})

    monkeypatch.setattr(launch_mod, "serve", fake_serve)
    monkeypatch.setattr(launch_mod, "running", lambda port: False)
    return calls


# --------------------------------------------------------------------------- the value
@pytest.mark.parametrize("origin", ["http://127.0.0.1:5173", "http://localhost:5173"])
def test_the_origin_and_its_loopback_twin(origin):
    assert list(frame_ancestor_origins(origin)) == TWINS


def test_port_limits_and_no_option():
    assert frame_ancestor_origins("http://127.0.0.1:1")[1] == "http://localhost:1"
    assert frame_ancestor_origins("http://localhost:65535")[0] == "http://127.0.0.1:65535"
    assert frame_ancestor_origins(None) == ()


@pytest.mark.parametrize("bad", BAD)
def test_bad_values_stop_every_start_with_exit_2(bad, served, tmp_path, capsys):
    with pytest.raises(api.UsageError):
        frame_ancestor_origins(bad)
    cfg = str(tmp_path / "c.json")
    out = tmp_path / "out"
    Manifest(str(out)).save()
    # --frame-ancestor=VALUE: argparse must not read a value as an option
    args = ["--no-browser", f"--frame-ancestor={bad}"]
    assert main(["app", "--config", cfg, *args]) == 2
    assert main(["review", str(out), *args]) == 2
    assert app_main.main(["--config", cfg, *args]) == 2
    assert served == [] and "--frame-ancestor must be" in capsys.readouterr().err


def test_every_command_hands_the_option_to_the_server(served, tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    out = tmp_path / "out"
    Manifest(str(out)).save()
    args = ["--no-browser", "--frame-ancestor", GIVEN]
    assert main(["app", *args]) == 0
    assert main(["review", str(out), *args]) == 0
    assert app_main.main(args) == 0
    assert [(c["frame_ancestor"], c["port"], c["fallback"]) for c in served] == [(GIVEN, 8780, False)] * 3
    served.clear()                                           # without it, nothing changes
    assert main(["app", "--no-browser"]) == 0
    assert (served[0]["frame_ancestor"], served[0]["fallback"]) == (None, True)


@pytest.mark.parametrize("command", [["app"], ["review"], None])
def test_help_lists_the_option(command, capsys):
    with pytest.raises(SystemExit) as e:
        app_main.main(["--help"]) if command is None else main([*command, "--help"])
    assert e.value.code == 0 and "--frame-ancestor ORIGIN" in capsys.readouterr().out


# --------------------------------------------------------------------------- headers
def every_kind_of_response(c, monkeypatch):
    """(status, headers) of pages, static files, JSON, an image route and every error path."""
    def boom():
        raise RuntimeError("boom")

    got = [c.request(p)[:2] for p in ("/", "/static/app.js", "/static/app.css", "/fix", "/api/ping", "/api/home",
                                      "/api/nope", "/static/nope.js", "/api/home/cover?output=x",
                                      "/api/project/scans")]
    got.append(c.request("/api/home", headers={"Host": "evil.example"})[:2])
    got.append(c.request("/api/home", headers={"Origin": "http://evil.example"})[:2])
    got.append(c.request("/api/project/close", {}, headers={"Content-Type": "text/plain"})[:2])
    got.append(c.request("/api/project/close", {})[:2])
    monkeypatch.setattr(c.state, "home", boom)
    got.append(c.request("/api/home")[:2])
    assert [s for s, _ in got] == [200] * 6 + [404] * 3 + [400, 403, 403, 400, 200, 500]
    return got


def test_without_the_option_the_headers_are_as_before(app, monkeypatch):
    for status, headers in every_kind_of_response(app, monkeypatch):
        assert headers.get_all("X-Frame-Options") == ["SAMEORIGIN"], status
        assert headers.get_all("Content-Security-Policy") == ["frame-ancestors 'self'"], status
    status, headers, _ = app.request("/", method="PUT")      # the stdlib's own answer never had them
    assert status == 501 and headers["X-Frame-Options"] is None and headers["Content-Security-Policy"] is None


def test_with_the_option_every_response_names_both_twins(framed, monkeypatch):
    got = every_kind_of_response(framed, monkeypatch)
    status, headers, _ = framed.request("/", method="PUT")   # written by the stdlib, not by _send
    assert status == 501
    for status, headers in got + [(status, headers)]:
        assert headers.get_all("X-Frame-Options") is None, status
        assert headers.get_all("Content-Security-Policy") == [FRAMED_CSP], status


def test_the_frame_option_opens_no_other_origin(framed):
    assert framed.request("/api/home", headers={"Origin": GIVEN})[0] == 403
    assert framed.request("/api/home", headers={"Host": "localhost:5173"})[0] == 403


def test_the_standalone_review_server_keeps_its_headers(tmp_path):
    out = tmp_path / "out"
    Manifest(str(out)).save()
    srv = make_review_server(ReviewApp(str(out)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/scans") as r:
            assert r.headers.get_all("X-Frame-Options") == ["SAMEORIGIN"]
            assert r.headers.get_all("Content-Security-Policy") == ["frame-ancestors 'self'"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_ping_lists_the_allowed_origins(app, framed):
    assert app.json("/api/ping")[1]["frame_ancestors"] == []
    assert framed.json("/api/ping")[1]["frame_ancestors"] == TWINS


def test_serve_passes_the_option_on(tmp_path):
    said = []
    seen = []
    real = make_server

    def keep(state, port, **kw):
        seen.append(real(state, port, **kw))
        return seen[-1]

    server_mod = importlib.import_module("polaroid_processor.app.server")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(server_mod, "make_server", keep)
        t = threading.Thread(target=serve, args=(AppState(tmp_path / "c.json"), 0),
                             kwargs={"open_browser": False, "announce": said.append, "frame_ancestor": GIVEN},
                             daemon=True)
        t.start()
        end = time.time() + 10
        while not said and time.time() < end:
            time.sleep(0.05)
        url = said[0].split()[2]
    try:
        with urllib.request.urlopen(url + "api/ping") as r:
            assert json.loads(r.read())["frame_ancestors"] == TWINS
    finally:
        seen[0].shutdown()
        t.join(timeout=5)


# --------------------------------------------------------------------------- no reuse
def test_with_the_option_a_running_app_is_not_reused_and_the_busy_port_is_an_error(app, tmp_path, monkeypatch):
    local_server = importlib.import_module("polaroid_processor.review.server").LocalServer

    def never(*a, **k):
        raise AssertionError("a server was started on a busy port")

    monkeypatch.setattr(local_server, "serve_forever", never)      # (the app's own thread is already inside it)
    opened = []
    monkeypatch.setattr(launch_mod.webbrowser, "open", opened.append)
    out = tmp_path / "res"
    Manifest(str(out)).save()
    cfg = str(tmp_path / "c.json")
    with pytest.raises(api.UsageError, match="not available"):
        launch_mod.launch(output=str(out), port=app.port, config=cfg, frame_ancestor=GIVEN, announce=lambda m: None)
    assert main(["app", "--port", str(app.port), "--config", cfg, "--frame-ancestor", GIVEN]) == 2
    # without --port too: no free port in place of the default one
    monkeypatch.setattr(launch_mod, "DEFAULT_PORT", app.port)
    with pytest.raises(api.UsageError, match="not available"):
        launch_mod.launch(config=cfg, frame_ancestor=GIVEN, announce=lambda m: None)
    assert app.state.project is None and opened == []              # the running app was never asked anything


def test_with_the_option_no_app_is_looked_for(served, tmp_path, monkeypatch):
    def asked(port):
        raise AssertionError("looked for a running app")

    monkeypatch.setattr(launch_mod, "running", asked)
    assert launch_mod.launch(open_browser=False, config=str(tmp_path / "c.json"), frame_ancestor=GIVEN,
                             announce=lambda m: None) == 0
    assert served[0]["fallback"] is False


@pytest.mark.parametrize("extra", [["--frame-ancestor", GIVEN], []], ids=["framed", "plain"])
def test_a_busy_port_leaves_the_folders_alone(extra, tmp_path, monkeypatch, capsys):
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    (scans_dir / "a.tif").write_bytes(b"")
    out = tmp_path / "res"
    Manifest(str(out)).save()
    cfg = tmp_path / "c.json"
    monkeypatch.setattr(launch_mod, "running", lambda port: False)
    taken = make_server(AppState(tmp_path / "taken.json"), 0)      # listens, never serves
    try:
        args = ["--no-browser", "--port", str(taken.server_address[1]), *extra]
        assert main(["app", str(scans_dir), "--config", str(cfg), *args]) == 2
        monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
        assert main(["review", str(out), *args]) == 2
    finally:
        taken.server_close()
    assert capsys.readouterr().err.count("is not available") == 2
    assert not (tmp_path / "scans_processed").exists()
    assert not cfg.exists() and not (tmp_path / "appdata").exists()      # nothing went onto the recent list


# --------------------------------------------------------------------------- fixed export format
def test_the_export_key_does_not_follow_the_package_version(monkeypatch):
    quad = np.array([[10, 10], [2000, 12], [1998, 2400], [8, 2398]], float)
    s, scale = api.make_settings(), Scale(25.6, "ppi")
    other = {"kind": "other"}

    def keys():
        return (s.export_key(quad, scale), s.export_base(quad, scale),
                s.export_key(quad, scale, item=other), s.export_base(quad, scale, item=other))

    before = keys()
    monkeypatch.setattr(pipeline, "__version__", "99.0.0")
    monkeypatch.setattr(polaroid_processor, "__version__", "99.0.0")
    assert keys() == before and pipeline.EXPORT_FORMAT == "0.3.0"
    monkeypatch.setattr(pipeline, "EXPORT_FORMAT", "99.0.0")          # the format value does enter every key
    assert all(a != b for a, b in zip(keys(), before))
