"""The app listens on both loopback addresses, 127.0.0.1 and [::1], on one port."""
import errno
import importlib
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from polaroid_processor.app import AppState, make_server
from polaroid_processor.app.server import serve
from polaroid_processor.cli import main
from polaroid_processor.manifest import Manifest

launch_mod = importlib.import_module("polaroid_processor.app.launch")   # (the package re-exports the function launch)
server_mod = importlib.import_module("polaroid_processor.app.server")
review_mod = importlib.import_module("polaroid_processor.review.server")

START = "polaroid app: http://127.0.0.1:"
FRAMED = ["--frame-ancestor", "http://localhost:5173"]


def _has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


def _has_ipv6_socket() -> bool:
    if not socket.has_ipv6:
        return False
    try:
        socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close()
        return True
    except OSError:
        return False


needs_ipv6 = pytest.mark.skipif(not _has_ipv6_loopback(), reason="no IPv6 loopback on this machine")
# for tests that fake the bind of [::1]: the socket itself is still made
needs_v6_socket = pytest.mark.skipif(not _has_ipv6_socket(), reason="no AF_INET6 socket on this machine")


def take_v6(port: int = 0) -> socket.socket:
    """Another program on [::1] only."""
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    s.bind(("::1", port))
    s.listen()
    return s


def accepts(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=5).close()
        return True
    except OSError:
        return False


def ping(address: str, port: int, host: str = "localhost") -> dict:
    """``/api/ping`` asked on ``address`` with the Host header a browser sends."""
    netloc = f"[{address}]" if ":" in address else address
    req = urllib.request.Request(f"http://{netloc}:{port}/api/ping", headers={"Host": f"{host}:{port}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as r:
        return json.loads(r.read())


def both_free(port: int) -> None:
    """Fails unless both addresses can be bound again."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", port))
    take_v6(port).close()


class Running:
    """``serve`` in a thread, with what it announced and what was listening at each announcement."""

    def __init__(self, tmp_path, monkeypatch, port=0, **kw):
        self.said, self.listening, servers = [], [], []
        real = server_mod.make_server

        def keep(*a, **k):
            servers.append(real(*a, **k))
            return servers[-1]

        def announce(m):
            p = servers[-1].server_address[1]
            self.listening.append((accepts("127.0.0.1", p), accepts("::1", p)))
            self.said.append(m)

        monkeypatch.setattr(server_mod, "make_server", keep)
        self.t = threading.Thread(target=serve, args=(AppState(tmp_path / "c.json"), port),
                                  kwargs={"open_browser": False, "announce": announce, **kw}, daemon=True)
        self.t.start()
        end = time.time() + 20
        while not any(m.startswith(START) for m in self.said) and time.time() < end:
            time.sleep(0.05)
        self.srv = servers[-1]
        self.port = self.srv.server_address[1]

    def stop(self):
        self.srv.shutdown()
        self.t.join(timeout=10)
        assert not self.t.is_alive()


# --------------------------------------------------------------------------- both addresses
@needs_ipv6
@pytest.mark.parametrize("frame_ancestor", [None, "http://localhost:5173"], ids=["plain", "framed"])
def test_both_addresses_are_served_on_one_port_and_the_line_comes_after_both(frame_ancestor, tmp_path, monkeypatch):
    app = Running(tmp_path, monkeypatch, frame_ancestor=frame_ancestor)
    try:
        assert app.said == [f"{START}{app.port}/  (Ctrl+C to stop)"]      # no warning, one line
        assert app.listening == [(True, True)]                            # both were bound when it was printed
        for address, host in (("127.0.0.1", "127.0.0.1"), ("::1", "localhost"), ("127.0.0.1", "localhost")):
            got = ping(address, app.port, host)
            assert got["app"] == "polaroid-app" and got["listen"] == ["127.0.0.1", "::1"]
        for host in ("[::1]", "evil.example"):                            # the Host check is as before
            with pytest.raises(urllib.error.HTTPError) as e:
                ping("::1", app.port, host)
            assert e.value.code == 403
    finally:
        app.stop()
    both_free(app.port)


@needs_ipv6
def test_only_loopback_is_bound_and_the_v6_socket_takes_no_ipv4(tmp_path):
    srv = make_server(AppState(tmp_path / "a.json"), 0)
    try:
        assert srv.listen == ("127.0.0.1", "::1")
        assert srv.v6.socket.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY)
        assert srv.v6.server_address[1] == srv.v4.server_address[1] == srv.server_address[1]
    finally:
        srv.server_close()
    both_free(srv.server_address[1])


@needs_ipv6
def test_ctrl_c_and_a_failing_prepare_close_both_listeners(tmp_path, monkeypatch):
    real = review_mod.LocalServer.serve_forever

    def interrupted(self, *a):
        if self.address_family == socket.AF_INET6:
            return real(self, *a)
        raise KeyboardInterrupt

    monkeypatch.setattr(review_mod.LocalServer, "serve_forever", interrupted)
    said = []
    serve(AppState(tmp_path / "a.json"), 0, open_browser=False, announce=said.append)      # returns, does not raise
    both_free(int(said[0].split(":")[3].split("/")[0]))

    bound, listening = [], []

    def fails():
        listening.append(accepts("::1", bound[0].server_address[1]))
        raise RuntimeError("prepare")

    real_make = server_mod.make_server

    def keep(*a, **k):
        bound.append(real_make(*a, **k))
        return bound[-1]

    monkeypatch.setattr(server_mod, "make_server", keep)
    said.clear()
    with pytest.raises(RuntimeError, match="prepare"):
        serve(AppState(tmp_path / "b.json"), 0, open_browser=False, announce=said.append, prepare=fails)
    assert said == [] and listening == [True]      # [::1] was bound before prepare, and is closed after it
    both_free(bound[0].server_address[1])


@needs_ipv6
def test_a_dead_v6_thread_is_logged_and_ipv4_goes_on(tmp_path, monkeypatch, caplog):
    def dies():          # called from inside the stdlib's serve loop
        raise ValueError("boom")

    app = Running(tmp_path, monkeypatch)
    try:
        # this one server only: a patch on the class also hits apps other tests left serving
        app.srv.v6.service_actions = dies
        assert ping("127.0.0.1", app.port)["app"] == "polaroid-app"
        end = time.time() + 10
        while "[::1] listener stopped" not in caplog.text and time.time() < end:
            time.sleep(0.05)
        (record,) = [r for r in caplog.records if "[::1] listener stopped" in r.getMessage()]
        assert record.levelname == "WARNING" and "ValueError: boom" in record.getMessage()
    finally:
        app.stop()                                           # the usual stop still ends


# --------------------------------------------------------------------------- busy
@needs_ipv6
@pytest.mark.parametrize("extra", [FRAMED, []], ids=["framed", "plain"])
def test_a_busy_v6_port_is_exit_2_and_leaves_the_folders_alone(extra, tmp_path, monkeypatch, capsys):
    def never(*a, **k):
        raise AssertionError("it served next to another program on [::1]")

    monkeypatch.setattr(review_mod.LocalServer, "serve_forever", never)
    monkeypatch.setattr(launch_mod, "running", lambda port: False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    (scans_dir / "a.tif").write_bytes(b"")
    out = tmp_path / "res"
    Manifest(str(out)).save()
    cfg = tmp_path / "c.json"
    other = take_v6()
    try:
        port = other.getsockname()[1]
        args = ["--no-browser", "--port", str(port), *extra]
        assert main(["app", str(scans_dir), "--config", str(cfg), *args]) == 2
        assert main(["review", str(out), *args]) == 2
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:      # the IPv4 listener was given back
            s.bind(("127.0.0.1", port))
    finally:
        other.close()
    err = capsys.readouterr().err
    assert err.count(f"port {port} is not available") == 2 and START not in err
    assert not (tmp_path / "scans_processed").exists()
    assert not cfg.exists() and not (tmp_path / "appdata").exists()


def refuse_v6(monkeypatch, errors, held=None):
    """The next binds of [::1] raise ``errors`` in turn (None: bind as usual); gives the ports asked for. ``held``
    gets, per bind, whether every port asked for before is still taken on 127.0.0.1."""
    real = server_mod.LocalServer6.server_bind
    ports = []

    def taken(port):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                return True
        return False

    def bind(self):
        if held is not None:
            held.append(all(taken(p) for p in ports))
        ports.append(self.server_address[1])
        e = errors.pop(0) if errors else None
        if e is not None:
            raise e
        real(self)

    monkeypatch.setattr(server_mod.LocalServer6, "server_bind", bind)
    return ports


@needs_ipv6
def test_a_busy_default_port_on_v6_alone_falls_back_to_a_port_free_on_both(tmp_path, monkeypatch):
    refuse_v6(monkeypatch, [OSError(errno.EADDRINUSE, "in use")])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        wanted = s.getsockname()[1]
    app = Running(tmp_path, monkeypatch, port=wanted, fallback=True)
    try:
        assert app.port != wanted and ping("127.0.0.1", app.port)["listen"] == ["127.0.0.1", "::1"]
    finally:
        app.stop()


@needs_ipv6
def test_port_0_tries_again_until_the_port_is_free_on_both(tmp_path, monkeypatch):
    held = []
    ports = refuse_v6(monkeypatch, [OSError(errno.EADDRINUSE, "in use"), OSError(errno.EACCES, "denied")], held)
    srv = make_server(AppState(tmp_path / "a.json"), 0)
    try:
        assert len(set(ports)) == 3 and srv.server_address[1] == ports[-1] == srv.v6.server_address[1]
        assert held == [True] * 3                            # a refused port stays taken while the others are tried
        for port in ports[:-1]:
            with socket.socket() as s:
                s.bind(("127.0.0.1", port))                  # the listeners of the failed tries are closed
    finally:
        srv.server_close()


@needs_v6_socket
def test_port_0_gives_up_after_some_tries(tmp_path, monkeypatch):
    ports = refuse_v6(monkeypatch, [OSError(errno.EADDRINUSE, "in use")] * 100)
    with pytest.raises(OSError):
        make_server(AppState(tmp_path / "a.json"), 0)
    assert len(ports) == server_mod.PORT_TRIES
    for port in ports:
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))


@needs_v6_socket
@pytest.mark.parametrize("code", [errno.EADDRINUSE, errno.EACCES, 10013, 10048])
def test_any_other_v6_error_stops_the_start(code, tmp_path, monkeypatch):
    refuse_v6(monkeypatch, [OSError(code, "no")])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    said = []
    with pytest.raises(OSError):
        serve(AppState(tmp_path / "a.json"), port, open_browser=False, announce=said.append)
    assert said == []                                        # no start line
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


# --------------------------------------------------------------------------- no IPv6 loopback
@pytest.mark.parametrize("why", [pytest.param(c, marks=needs_v6_socket)
                                 for c in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, 10049, 10047)] + ["python"])
def test_without_an_ipv6_loopback_only_ipv4_is_served_and_said_so(why, tmp_path, monkeypatch):
    if why == "python":
        monkeypatch.setattr(socket, "has_ipv6", False)
    else:
        refuse_v6(monkeypatch, [OSError(why, "address not available")])
    servers = []
    real = server_mod.make_server

    def keep(*a, **k):
        servers.append(real(*a, **k))
        return servers[-1]

    monkeypatch.setattr(server_mod, "make_server", keep)
    said = []
    t = threading.Thread(target=serve, args=(AppState(tmp_path / "a.json"), 0),
                         kwargs={"open_browser": False, "announce": said.append}, daemon=True)
    t.start()
    end = time.time() + 20
    while len(said) < 2 and time.time() < end:
        time.sleep(0.05)
    srv = servers[0]
    try:
        warning, start = said
        assert "[::1] is not available" in warning and "127.0.0.1 only" in warning and "\n" not in warning
        assert not warning.startswith("polaroid app:") and start.startswith(f"{START}{srv.server_address[1]}/")
        assert ping("127.0.0.1", srv.server_address[1])["listen"] == ["127.0.0.1"]
    finally:
        srv.shutdown()
        t.join(timeout=10)
    assert not t.is_alive()
