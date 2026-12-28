# Copyright 2026 STARGA, Inc.
"""Text for a model or a peer in the own network never reaches the proxy that the environment or the system names."""

from __future__ import annotations

import http.server
import ipaddress
import json
import socket
import sys
import threading
import types
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from test_outbound_redirects import SENDERS

from mind_mem import alert_urls, outbound_http
from mind_mem.importers.qdrant_source import scroll_qdrant
from mind_mem.importers.records import ImportParseError
from mind_mem.v4.federation_client import FederationClient, FederationTransportError

TEXT = "alpha"
PROXY_NAMES = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


class Proxy:
    """A listener that counts each connection and each byte, and answers as a proxy would."""

    def __init__(self) -> None:
        self.connections = 0
        self.received = b""
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._socket.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                peer, _ = self._socket.accept()
            except OSError:
                return
            with peer:
                self.connections += 1
                peer.settimeout(5)
                self.received += peer.recv(65536)
                peer.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

    def close(self) -> None:
        self._socket.close()


class Model:
    """A model server, a vector server and a peer on this machine."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.location = ""
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.requests.append((self.command, self.path))
                body = json.dumps({"response": "x", "data": [], "models": [], "result": {"points": []}, "version_vector": {}}).encode()
                self.send_response(302 if outer.location else 200)
                if outer.location:
                    self.send_header("Location", outer.location)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_POST = do_GET

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def proxy() -> Iterator[Proxy]:
    listener = Proxy()
    yield listener
    listener.close()


@pytest.fixture
def model() -> Iterator[Model]:
    server = Model()
    yield server
    server.close()


def _environment(mp: pytest.MonkeyPatch, proxy: Proxy, *names: str) -> None:
    for name in (*PROXY_NAMES, "no_proxy", "NO_PROXY"):
        mp.delenv(name, raising=False)
    for name in names:
        mp.setenv(name, proxy.url)


def _peer(base: str, mp: pytest.MonkeyPatch) -> None:
    FederationClient(base, token="invented").get_vclock("D-1")


def _qdrant_import(base: str, mp: pytest.MonkeyPatch) -> None:
    scroll_qdrant(base, "memories")


def _door(base: str, mp: pytest.MonkeyPatch) -> None:
    outbound_http.open_url(urllib.request.Request(base, data=TEXT.encode()), timeout=5).close()


def _qdrant_client(base: str, mp: pytest.MonkeyPatch) -> None:
    """The vector index, with a client that hands its options to ``httpx`` as the real one does."""
    httpx = pytest.importorskip("httpx")

    class QdrantClient:
        def __init__(self, url: str, check_compatibility: bool = True, **options: Any) -> None:
            self.url, self.http = url, httpx.Client(**options)
            if check_compatibility:
                httpx.get(url)

        def delete_collection(self, name: str) -> None:
            self.http.request("DELETE", f"{self.url}/collections/{name}")

        def create_collection(self, **_: Any) -> None:
            pass

        def upsert(self, collection_name: str, points: list[Any]) -> None:
            self.http.post(f"{self.url}/collections/{collection_name}/points", json=points)

    models = types.ModuleType("qdrant_client.models")
    models.Distance = types.SimpleNamespace(COSINE="Cosine")  # type: ignore[attr-defined]
    models.PointStruct = models.VectorParams = lambda **fields: fields  # type: ignore[attr-defined]
    package = types.ModuleType("qdrant_client")
    package.QdrantClient, package.models = QdrantClient, models  # type: ignore[attr-defined]
    mp.setitem(sys.modules, "qdrant_client", package)
    mp.setitem(sys.modules, "qdrant_client.models", models)
    from mind_mem.recall_vector import VectorBackend

    VectorBackend({"qdrant_url": base})._index_qdrant("/invented", [{"_id": "D-1", "excerpt": TEXT}], [[0.1]])


ASKERS = [*SENDERS, _peer, _qdrant_import, _qdrant_client, _door]


def _run(ask: Callable[..., None], base: str, mp: pytest.MonkeyPatch) -> None:
    try:
        ask(base, mp)
    except Exception:  # noqa: BLE001 - only who was asked matters: the answers here are not those of a real service
        pass


@pytest.mark.parametrize("ask", ASKERS, ids=lambda f: f.__name__.lstrip("_"))
def test_a_model_on_this_machine_is_asked_directly(
    proxy: Proxy, model: Model, monkeypatch: pytest.MonkeyPatch, ask: Callable[..., None]
) -> None:
    _environment(monkeypatch, proxy, *PROXY_NAMES)
    _run(ask, model.url, monkeypatch)
    assert model.requests, "the request did not reach the configured address, so the test saw nothing"
    assert (proxy.connections, proxy.received) == (0, b"")


@pytest.mark.parametrize("name", PROXY_NAMES)
def test_no_variable_of_the_environment_changes_that(proxy: Proxy, model: Model, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    _environment(monkeypatch, proxy, name)
    _door(model.url, monkeypatch)
    assert proxy.connections == 0


@pytest.mark.parametrize("ask", [_door, _peer, _qdrant_import], ids=lambda f: f.__name__.lstrip("_"))
def test_the_proxy_of_the_system_settings_is_not_asked_either(
    proxy: Proxy, model: Model, monkeypatch: pytest.MonkeyPatch, ask: Callable[..., None]
) -> None:
    """Windows and macOS keep the proxy in the system settings, and ``urllib`` reads both through one function."""
    _environment(monkeypatch, proxy)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"http": proxy.url, "https": proxy.url})
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host, proxies=None: False)
    ask(model.url, monkeypatch)
    assert model.requests and proxy.connections == 0


def _public_name(mp: pytest.MonkeyPatch) -> str:
    name = "models.example.test"
    real = alert_urls._resolve
    mp.setattr(alert_urls, "_resolve", lambda host, port: [ipaddress.ip_address("93.184.216.34")] if host == name else real(host, port))
    return f"http://{name}"


@pytest.mark.parametrize("ask", [_door, _peer, _qdrant_import, _qdrant_client], ids=lambda f: f.__name__.lstrip("_"))
def test_a_public_address_keeps_the_proxy(proxy: Proxy, monkeypatch: pytest.MonkeyPatch, ask: Callable[..., None]) -> None:
    _environment(monkeypatch, proxy, "http_proxy")
    _run(ask, _public_name(monkeypatch), monkeypatch)
    assert proxy.connections >= 1
    assert b"models.example.test" in proxy.received


@pytest.mark.parametrize("ask", [_door, _peer, _qdrant_import], ids=lambda f: f.__name__.lstrip("_"))
def test_a_local_address_cannot_send_the_request_on(
    proxy: Proxy, model: Model, monkeypatch: pytest.MonkeyPatch, ask: Callable[..., None]
) -> None:
    _environment(monkeypatch, proxy, "http_proxy")
    model.location = f"{_public_name(monkeypatch)}/taken"
    with pytest.raises((urllib.error.HTTPError, FederationTransportError, ImportParseError)):
        ask(model.url, monkeypatch)
    assert len(model.requests) == 1 and proxy.connections == 0


LOCAL = ["127.0.0.1", "127.9.9.9", "127.1", "2130706433", "0x7f000001", "0.0.0.0", "localhost", "LOCALHOST.", "a.localhost", "[::1]"]
LOCAL += ["10.1.2.3", "172.20.0.4", "192.168.1.9", "169.254.1.1", "100.64.3.2", "100.127.255.254", "[fd00::5]", "[fe80::1]"]
LOCAL += [
    "[fec0::1]",
    "[::10.0.0.1]",
    "%31%32%37.0.0.1",
    "[::ffff:10.0.0.1]",
    "ollama",
    "gpu-box.lan",
    "gpu.local",
    "m.internal",
    "m.home.arpa",
    "user:pw@127.0.0.1",
]


@pytest.mark.parametrize("host", LOCAL)
def test_each_form_of_a_local_address_is_known(host: str) -> None:
    for url in (f"http://{host}:11434/api", f"https://{host}", f"{host}:11434"):
        assert outbound_http.is_local_address(url), url


@pytest.mark.parametrize(
    "host", ["93.184.216.34", "[2606:4700::1111]", "134744072", "100.63.255.255", "100.128.0.1", "172.32.0.1", "[::ffff:8.8.8.8]"]
)
def test_a_public_address_is_not_local(host: str) -> None:
    assert not outbound_http.is_local_address(f"http://{host}:80/v1")


@pytest.mark.parametrize("found,local", [(["10.0.0.7"], True), (["8.8.8.8"], False), (["8.8.8.8", "10.0.0.7"], True), ([], False)])
def test_any_other_name_is_judged_by_its_addresses(monkeypatch: pytest.MonkeyPatch, found: list[str], local: bool) -> None:
    monkeypatch.setattr(alert_urls, "_resolve", lambda host, port: [ipaddress.ip_address(a) for a in found])
    assert outbound_http.is_local_address("http://gpu.example.test:8000/v1") is local


def test_nothing_is_looked_up_without_a_proxy(proxy: Proxy, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    _environment(monkeypatch, proxy)
    monkeypatch.setattr(outbound_http, "is_local_address", lambda url: pytest.fail("the address was looked up"))
    for ask in (_door, _peer, _qdrant_import):
        ask(model.url, monkeypatch)
    assert outbound_http.qdrant_direct(dict, model.url) == {}


def test_the_options_fit_a_client_without_the_version_check(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    _environment(monkeypatch, proxy, "http_proxy")

    class Old:
        def __init__(self, url: str, **options: Any) -> None: ...

    assert "check_compatibility" not in outbound_http.qdrant_direct(Old, "http://127.0.0.1:6333")


def test_the_trace_exporter_asks_a_local_collector_directly(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    _environment(monkeypatch, proxy, "http_proxy")

    class Exporter:
        def __init__(self, endpoint: str, channel_options: Any = None) -> None: ...

    class Old:
        def __init__(self, endpoint: str) -> None: ...

    assert outbound_http.grpc_direct(Exporter, "127.0.0.1:4317") == {"channel_options": (("grpc.enable_http_proxy", 0),)}
    assert outbound_http.grpc_direct(Old, "http://93.184.216.34:4317") == {}
    with pytest.raises(ValueError, match="exporter"):
        outbound_http.grpc_direct(Old, "127.0.0.1:4317")
