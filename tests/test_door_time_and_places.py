# Copyright 2026 STARGA, Inc.
"""A stdlib door limits the whole head and the whole body in time, and shares its places between peers."""

from __future__ import annotations

import http.client
import socket
import ssl
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from _slow_peer import LIMIT_SECS, answer_to, free_port, is_closed, request_bytes

from mind_mem import http_transport, viewer
from mind_mem.ingest_webhook import WebhookSetup, build_webhook_handler
from mind_mem.ingestion_pipeline import IngestionQueue
from mind_mem.init_workspace import init

TOKEN = "t" * 40
AUTH = {http_transport.AUTH_HEADER: TOKEN}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "MIND_MEM_ADMIN_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "ws"
    init(str(root))
    return str(root)


def _transport_handler(ws: str) -> type[BaseHTTPRequestHandler]:
    return http_transport.build_handler(ws, token=TOKEN, bind_host="127.0.0.1", allow_unauthenticated_localhost=False)


def _webhook_handler(_ws: str) -> type[BaseHTTPRequestHandler]:
    setup = WebhookSetup(IngestionQueue(), None, "127.0.0.1", True, None, "X-Client-Id")
    return build_webhook_handler(setup)


def _viewer_handler(ws: str) -> type[BaseHTTPRequestHandler]:
    server = viewer.make_server(ws, port=0)
    server.server_close()
    return server.RequestHandlerClass  # type: ignore[return-value]


DOORS = {"transport": _transport_handler, "webhook": _webhook_handler, "viewer": _viewer_handler}


@pytest.fixture
def quick(ws: str, request: pytest.FixtureRequest) -> Iterator[int]:
    """The port of one door whose limit is :data:`LIMIT_SECS`."""
    handler = DOORS[request.param](ws)
    handler.timeout = LIMIT_SECS  # type: ignore[attr-defined]
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield int(server.server_port)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("quick", DOORS, indirect=True)
def test_the_whole_head_has_one_time_limit(quick: int) -> None:
    head = request_bytes("GET /status", quick, AUTH)
    assert answer_to(quick, head).startswith(b"HTTP/1."), "control: a head that arrives at once is answered"
    assert answer_to(quick, b"", head) == b""


@pytest.mark.parametrize(("quick", "path"), [("transport", "/unknown"), ("webhook", "/ingest")], indirect=["quick"])
def test_the_whole_body_has_one_time_limit(quick: int, path: str) -> None:
    body = b'{"text": "a body of some words that arrives in pieces"}'
    head = request_bytes(f"POST {path}", quick, {**AUTH, "Content-Length": str(len(body))})
    assert answer_to(quick, head + body).startswith(b"HTTP/1."), "control: a body that arrives at once is answered"
    assert answer_to(quick, head, body) == b""


def test_a_body_gets_its_own_time_after_the_head(ws: str) -> None:
    """The clock of the body starts when the head is complete: 0.8 of the limit for each is in time."""
    handler = _transport_handler(ws)
    handler.timeout = 3.0  # type: ignore[attr-defined]
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        head = request_bytes("POST /unknown", server.server_port, {**AUTH, "Content-Length": "2"})
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=20) as sock:
            time.sleep(2.0)
            sock.sendall(head)
            time.sleep(2.0)
            sock.sendall(b"{}")
            assert sock.recv(64).startswith(b"HTTP/1.")
    finally:
        server.shutdown()
        server.server_close()


def _status(port: int, source: str = "127.0.0.1") -> int | None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10, source_address=(source, 0))
    try:
        conn.request("GET", "/status", headers=AUTH)
        return conn.getresponse().status
    except (http.client.HTTPException, OSError):
        return None
    finally:
        conn.close()


def _until(port: int, wanted: int | None, source: str = "127.0.0.1") -> int | None:
    deadline = time.monotonic() + 10
    while (got := _status(port, source)) != wanted and time.monotonic() < deadline:
        time.sleep(0.1)
    return got


@pytest.mark.skipif(sys.platform != "linux", reason="a second loopback address needs no setup on Linux only")
def test_one_peer_leaves_places_for_the_others(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http_transport._ThreadingHTTPServer, "max_connections", 8)
    port = free_port()
    _thread, stop = http_transport.serve_http(workspace=ws, port=port, host="0.0.0.0", token=TOKEN)  # nosec B104 -- the rule for a wide bind
    held = []
    try:
        assert _until(port, 200) == 200
        held = [socket.create_connection(("127.0.0.1", port)) for _ in range(8)]
        assert _until(port, None) is None, "the share of this peer is taken"
        assert _until(port, 200, "127.0.0.2") == 200, "another peer still gets a place"
        for sock in held:
            sock.close()
        assert _until(port, 200) == 200, "the places come back"
    finally:
        for sock in held:
            sock.close()
        stop()


def test_a_silent_peer_does_not_hold_up_the_next_tls_client(ws: str, tmp_path: Path) -> None:
    pytest.importorskip("cryptography", reason="the certificates of the test are made with it")
    from _tls_certs import mint_ca_and_certs

    ca, cert, key, _client_cert, _client_key = mint_ca_and_certs(tmp_path)
    port = free_port()
    _thread, stop = http_transport.serve_http(workspace=ws, port=port, token=TOKEN, tls_certfile=str(cert), tls_keyfile=str(key))
    silent = socket.create_connection(("127.0.0.1", port))
    try:
        time.sleep(0.3)  # the door has taken the silent connection
        began = time.monotonic()
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=30, context=ssl.create_default_context(cafile=str(ca)))
        conn.request("GET", "/status", headers=AUTH)
        assert conn.getresponse().status == 200
        conn.close()
        assert time.monotonic() - began < http_transport._TLS_HANDSHAKE_TIMEOUT_SECS / 2
        assert not is_closed(silent, 0.1), "control: the silent connection was open all that time"
    finally:
        silent.close()
        stop()


def _places(total: int, host: str) -> Any:
    from mind_mem.door_limits import PeerPlaces

    return PeerPlaces(total, host)


def test_the_share_of_a_peer_is_a_quarter_beyond_loopback_only() -> None:
    wide, own = _places(8, "0.0.0.0"), _places(8, "127.0.0.1")  # nosec B104 -- no bind here
    assert [wide.take("192.0.2.1") for _ in range(3)] == [True, True, False]
    assert wide.take("192.0.2.2")
    wide.give_back("192.0.2.1")
    assert wide.take("192.0.2.1")
    assert [own.take("127.0.0.1") for _ in range(9)] == [True] * 8 + [False]


def test_all_peers_together_get_the_places_of_the_door() -> None:
    wide = _places(8, "0.0.0.0")  # nosec B104 -- no bind here
    assert [wide.take(f"192.0.2.{n // 2}") for n in range(9)] == [True] * 8 + [False]


@pytest.mark.parametrize(
    ("address", "peer"),
    [
        ("192.0.2.7", "192.0.2.7"),
        ("::ffff:192.0.2.7", "192.0.2.7"),
        ("2001:db8:0:1::7", "2001:db8:0:1::/64"),
        ("2001:db8:0:1:ffff::1", "2001:db8:0:1::/64"),
        ("fe80::1%eth0", "fe80::/64"),
        ("", ""),
    ],
)
def test_an_ipv6_host_is_one_peer_with_all_its_addresses(address: str, peer: str) -> None:
    from mind_mem.door_limits import peer_key

    assert peer_key(address) == peer


class _Sent:
    """The read side of a connection that holds *data* and then waits past every limit."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def settimeout(self, _seconds: float) -> None:
        pass

    def recv_into(self, buffer) -> int:
        if not self.data:
            raise TimeoutError("nothing more arrives")
        count = min(len(buffer), len(self.data))
        buffer[:count], self.data = self.data[:count], self.data[count:]
        return count


def _refused(length: str, sent: bytes):
    import io

    from mind_mem.door_limits import TimedRequests, _TimedReads

    handler = object.__new__(TimedRequests)
    handler._reads = _TimedReads(_Sent(sent), 30.0)
    handler.rfile = io.BufferedReader(handler._reads)
    handler.headers = {"Content-Length": length} if length else {}
    handler.close_connection = False
    handler.drop_body()
    return handler


def test_the_body_of_a_refused_request_is_read_so_that_the_answer_arrives() -> None:
    handler = _refused("5000", b"x" * 5000 + b"NEXT")
    assert handler.rfile.read(4) == b"NEXT" and handler.close_connection is False


def test_a_refused_request_with_no_body_changes_nothing() -> None:
    assert _refused("", b"NEXT").close_connection is False
    assert _refused("0", b"NEXT").rfile.read(4) == b"NEXT"


@pytest.mark.parametrize(
    ("length", "sent", "read"),
    [("65537", b"x" * 70_000, 0), ("-4", b"xxxx", 0), ("many", b"xxxx", 0), ("5000", b"x" * 100, 100)],
    ids=["above-the-limit", "negative", "no-number", "sender-stops"],
)
def test_a_refused_body_that_is_not_read_to_its_end_closes_the_connection(length: str, sent: bytes, read: int) -> None:
    handler = _refused(length, sent)
    assert handler.close_connection is True
    assert len(sent) - len(handler._reads._connection.data) == read
