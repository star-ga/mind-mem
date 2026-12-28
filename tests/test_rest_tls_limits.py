# Copyright 2026 STARGA, Inc.
"""REST with a TLS certificate of its own counts a connection, and starts its time limit, before the handshake."""

from __future__ import annotations

import http.client
import logging
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from _slow_peer import free_port, is_closed, request_bytes
from _tls_certs import mint_ca_and_certs

from mind_mem.init_workspace import init

TOKEN = "t" * 40
BEARER = {"Authorization": f"Bearer {TOKEN}"}
Start = Callable[..., int]


@pytest.fixture
def certs(tmp_path: Path) -> tuple[Path, ...]:
    pytest.importorskip("cryptography", reason="mints the certificates of these tests")
    return mint_ca_and_certs(tmp_path)


@pytest.fixture
def start(tmp_path: Path, certs: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch) -> Iterator[Start]:
    """Start the REST server as ``mm serve --tls-certfile`` does."""
    pytest.importorskip("fastapi", reason="fastapi not installed")
    uvicorn = pytest.importorskip("uvicorn", reason="uvicorn not installed")
    from mind_mem import asgi_connections
    from mind_mem.api import rest

    ws = tmp_path / "ws"
    init(str(ws))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_TOKEN", TOKEN)
    monkeypatch.setenv(rest.BIND_HOST_ENV, "127.0.0.1")
    monkeypatch.setattr(asgi_connections, "MAX_ASGI_CONNECTIONS", 4)
    servers: list[tuple[Any, threading.Thread]] = []
    real = uvicorn.Server.run

    def run(server: Any, sockets: Any = None) -> None:
        server.config.timeout_graceful_shutdown = 1
        thread = threading.Thread(target=real, args=(server, sockets), daemon=True)
        servers.append((server, thread))
        thread.start()
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started

    monkeypatch.setattr(uvicorn.Server, "run", run)

    def _start(seconds: float = 30.0, **options: Any) -> int:
        monkeypatch.setattr(asgi_connections, "PEER_TIMEOUT_SECS", seconds)
        port = free_port()
        rest.run(port=port, workspace=str(ws), tls_certfile=str(certs[1]), tls_keyfile=str(certs[2]), **options)
        return port

    yield _start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=20)


def _client(certs: tuple[Path, ...], *, own: bool = False) -> ssl.SSLContext:
    context = ssl.create_default_context(cafile=str(certs[0]))
    if own:
        context.load_cert_chain(str(certs[3]), str(certs[4]))
    return context


def _status(port: int, context: ssl.SSLContext) -> int:
    conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=20, context=context)
    try:
        for _ in range(2):  # the second request on the kept connection
            conn.request("GET", "/v1/health", headers=BEARER)
            reply = conn.getresponse()
            reply.read()
        return reply.status
    finally:
        conn.close()


def _served_within(port: int, context: ssl.SSLContext, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            return _status(port, context) == 200
        except OSError:
            time.sleep(0.1)
    return False


def test_a_peer_that_sends_no_handshake_meets_the_time_limit(start: Start, certs: tuple[Path, ...]) -> None:
    port = start(seconds=1.0)
    assert _status(port, _client(certs)) == 200, "control"
    with socket.create_connection(("127.0.0.1", port)) as silent:
        assert is_closed(silent, 5.0)


def test_the_handshake_and_the_first_head_share_one_limit(start: Start, certs: tuple[Path, ...]) -> None:
    port = start(seconds=2.0)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        began = time.monotonic()
        time.sleep(1.4)
        with _client(certs).wrap_socket(raw, server_hostname="127.0.0.1") as slow:
            slow.sendall(request_bytes("GET /v1/health", port, BEARER)[:-2])  # no end of the head
            assert is_closed(slow, 8.0) and time.monotonic() - began < 3.2, "the limit did not begin again after the handshake"


def test_connections_with_no_handshake_take_the_places_and_give_them_back(start: Start, certs: tuple[Path, ...]) -> None:
    port = start()
    context = _client(certs)
    held = [socket.create_connection(("127.0.0.1", port)) for _ in range(6)]
    try:
        assert sum(is_closed(sock, 1.0) for sock in held) == 2, "the door has 4 places"
        with pytest.raises(OSError):
            _status(port, context)
    finally:
        for sock in held:
            sock.close()
    assert _served_within(port, context), "the places come back"


def test_a_refused_handshake_gives_its_place_back(start: Start, certs: tuple[Path, ...]) -> None:
    port = start(tls_client_ca=str(certs[0]))
    for _ in range(8):  # two times the places
        with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
            raw.sendall(b"GET / HTTP/1.1\r\n\r\n")  # no TLS at all
            is_closed(raw, 5.0)  # an alert, or the end of the connection
    with pytest.raises(OSError):
        _status(port, _client(certs))
    assert _served_within(port, _client(certs, own=True))


def test_an_open_connection_holds_one_place_and_not_two(start: Start, certs: tuple[Path, ...]) -> None:
    port = start()
    context = _client(certs)
    kept = [context.wrap_socket(socket.create_connection(("127.0.0.1", port)), server_hostname="127.0.0.1") for _ in range(3)]
    try:
        for sock in kept:
            sock.sendall(b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n" + f"Authorization: Bearer {TOKEN}\r\n\r\n".encode())
            assert sock.recv(64).startswith(b"HTTP/1.1 200")
        assert _served_within(port, context), "the fourth place is free"
    finally:
        for sock in kept:
            sock.close()


def test_the_app_sees_https_and_the_peer(start: Start, certs: tuple[Path, ...], caplog: pytest.LogCaptureFixture) -> None:
    seen: list[tuple[Any, Any]] = []
    from mind_mem.api import rest

    real = rest.create_app

    def spied(*args: Any, **kwargs: Any) -> Any:
        app = real(*args, **kwargs)

        async def spy(scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] == "http":
                seen.append((scope["scheme"], scope["client"][0]))
            await app(scope, receive, send)

        return spy

    rest.create_app, before = spied, rest.create_app
    try:
        logging.getLogger("uvicorn.error").addHandler(caplog.handler)
        port = start()
    finally:
        rest.create_app = before
        logging.getLogger("uvicorn.error").removeHandler(caplog.handler)
    assert _status(port, _client(certs)) == 200
    assert set(seen) == {("https", "127.0.0.1")}
    assert f"https://127.0.0.1:{port}" in caplog.text
