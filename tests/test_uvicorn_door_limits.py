# Copyright 2026 STARGA, Inc.
"""The REST and MCP HTTP servers limit the head, the body and the connections of a peer, as the stdlib doors do."""

from __future__ import annotations

import http.client
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from _slow_peer import LIMIT_SECS, PAUSE_SECS, answer_to, free_port, is_closed, request_bytes

from mind_mem.init_workspace import init

TOKEN = "t" * 40
BEARER = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
Start = Callable[..., int]


@pytest.fixture
def start_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Start]:
    """Start the REST server with exactly the options that ``rest.run`` gives to uvicorn."""
    pytest.importorskip("fastapi", reason="fastapi not installed")
    uvicorn = pytest.importorskip("uvicorn", reason="uvicorn not installed")
    from mind_mem import asgi_connections, door_limits
    from mind_mem.api import rest

    ws = tmp_path / "ws"
    init(str(ws))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_TOKEN", TOKEN)
    monkeypatch.setenv(rest.BIND_HOST_ENV, "127.0.0.1")  # run() sets it; the test puts the old value back
    monkeypatch.setattr(asgi_connections, "MAX_ASGI_CONNECTIONS", 8)
    servers: list[tuple[Any, threading.Thread]] = []

    def _start(host: str = "127.0.0.1", seconds: float = LIMIT_SECS) -> int:
        for module in (asgi_connections, door_limits):
            monkeypatch.setattr(module, "PEER_TIMEOUT_SECS", seconds)
        monkeypatch.setattr(uvicorn, "run", lambda app, **options: servers.append(_serve(uvicorn, app, options)))
        port = free_port()
        rest.run(host=host, port=port, workspace=str(ws))
        return port

    yield _start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=20)


def _serve(uvicorn: Any, app: Any, options: dict[str, Any]) -> tuple[Any, threading.Thread]:
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical", timeout_graceful_shutdown=1, **options))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    return server, thread


def test_rest_limits_the_time_of_the_whole_head(start_rest: Start) -> None:
    port = start_rest()
    head = request_bytes("GET /v1/health", port, BEARER)
    assert answer_to(port, head).startswith(b"HTTP/1.1 200"), "control"
    assert answer_to(port, b"", head) == b""


def test_rest_limits_the_time_of_the_whole_body(start_rest: Start) -> None:
    port = start_rest()
    body = b'{"query": "a query of some words that arrives in pieces"}'
    head = request_bytes("POST /v1/recall", port, {**BEARER, "Content-Length": str(len(body))})
    assert answer_to(port, head + body).startswith(b"HTTP/1.1 200"), "control"
    assert answer_to(port, head, body).startswith(b"HTTP/1.1 408")


def test_rest_limits_the_next_head_on_a_kept_connection(start_rest: Start) -> None:
    port = start_rest()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    conn.request("GET", "/v1/health", headers=BEARER)
    conn.getresponse().read()
    conn.request("GET", "/v1/health", headers=BEARER)
    reply = conn.getresponse()
    reply.read()
    assert reply.status == 200, "control: the connection is kept, and a whole head is served on it"
    try:
        for piece in (b"GET /v1/health HTTP/1.1\r\n", *[b"X-A: 1\r\n"] * 8, f"Host: 127.0.0.1:{port}\r\n\r\n".encode()):
            conn.sock.sendall(piece)
            time.sleep(PAUSE_SECS)
        got = conn.sock.recv(64)
    except ConnectionError:
        got = b""
    conn.close()
    assert got == b""


def test_rest_limits_the_size_of_the_head(start_rest: Start) -> None:
    port = start_rest(seconds=30.0)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        try:
            sock.sendall(b"GET /v1/health HTTP/1.1\r\nX-A: ")
            for _ in range(200):
                sock.sendall(b"X" * 1000)
            assert not sock.recv(64).startswith(b"HTTP/1.1 200")  # a TimeoutError: the door still waits
        except ConnectionError:
            pass  # closed while the client still sends


@pytest.mark.skipif(sys.platform != "linux", reason="a second loopback address needs no setup on Linux only")
def test_rest_one_peer_leaves_places_for_the_others(start_rest: Start) -> None:
    port = start_rest(host="0.0.0.0", seconds=30.0)  # nosec B104 -- the rule for a wide bind
    held = [socket.create_connection(("127.0.0.1", port)) for _ in range(5)]
    try:
        assert sum(is_closed(sock, 1.0) for sock in held) == 3, "a quarter of the 8 places for one peer"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20, source_address=("127.0.0.2", 0))
        conn.request("GET", "/v1/health", headers=BEARER)
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        for sock in held:
            sock.close()
    deadline = time.monotonic() + 10
    head = request_bytes("GET /v1/health", port, BEARER)
    while not (got := answer_to(port, head)) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert got.startswith(b"HTTP/1.1 200"), "the places come back"


#: ``mind-mem-mcp`` with short limits; the rest is the server of the package.
MCP_LAUNCHER = (
    "import sys\n"
    "import mind_mem.asgi_connections as limits\n"
    f"limits.PEER_TIMEOUT_SECS = limits.MCP_BODY_SECS = {LIMIT_SECS}\n"
    "from mind_mem.mcp.server import main\n"
    "sys.argv = ['mind-mem-mcp', *sys.argv[1:]]\n"
    "main()\n"
)


def test_mcp_http_limits_the_time_of_the_head_and_of_the_body(tmp_path: Path) -> None:
    pytest.importorskip("fastmcp", reason="fastmcp not installed")
    import json

    from anon_http_harness import http_server

    ws = tmp_path / "ws"
    init(str(ws))
    params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}).encode()
    kind = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Content-Length": str(len(body))}
    with http_server(ws, tmp_path, launcher=MCP_LAUNCHER) as server:
        port = urlsplit(server.url).port or 0
        head = request_bytes("POST /mcp", port, kind)
        assert answer_to(port, head + body).startswith(b"HTTP/1.1 200"), "control"
        assert answer_to(port, b"", head + body) == b""
        assert answer_to(port, head, body).startswith(b"HTTP/1.1 408")
