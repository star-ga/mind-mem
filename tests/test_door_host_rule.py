# Copyright 2026 STARGA, Inc.
"""A door that asks for no credential serves only requests addressed to its own loopback name."""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem.http_transport import AUTH_HEADER, serve_http
from mind_mem.init_workspace import init

OTHER = "other.example"
CREDENTIALS = (
    "MIND_MEM_TOKEN",
    "MIND_MEM_TOKENS",
    "MIND_MEM_ADMIN_TOKEN",
    "MIND_MEM_API_KEY_DB",
    "OIDC_ISSUER",
    "OIDC_AUDIENCE",
)


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _get(port: int, path: str, headers: dict[str, str]) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path, headers=headers)
        reply = conn.getresponse()
        reply.read()
        return reply.status
    finally:
        conn.close()


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "ws"
    init(str(root))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    return str(root)


@pytest.fixture
def open_door(ws: str) -> Iterator[int]:
    port = _free_port()
    _thread, stop = serve_http(workspace=ws, port=port, allow_unauthenticated_localhost=True)
    try:
        yield port
    finally:
        stop()


@pytest.mark.parametrize("path", ["/memories", "/status"])
@pytest.mark.parametrize("name", ["127.0.0.1", "localhost", "LOCALHOST"])
def test_http_door_serves_its_own_name(open_door: int, name: str, path: str) -> None:
    assert _get(open_door, path, {"Host": f"{name}:{open_door}"}) == 200


@pytest.mark.parametrize("path", ["/memories", "/status"])
@pytest.mark.parametrize("host", [f"{OTHER}:{{port}}", OTHER, "127.0.0.1.other.example:{port}", "127.0.0.1:1", ""])
def test_http_door_refuses_another_name(open_door: int, host: str, path: str) -> None:
    assert _get(open_door, path, {"Host": host.format(port=open_door)}) == 403


@pytest.mark.parametrize("path", ["/memories", "/status"])
@pytest.mark.parametrize(
    "origin", ["http://localhost", "http://127.0.0.1", "https://localhost", "http://127.0.0.1:1", f"http://{OTHER}", "null", ""]
)
def test_http_door_refuses_the_page_of_another_server(open_door: int, origin: str, path: str) -> None:
    assert _get(open_door, path, {"Host": f"127.0.0.1:{open_door}", "Origin": origin}) == 403


def test_http_door_with_a_token_takes_any_name(ws: str) -> None:
    """Control: behind a credential the name of the server is the operator's choice."""
    port = _free_port()
    _thread, stop = serve_http(workspace=ws, port=port, token="t" * 40)
    try:
        assert _get(port, "/status", {"Host": OTHER, AUTH_HEADER: "t" * 40}) == 200
        assert _get(port, "/status", {"Host": OTHER}) == 401
    finally:
        stop()


def _rest(ws: str, *, anonymous: bool) -> Any:
    pytest.importorskip("fastapi", reason="fastapi not installed")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    capability = rest._enforce_fail_closed("127.0.0.1", True) if anonymous else None
    app = rest.create_app(ws, _local_anonymous_capability=capability)
    return TestClient(app, base_url="http://127.0.0.1:8080", raise_server_exceptions=False)


def test_rest_door_serves_its_own_name(ws: str) -> None:
    client = _rest(ws, anonymous=True)
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/scan", headers={"Origin": "http://localhost:8080"}).status_code == 200


@pytest.mark.parametrize("headers", [{"Host": f"{OTHER}:8080"}, {"Host": OTHER}, {"Origin": f"http://{OTHER}"}, {"Origin": "null"}])
@pytest.mark.parametrize("call", [("GET", "/v1/health"), ("GET", "/v1/scan"), ("POST", "/v1/recall")])
def test_rest_door_refuses_another_name_or_page(ws: str, headers: dict[str, str], call: tuple[str, str]) -> None:
    method, path = call
    body = {"query": "x"} if method == "POST" else None
    assert _rest(ws, anonymous=True).request(method, path, headers=headers, json=body).status_code == 403


def test_rest_door_with_a_token_takes_any_name(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 40)
    client = _rest(ws, anonymous=False)
    assert client.get("/v1/health", headers={"Host": OTHER, "Authorization": f"Bearer {'t' * 40}"}).json()["workspace_exists"] is True


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
}


def _initialize(port: int, headers: dict[str, str]) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        wanted = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **headers}
        conn.request("POST", "/mcp", body=json.dumps(INITIALIZE), headers=wanted)
        return conn.getresponse().status
    finally:
        conn.close()


def test_mcp_http_door_applies_the_rule(ws: str, tmp_path: Path) -> None:
    pytest.importorskip("fastmcp", reason="fastmcp not installed")
    from urllib.parse import urlsplit

    from anon_http_harness import http_server

    with http_server(Path(ws), tmp_path) as server:
        port = urlsplit(server.url).port or 0
        own = _initialize(port, {})
        others = [_initialize(port, headers) for headers in ({"Host": f"{OTHER}:{port}"}, {"Origin": f"http://{OTHER}"})]
    assert own == 200
    assert all(status in (403, 421) for status in others), others  # 421: an MCP library that refuses the name by itself
