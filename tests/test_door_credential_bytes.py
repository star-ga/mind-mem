"""A credential that is not ASCII is a wrong credential on every door: refused, never an unhandled error."""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import warnings
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest

from mind_mem.init_workspace import init

USER = "fixture-user-credential-0123456789abcdef"
ADMIN = "fixture-admin-credential-0123456789abcde"
#: Sent as latin-1 bytes, which is how every HTTP server in this package reads a header.
ODD = "caf\u00e9-credential"

_ENV = (
    "MIND_MEM_TOKEN",
    "MIND_MEM_TOKENS",
    "MIND_MEM_ADMIN_TOKEN",
    "MIND_MEM_API_KEY_DB",
    "OIDC_ISSUER",
    "OIDC_AUDIENCE",
    "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST",
)


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    path = str(tmp_path / "ws")
    init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    return path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def http_port(ws: str) -> Iterator[int]:
    from mind_mem.http_transport import serve_http

    port = _free_port()
    _thread, stop = serve_http(workspace=ws, port=port, host="127.0.0.1")
    try:
        yield port
    finally:
        stop()


def _status(port: int, path: str, headers: dict[str, str], method: str = "GET") -> int:
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, headers=headers)
        return conn.getresponse().status
    finally:
        conn.close()


@pytest.mark.parametrize("path", ["/status", "/memories"])
def test_http_serve_answers_401_to_a_credential_that_is_not_ascii(http_port: int, path: str) -> None:
    assert _status(http_port, path, {"X-MindMem-Token": USER}) == 200  # positive control: the route serves
    assert _status(http_port, path, {"X-MindMem-Token": ODD}) == 401
    assert _status(http_port, path, {"X-MindMem-Token": USER}) == 200  # the server still serves


@pytest.mark.parametrize("sent", [ODD, "mmk_live_caf\u00e9", "caf\u00e9.caf\u00e9.caf\u00e9"])
def test_rest_answers_401_to_a_credential_that_is_not_ascii(ws: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, sent: str) -> None:
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    monkeypatch.setenv("MIND_MEM_API_KEY_DB", str(tmp_path / "keys.db"))
    client = TestClient(rest.create_app(ws), raise_server_exceptions=False)
    ask = lambda bearer: client.post("/v1/recall", json={"query": "anything"}, headers={"Authorization": bearer})  # noqa: E731
    assert ask(f"Bearer {USER}".encode()).status_code == 200  # positive control
    assert ask(b"Bearer " + sent.encode("latin-1")).status_code == 401
    assert client.get("/v1/health", headers={"Authorization": b"Bearer " + sent.encode("latin-1")}).status_code == 200


def test_mcp_http_and_the_shared_helpers_refuse_it(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.http_transport import _caller_is_admin
    from mind_mem.mcp import server as srv
    from mind_mem.mcp.infra.http_auth import static_principal, verify_token

    previous = getattr(srv.mcp, "auth", None)
    try:
        with mock.patch.object(sys, "argv", ["mind-mem-mcp", "--transport", "http"]), mock.patch.object(srv.mcp, "run"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                srv.main()
        assert asyncio.run(srv.mcp.auth.verify_token(USER)) is not None
        assert asyncio.run(srv.mcp.auth.verify_token(ODD)) is None
    finally:
        srv.mcp.auth = previous
    assert verify_token({"Authorization": f"Bearer {USER}"}) is True
    assert verify_token({"Authorization": f"Bearer {ODD}"}) is False
    assert verify_token({"X-MindMem-Token": ODD}) is False
    assert static_principal(ODD) == ""
    assert _caller_is_admin(ODD, [ADMIN]) is False
    assert os.environ["MIND_MEM_TOKEN"] == USER


def test_a_configured_token_that_is_not_ascii_refuses_others_without_an_error(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra.http_auth import static_principal, verify_token

    monkeypatch.setenv("MIND_MEM_TOKEN", ODD)
    assert verify_token({"Authorization": f"Bearer {ODD}"}) is True
    assert verify_token({"Authorization": f"Bearer {USER}"}) is False
    assert static_principal(ADMIN) == "mind-mem-admin"
