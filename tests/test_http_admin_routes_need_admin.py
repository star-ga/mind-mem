# Copyright 2026 STARGA, Inc.
"""On the stdlib HTTP door an admin route takes an admin credential, or the operator's written choice of one tier."""

from __future__ import annotations

import http.client
import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem.http_transport import AUTH_HEADER, ROUTES, serve_http
from mind_mem.init_workspace import init

USER = "u" * 40
ADMIN = "a" * 40
ONE_TIER = "MIND_MEM_HTTP_SINGLE_TIER"


@pytest.fixture
def door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., int]]:
    for name in ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "MIND_MEM_ADMIN_TOKEN", "MIND_MEM_API_KEY_DB", ONE_TIER):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_HTTP_RATE_MAX_CALLS", "0")
    ws = tmp_path / "ws"
    init(str(ws))
    stops: list[Any] = []

    def _start(**options: Any) -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        stops.append(serve_http(workspace=str(ws), port=port, **options)[1])
        return port

    yield _start
    for stop in stops:
        stop()


def _call(port: int, method: str, path: str, token: str | None) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = json.dumps({}) if method == "POST" else None
        conn.request(method, path, body=body, headers={AUTH_HEADER: token} if token else {})
        return conn.getresponse().status
    finally:
        conn.close()


ADMIN_ROUTES = [(r.method, r.path + ("D-20260101-001" if r.takes == "tail" else "")) for r in ROUTES if r.scope == "admin"]


@pytest.mark.parametrize("route", ADMIN_ROUTES, ids=lambda r: f"{r[0]}{r[1]}")
def test_the_user_token_alone_opens_no_admin_route(
    door: Callable[..., int], monkeypatch: pytest.MonkeyPatch, route: tuple[str, str]
) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    port = door()
    assert _call(port, "GET", "/status", USER) == 200
    assert _call(port, *route, USER) == 404


@pytest.mark.parametrize("route", ADMIN_ROUTES, ids=lambda r: f"{r[0]}{r[1]}")
def test_the_door_without_a_credential_opens_no_admin_route(door: Callable[..., int], route: tuple[str, str]) -> None:
    port = door(allow_unauthenticated_localhost=True)
    assert _call(port, "GET", "/status", None) == 200
    assert _call(port, *route, None) == 404


def test_the_admin_token_opens_them(door: Callable[..., int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    port = door()
    assert _call(port, "POST", "/clear", ADMIN) == 400
    assert _call(port, "POST", "/clear", USER) == 404


@pytest.mark.parametrize(("value", "status"), [("1", 400), ("true", 400), ("0", 404), ("", 404), ("maybe", 404)])
def test_the_operator_may_choose_one_tier(door: Callable[..., int], monkeypatch: pytest.MonkeyPatch, value: str, status: int) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setenv(ONE_TIER, value)
    assert _call(door(), "POST", "/clear", USER) == status


def test_one_tier_does_not_undo_a_configured_admin_token(door: Callable[..., int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv(ONE_TIER, "1")
    assert _call(door(), "POST", "/clear", USER) == 404
