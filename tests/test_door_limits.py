# Copyright 2026 STARGA, Inc.
"""Each door bounds the time it waits for a peer, the connections it holds and the body it takes."""

from __future__ import annotations

import http.client
import json
import socket
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem import http_transport, ingestion_pipeline, viewer
from mind_mem.init_workspace import init


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Captured(Exception):
    pass


def _webhook_handler(monkeypatch: pytest.MonkeyPatch) -> Any:
    seen: list[Any] = []

    class Recorder:
        def __init__(self, _address: Any, handler: Any) -> None:
            seen.append(handler)
            raise _Captured

    monkeypatch.setattr(ingestion_pipeline, "_ThreadingHTTPServer", Recorder)
    with pytest.raises(_Captured):
        ingestion_pipeline.serve_webhook(0, ingestion_pipeline.IngestionQueue())
    return seen[0]


def test_each_stdlib_door_bounds_the_wait_for_a_peer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = http_transport.build_handler(str(tmp_path), token="t", bind_host="127.0.0.1", allow_unauthenticated_localhost=False)
    for handler in (transport, viewer.ViewerHandler, _webhook_handler(monkeypatch)):
        assert isinstance(handler.timeout, (int, float)) and 0 < handler.timeout <= 60, handler


@pytest.fixture
def small_door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    ws = tmp_path / "ws"
    init(str(ws))
    monkeypatch.setattr(http_transport._ThreadingHTTPServer, "max_connections", 2, raising=False)
    port = _free_port()
    _thread, stop = http_transport.serve_http(workspace=str(ws), port=port, token="t" * 40)
    try:
        yield port
    finally:
        stop()


def _status(port: int) -> int | None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/status", headers={http_transport.AUTH_HEADER: "t" * 40})
        return conn.getresponse().status
    except (http.client.HTTPException, OSError):
        return None
    finally:
        conn.close()


def _until(port: int, wanted: int | None) -> int | None:
    deadline = time.monotonic() + 10
    while (got := _status(port)) != wanted and time.monotonic() < deadline:
        time.sleep(0.1)
    return got


def test_a_door_holds_a_bounded_number_of_connections_and_recovers(small_door: int) -> None:
    assert _until(small_door, 200) == 200
    idle = [socket.create_connection(("127.0.0.1", small_door)) for _ in range(2)]
    try:
        assert _until(small_door, None) is None
    finally:
        for sock in idle:
            sock.close()
    assert _until(small_door, 200) == 200


@pytest.fixture
def rest_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("fastapi", reason="fastapi not installed")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    ws = tmp_path / "ws"
    init(str(ws))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 40)
    return TestClient(rest.create_app(str(ws)), raise_server_exceptions=False)


LIMIT = 1_048_576


def test_rest_refuses_a_declared_oversized_body(rest_client: Any) -> None:
    reply = rest_client.post("/v1/recall", content=b"{}", headers={"Content-Length": str(LIMIT + 1), "Content-Type": "application/json"})
    assert reply.status_code == 413


def test_rest_counts_a_body_with_no_declared_length(rest_client: Any) -> None:
    sent: list[int] = []

    def chunks() -> Iterator[bytes]:
        for index in range(40):
            sent.append(index)
            yield b" " * 65_536

    reply = rest_client.post("/v1/recall", content=chunks(), headers={"Content-Type": "application/json"})
    assert reply.status_code == 413


def test_rest_takes_a_body_of_normal_size(rest_client: Any) -> None:
    body = json.dumps({"query": "x" * 8000})
    kind = {"Content-Type": "application/json"}
    assert rest_client.post("/v1/recall", content=body, headers={**kind, "Authorization": f"Bearer {'t' * 40}"}).status_code == 200
    assert rest_client.post("/v1/recall", content=body, headers=kind).status_code == 401


@pytest.mark.parametrize("length", ["-1", "many"])
def test_rest_refuses_a_length_that_is_no_length(rest_client: Any, length: str) -> None:
    assert rest_client.post("/v1/recall", content=b"{}", headers={"Content-Length": length}).status_code == 400
