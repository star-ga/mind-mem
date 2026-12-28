# Copyright 2026 STARGA, Inc.
"""The ingest webhook: who may post, and what a refused event leaves behind."""

from __future__ import annotations

import http.client
import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mind_mem import ingestion_pipeline as ip
from mind_mem import mm_cli
from mind_mem.init_workspace import init

TOKEN = "t" * 40
CREDENTIALS = ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "MIND_MEM_ADMIN_TOKEN", "MIND_MEM_API_KEY_DB", "OIDC_ISSUER", "OIDC_AUDIENCE")


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "ws"
    init(str(root))
    config = root / "mind-mem.json"
    body = json.loads(config.read_text(encoding="utf-8"))
    body.setdefault("v4", {})["ingest_serve"] = {"enabled": True}
    config.write_text(json.dumps(body), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    return str(root)


@pytest.fixture
def opened(ws: str) -> Any:
    doors: list[ip.IngestDoor] = []

    def _open(**options: Any) -> ip.IngestDoor:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        door = ip.open_ingest_door(ws, port=port, wal_path=ip.default_wal_path(ws), **options)
        doors.append(door)
        return door

    yield _open
    for door in doors:
        door.stop()


def _post(door: ip.IngestDoor, event: Any, headers: dict[str, str] | None = None, *, length: str | None = None) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", door.port, timeout=10)
    body = json.dumps(event).encode()
    try:
        conn.request("POST", "/ingest", body=body, headers={"Content-Length": length or str(len(body)), **(headers or {})})
        return conn.getresponse().status
    finally:
        conn.close()


def _wal_size(ws: str) -> int:
    path = ip.default_wal_path(ws)
    return os.path.getsize(path) if os.path.exists(path) else 0


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", ""])
def test_a_routable_bind_needs_a_credential(ws: str, host: str, monkeypatch: pytest.MonkeyPatch) -> None:
    bound: list[Any] = []
    monkeypatch.setattr(ip, "_ThreadingHTTPServer", lambda *args: bound.append(args))
    with pytest.raises(ValueError, match="MIND_MEM_TOKEN"):
        ip.open_ingest_door(ws, port=0, host=host)
    assert bound == []


def test_the_command_answers_a_refused_bind_in_words(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert mm_cli.main(["ingest-serve", "--host", "0.0.0.0", "--port", "0"]) == 2
    assert "MIND_MEM_TOKEN" in capsys.readouterr().err


def test_a_routable_bind_with_a_credential_asks_for_it(opened: Callable[..., Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", TOKEN)
    door = opened(host="0.0.0.0")
    assert _post(door, {"text": "a"}, {"Host": "memory.example"}) == 401
    assert _post(door, {"text": "a"}, {"X-MindMem-Token": "no"}) == 401
    assert _post(door, {"text": "a"}, {"Host": "memory.example", "X-MindMem-Token": TOKEN}) == 202
    assert _post(door, {"text": "b"}, {"Authorization": f"Bearer {TOKEN}"}) == 202


def test_a_loopback_door_asks_for_a_configured_credential(opened: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, ws: str) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", TOKEN)
    door = opened()
    assert _post(door, {"text": "a"}) == 401
    assert _wal_size(ws) == 0 and door.queue.depth == 0
    assert _post(door, {"text": "a"}, {"X-MindMem-Token": TOKEN}) == 202


@pytest.mark.parametrize("headers", [{"Host": "other.example"}, {"Origin": "http://other.example"}, {"Origin": "null"}])
def test_a_request_of_another_name_or_page_is_refused(opened: Callable[..., Any], ws: str, headers: dict[str, str]) -> None:
    door = opened()
    assert _post(door, {"text": "a"}, headers) == 403
    assert _wal_size(ws) == 0 and door.queue.depth == 0
    assert _post(door, {"text": "a"}) == 202


@pytest.mark.parametrize("length", ["-5", "many"])
def test_a_length_that_is_no_length_is_a_bad_request(opened: Callable[..., Any], length: str) -> None:
    door = opened()
    assert _post(door, {"text": "a"}, length=length) == 400
    assert door.queue.stats().rejected == 1


def test_an_event_the_queue_refuses_is_not_logged_and_not_applied(opened: Callable[..., Any], ws: str) -> None:
    door = opened(capacity=1)
    assert _post(door, {"text": "first"}) == 202
    size = _wal_size(ws)
    assert _post(door, {"text": "second"}) == 503
    assert _wal_size(ws) == size
    assert len(door.drain().written) == 1
    assert _post(door, {"text": "second"}) == 202


def test_a_failed_log_write_gives_the_place_back(opened: Callable[..., Any], monkeypatch: pytest.MonkeyPatch) -> None:
    door = opened(capacity=1)

    def _fail(_event: Any) -> None:
        raise OSError("no space")

    with monkeypatch.context() as patch:
        patch.setattr(door.wal, "append", _fail)
        assert _post(door, {"text": "a"}) == 503
    assert door.queue.depth == 0 and door.queue.stats().accepted == 0
    assert _post(door, {"text": "a"}) == 202


def test_the_log_has_a_size_limit(opened: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, ws: str) -> None:
    monkeypatch.setattr(ip.WriteAheadLog, "max_bytes", 400, raising=False)
    door = opened()
    answers = [_post(door, {"text": f"{index} " + "x" * 100}) for index in range(6)]
    assert answers[0] == 202 and answers[-1] == 503
    assert _wal_size(ws) <= 400
    assert door.queue.depth == answers.count(202)


def test_a_drained_log_gives_its_space_back_and_keeps_what_is_pending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ip.WriteAheadLog, "compact_bytes", 100, raising=False)
    wal = ip.WriteAheadLog(str(tmp_path / "wal.jsonl"))
    events = [{"text": f"{index} " + "x" * 60} for index in range(4)]
    for event in events:
        wal.append(event)
    before = os.path.getsize(wal.path)
    wal.advance(3)
    wal.compact()
    assert os.path.getsize(wal.path) < before
    assert wal.pending() == events[3:]
    wal.append({"text": "late"})
    assert wal.pending() == [events[3], {"text": "late"}]


def test_a_drain_pass_compacts_the_log(opened: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, ws: str) -> None:
    monkeypatch.setattr(ip.WriteAheadLog, "compact_bytes", 10, raising=False)
    door = opened()
    assert _post(door, {"text": "a"}) == 202
    assert len(door.drain().written) == 1
    assert _wal_size(ws) == 0
    assert _post(door, {"text": "b"}) == 202
    assert len(door.drain().written) == 1
