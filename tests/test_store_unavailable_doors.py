# Copyright 2026 STARGA, Inc.
"""A store that cannot be read now: no row of it is served, and a search left with no row refuses at every door.

The refusal names the cause ``store_unavailable`` and nothing of the store's error: the error of a down store can name
a connection string. MCP gives the refusal body, the CLI exits 1, REST answers 503, gRPC answers ``UNAVAILABLE``, and
Python ``query_index`` raises.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from typing import Any

import pytest
from _doctor_store import doctor, row, store_ws

from mind_mem import sqlite_index
from mind_mem.sqlite_index import query_index
from mind_mem.storage.refusal import StoreRefused

#: Each value of the request's backend: the default runs the hybrid search, whose BM25 leg must let the refusal through.
BACKENDS = ("auto", "hybrid", "bm25")
SECRET = "postgresql://reader:PASSWORDMARKER@db.internal:5432/notes"
ID = "D-20261223-001"


_LOGGED: list[str] = []


@pytest.fixture(autouse=True)
def _every_log_line(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Each test ends with no log line of ours that holds the store's error text (the loggers do not propagate)."""
    real = logging.Logger.callHandlers

    def keep(self: logging.Logger, record: logging.LogRecord) -> None:
        _LOGGED.append(f"{record.getMessage()} {getattr(record, 'data', '')} {record.exc_text or ''}")
        real(self, record)

    _LOGGED.clear()
    monkeypatch.setattr(logging.Logger, "callHandlers", keep)
    yield
    _clean("\n".join(_LOGGED))


def _down(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    """A workspace whose index holds a row of the store, and then the store is down."""
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(ID, "zebras graze at noon")], dsn=SECRET)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0 and ID in {h["_id"] for h in query_index(ws, "zebras")}, report  # control: served while the store is up
    store.fail = RuntimeError(f"connection to {SECRET} failed")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    return ws


def _clean(text: str) -> None:
    assert "PASSWORDMARKER" not in text and "db.internal" not in text and "reader" not in text, text


def test_python_raises_the_refusal(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _down(tmp_path, monkeypatch, capsys)
    with pytest.raises(StoreRefused) as info:
        query_index(ws, "zebras")
    assert info.value.cause == "store_unavailable"
    _clean(str(info.value))


@pytest.mark.parametrize("backend", BACKENDS)
def test_mcp_gives_the_refusal_body(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], backend: str
) -> None:
    from mind_mem.mcp.tools.recall import recall

    _down(tmp_path, monkeypatch, capsys)
    raw = recall(query="zebras", backend=backend)
    _clean(raw)
    body = json.loads(raw)
    assert (body["code"], body["cause"]) == ("store_unavailable", "store_unavailable"), body


def test_the_cli_exits_1_with_the_cause(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _down(tmp_path, monkeypatch, capsys)
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["sqlite_index", "query", "-q", "zebras", "-w", ws])
    with pytest.raises(SystemExit) as info:
        sqlite_index.main()
    captured = capsys.readouterr()
    assert info.value.code == 1, captured
    assert "cause: store_unavailable" in captured.err, captured
    _clean(captured.out + captured.err)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rest_answers_503(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], backend: str) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    ws = _down(tmp_path, monkeypatch, capsys)
    for name in ("MIND_MEM_API_KEY_DB", "MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")  # the unbound caller, as at the other doors here
    app = rest.create_app(ws, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, raise_server_exceptions=False) as client:
        got = client.post("/v1/recall", json={"query": "zebras", "backend": backend})
    _clean(got.text)
    assert got.status_code == 503, got.text
    assert got.json()["code"] == "store_unavailable", got.text


@pytest.mark.parametrize("backend", BACKENDS)
def test_grpc_answers_unavailable(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], backend: str) -> None:
    """With a stand-in for ``grpcio``, which this package does not install: the status the servicer sets."""
    from mind_mem.api.grpc_server import _build_servicer

    fake = types.ModuleType("grpc")
    fake.StatusCode = types.SimpleNamespace(UNAVAILABLE="UNAVAILABLE")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "grpc", fake)
    _down(tmp_path, monkeypatch, capsys)

    class Context:
        code: Any = None
        details = ""

        def set_code(self, code: Any) -> None:
            self.code = code

        def set_details(self, details: str) -> None:
            self.details = details

        def invocation_metadata(self) -> tuple[()]:
            return ()

    context = Context()
    answer = _build_servicer().Recall({"query": "zebras", "backend": backend}, context)
    assert context.code == "UNAVAILABLE", answer
    assert json.loads(answer["payload"])["code"] == "store_unavailable", answer
    _clean(json.dumps(answer) + context.details)
