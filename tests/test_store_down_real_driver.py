# Copyright 2026 STARGA, Inc.
"""The real PostgreSQL store and driver against a port where no database listens: ``store_unavailable`` at every door.

The class of the error comes from the real library (``psycopg``), so this
cell uses it and no stand-in: it skips where the ``postgres`` extra is not
installed. MCP gives the refusal body for each request backend, REST answers
503, gRPC ``UNAVAILABLE``, ``recall()`` raises the refusal, and ``mm recall``
and ``mind-mem-recall`` exit 1 with the cause. No reply, stderr or log line
holds the host, the user, the password or the database of the DSN.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from collections.abc import Iterator
from typing import Any

import pytest
from _doctor_store import row, store_ws

SECRET = "postgresql://dbreader:PASSWORDMARKER@127.0.0.1:1/notesdb?connect_timeout=1"
MARKS = ("PASSWORDMARKER", "dbreader", "127.0.0.1", "notesdb")


#: The loggers whose records the cells do not read, by name only: the pool of psycopg writes the host in its
#: own records (docs/storage-backends.md says so); mind-mem masks the password there and does not own them.
NOT_OURS = frozenset({"psycopg.pool"})


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Every log record of this process, at its source (the loggers of the package do not propagate), but NOT_OURS."""
    lines: list[str] = []
    real = logging.Logger.callHandlers

    def keep(self: logging.Logger, record: logging.LogRecord) -> None:
        if record.name not in NOT_OURS:
            lines.append(f"{record.getMessage()} {getattr(record, 'data', '')} {record.exc_text or ''}")
        real(self, record)

    monkeypatch.setattr(logging.Logger, "callHandlers", keep)
    yield lines


@pytest.fixture
def down(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """A workspace whose index was built from the store while it answered (a stand-in then), then the real store."""
    pytest.importorskip("psycopg")  # the real driver: each cell of this file needs it, the full suite installs it
    pytest.importorskip("psycopg_pool")
    from mind_mem import sqlite_index

    with pytest.MonkeyPatch.context() as built:
        ws, _store = store_ws(tmp_path / "ws", built, [row("D-20261224-001", "zebras graze at noon")], dsn=SECRET)
        sqlite_index.build_index(ws, incremental=False)
    monkeypatch.setenv("MIND_MEM_PG_POOL_TIMEOUT", "1")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.chdir(ws)
    return ws


def _clean(text: str) -> None:
    assert not [m for m in MARKS if m in text], text[:2000]


@pytest.mark.parametrize("backend", ["auto", "hybrid", "bm25"])
def test_mcp_gives_the_refusal_body(down: str, logged: list[str], backend: str) -> None:
    from mind_mem.mcp.tools.recall import recall

    body = recall(query="zebras", backend=backend)
    assert json.loads(body)["code"] == "store_unavailable", body
    _clean(body + "\n".join(logged))


def test_rest_answers_503(down: str, logged: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    for name in ("MIND_MEM_API_KEY_DB", "MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")
    app = rest.create_app(down, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, raise_server_exceptions=False) as client:
        got = client.post("/v1/recall", json={"query": "zebras"})
    assert got.status_code == 503 and got.json()["code"] == "store_unavailable", got.text
    _clean(got.text + "\n".join(logged))


def test_grpc_answers_unavailable(down: str, logged: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.api.grpc_server import _build_servicer

    fake = types.ModuleType("grpc")
    fake.StatusCode = types.SimpleNamespace(UNAVAILABLE="UNAVAILABLE")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "grpc", fake)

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
    answer = _build_servicer().Recall({"query": "zebras"}, context)
    assert context.code == "UNAVAILABLE" and json.loads(answer["payload"])["code"] == "store_unavailable", answer
    _clean(json.dumps(answer) + context.details + "\n".join(logged))


def test_recall_raises_the_refusal(down: str, logged: list[str]) -> None:
    from mind_mem.recall import recall
    from mind_mem.storage.refusal import StoreRefused

    with pytest.raises(StoreRefused) as info:
        recall(down, "zebras")
    assert info.value.cause == "store_unavailable"
    _clean(str(info.value) + repr(info.value.__cause__) + "\n".join(logged))


@pytest.mark.parametrize("command", ["mm recall", "mind-mem-recall"])
def test_the_commands_exit_1_with_the_cause(
    down: str, logged: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    from mind_mem import _recall_core, mm_cli

    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["mind-mem-recall", "--query", "zebras", "--workspace", down])
    with pytest.raises(SystemExit) as info:
        mm_cli.main(["recall", "zebras"]) if command == "mm recall" else _recall_core.main()
    code = info.value.code
    out = capsys.readouterr()
    assert code == 1 and "store_unavailable" in out.err, out
    _clean(out.out + out.err + "\n".join(logged))


def test_only_the_pool_of_psycopg_is_left_out(logged: list[str]) -> None:
    """The one logger that the cells do not read is the pool's, by its name: psycopg's other loggers and ours are read."""
    assert NOT_OURS == {"psycopg.pool"}
    for name in ("psycopg.pool", "psycopg", "psycopg.pool.child", "mind-mem.block_store_postgres"):
        logging.getLogger(name).warning("host 127.0.0.1 from %s", name)
    assert [line.split(" from ")[1].strip() for line in logged] == ["psycopg", "psycopg.pool.child", "mind-mem.block_store_postgres"]
