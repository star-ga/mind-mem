# Copyright 2026 STARGA, Inc.
"""The real PostgreSQL store over a recorder: each SQL statement is kept, none reaches a server.

``psycopg.connect`` and the pool class are replaced. The store, the driver's
SQL composition and the code under test are the real ones.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

import psycopg
import pytest

from mind_mem import block_store_postgres

DSN = "host=db.invalid port=1 dbname=none"
WRITE = re.compile(r"\b(?:CREATE|ALTER|DROP|INSERT|UPDATE|DELETE|TRUNCATE|GRANT|COMMENT|MERGE|COPY|CALL|DO|LOCK|SET)\b", re.IGNORECASE)


class Recorder:
    """The statements sent, and the rows that the ``blocks`` table answers with (None: there is no such table)."""

    def __init__(self, rows: list[dict[str, Any]] | None) -> None:
        self.rows = rows
        self.sent: list[str] = []
        self.pools = 0

    def writes(self) -> list[str]:
        """Each statement that is not one plain SELECT."""
        return [s for s in self.sent if not s.upper().startswith("SELECT ") or WRITE.search(s)]

    def answer(self, query: Any) -> list[Any]:
        text = " ".join((query if isinstance(query, str) else query.as_string(None)).split())
        self.sent.append(text)
        if ".blocks" not in text and '"blocks"' not in text:
            return [(1,)] if text == "SELECT 1" else []
        if self.rows is None:
            raise psycopg.errors.UndefinedTable('relation "mind_mem.blocks" does not exist')
        if "count(*)" in text:
            return [(len(self.rows),)]
        return self.rows if text.startswith("SELECT id, file_path") else []


class _Cursor:
    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder
        self._rows: list[Any] = []

    def execute(self, query: Any, params: Any = None) -> _Cursor:
        self._rows = self._recorder.answer(query)
        return self

    def fetchall(self) -> list[Any]:
        return self._rows

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class _Connection:
    autocommit = False

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    def cursor(self, **_kw: Any) -> _Cursor:
        return _Cursor(self._recorder)

    def execute(self, query: Any, params: Any = None) -> _Cursor:
        return _Cursor(self._recorder).execute(query, params)

    def rollback(self) -> None:
        return None

    def transaction(self) -> Any:
        return contextlib.nullcontext()

    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def pg_row(bid: str, text: str, status: str = "active", active: bool = True) -> dict[str, Any]:
    """A row of ``blocks`` as the driver gives it."""
    meta = {"Statement": text, "Status": status}
    return {
        "id": bid,
        "file_path": "decisions/DECISIONS.md",
        "content": text,
        "metadata": meta,
        "created_at": None,
        "updated_at": None,
        "active": active,
    }


def record(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]] | None) -> Recorder:
    """Put the recorder under the real store."""
    recorder = Recorder(rows)

    class Pool:
        closed = False

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            recorder.pools += 1

        def connection(self, *_a: Any, **_kw: Any) -> Any:
            return contextlib.nullcontext(_Connection(recorder))

        def close(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(psycopg, "connect", lambda *_a, **_kw: _Connection(recorder))
    monkeypatch.setattr(block_store_postgres, "_psycopg", psycopg)
    monkeypatch.setattr(block_store_postgres, "_psycopg_pool", Pool)
    monkeypatch.setattr(block_store_postgres, "_pool_registry", {})
    return recorder


def configure(ws: str, dsn: str = DSN, **block_store: Any) -> None:
    """Point the workspace at a PostgreSQL store."""
    config = {
        "version": "1.1.0",
        "block_store": {"backend": "postgres", "dsn": dsn, **block_store},
        "recall": {"backend": "sqlite"},
    }
    with open(f"{ws}/mind-mem.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle)
