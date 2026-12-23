# Copyright 2026 STARGA, Inc.
"""A store workspace for the ``mm doctor`` tests, with no database behind it.

The doctor reads a PostgreSQL workspace through the block store
(``get_block_store``, which ``iter_active_blocks``, the parity and the index
build use). A ``psycopg`` stand-in answers a direct connection from the same
rows, so no code path reaches a driver. Each row is a block dict;
``_pg_active`` is the value of the store's ``active`` column for that row
(default ``True``, a column the store has not derived from the status yet).
``get_all`` gives it as ``_active``, as the PostgreSQL store does. The real
store class is used in ``test_doctor_sends_no_write.py``, with a SQL recorder.

The DSN names a host under ``.invalid``, which never resolves, so a call that
reaches a real driver by mistake fails instead of reaching a server.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from _status_forms import new_workspace

from mind_mem import mm_cli

DSN = "postgresql://doctor@db.invalid:1/none"
STATEMENT_WITH_FACT = "Alice moved to Berlin in 2024 and works at Acme as an engineer near the lions."


class PostgresBlockStore:
    """Stand-in store. The report gives its class name. Its ``ping`` is ok also when ``fail`` breaks the reads."""

    _schema = "mind_mem"

    def __init__(self, rows: list[dict[str, Any]], dsn: str = DSN) -> None:
        self.rows = rows
        self._dsn = dsn
        self.fail: BaseException | None = None  # raised by every read when set

    def ping(self, timeout: float = 5.0) -> dict[str, Any]:
        return {"backend": "postgres", "ok": True, "error": None}

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        if self.fail is not None:
            raise self.fail
        rows = [{**{k: v for k, v in r.items() if k != "_pg_active"}, "_active": r.get("_pg_active", True)} for r in self.rows]
        return [r for r, src in zip(rows, self.rows) if src.get("_pg_active", True)] if active_only else rows

    def column_active(self) -> list[dict[str, Any]]:
        if self.fail is not None:
            raise self.fail
        return [r for r in self.rows if r.get("_pg_active", True)]


def _psycopg(store: PostgresBlockStore) -> tuple[types.ModuleType, types.ModuleType]:
    """A ``psycopg`` stand-in that answers the doctor's queries from *store*."""

    class SQL:
        def __init__(self, text: str) -> None:
            self.text = text

        def format(self, **_kw: Any) -> SQL:
            return self

    class Identifier:
        def __init__(self, *parts: str) -> None:
            self.parts = parts

    class Cursor:
        def __init__(self) -> None:
            self._rows: list[tuple[Any, ...]] = []

        def execute(self, query: SQL, params: tuple[Any, ...] | None = None) -> None:
            live = store.column_active()
            if params:  # SELECT id, file_path, content, metadata, created_at ... id = ANY(%s)
                wanted = set(params[0])
                meta = [{k: v for k, v in r.items() if not k.startswith("_")} for r in live]
                self._rows = [
                    (r["_id"], r.get("_source_file", ""), r.get("Statement", ""), m, None) for r, m in zip(live, meta) if r["_id"] in wanted
                ]
            else:  # SELECT id ... WHERE active
                self._rows = [(r["_id"],) for r in live]

        def fetchall(self) -> list[tuple[Any, ...]]:
            return list(self._rows)

    class Connection:
        def cursor(self) -> Any:
            return _ctx(Cursor())

        def __enter__(self) -> Connection:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    @contextmanager
    def _ctx(obj: Any) -> Iterator[Any]:
        yield obj

    def connect(dsn: str, **_kw: Any) -> Connection:
        if store.fail is not None:
            raise store.fail
        return Connection()

    sql = types.ModuleType("psycopg.sql")
    sql.SQL = SQL  # type: ignore[attr-defined]
    sql.Identifier = Identifier  # type: ignore[attr-defined]
    mod = types.ModuleType("psycopg")
    mod.sql = sql  # type: ignore[attr-defined]
    mod.connect = connect  # type: ignore[attr-defined]
    mod.OperationalError = type("OperationalError", (Exception,), {})  # type: ignore[attr-defined]
    return mod, sql


def store_ws(
    root: Any,
    monkeypatch: Any,
    rows: list[dict[str, Any]],
    *,
    disk: str = "",
    dsn: str = DSN,
    replicas: list[str] | None = None,
    store_class: str = "PostgresBlockStore",
) -> tuple[str, PostgresBlockStore]:
    """A PostgreSQL-configured workspace whose rows come from a stand-in store.

    *disk* goes into ``decisions/DECISIONS.md`` (the index build reads the
    release set from there). Recall uses the sqlite backend. *store_class*
    names the class of the stand-in (a replicated store has another name).
    """
    ws = new_workspace(
        root,
        {"decisions/DECISIONS.md": disk} if disk else {},
        backend="sqlite",
        extra={"block_store": {"backend": "postgres", "dsn": dsn, **({"replicas": replicas} if replicas else {})}},
    )
    cls = PostgresBlockStore if store_class == "PostgresBlockStore" else type(store_class, (PostgresBlockStore,), {})
    store = cls(rows, dsn=dsn)
    mod, sql = _psycopg(store)
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    monkeypatch.setitem(sys.modules, "psycopg", mod)
    monkeypatch.setitem(sys.modules, "psycopg.sql", sql)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.chdir(ws)
    return ws, store


def doctor(monkeypatch: Any, capsys: Any, *flags: str) -> tuple[int, dict[str, Any], str]:
    """Run ``mm doctor`` as the CLI runs it, on the config of its workspace; return (exit status, report, all output)."""
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)  # one that another test left would decide the vocabulary check
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["mm", "doctor", *flags])
    rc = mm_cli.main()
    captured = capsys.readouterr()
    out = captured.out
    report = json.loads(out[out.index("{") : out.rindex("}") + 1])
    return rc, report, out + captured.err


def row(bid: str, statement: str, status: object = "active", **extra: Any) -> dict[str, Any]:
    r: dict[str, Any] = {"_id": bid, "Statement": statement, "_source_file": "decisions/DECISIONS.md", **extra}
    if status is not None:
        r["Status"] = status
    return r


def db_path(ws: str) -> str:
    return f"{ws}/.mind-mem-index/recall.db"


def second_writer_is_free(ws: str) -> bool:
    """A new connection takes the write lock at once (no open transaction holds it)."""
    conn = sqlite3.connect(db_path(ws), timeout=0)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.rollback()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


def cell(ws: str, bid: str) -> Any:
    conn = sqlite3.connect(db_path(ws))
    try:
        got = conn.execute("SELECT status FROM blocks WHERE id = ?", (bid,)).fetchone()
    finally:
        conn.close()
    return None if got is None else got[0]
