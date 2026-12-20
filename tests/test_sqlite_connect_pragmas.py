"""A connection opener applies its pragmas, and a failing one raises after it closes.

``connect_with_pragmas`` and the read path of ``ConnectionManager`` close a
connection whose setup fails, and then raise the error again, so the caller
sees the failure and a manager works again once the file is a database. The
pragma values and keyword arguments each opener asks for reach the connection.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mind_mem import retrieval_graph
from mind_mem.connection_manager import ConnectionManager
from mind_mem.sqlite_connect import connect_with_pragmas

NOT_A_DATABASE = b"not a sqlite file" * 400


def test_a_failing_pragma_raises_after_the_close(tmp_path: Path) -> None:
    bad = tmp_path / "bad.db"
    bad.write_bytes(NOT_A_DATABASE)
    with pytest.raises(sqlite3.DatabaseError):
        connect_with_pragmas(str(bad), ("journal_mode=WAL",))


def test_each_pragma_and_keyword_reaches_the_connection(tmp_path: Path) -> None:
    conn = connect_with_pragmas(str(tmp_path / "ok.db"), ("journal_mode=WAL", "busy_timeout=4321"), isolation_level=None)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 4321
        assert conn.isolation_level is None
    finally:
        conn.close()


def test_the_graph_store_connection_has_its_pragmas(tmp_path: Path) -> None:
    conn = retrieval_graph._connect(str(tmp_path / "ws"))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
    finally:
        conn.close()


def test_a_corrupt_store_raises_and_the_manager_works_again_once_repaired(tmp_path: Path) -> None:
    path = tmp_path / "store.db"
    path.write_bytes(NOT_A_DATABASE)
    manager = ConnectionManager(str(path))
    try:
        with pytest.raises(sqlite3.DatabaseError):
            manager.get_read_connection()
        path.unlink()
        with sqlite3.connect(str(path)) as fresh:
            fresh.execute("CREATE TABLE t (x INTEGER)")
        assert manager.get_read_connection().execute("SELECT count(*) FROM t").fetchone()[0] == 0
    finally:
        manager.close()
