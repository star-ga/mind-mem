# Copyright 2026 STARGA, Inc.
"""The WAL switch of a new database is retried while another connection holds the lock (sqlite_wal)."""

from __future__ import annotations

import sqlite3

import pytest

from mind_mem import sqlite_wal


class _Conn:
    def __init__(self, failures: list[str]) -> None:
        self.failures, self.calls = failures, 0

    def execute(self, sql: str):
        self.calls += 1
        if self.failures:
            raise sqlite3.OperationalError(self.failures.pop(0))
        return None


def test_a_locked_switch_is_tried_again_until_it_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(sqlite_wal.time, "sleep", lambda _s: None)
    conn = _Conn(["database is locked", "database is locked"])
    sqlite_wal.enable_wal(conn)  # type: ignore[arg-type]
    assert conn.calls == 3


def test_another_error_and_a_lock_past_the_wait_are_raised(monkeypatch) -> None:
    monkeypatch.setattr(sqlite_wal.time, "sleep", lambda _s: None)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        sqlite_wal.enable_wal(_Conn(["disk I/O error"]))  # type: ignore[arg-type]
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        sqlite_wal.enable_wal(_Conn(["database is locked"] * 3), wait=0.0)  # type: ignore[arg-type]


def test_a_real_database_ends_in_wal_mode(tmp_path) -> None:
    conn = sqlite3.connect(str(tmp_path / "chain.db"))
    try:
        sqlite_wal.enable_wal(conn)
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()
