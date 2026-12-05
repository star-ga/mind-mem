# Copyright 2026 STARGA, Inc.
"""Switch a SQLite database to WAL mode when several processes open it for the first time.

``PRAGMA journal_mode=WAL`` takes an exclusive lock. When two connections
switch a new database at once, SQLite answers ``database is locked`` at once,
without calling the busy handler that the ``timeout`` argument of
``sqlite3.connect`` installs. Six processes that sent their first governed
write to a fresh workspace together failed that way in about one run of ten.
"""

from __future__ import annotations

import sqlite3
import time

#: Seconds a connection keeps trying the switch while another one holds the lock.
WAL_SWITCH_WAIT = 30.0


def enable_wal(conn: sqlite3.Connection, *, wait: float = WAL_SWITCH_WAIT) -> None:
    """Put the database of *conn* in WAL mode, trying again while another connection holds the lock."""
    deadline = time.monotonic() + wait
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
