# Copyright 2026 STARGA, Inc.
"""The closure walk waits for a writer that holds the edge database for a short time.

An index write can hold the database for a moment. The walk must wait for it and then read the edge, not refuse
the erase at once.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from mind_mem.derivation_closure import EDGE_KIND, RELATION_EDGE, derivation_closure

S, E = "D-20260101-991", "D-20260101-992"
HOLD_SECONDS = 2.5


def _edge_db(tmp_path: Path) -> tuple[str, Path]:
    ws = tmp_path / "ws"
    db = ws / ".mind-mem-index" / "recall.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT, PRIMARY KEY (mem1_id, mem2_id))")
        conn.execute("INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)", (E, S, EDGE_KIND))
        conn.commit()
    finally:
        conn.close()
    return str(ws), db


def test_the_walk_waits_for_a_writer_that_holds_the_database(tmp_path: Path) -> None:
    ws, db = _edge_db(tmp_path)
    locked, release = threading.Event(), threading.Event()

    def writer() -> None:
        conn = sqlite3.connect(db, isolation_level=None)
        try:
            conn.execute("BEGIN EXCLUSIVE")
            locked.set()
            release.wait(HOLD_SECONDS)
            conn.execute("COMMIT")
        finally:
            conn.close()

    holder = threading.Thread(target=writer)
    holder.start()
    try:
        assert locked.wait(10), "the writer did not take the lock"
        threading.Timer(HOLD_SECONDS, release.set).start()
        start = time.monotonic()
        reached = derivation_closure(ws, [S], [])
        waited = time.monotonic() - start
    finally:
        release.set()
        holder.join()
    assert reached == {E: RELATION_EDGE}
    assert waited >= 1.5, f"the walk did not wait for the writer ({waited:.2f}s)"
