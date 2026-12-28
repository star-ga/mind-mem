# Copyright 2026 STARGA, Inc.
"""The lineage schema and the edge read of an erase plan, for each workspace name and each edge database state.

* A workspace named as ``""`` (the working directory) gets the set-once ``derives`` column, as its path does.
* An edge database with no ``co_retrieval`` table gives no edges, and the plan still walks the field relation.
* The edge read waits for a lock held a short time (the reader's busy timeout is 5 seconds), and refuses the
  erase when the lock outlives that wait: an edge it cannot read leaves the closure unknown.
* On every platform: a lock that is released only after the walk returns outlives each wait, so the erase is refused.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

from mind_mem.block_lineage import ensure_lineage_schema
from mind_mem.derivation_closure import RELATION_EDGE, RELATION_FIELD, ClosureRefused, derivation_closure, plan_delete
from mind_mem.init_workspace import init

S, X, E = "D-20260101-941", "D-20260101-942", "D-20260101-943"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"
DDL = "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT, derives INTEGER)"


def _db(ws: Path) -> Path:
    os.makedirs(ws / ".mind-mem-index", exist_ok=True)
    return ws / ".mind-mem-index" / "recall.db"


def _columns(ws: Path) -> set[str]:
    with sqlite3.connect(_db(ws)) as con:
        return {row[1] for row in con.execute("PRAGMA table_info(co_retrieval)")}


def test_the_working_directory_named_as_an_empty_workspace_gets_the_derives_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    ensure_lineage_schema("")
    assert {"kind", "origin_project", "derives"} <= _columns(tmp_path)


def test_an_edge_database_with_no_edge_table_gives_the_field_relation_only(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    with sqlite3.connect(_db(ws)) as con:
        con.execute("CREATE TABLE other (a TEXT)")
    assert dict(plan_delete(str(ws), [S]).reached) == {X: RELATION_FIELD}


def _locked_walk(tmp_path: Path, hold: float) -> tuple[dict[str, str] | None, BaseException | None, float]:
    """The closure of S while another connection holds an exclusive lock on the edge database for *hold* seconds."""
    with sqlite3.connect(_db(tmp_path)) as con:  # a rollback-journal database: a reader waits on a writer's lock
        con.execute(DDL)
        con.execute("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from', 0)", (E, S))
    holder = sqlite3.connect(_db(tmp_path), isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN EXCLUSIVE")
    timer = threading.Timer(hold, holder.execute, ("COMMIT",))
    timer.start()
    start = time.monotonic()
    try:
        return derivation_closure(str(tmp_path), [S], []), None, time.monotonic() - start
    except ClosureRefused as exc:
        return None, exc, time.monotonic() - start
    finally:
        timer.join()
        holder.close()


def test_the_edge_read_waits_for_a_lock_shorter_than_its_busy_timeout(tmp_path: Path) -> None:
    reached, error, waited = _locked_walk(tmp_path, 4.5)
    assert error is None, error
    assert reached == {E: RELATION_EDGE}
    assert waited >= 4.0


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="the busy wait of the SQLite of the macOS and Windows runners outlived a 5.6-second lock (each of their rows "
    "in one CI run); the refusal at 5 seconds is measured on Linux, where the wait ends at the timeout",
)
def test_the_edge_read_refuses_the_erase_when_the_lock_outlives_its_busy_timeout(tmp_path: Path) -> None:
    reached, error, waited = _locked_walk(tmp_path, 5.6)
    assert reached is None
    assert "the lineage edges cannot be read" in str(error)
    assert waited < 5.6


SAFETY_RELEASE = 20.0  # seconds: a reader that never gives up gets the edges here and fails the test; it never hangs it


def test_the_edge_read_refuses_the_erase_on_every_platform_while_the_lock_outlives_the_walk(tmp_path: Path) -> None:
    with sqlite3.connect(_db(tmp_path)) as con:
        con.execute(DDL)
        con.execute("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from', 0)", (E, S))
    holder = sqlite3.connect(_db(tmp_path), isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN EXCLUSIVE")
    once = threading.Lock()

    def release() -> None:
        with once:
            if holder.in_transaction:
                holder.execute("COMMIT")

    safety = threading.Timer(SAFETY_RELEASE, release)
    safety.start()
    try:
        with pytest.raises(ClosureRefused, match="the lineage edges cannot be read"):
            derivation_closure(str(tmp_path), [S], [])
    finally:
        safety.cancel()
        safety.join()
        release()
        holder.close()
