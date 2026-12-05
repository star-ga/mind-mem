# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported fixtures as its arguments)
"""Named regressions B29 (a) and B30 of the 5.0.4 write class, through the served doors, on both stores.

* B29 (a): a re-extract (MCP pipeline door) that read a record inside a
  failed apply's undo window must not write its stale copy over the undo.
* B30: a failed apply whose undo cannot take its locks stays pending. Doors
  then write record T (in the apply) and record O (not in it). ``mm
  apply-undo`` keeps both writes and names T. Up to round 7 the retry was a
  whole restore of the snapshot.

The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import os
import threading
import time

import pytest
from _write_workers import hold_lock_worker, reextract_worker
from test_apply_rollback_rows import _apply, _rows, _stage, folders  # noqa: F401  (a fixture)
from test_failed_apply_keeps_later_writes import _post_check_fails_after
from test_failed_apply_window_doors import _in_the_window, _wait_for, doors  # noqa: F401  (a fixture)

from mind_mem import mm_cli, record_undo
from mind_mem.apply_undo import _target
from mind_mem.governance_gate import get_gate
from mind_mem.rollback_rows import write_gate_key
from mind_mem.storage import get_block_store

TARGET, OTHER = "D-20261201-001", "D-20261201-002"
DOOR = "written by a door after the failed apply"


def _get(path: str, block_id: str) -> dict | None:
    return get_block_store(path).get_by_id(block_id)


def _door(path: str, block_id: str, **fields: str) -> None:
    from mind_mem.block_cas import read_for_write, write_unchanged

    store = get_block_store(path)
    block, seen = read_for_write(store, block_id)
    with get_gate(path).admit_proposal(proposal_id="DOOR", content="[]", actor="other-door"):
        write_unchanged(store, {**block, **fields}, seen)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b29_a_reextract_that_read_inside_the_undo_window_is_refused(folders, doors, tmp_path, monkeypatch) -> None:
    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    seen = {}

    def door() -> None:
        assert _get(path, TARGET)["Status"] == "superseded"  # the door reads the failed apply's version
        seen["reextract"] = doors.apply_async(reextract_worker, ((path, TARGET, marks),))
        _wait_for(os.path.join(marks, "read"))
        time.sleep(1.5)

    _in_the_window(monkeypatch, door)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    result = seen["reextract"].get(timeout=90)
    assert result["refused"] == [TARGET] and result["processed"] == 0, result
    assert _get(path, TARGET)["Status"] == "active", "the re-extract wrote the failed apply's version back over the undo"
    assert new_id not in _rows(path)


class _GateHolder:
    """Holds the Postgres write gate alone from its own session (a thread), as a long rollback would."""

    def __init__(self, path: str) -> None:
        self.key, self.go, self.held = write_gate_key(_target(path)._schema), threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import psycopg

        with psycopg.connect(os.environ["MIND_MEM_TEST_PG_DSN"], autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (self.key,))
            self.held.set()
            self.go.wait(60)
            conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (self.key,))


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b30_mm_apply_undo_after_a_busy_window_keeps_later_door_writes_and_names_them(folders, doors, tmp_path, monkeypatch, capsys):
    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    holder = _GateHolder(path) if _target(path) is not None else None
    held = {}

    def hold_the_window() -> None:
        if holder is not None:
            holder.thread.start()
            assert holder.held.wait(30)
            return
        decisions = os.path.realpath(os.path.join(path, "decisions", "DECISIONS.md"))
        held["door"] = doors.apply_async(hold_lock_worker, ((decisions, marks, 30.0),))
        _wait_for(os.path.join(marks, "held"))

    _post_check_fails_after(monkeypatch, hold_the_window)
    try:
        ok, message = _apply(path, proposal_id)
    finally:
        if holder is not None:
            holder.go.set()
            holder.thread.join(30)
        else:
            open(os.path.join(marks, "go"), "w", encoding="utf-8").close()
            assert held["door"].get(timeout=60) == "released"
    assert not ok and "undo did NOT run" in message, message
    snap_id = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]
    _door(path, TARGET, Rationale=DOOR)  # T: a record the apply wrote
    _door(path, OTHER, Rationale="O, written after the failure")  # O: a record outside the apply
    capsys.readouterr()
    assert mm_cli.main(["apply-undo", path, snap_id]) == 0
    reply = capsys.readouterr().out
    assert TARGET in reply and OTHER not in reply, reply
    assert _get(path, TARGET)["Rationale"] == DOOR and _get(path, TARGET)["Status"] == "superseded"
    assert _get(path, OTHER)["Rationale"] == "O, written after the failure"
    assert new_id not in _rows(path), "the apply's own creation, untouched since, is withdrawn"
