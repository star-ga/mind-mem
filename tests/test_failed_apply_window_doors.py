# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""Doors that act inside a failed apply's restore window, each from a second process.

Four repairs of the 5.0.4 review, round 7:

* A Markdown compare-and-set door that read a record inside the window passed
  its digest check before the file lock, waited for that lock, and then wrote
  the failed apply's version back over the restore. The check now runs inside
  the write, under the file lock (as Postgres checks it on the locked row).
* A Postgres delete that does not take the write gate landed inside the
  window: the reply named the record and the RESTORE record did not.
* A file another door made during the apply is not the apply's own: no sweep
  removes it.
* A restore window that cannot take its locks in time no longer lets the
  restore run without it: nothing is restored, the reply says so, the
  receipt reads ``restore_pending``, the proposal ``deferred``, and the kept
  snapshot restores later.

The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import multiprocessing
import os
import time

import pytest
from _write_workers import cas_after_read_worker, hold_lock_worker, other_delete_worker, warm_worker
from test_apply_rollback_rows import _apply, _rows, _stage, folders  # noqa: F401  (a fixture)
from test_failed_apply_keeps_later_writes import _post_check_fails_after
from test_restore_does_not_rewind import restore_rows

from mind_mem import apply_engine, record_undo
from mind_mem.apply_engine import RESTORE_VERB
from mind_mem.storage import get_block_store

TARGET = "D-20261201-001"
EDIT = "written by a door that read the record inside the restore window"


@pytest.fixture(scope="module")
def doors():
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        pool.apply(warm_worker)  # imports done, so a door starts at once
        yield pool


def _wait_for(path: str, seconds: float = 60.0) -> None:
    end = time.monotonic() + seconds
    while not os.path.exists(path):
        assert time.monotonic() < end, f"no {os.path.basename(path)} within {seconds:.0f}s"
        time.sleep(0.05)


def _in_the_window(monkeypatch, door) -> None:
    """The apply's post-check fails; *door* runs once inside the restore window, after the RESTORE record's read."""
    real, done = record_undo.plan, []

    def read_then_door(ws, journal, target):
        got = real(ws, journal, target)
        if journal.records and not done:
            done.append(True)
            door()
        return got

    monkeypatch.setattr(record_undo, "plan", read_then_door)
    _post_check_fails_after(monkeypatch, lambda: None)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_compare_and_set_door_that_read_inside_the_window_is_refused(folders, doors, tmp_path, monkeypatch):
    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    seen = {}

    def door():
        assert get_block_store(path).get_by_id(TARGET)["Status"] == "superseded"  # the door reads the failed apply's version
        seen["door"] = doors.apply_async(cas_after_read_worker, ((path, TARGET, EDIT, marks),))
        _wait_for(os.path.join(marks, "read"))
        time.sleep(1.0)  # the door goes on to its write, which waits for the lock the window holds

    _in_the_window(monkeypatch, door)
    ok, message = _apply(path, proposal_id)
    assert not ok and "Post-checks failed" in message, message
    assert seen["door"].get(timeout=60) == "stale", "the door wrote the failed apply's version back after the restore"
    after = get_block_store(path).get_by_id(TARGET)
    assert after["Status"] == "active" and after.get("Rationale") != EDIT, after
    assert new_id not in _rows(path)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_delete_inside_the_window_waits_for_the_restore(folders, doors, tmp_path, monkeypatch):
    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    seen = {}

    def door():  # measured on the row, from the moment the delete is called: a loaded host cannot pass it by being slow
        seen["delete"] = doors.apply_async(other_delete_worker, ((path, TARGET, marks),))
        _wait_for(os.path.join(marks, "deleting"))
        end = time.monotonic() + 3.0
        while time.monotonic() < end and not seen["delete"].ready() and get_block_store(path).get_by_id(TARGET) is not None:
            time.sleep(0.05)
        seen["landed_in_window"] = seen["delete"].ready() or get_block_store(path).get_by_id(TARGET) is None

    _in_the_window(monkeypatch, door)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert seen["landed_in_window"] is False, "a delete landed while the restore window held its locks"
    assert seen["delete"].get(timeout=60) is True
    assert get_block_store(path).get_by_id(TARGET) is None  # it landed after the restore
    assert "another door wrote them" not in message, message
    assert restore_rows(path, RESTORE_VERB)[-1]["metadata"].get("kept_later_writes") == []


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_files_another_door_made_during_the_apply_are_kept(folders, monkeypatch):
    path = folders[0]
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    made = [os.path.join(path, "memory", "door_made.json"), os.path.join(path, "decisions", "door_notes.txt")]

    def door():
        for name in made:
            with open(name, "w", encoding="utf-8") as handle:
                handle.write('{"door": "made by another door during the apply"}\n')

    _post_check_fails_after(monkeypatch, door)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    gone = [os.path.relpath(name, path) for name in made if not os.path.exists(name)]
    assert gone == [], f"the failed apply's sweep removed files another door made: {gone}"


def _proposal_status(path: str, proposal_id: str) -> str:
    block, _file = apply_engine.find_proposal(path, proposal_id)
    return str((block or {}).get("Status"))


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_window_that_cannot_take_its_locks_restores_nothing_and_keeps_the_snapshot(folders, doors, tmp_path, monkeypatch):
    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)
    decisions = os.path.realpath(os.path.join(path, "decisions", "DECISIONS.md"))
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    held = {}

    def door_holds_the_file():
        held["door"] = doors.apply_async(hold_lock_worker, ((decisions, marks, 20.0),))
        _wait_for(os.path.join(marks, "held"))

    _post_check_fails_after(monkeypatch, door_holds_the_file)
    try:
        ok, message = _apply(path, proposal_id)
    finally:
        open(os.path.join(marks, "go"), "w", encoding="utf-8").close()
        assert held["door"].get(timeout=60) == "released"
    assert not ok and "undo did NOT run" in message, message
    assert get_block_store(path).get_by_id(TARGET)["Status"] == "superseded", "a restore ran without its window"
    assert restore_rows(path, RESTORE_VERB) == [], "a RESTORE record was written for a restore that did not run"
    snap_id = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]
    snap_dir = os.path.join(path, "intelligence", "applied", snap_id)
    assert os.path.isdir(snap_dir), "the snapshot for the retry is gone"
    assert apply_engine._receipt_result(os.path.join(snap_dir, "APPLY_RECEIPT.md")) == "restore_pending"
    assert _proposal_status(path, proposal_id) == "deferred", "the proposal can be applied again over its own writes"
    apply_engine.restore_snapshot(path, snap_dir)  # the retry, once the lock is free
    after = get_block_store(path).get_by_id(TARGET)
    assert after["Status"] == "active", after
    assert new_id not in _rows(path)
