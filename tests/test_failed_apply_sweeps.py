# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""A failed apply's orphan sweeps remove only the files that the apply itself created.

Up to 5.0.3 a failed apply removed every file that was not there
before it ran. Two files another process created meanwhile went too:

* the lock file of ``intelligence/SIGNALS.md`` while that process held it:
  a third door then took the lock, the held write replaced that door's
  record, and both doors reported success;
* ``memory/deleted_blocks.jsonl``, which another door's first deletion
  created: the deleted content was gone.

Each door runs in its own process.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time

import pytest
from _write_workers import other_delete_worker, signal_door_worker, warm_worker
from test_apply_rollback_rows import _apply, _stage, folders  # noqa: F401  (a fixture)
from test_failed_apply_keeps_later_writes import _post_check_fails_after

from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.rollback_rows import _APPLY
from mind_mem.storage import get_block_store

TARGET, OTHER = "D-20261201-001", "D-20261201-002"
HELD, NEXT = "SIG-20261204-901", "SIG-20261204-902"


@pytest.fixture(scope="module")
def doors():
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        pool.apply(warm_worker)
        yield pool


def _wait_for(path: str, seconds: float = 60.0) -> None:
    end = time.monotonic() + seconds
    while not os.path.exists(path):
        assert time.monotonic() < end, f"no {os.path.basename(path)} within {seconds:.0f}s"
        time.sleep(0.05)


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_lock_file_another_process_holds_is_not_swept(folders, doors, tmp_path, monkeypatch):
    """Both door legs must run (each answers "ok"); a door helper that fails is a red test, not a pass."""
    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    lock = os.path.join(path, "intelligence", "SIGNALS.md.lock")
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    held = {}

    def door_holds_the_lock():
        held["door"] = doors.apply_async(signal_door_worker, ((path, HELD, marks, True),))
        _wait_for(os.path.join(marks, HELD + ".ready"))

    _post_check_fails_after(monkeypatch, door_holds_the_lock)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert os.path.exists(lock), "the failed apply's sweep removed a lock file another process holds"
    second = doors.apply_async(signal_door_worker, ((path, NEXT, marks, False),))
    _wait_for(os.path.join(marks, NEXT + ".trying"))
    second.wait(3)  # it waits for the held lock (with the lock file gone it would write now)
    open(os.path.join(marks, "go"), "w", encoding="utf-8").close()
    assert held["door"].get(timeout=60) == "ok" and second.get(timeout=60) == "ok"
    store = get_block_store(path)
    assert store.get_by_id(HELD) is not None and store.get_by_id(NEXT) is not None, "a door's record was replaced"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses to remove a held file: the planted sweep cannot happen there")
@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_lockctrl_a_planted_sweep_of_the_held_lock_file_is_seen(folders, doors, tmp_path, monkeypatch):
    """Positive control: with the pre-5.0.4 sweep planted, the lock-file check above would go red.

    The door leg must run here too: door A, which held the lock, still answers "ok" once it may go on.
    """
    from mind_mem import record_undo

    path, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    lock = os.path.join(path, "intelligence", "SIGNALS.md.lock")
    real = record_undo._created_files

    def old_sweep(journal):  # the planted defect: every file not there before the apply goes, the held lock file too
        out = real(journal)
        if os.path.exists(lock):
            os.remove(lock)
        return out

    monkeypatch.setattr(record_undo, "_created_files", old_sweep)
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    held = {}

    def door_holds_the_lock():
        held["door"] = doors.apply_async(signal_door_worker, ((path, HELD, marks, True),))
        _wait_for(os.path.join(marks, HELD + ".ready"))

    _post_check_fails_after(monkeypatch, door_holds_the_lock)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert not os.path.exists(lock), "the planted sweep did not remove the lock file: the check above could never fail"
    open(os.path.join(marks, "go"), "w", encoding="utf-8").close()
    assert held["door"].get(timeout=60) == "ok"  # the door leg ran


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_deletion_journal_another_door_created_is_not_swept(folders, doors, monkeypatch):
    path = folders[0]
    journal = os.path.join(path, "memory", "deleted_blocks.jsonl")
    assert not os.path.exists(journal)  # the other door's deletion is the first one: it creates the journal
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    _post_check_fails_after(monkeypatch, lambda: doors.apply(other_delete_worker, ((path, OTHER),)))
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert os.path.exists(journal), "the failed apply's sweep removed the deletion journal another door created"
    with open(journal, encoding="utf-8") as handle:
        assert OTHER in handle.read()
    assert get_block_store(path).get_by_id(OTHER) is None


def _journaled_create(ws: str, door_block: dict | None = None) -> tuple[str, object]:
    """Inside a stand-in apply: an op creates ``memory/IMPORTED.md`` (journaled); optionally a door then writes into it."""
    from mind_mem.undo_journal import begin_op, end_op, load, open_journal

    token = _APPLY.set({"snap_id": "20261204-000000", "ws": ws})
    try:
        open_journal(ws, "20261204-000000")
        begin_op(0)
        with get_gate(ws).admit_proposal(proposal_id="P-OWN", content="[]", actor="apply_engine"):
            block = {"_id": "IMP-20261201-001", "Statement": "imported by the apply", "Date": "2026-12-01", "Status": "active"}
            get_block_store(ws).write_block(block)
        end_op()
        if door_block is not None:
            with get_gate(ws).admit_proposal(proposal_id="P-DOOR", content="[]", actor="other-door"):
                get_block_store(ws).write_block(door_block)
        for name in ("memory/OTHER.md.lock", "memory/deleted_blocks.jsonl"):  # made by others meanwhile: never journaled
            with open(os.path.join(ws, name), "a", encoding="utf-8") as handle:
                handle.write("")
        return os.path.join(ws, "memory", "IMPORTED.md"), load(_APPLY.get()["journal"])
    finally:
        _APPLY.reset(token)


def test_the_undo_removes_a_file_the_apply_created_and_nothing_it_did_not(tmp_path, monkeypatch):
    """POSITIVE CONTROL: the file the apply's op created goes; a lock file and the deletion journal made meanwhile stay."""
    from mind_mem.record_undo import BEST_EFFORT, undo_records

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = str(tmp_path / "ws")
    init(ws)
    created, journal = _journaled_create(ws)
    assert os.path.relpath(os.path.realpath(created), os.path.realpath(ws)) in journal.created_files  # relative
    result = undo_records(ws, journal, BEST_EFFORT)
    assert result.withdrawn == ("IMP-20261201-001",)
    assert not os.path.exists(created), "the file the apply created stayed"
    assert os.path.exists(os.path.join(ws, "memory", "OTHER.md.lock")) and os.path.exists(
        os.path.join(ws, "memory", "deleted_blocks.jsonl")
    )


def test_a_file_the_apply_created_that_another_door_wrote_into_is_kept(tmp_path, monkeypatch):
    from mind_mem.record_undo import BEST_EFFORT, undo_records

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = str(tmp_path / "ws")
    init(ws)
    door = {"_id": "IMP-20261201-002", "Statement": "another door's import", "Date": "2026-12-01", "Status": "active"}
    created, journal = _journaled_create(ws, door)
    result = undo_records(ws, journal, BEST_EFFORT)
    assert result.withdrawn == ("IMP-20261201-001",) and result.kept_files == (os.path.realpath(created),)
    store = get_block_store(ws)
    assert store.get_by_id("IMP-20261201-002") is not None and store.get_by_id("IMP-20261201-001") is None
