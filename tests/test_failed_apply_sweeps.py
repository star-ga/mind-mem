# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""A failed apply's orphan sweeps remove only the files that the apply itself created.

Up to the 5.0.4 review a failed apply removed every file that was not there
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
import time

import pytest
from _write_workers import other_delete_worker, signal_door_worker, warm_worker
from test_apply_rollback_rows import _apply, _stage, folders  # noqa: F401  (a fixture)
from test_failed_apply_keeps_later_writes import _post_check_fails_after

from mind_mem import apply_engine
from mind_mem.apply_created import note_created
from mind_mem.backup_restore import WAL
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


def test_inside_an_apply_the_sweep_removes_only_the_files_the_apply_created(tmp_path):
    """POSITIVE CONTROL: the sweep still runs, and removes a file the apply noted as its own."""
    ws = str(tmp_path / "ws")
    init(ws)
    before = apply_engine._list_workspace_files(ws)
    own, other = os.path.join(ws, "decisions", "OWN.md"), os.path.join(ws, "decisions", "OTHER.md")
    token = _APPLY.set({})
    try:
        for name in (own, other, other + ".lock", os.path.join(ws, "memory", "deleted_blocks.jsonl")):
            with open(name, "w", encoding="utf-8") as handle:
                handle.write("created during the apply\n")
        note_created(own)
        note_created(other + ".lock")  # even the apply's own lock file stays: a writer may hold it
        apply_engine._cleanup_orphan_files(ws, before)
    finally:
        _APPLY.reset(token)
    assert not os.path.exists(own), "the sweep did not remove the file the apply created"
    assert os.path.exists(other) and os.path.exists(other + ".lock")
    assert os.path.exists(os.path.join(ws, "memory", "deleted_blocks.jsonl"))


def test_the_files_an_apply_writes_into_being_are_noted_and_swept(tmp_path, monkeypatch):
    """Both doors of an apply that create a file note it: a store write (a new corpus file) and an op whose WAL entry began first."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = str(tmp_path / "ws")
    init(ws)
    before = apply_engine._list_workspace_files(ws)
    stored, raw = os.path.join(ws, "memory", "IMPORTED.md"), os.path.join(ws, "decisions", "RAW.md")
    assert not os.path.exists(stored) and not os.path.exists(raw)
    token = _APPLY.set({})
    try:
        with get_gate(ws).admit_proposal(proposal_id="P-OWN", content="[]", actor="apply_engine"):  # the apply's scope
            block = {"_id": "IMP-20261201-001", "Statement": "imported by the apply", "Date": "2026-12-01", "Status": "active"}
            get_block_store(ws).write_block(block)
            entry = WAL(ws).begin("append_block", raw, "{}")
            with open(raw, "a", encoding="utf-8") as handle:  # an op that writes a file that is not there yet
                handle.write("notes the op wrote\n")
            WAL(ws).commit(entry)
            apply_engine._cleanup_orphan_files(ws, before)
    finally:
        _APPLY.reset(token)
    assert not os.path.exists(stored), "a corpus file the apply's store write created stayed"
    assert not os.path.exists(raw), "a file the apply's op created stayed"
