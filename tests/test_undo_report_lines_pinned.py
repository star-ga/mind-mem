# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""Lines of the undo doors that tell an operator what happened: each one, once dropped or weakened, changed a reply.

* the replay the apply door runs prints the count it settled;
* the replay logs one error for each journal that closed with a failure, and none for a journal that closed well;
* an undo that kept records another writer wrote did run an op, so a missing receipt is named, not reported as done
  (on Postgres the journal file holds no records: the kept ones are the only sign that an op ran).
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import replace

import pytest
from test_replay_report_truth import _refused_rollback, _Spy
from test_undo_operator_steps import _busy_failed_apply
from test_undo_operator_steps import ws as store_ws  # noqa: F401  (a fixture)
from test_wal_replay_per_record import (
    _crashed_apply,
    ws,  # noqa: F401  (a fixture)
)

from mind_mem import undo_finish, undo_journal, write_ahead_log
from mind_mem.backup_restore import WAL
from mind_mem.record_undo import UndoResult
from mind_mem.rollback_finish import WRITTEN


def test_the_apply_door_prints_the_count_of_the_entries_it_replayed(ws) -> None:
    _crashed_apply(ws, "the crashed op's text")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        replayed = write_ahead_log.replay_reported(ws)
    assert replayed == 1 and "WAL: Replayed 1 pending entry(ies)" in out.getvalue(), (replayed, out.getvalue())


def test_the_apply_door_prints_nothing_when_nothing_was_replayed(ws) -> None:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert write_ahead_log.replay_reported(ws) == 0
    assert out.getvalue() == ""


def _pending_journal(store_ws: str, monkeypatch) -> tuple[str, undo_journal.Journal]:
    """The Postgres shape on Markdown: a journal file with a header and no records, a snapshot folder with no receipt."""
    snap = "20261204-020202"
    os.makedirs(os.path.join(store_ws, "intelligence", "applied", snap))
    path = undo_journal.journal_path(store_ws, f"apply-1-{snap}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    head = {"k": "head", "token": f"apply-1-{snap}", "ws": os.path.realpath(store_ws), "snap_id": snap, "proposal_id": "P-x"}
    undo_journal._append(path, head)
    undo_journal.set_status(path, undo_journal.UNDO_PENDING)
    monkeypatch.setattr(undo_finish, "mark_rolled_back", lambda *_args: (WRITTEN, ""))
    journal = undo_journal.load(path)
    assert not journal.records and not journal.created_files, "positive control: the journal itself shows no op"
    return path, journal


_RECORD = undo_journal.Record("decisions/DECISIONS.md", "D-1", None, "", "text", "w1")
SIGNS = {
    "a record of the journal": (lambda j: replace(j, records={(_RECORD.where, _RECORD.block_id): _RECORD}), UndoResult()),
    "a file the apply created": (lambda j: replace(j, created_files=frozenset({"decisions/NEW.md"})), UndoResult()),
    "a record put back": (lambda j: j, UndoResult(restored=("R9",))),
    "a record withdrawn": (lambda j: j, UndoResult(withdrawn=("R9",))),
    "a record done": (lambda j: j, UndoResult(done=("R9",))),
    "a record kept": (lambda j: j, UndoResult(kept={"R9": "changed"})),
}


@pytest.mark.parametrize("sign", sorted(SIGNS))
@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_an_apply_that_ran_an_op_and_lost_its_receipt_is_not_reported_done(store_ws, monkeypatch, sign) -> None:
    """Each sign of an op that ran is enough: on Postgres the journal file holds no records, so the result is the only sign."""
    path, journal = _pending_journal(store_ws, monkeypatch)
    change, result = SIGNS[sign]
    ok, message = undo_finish.finish_undone(store_ws, path, change(journal), result)
    assert not ok and "its receipt" in message and "is missing" in message, message


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_an_apply_that_failed_before_any_op_and_has_no_receipt_is_reported_done(store_ws, monkeypatch) -> None:
    path, journal = _pending_journal(store_ws, monkeypatch)
    ok, message = undo_finish.finish_undone(store_ws, path, journal, UndoResult())
    assert ok and message == f"undo of {journal.snap_id} done", message


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_the_replay_logs_no_error_for_a_journal_that_closed_well(store_ws, monkeypatch) -> None:
    _busy_failed_apply(store_ws, monkeypatch)
    spy = _Spy()
    monkeypatch.setattr(write_ahead_log, "_log", spy)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert WAL(store_ws).replay() == 1
    assert spy.errors == [], spy.errors


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_the_replay_logs_each_journal_that_closed_with_a_failure_once_without_the_prefix(store_ws, monkeypatch) -> None:
    snap = _refused_rollback(store_ws, monkeypatch)
    spy = _Spy()
    monkeypatch.setattr(write_ahead_log, "_log", spy)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        WAL(store_ws).replay()
    assert [event for event, _fields in spy.errors] == ["undo_journal_closed_failed"], spy.errors
    note = str(spy.errors[0][1]["note"])
    assert note.startswith(f"the rollback of {snap} was refused"), note
