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


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_an_undo_that_kept_every_record_and_lost_its_receipt_is_not_done(store_ws, monkeypatch) -> None:
    """The Postgres shape on Markdown: the journal file has a header and no records, every record is kept, the receipt is gone."""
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
    ok, message = undo_finish.finish_undone(store_ws, path, journal, UndoResult(kept={"R9": "changed"}))
    assert not ok and "its receipt" in message and "is missing" in message, message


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
