# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""Every except branch, early return and status write of the undo doors, with the fault that drops it.

One test per branch that no other test watched. Each was found by planting its drop-the-line fault and seeing every test
stay green; each now goes red on that fault:

* a journal whose header names no proposal or no source, and a source that raises, keep the journal pending
  (the commit point is unknown, never guessed);
* a journal of another workspace folder is named and left alone;
* ``mm apply-undo`` settles a journal that is only ``running`` by the replay rule (the commit point decides);
* a close or an undo that raises is logged, named in the reply and kept pending, and the undo keeps its
  ``undo_pending`` status so ``mm apply-undo`` runs it;
* a second rollback of a proposal put back to ``applied`` is refused at the sealed state;
* a crashed rollback whose close fails keeps the status ``undone``, so the next retry does not undo it twice.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os

import pytest
from test_undo_operator_steps import _status
from test_undo_operator_steps import ws as store_ws  # noqa: F401  (a fixture)
from test_undo_report_truth import _BusyLock, _journal_status
from test_undo_rollback_close import _committed, _rollback
from test_wal_replay_per_record import (
    OP,
    SNAP,
    _crashed_apply,
    _get,
    ws,  # noqa: F401  (a fixture)
)

from mind_mem import _fault_points, apply_engine, apply_undo, block_parser, proposal_status, rollback_finish, undo_journal, wal_resolve
from mind_mem.backup_restore import WAL

CRASHED = "the crashed op's text"


def _head_edit(path: str, **changes: object) -> None:
    """Rewrite the header line of a journal file (the other lines stay)."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    head = json.loads(lines[0])
    head.update(changes)
    lines[0] = json.dumps(head)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _crashed(ws: str) -> tuple[str, str]:
    source = _crashed_apply(ws, CRASHED)
    (path,) = undo_journal.pending(ws)
    return source, path


def _untouched(ws: str, path: str) -> None:
    assert _get(ws, OP)["Rationale"] == CRASHED, "the replay undid an apply it could not place"
    assert undo_journal.pending(ws) == [path], "the journal was closed or lost"


@pytest.mark.parametrize("field", ["proposal_id", "source_file"])
def test_a_journal_that_names_no_proposal_or_no_source_is_kept_pending(ws, field) -> None:
    _source, path = _crashed(ws)
    assert undo_journal.load(path).header[field], "positive control: the header does not name it"
    _head_edit(path, **{field: ""})
    assert WAL(ws).replay() == 0
    _untouched(ws, path)
    _settled, still = apply_undo.replay_pending(ws)
    assert still and "commit point cannot be read" in still[0], still


@pytest.mark.parametrize("error", [OSError, ValueError])
def test_a_proposal_source_that_cannot_be_parsed_keeps_the_journal_pending(ws, monkeypatch, error) -> None:
    _source, path = _crashed(ws)

    def broken(_source: str):
        raise error("planted: the source cannot be parsed")

    monkeypatch.setattr(block_parser, "parse_file", broken)
    assert WAL(ws).replay() == 0
    _untouched(ws, path)
    _settled, still = apply_undo.replay_pending(ws)
    assert still and "cannot be read (planted" in still[0], still


def test_a_journal_of_another_workspace_folder_is_named_and_left_alone(ws) -> None:
    _source, path = _crashed(ws)
    _head_edit(path, ws=os.path.join(os.path.dirname(ws), "another-workspace"))
    assert WAL(ws).replay() == 0
    _untouched(ws, path)
    assert apply_undo.replay_pending(ws) == (0, [f"{SNAP}: journal of another workspace folder"])


def test_mm_apply_undo_settles_a_running_journal_by_the_replay_rule(ws) -> None:
    """A journal that is only ``running`` reads the commit point, as the replay does: not applied, so the apply is undone."""
    _source, path = _crashed(ws)
    assert undo_journal.load(path).status == undo_journal.RUNNING, "positive control"
    with open(os.path.join(ws, "intelligence", "applied", SNAP, "APPLY_RECEIPT.md"), "w", encoding="utf-8") as handle:
        handle.write(f"[AR-{SNAP}]\nProposal: P\nResult: in_progress\nSnapshot: {SNAP}\n")  # the op wrote its receipt first
    ok, reply = wal_resolve.apply_undo(ws, SNAP)
    assert ok and f"undo of {SNAP} done" in reply, reply
    assert _get(ws, OP)["Rationale"] != CRASHED, "the crashed apply was not undone"
    assert undo_journal.pending(ws) == [], "the journal was not closed"


class _Events(logging.Handler):
    """The events one component logs (its own handler holds the stderr of the first test that logged)."""

    def __init__(self, component: str) -> None:
        super().__init__()
        self.events: list[str] = []
        self.target = logging.getLogger(f"mind-mem.{component}")

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(str(record.msg))

    def __enter__(self) -> list[str]:
        self.target.addHandler(self)
        return self.events

    def __exit__(self, *_exc) -> None:
        self.target.removeHandler(self)


def test_a_close_that_raises_in_the_retry_is_logged_named_and_kept_pending(ws, monkeypatch) -> None:
    _source, path = _crashed(ws)
    undo_journal.set_status(path, undo_journal.UNDO_PENDING)

    def raises(*_args, **_kwargs):
        raise RuntimeError("planted: the close failed")

    with monkeypatch.context() as patch:
        patch.setattr(apply_undo, "finish_undone", raises)
        with _Events("apply_undo") as events:
            ok, reply = wal_resolve.apply_undo(ws, SNAP)
        logged = "undo_journal_close_failed" in events
    assert not ok and "failed (RuntimeError: planted" in reply and "stays pending" in reply, reply
    assert logged, "the close that raised was not logged"
    assert undo_journal.pending(ws) == [path]


def test_a_commit_close_that_raises_in_the_replay_is_logged_named_and_kept_pending(ws, monkeypatch) -> None:
    source, path = _crashed(ws)
    pid = str(undo_journal.load(path).header["proposal_id"])
    assert proposal_status._mark_proposal_status(source, pid, "applied"), "positive control: the commit point was not written"

    def raises(*_args, **_kwargs):
        raise RuntimeError("planted: the seal failed")

    with monkeypatch.context() as patch:
        patch.setattr(apply_undo, "_close", raises)
        with _Events("apply_undo") as events:
            settled, still = apply_undo.replay_pending(ws)
        logged = "undo_journal_close_failed" in events
    assert settled == 0 and still == [f"{SNAP}: the close failed (RuntimeError: planted: the seal failed)"], still
    assert logged, "the close that raised was not logged"
    assert undo_journal.pending(ws) == [path]


def test_an_undo_that_raises_in_the_replay_is_logged_named_and_left_for_mm_apply_undo(ws, monkeypatch) -> None:
    _source, path = _crashed(ws)

    def raises(*_args, **_kwargs):
        raise RuntimeError("planted: the undo failed")

    with monkeypatch.context() as patch:
        patch.setattr(apply_undo, "_undo", raises)
        with _Events("apply_undo") as events:
            settled, still = apply_undo.replay_pending(ws)
        logged = "undo_journal_failed" in events
    assert settled == 0 and still == [f"{SNAP}: the undo failed (RuntimeError: planted: the undo failed)"], still
    assert logged, "the undo that raised was not logged"
    journal = undo_journal.load(path)
    assert journal.status == undo_journal.UNDO_PENDING, "the journal that could not be undone did not keep its undo_pending status"
    _untouched(ws, path)
    _ok, reply = wal_resolve.apply_undo(ws, SNAP)  # the retry finds it pending and runs the undo
    assert "no pending undo" not in reply, reply
    assert _get(ws, OP)["Rationale"] != CRASHED, "mm apply-undo did not put the record back"


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_a_rollback_of_a_sealed_state_that_is_not_committed_is_refused_and_changes_nothing(store_ws, monkeypatch) -> None:
    """The door refuses first (the receipt says ``rolled_back``); the undo of the rollback checks the sealed state itself."""
    from mind_mem.rollback_undo import rollback_applied

    pid, snap = _committed(store_ws, monkeypatch)
    ok, _out = _rollback(store_ws, snap)
    assert ok and _status(store_ws, pid) == "rolled_back", "positive control: the first rollback did not run"
    snap_dir = os.path.join(store_ws, "intelligence", "applied", snap)
    assert undo_journal.load_sealed(snap_dir)[0].status == "rolled_back", "positive control: the sealed state did not change"
    why = rollback_applied(store_ws, snap_dir, {})
    assert why is not None and "not committed; nothing to roll back" in why, why
    assert undo_journal.pending(store_ws) == [] and _status(store_ws, pid) == "rolled_back"


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_whose_close_fails_keeps_the_status_undone(store_ws, monkeypatch) -> None:
    """The replay undid it, the receipt lock was busy: the journal says ``undone``, so the retry does not undo it again."""
    pid, snap = _committed(store_ws, monkeypatch)

    class Stopped(Exception):
        pass

    def stop(name: str) -> None:
        if name == "rollback_reopened":
            raise Stopped(name)

    _fault_points.arm(stop)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(Stopped):
            apply_engine.rollback(store_ws, snap, reason="crash after the reopen")
    finally:
        _fault_points.arm(None)
    assert _journal_status(store_ws) == ["undo_pending"], "positive control: the rollback did not stop after its reopen"
    with monkeypatch.context() as patch, contextlib.redirect_stderr(io.StringIO()):
        patch.setattr(rollback_finish, "FileLock", _BusyLock)
        settled, still = apply_undo.replay_pending(store_ws)
    assert settled == 0 and len(still) == 1, still
    assert _journal_status(store_ws) == ["undone"], "the undo ran but its journal does not say so: a retry would run it again"
    assert _status(store_ws, pid) == "rolled_back"
