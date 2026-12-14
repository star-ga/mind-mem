# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Each door of the undo passes on the result of the undo: a step that did not complete is never read as done.

* ``restore_snapshot`` raises ``RestoreRefused`` when the undo ran but the
  proposal status was not written; the journal stays pending.
* the rollback belief update of a failed apply is written once, with its
  ``rolled_back`` status: never for a busy undo, once by the retry.
* the precondition door names an undo that did not run.
* the post-check door names a close that failed, and the retry closes it.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from test_rollback_partial_state import _undo_failed_apply_spy
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _journal_status, _not_persisted, _post_check_fails

from mind_mem import apply_engine, apply_undo, proposal_status, undo_journal, wal_resolve
from mind_mem.apply_undo import RestoreRefused
from mind_mem.record_undo import UndoWindowBusy


def _beliefs(monkeypatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(apply_engine, "_record_belief_update", lambda _ws, _bid, _obs, source: seen.append(source))
    return seen


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_restore_snapshot_refuses_when_the_undo_ran_but_the_proposal_status_was_not_written(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    snap_dir = os.path.join(ws, "intelligence", "applied", snap)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        with contextlib.redirect_stderr(io.StringIO()), pytest.raises(RestoreRefused, match="not written"):
            apply_engine.restore_snapshot(ws, snap_dir)
    assert _status(ws, pid) == "deferred" and _journal_status(ws) == ["undo_pending"], "a refused restore closed the journal"
    apply_engine.restore_snapshot(ws, snap_dir)  # the status is written now: the restore completes
    assert _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == []
    with pytest.raises(RestoreRefused, match="closed with status undone; no undo is pending"):
        apply_engine.restore_snapshot(ws, snap_dir)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_busy_undo_records_no_rollback_belief_and_the_retry_records_it_once(ws, monkeypatch) -> None:
    seen, returned = _beliefs(monkeypatch), _undo_failed_apply_spy(monkeypatch)
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    assert [done for done, _reply in returned] == [False], f"a busy undo read as done: {returned}"
    assert seen.count("rollback") == 0, f"a belief update for an undo that did not run: {seen}"
    assert _status(ws, pid) == "deferred" and _journal_status(ws) == ["undo_pending"]
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and seen.count("rollback") == 1, (reply, seen)
    assert wal_resolve.apply_undo(ws, snap)[0] is False and seen.count("rollback") == 1, seen


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_rollback_records_its_belief_once(ws, monkeypatch) -> None:
    seen, pid, returned = _beliefs(monkeypatch), _stage(ws), _undo_failed_apply_spy(monkeypatch)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == [], message
    assert seen.count("rollback") == 1 and [done for done, _reply in returned] == [True], (seen, returned)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_status_that_does_not_persist_records_the_belief_at_the_retry_only(ws, monkeypatch) -> None:
    seen, pid = _beliefs(monkeypatch), _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        with contextlib.redirect_stdout(io.StringIO()):
            ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and seen.count("rollback") == 0 and _journal_status(ws) == ["undo_pending"], (message, seen)
    snap = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]
    assert wal_resolve.apply_undo(ws, snap)[0] and seen.count("rollback") == 1, seen


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_close_that_raises_fails_records_the_belief_once_and_the_retry_closes_it(ws, monkeypatch) -> None:
    seen, pid, returned = _beliefs(monkeypatch), _stage(ws), _undo_failed_apply_spy(monkeypatch)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with monkeypatch.context() as patch:
        patch.setattr(undo_journal, "seal", _seal_raises)
        with contextlib.redirect_stdout(io.StringIO()):
            ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and "planted" in message and "mm apply-undo" in message, "a close that raised is not named: " + message
    assert [done for done, _reply in returned] == [False], f"a close that raised read as done: {returned}"
    assert _status(ws, pid) == "rolled_back" and _journal_status(ws) == ["undone"] and seen.count("rollback") == 1, seen
    snap = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and undo_journal.pending(ws) == [] and seen.count("rollback") == 1, (reply, seen)
    assert _receipt(ws, snap).count("Result: rolled_back") >= 1


def _seal_raises(*_args, **_kwargs) -> None:
    raise OSError("planted: the seal failed")


def _busy_undo(*_args, **_kwargs) -> None:
    raise UndoWindowBusy("planted: another writer holds the undo window")


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_precondition_door_names_a_busy_undo(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (False, ["FAIL: planted precondition"]))
    real = apply_undo.undo_records
    monkeypatch.setattr(apply_undo, "undo_records", _busy_undo)
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and "FAIL: planted precondition" in message, message
    assert "undo did NOT run" in message and "mm apply-undo" in message, "the precondition door dropped its undo note: " + message
    assert _journal_status(ws) == ["undo_pending"] and _status(ws, pid) == "deferred"
    monkeypatch.setattr(apply_undo, "undo_records", real)  # the window is free: the retry completes an undo with no receipt (no op ran)
    snap = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and f"undo of {snap} done" in reply and undo_journal.pending(ws) == [], reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_precondition_door_names_a_journal_that_cannot_be_read(ws, monkeypatch) -> None:
    from mind_mem.rollback_rows import _APPLY

    pid, returned = _stage(ws), _undo_failed_apply_spy(monkeypatch)

    def checks(_ws: str) -> tuple[bool, list[str]]:
        os.remove(str((_APPLY.get() or {}).get("journal")))
        return False, ["FAIL: planted precondition"]

    monkeypatch.setattr(apply_engine, "check_preconditions", checks)
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert [done for done, _reply in returned] == [False], f"an undo with no journal read as done: {returned}"
    assert not ok and "undo did NOT run" in message and "empty or unreadable" in message, message


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_precondition_door_names_no_undo_when_it_completed(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (False, ["FAIL: planted precondition"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and message == "Precondition check failed: FAIL: planted precondition", message
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "staged"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_restore_of_a_committed_apply_names_rollback(ws, monkeypatch) -> None:
    from test_undo_rollback_close import _committed

    _pid, snap = _committed(ws, monkeypatch)
    with pytest.raises(RestoreRefused, match="is committed; undo it with rollback"):
        apply_engine.restore_snapshot(ws, os.path.join(ws, "intelligence", "applied", snap))


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_retry_and_a_replay_with_a_busy_undo_window_fail_and_keep_the_journal(ws, monkeypatch) -> None:
    from test_undo_operator_steps import _undo_window_held

    from mind_mem import record_undo

    pid, snap = _busy_failed_apply(ws, monkeypatch)
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)
    with _undo_window_held(ws):
        ok, reply = wal_resolve.apply_undo(ws, snap)
        settled, still = apply_undo.replay_pending(ws)
    assert ok is False and "still pending" in reply, f"a busy retry read as done: {reply}"
    assert (settled, len(still)) == (0, 1) and snap in still[0], f"a busy replay counted the journal settled: {still}"
    assert _journal_status(ws) == ["undo_pending"] and _status(ws, pid) == "deferred"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_mm_apply_undo_fails_while_an_apply_holds_the_lock(ws, monkeypatch) -> None:
    import threading

    from mind_mem import apply_state
    from mind_mem.mind_filelock import FileLock

    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    monkeypatch.setattr(apply_state, "ROLLBACK_LOCK_WAIT", 0.5)
    holding, done = threading.Event(), threading.Event()

    def hold() -> None:
        with FileLock(apply_engine._get_workspace_lock_path(os.path.realpath(ws))):
            holding.set()
            done.wait(30)

    threading.Thread(target=hold, daemon=True).start()
    assert holding.wait(30)
    try:
        ok, reply = wal_resolve.apply_undo(ws, snap)
    finally:
        done.set()
    assert ok is False and "an apply holds" in reply, f"a retry that did not run read as done: {reply}"
    assert _journal_status(ws) == ["undo_pending"]
