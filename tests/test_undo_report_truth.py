# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""An undo or rollback reports success only when every step of it was written; until then its journal stays pending.

* a receipt lock that is not free fails the operator rollback (no
  ``ROLLED BACK`` banner, ``False``); the journal stays pending and the
  replay writes the receipt once.
* ``mm apply-undo`` of a crashed rollback whose proposal status does
  not persist exits 1 and the replay counts the journal as pending; the next
  retry completes it once.
* the retry of a failed apply whose proposal status does not persist
  keeps its journal ``undo_pending`` (not sealed) and the proposal
  ``deferred``; the next retry sets ``rolled_back`` and closes it once.
* the failed apply door: a proposal status that does not persist (``deferred``
  on a busy undo, ``rolled_back`` after a post-check failure) is named in the
  reply, and the post-check door keeps its journal pending until a retry.
* the precondition door names a pending undo in its reply.
* the post-check door writes the proposal status, then the receipt, then
  closes the journal: a receipt write that raises leaves the journal open.
"""

from __future__ import annotations

import argparse
import contextlib
import io

import pytest
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, _undo_window_held, ws  # noqa: F401  (ws is a fixture)
from test_undo_rollback_close import _committed, _rollback

from mind_mem import _fault_points, apply_engine, apply_undo, proposal_status, record_undo, rollback_finish, undo_journal, wal_resolve
from mind_mem.mind_filelock import LockTimeout


class _BusyLock:
    """A receipt lock another process holds: entering it times out."""

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def __enter__(self) -> None:
        raise LockTimeout("planted: another process holds the receipt lock")

    def __exit__(self, *_exc) -> None:
        return None


def _not_persisted(*_args, **_kwargs) -> bool:
    return False


def _post_check_fails(before_failure):
    """Preconditions pass; the post-check (the second call) fails after *before_failure* ran."""
    calls: list[str] = []

    def checks(_ws: str) -> tuple[bool, list[str]]:
        calls.append(_ws)
        if len(calls) == 2:
            before_failure()
            return False, ["FAIL: planted post-check failure"]
        return True, ["ok"]

    return checks


def _journal_status(ws: str) -> list[str]:
    return [str(getattr(undo_journal.load(p), "status", "unreadable")) for p in undo_journal.pending(ws)]


def _stopped_rollback(ws: str, snap: str) -> None:
    """A rollback that stops after its undo, before its receipt: its journal stays pending ``undone``."""

    class Stopped(Exception):
        pass

    def stop(name: str) -> None:
        if name == "rollback_undone":
            raise Stopped(name)

    _fault_points.arm(stop)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(Stopped):
            apply_engine.rollback(ws, snap, reason="report truth")
    finally:
        _fault_points.arm(None)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_busy_receipt_lock_fails_the_rollback_and_the_replay_completes_it_once(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(rollback_finish, "FileLock", _BusyLock)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            ok, out = _rollback(ws, snap)
    assert "Could not acquire lock for rollback receipt" in err.getvalue(), "positive control: the receipt lock was not busy"
    assert ok is False, "the rollback reported success while its receipt was not written"
    assert "ROLLED BACK" not in out and "ROLLBACK INCOMPLETE" in out, out[-1500:]
    assert "its receipt was not written" in err.getvalue(), err.getvalue()[-1500:]
    assert "RolledBack:" not in _receipt(ws, snap) and _journal_status(ws) == ["undone"], _journal_status(ws)
    assert _status(ws, pid) == "rolled_back", "the proposal status was skipped because the receipt step failed"
    again, out = _rollback(ws, snap)
    assert again is False and "not 'applied'" in out and "ROLLED BACK" not in out, "a second rollback ran: " + out[-1500:]
    ok, reply = wal_resolve.wal_replay(ws)
    assert ok and "settled 1" in reply, reply
    assert _receipt(ws, snap).count("RolledBack:") == 1 and _status(ws, pid) == "rolled_back"
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_proposal_that_does_not_persist_fails_mm_apply_undo_until_a_retry_completes_it(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    assert _journal_status(ws) == ["undone"], "positive control: the rollback did not stop after its undo"
    args = argparse.Namespace(workspace=ws, command="apply-undo", snapshot=snap)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ok, reply = wal_resolve.apply_undo(ws, snap)
            with pytest.raises(SystemExit) as code:
                wal_resolve.run_command(args)
            settled, still = apply_undo.replay_pending(ws)
    assert ok is False and "not written" in reply, reply
    assert code.value.code == 1, "mm apply-undo exited 0 while the proposal status was not written"
    assert (settled, len(still)) == (0, 1), (settled, still)
    assert _status(ws, pid) == "applied" and _journal_status(ws) == ["undone"]
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and f"rollback of {snap} completed" in reply, reply
    assert _receipt(ws, snap).count("RolledBack:") == 1 and _status(ws, pid) == "rolled_back"
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_retry_keeps_its_journal_until_the_proposal_status_persists(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    assert _status(ws, pid) == "deferred" and _journal_status(ws) == ["undo_pending"], "positive control: no pending undo"
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        ok, reply = wal_resolve.apply_undo(ws, snap)
        settled, still = apply_undo.replay_pending(ws)
    assert ok is False and "mm apply-undo" in reply, reply
    assert (settled, len(still)) == (0, 1), (settled, still)
    assert _status(ws, pid) == "deferred" and _journal_status(ws) == ["undo_pending"], "the journal closed, the proposal did not"
    assert "UNDO COMPLETED" not in _receipt(ws, snap), "the receipt says rolled back while the proposal says deferred"
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and f"undo of {snap} done" in reply, reply
    assert _status(ws, pid) == "rolled_back" and _receipt(ws, snap).count("UNDO COMPLETED") == 1
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_busy_undo_names_a_deferred_status_that_did_not_persist(ws, monkeypatch) -> None:
    pid, stack = _stage(ws), contextlib.ExitStack()
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: stack.enter_context(_undo_window_held(ws))))
    monkeypatch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
    with stack, contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and "undo did NOT run" in message, "positive control: the undo was not busy: " + message
    assert "deferred" in message and "not written" in message, message
    assert _status(ws, pid) == "staged" and _journal_status(ws) == ["undo_pending"]


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_rollback_keeps_its_journal_until_the_proposal_status_persists(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        with contextlib.redirect_stdout(io.StringIO()):
            ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and "mm apply-undo" in message, message
    assert _status(ws, pid) == "staged" and _journal_status(ws) == ["undo_pending"], _journal_status(ws)
    snap = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == [], reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_precondition_door_names_a_pending_undo(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (False, ["FAIL: planted precondition"]))
    monkeypatch.setattr(apply_engine, "undo_failed_apply", lambda *_a, **_k: (False, "planted: the undo is pending"))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and "FAIL: planted precondition" in message and "planted: the undo is pending" in message, message


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_journal_stays_pending_when_its_receipt_write_raises(ws, monkeypatch) -> None:
    pid, real = _stage(ws), apply_engine.update_receipt

    def receipt(path, checks, delta, status, *more):
        if status == "rolled_back":
            raise OSError("planted: the receipt write failed")
        return real(path, checks, delta, status, *more)

    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    monkeypatch.setattr(apply_engine, "update_receipt", receipt)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(OSError, match="planted"):
        apply_engine.apply_proposal(ws, pid)
    assert _journal_status(ws) == ["running"], "the journal was sealed before the receipt write it records"
    assert _status(ws, pid) == "rolled_back", "the proposal status is written first, before the receipt"
    monkeypatch.setattr(apply_engine, "update_receipt", real)
    ok, reply = wal_resolve.wal_replay(ws)
    assert ok and undo_journal.pending(ws) == [], reply
    snap = message_snap(ws, pid)
    assert _receipt(ws, snap).rstrip().endswith("Result: rolled_back"), "the journal is sealed while its receipt says in_progress"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_retry_after_a_receipt_write_that_raised_writes_the_proposal_status_once(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", _raises)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "planted" in reply and "stays pending" in reply, reply
    assert _status(ws, pid) == "rolled_back" and _journal_status(ws) == ["undo_pending"], "positive control: no status before the raise"
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and f"undo of {snap} done" in reply, reply
    source = apply_engine.find_proposal(ws, pid)[1]
    with open(source, encoding="utf-8") as handle:
        assert handle.read().count("Reason: failed apply undone by retry") == 1, "the retry wrote the proposal status twice"
    assert _receipt(ws, snap).count("UNDO COMPLETED") == 1 and undo_journal.pending(ws) == []


def _raises(*_args, **_kwargs) -> None:
    raise OSError("planted: the receipt write failed")


def message_snap(ws: str, pid: str) -> str:
    """The snapshot whose receipt names *pid*."""
    import os

    folder = os.path.join(ws, "intelligence", "applied")
    named = [snap for snap in sorted(os.listdir(folder)) if f"Proposal: {pid}" in _receipt(ws, snap)]
    assert len(named) == 1, named
    return named[0]
