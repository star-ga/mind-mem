# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Every door that settles a journal reports what it settled; a journal closes only after every write it records.

* a crashed rollback that its replay refuses is named wherever the replay
  runs: the reply of the next apply, its stderr and the log; ``mm
  wal-replay`` prints it and exits 1. The refusal is logged where it is made.
* a failed apply whose receipt write raised after its proposal status
  landed: the replay writes the receipt, then closes the journal.
* a replay or a retry whose close raises keeps the journal pending (not
  sealed), names it, and settles every other journal.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from typing import Any

import pytest
from test_rollback_replay_rule import _crash_rollback, _stage_create
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import R2, _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _journal_status, _post_check_fails, _stopped_rollback
from test_undo_rollback_close import _committed
from write_class.harness import door

from mind_mem import apply_engine, apply_undo, rollback_undo, undo_journal, wal_resolve, write_ahead_log


class _Spy:
    """A logger that records each error event and its fields."""

    def __init__(self) -> None:
        self.errors: list[tuple[str, dict[str, Any]]] = []

    def error(self, event: str, **fields: Any) -> None:
        self.errors.append((event, fields))

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def text(self) -> str:
        return " ".join(f"{event} {fields}" for event, fields in self.errors)


def _refused_rollback(ws: str, monkeypatch) -> str:
    """A committed apply whose rollback crashed after its reopen, then a door moved R2: its replay refuses. Returns the snapshot."""
    _pid, snap = _committed(ws, monkeypatch)
    _crash_rollback(ws, snap, "rollback_reopened")
    assert door((ws, "cas", R2, "moved"))["ack"], "positive control: the door did not move R2"
    return snap


def _next_apply(ws: str, monkeypatch) -> tuple[bool, str, str]:
    """Apply a second proposal: ``(ok, reply, stderr)``."""
    pid = _stage_create(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    monkeypatch.setattr(apply_engine, "check_no_touch_window", lambda _ws: (True, "planted: no window"))
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    return ok, reply, err.getvalue()


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_next_apply_names_a_refused_crashed_rollback_in_its_reply_stderr_and_log(ws, monkeypatch) -> None:
    snap = _refused_rollback(ws, monkeypatch)
    spy = _Spy()
    monkeypatch.setattr(write_ahead_log, "_log", spy)
    ok, reply, err = _next_apply(ws, monkeypatch)
    assert ok, reply
    assert f"the rollback of {snap} was refused" in reply and R2 in reply, "the apply reply drops the refusal: " + reply
    assert f"the rollback of {snap} was refused" in err and R2 in err, "stderr drops the refusal: " + err
    assert f"the rollback of {snap} was refused" in spy.text(), "the log drops the refusal: " + spy.text()
    assert undo_journal.pending(ws) == [], "the refused rollback stays pending"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_mm_wal_replay_prints_a_refused_crashed_rollback_and_exits_1(ws, monkeypatch) -> None:
    snap = _refused_rollback(ws, monkeypatch)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as code:
        wal_resolve.run_command(argparse.Namespace(workspace=ws, command="wal-replay"))
    assert code.value.code == 1, "mm wal-replay exited 0 on a refused rollback"
    assert f"the rollback of {snap} was refused" in out.getvalue() and R2 in out.getvalue(), out.getvalue()


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_refusal_of_a_crashed_rollback_is_logged_where_it_is_made(ws, how, monkeypatch) -> None:
    snap = _refused_rollback(ws, monkeypatch)
    spy = _Spy()
    monkeypatch.setattr(rollback_undo, "_log", spy)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ok, _reply = wal_resolve.apply_undo(ws, snap) if how == "apply-undo" else wal_resolve.wal_replay(ws)
    assert ok is False
    assert [event for event, _fields in spy.errors] == ["rollback_refused"], spy.errors
    assert spy.errors[0][1].get("snapshot") == snap and R2 in str(spy.errors[0][1]), spy.errors


def _receipt_raises_once(monkeypatch) -> None:
    real = apply_engine.update_receipt

    def receipt(path, checks, delta, status, *more):
        if status == "rolled_back":
            monkeypatch.setattr(apply_engine, "update_receipt", real)
            raise OSError("planted: the receipt write failed")
        return real(path, checks, delta, status, *more)

    monkeypatch.setattr(apply_engine, "update_receipt", receipt)


def _snap(ws: str) -> str:
    return undo_journal.load(undo_journal.pending(ws)[0]).snap_id


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_replay_writes_the_receipt_of_a_failed_apply_before_it_closes_the_journal(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    _receipt_raises_once(monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(OSError, match="planted"):
        apply_engine.apply_proposal(ws, pid)
    snap = _snap(ws)
    assert _journal_status(ws) == ["running"] and _status(ws, pid) == "rolled_back", "positive control: not the receipt step"
    assert "Result: rolled_back" not in _receipt(ws, snap), "positive control: the receipt was written"
    ok, reply = wal_resolve.wal_replay(ws)
    assert ok and undo_journal.pending(ws) == [], reply
    tail = _receipt(ws, snap).rsplit("PostChecks:", 1)[-1]
    assert "Result: rolled_back" in tail and "UNDO COMPLETED" in tail, "the journal closed while its receipt says in_progress"
    assert _status(ws, pid) == "rolled_back"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_replay_of_a_dead_apply_writes_its_receipt_and_leaves_the_proposal_staged(ws, monkeypatch) -> None:
    pid = _stage(ws)

    def dies(name: str) -> None:
        if name == "between_ops":
            raise KeyboardInterrupt("planted: the apply died")

    from mind_mem import _fault_points

    _fault_points.arm(dies)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(KeyboardInterrupt):
            apply_engine.apply_proposal(ws, pid)
    finally:
        _fault_points.arm(None)
    snap = _snap(ws)
    assert _journal_status(ws) == ["running"], "positive control: the apply did not die mid-way"
    ok, reply = wal_resolve.wal_replay(ws)
    assert ok and undo_journal.pending(ws) == [], reply
    assert "Result: rolled_back" in _receipt(ws, snap), "a dead apply's journal closed while its receipt says in_progress"
    assert _status(ws, pid) == "staged", "the replay of a dead apply changed its proposal status"


def _finish_raises(monkeypatch) -> None:
    def raises(*_args, **_kwargs):
        raise OSError("planted: the close failed")

    monkeypatch.setattr(apply_undo, "finish_undone", raises)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_replay_whose_close_raises_keeps_the_journal_pending_and_names_it(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    _finish_raises(monkeypatch)
    settled, still = apply_undo.replay_pending(ws)
    assert (settled, len(still)) == (0, 1) and snap in still[0] and "planted: the close failed" in still[0], still
    assert _journal_status(ws) == ["undo_pending"] and _status(ws, pid) == "deferred"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_retry_whose_close_raises_fails_and_keeps_the_journal_pending(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    _finish_raises(monkeypatch)
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "planted: the close failed" in reply and "pending" in reply, reply
    assert _journal_status(ws) == ["undo_pending"] and _status(ws, pid) == "deferred"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_next_apply_runs_when_a_replayed_close_raises_and_names_the_pending_journal(ws, monkeypatch) -> None:
    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    _finish_raises(monkeypatch)
    ok, reply, err = _next_apply(ws, monkeypatch)
    assert snap in reply and "still pending" in reply, "the apply reply does not name the journal its replay kept: " + reply
    assert snap in err and "planted: the close failed" in err, "stderr does not name the journal the replay kept: " + err
    assert _journal_status(ws)[:1] == ["undo_pending"], _journal_status(ws)


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_whose_close_raises_stays_pending_and_named(ws, how, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    assert _journal_status(ws) == ["undone"], "positive control: the rollback did not stop after its undo"
    _finish_raises(monkeypatch)
    if how == "apply-undo":
        ok, reply = wal_resolve.apply_undo(ws, snap)
        assert ok is False and "planted: the close failed" in reply and "stays pending" in reply, reply
    else:
        settled, still = apply_undo.replay_pending(ws)
        assert (settled, len(still)) == (0, 1) and "planted: the close failed" in still[0], still
    assert _journal_status(ws) == ["undone"] and _status(ws, pid) == "applied" and "RolledBack:" not in _receipt(ws, snap)
