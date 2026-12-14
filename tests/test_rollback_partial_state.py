# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A rollback or undo that ran only in part says so, and each door acts on what did run.

* the MCP ``rollback_proposal`` door: when the records were restored but the
  receipt was not written, the reply is ``rollback_incomplete`` with
  ``restored: true``, the recall cache is flushed and the rollback event is
  emitted with ``success: false``. A refused rollback restores nothing and
  flushes nothing.
* a post-check failure whose proposal status ``rolled_back`` does not persist:
  ``undo_failed_apply`` returns ``False``, no ``rollback`` belief update is
  recorded and the receipt does not say ``rolled_back``; the retry writes the
  status, records the belief update once and completes the receipt.
* a receipt that disappears during the rollback: the proposal status (named
  by the journal) is written before the journal closes; when it does not
  persist the journal stays pending, and the retry says the receipt is missing.
* an undo journal that is empty when the post-check fails: the undo did not
  run, and the reply never says rolled back.
* a rollback or retry whose proposal cannot be found names that on stderr.
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import pytest
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _BusyLock, _journal_status, _not_persisted, _post_check_fails
from test_undo_rollback_close import _committed, _rollback

from mind_mem import _fault_points, apply_engine, proposal_status, rollback_finish, undo_journal, wal_resolve
from mind_mem.mcp.tools import governance


def _mcp_rollback(ws: str, snap: str, monkeypatch) -> tuple[dict, list[str], list[dict]]:
    """Call the MCP door with a cache spy and an event spy: ``(reply, cache flushes, events)``."""
    flushes: list[str] = []
    events: list[dict] = []
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setattr(governance, "_invalidate_recall_cache", lambda: flushes.append("flush"))
    monkeypatch.setattr(governance, "emit_event", lambda _ws, kind, payload: events.append({"kind": kind, **payload()}))
    reply = json.loads(governance.rollback_proposal(snap, reason="partial state of the rollback"))
    return reply, flushes, events


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_mcp_door_flushes_and_reports_a_restore_whose_receipt_was_not_written(ws, monkeypatch) -> None:
    _pid, snap = _committed(ws, monkeypatch)
    monkeypatch.setattr(rollback_finish, "FileLock", _BusyLock)
    with contextlib.redirect_stderr(io.StringIO()):
        reply, flushes, events = _mcp_rollback(ws, snap, monkeypatch)
    assert _journal_status(ws) == ["undone"], "positive control: the records were not restored"
    assert reply["status"] == "rollback_incomplete" and reply["success"] is False and reply["restored"] is True, reply
    assert flushes == ["flush"], "the recall cache was not flushed over a restored tree"
    assert [(e["kind"], e["success"], e["restored"]) for e in events] == [("rollback_executed", False, True)], events


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_mcp_door_flushes_nothing_for_a_refused_rollback(ws, monkeypatch) -> None:
    reply, flushes, events = _mcp_rollback(ws, "20260101-120000", monkeypatch)
    assert reply["status"] == "rollback_failed" and reply["restored"] is False, reply
    assert flushes == [] and events == []
    _pid, snap = _committed(ws, monkeypatch)
    first, flushes, _events = _mcp_rollback(ws, snap, monkeypatch)
    assert first["status"] == "rolled_back" and flushes == ["flush"], "positive control: the first rollback did not run"
    again, flushes, events = _mcp_rollback(ws, snap, monkeypatch)  # refused: the proposal is rolled_back, not applied
    assert again["status"] == "rollback_failed" and again["restored"] is False and "refusing" in again["log"], again
    assert flushes == [] and events == []


def _undo_failed_apply_spy(monkeypatch) -> list[tuple[bool, str]]:
    returned: list[tuple[bool, str]] = []
    real = apply_engine.undo_failed_apply

    def spy(*args, **kwargs):
        returned.append(real(*args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(apply_engine, "undo_failed_apply", spy)
    return returned


def _beliefs(monkeypatch) -> list[str]:
    recorded: list[str] = []
    monkeypatch.setattr(apply_engine, "_record_belief_update", lambda _ws, _bid, _obs, source: recorded.append(source))
    return recorded


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_rollback_with_a_lost_status_returns_false_and_the_retry_records_the_belief(ws, monkeypatch) -> None:
    pid = _stage(ws)
    returned, beliefs = _undo_failed_apply_spy(monkeypatch), _beliefs(monkeypatch)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ok, _message = apply_engine.apply_proposal(ws, pid)
    assert not ok and [done for done, _reply in returned] == [False], returned
    assert "rollback" not in beliefs, "a rollback belief was recorded while the status did not persist"
    snap = undo_journal.load(undo_journal.pending(ws)[0]).snap_id
    assert "Result: rolled_back" not in _receipt(ws, snap) and "PROPOSAL STATUS NOT WRITTEN" in _receipt(ws, snap)
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and _status(ws, pid) == "rolled_back" and beliefs.count("rollback") == 1, (reply, beliefs)
    assert _receipt(ws, snap).count("UNDO COMPLETED") == 1


def _receipt_vanishes(ws: str, snap: str):
    def vanish(name: str) -> None:
        if name == "rollback_undone":
            os.remove(os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md"))

    return vanish


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_vanished_receipt_writes_the_proposal_status_before_the_journal_closes(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _fault_points.arm(_receipt_vanishes(ws, snap))
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ok, out = _rollback(ws, snap)
    finally:
        _fault_points.arm(None)
    assert ok is False and "disappeared during the rollback" in out, out[-1500:]
    assert _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == [], (_status(ws, pid), _journal_status(ws))


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_vanished_receipt_with_a_lost_status_keeps_the_journal_until_the_retry(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _fault_points.arm(_receipt_vanishes(ws, snap))
    try:
        with monkeypatch.context() as patch, contextlib.redirect_stderr(io.StringIO()):
            patch.setattr(apply_engine, "_mark_proposal_status", _not_persisted)
            ok, _out = _rollback(ws, snap)
    finally:
        _fault_points.arm(None)
    assert ok is False and _status(ws, pid) == "applied" and _journal_status(ws) == ["undone"], _journal_status(ws)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "receipt is missing" in reply, reply
    assert _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_empty_undo_journal_is_a_failed_undo_never_rolled_back(ws, monkeypatch) -> None:
    pid, beliefs = _stage(ws), _beliefs(monkeypatch)

    def empty_journals() -> None:
        for path in undo_journal.pending(ws):
            open(path, "w", encoding="utf-8").close()

    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(empty_journals))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and "undo did NOT run" in message and "empty or unreadable" in message, message
    assert "rolled back" not in message and "rollback" not in beliefs, message
    snap = message.split("snapshot ", 1)[1].split()[0].rstrip(";,")
    assert "RESTORE NOT RUN" in _receipt(ws, os.path.basename(snap)), "the receipt does not say the undo did not run"
    assert _status(ws, pid) != "rolled_back"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_rollback_whose_proposal_is_not_found_names_it(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    monkeypatch.setattr(apply_engine, "find_proposal", lambda _ws, _pid: (None, None))
    with contextlib.redirect_stderr(io.StringIO()) as err:
        ok, _out = _rollback(ws, snap)
    assert ok is True and undo_journal.pending(ws) == [], "positive control: the rollback did not complete"
    assert f"proposal {pid} was not found" in err.getvalue(), err.getvalue()[-1500:]


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_retry_whose_journal_names_no_proposal_names_it(ws, monkeypatch) -> None:
    from test_undo_operator_steps import _busy_failed_apply

    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    (path,) = undo_journal.pending(ws)
    with open(path, encoding="utf-8") as handle:
        lines = [json.loads(line) for line in handle if line.strip()]
    lines[0] = {k: v for k, v in lines[0].items() if k not in ("proposal_id", "source_file")}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(line) + "\n" for line in lines))
    with contextlib.redirect_stderr(io.StringIO()) as err:
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and undo_journal.pending(ws) == [], reply
    assert "names no proposal" in err.getvalue(), err.getvalue()[-1500:]


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_rollback_while_an_apply_holds_the_lock_restores_nothing(ws, monkeypatch) -> None:
    from mind_mem import rollback_rows
    from mind_mem.mind_filelock import LockTimeout

    pid, snap = _committed(ws, monkeypatch)

    def held(_store, _wait):
        raise LockTimeout("planted: an apply holds the database apply lock")

    monkeypatch.setattr(rollback_rows, "_database_apply_lock", held)
    ok, out = _rollback(ws, snap)
    assert ok is False and "an apply holds the lock" in out and "Restoring from snapshot" not in out, out[-1500:]
    reply, flushes, events = _mcp_rollback(ws, snap, monkeypatch)
    assert reply["status"] == "rollback_failed" and reply["restored"] is False and flushes == [] and events == [], reply
    assert _status(ws, pid) == "applied" and undo_journal.pending(ws) == [], "the rollback ran without the apply locks"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_rollback_records_its_belief_update_once(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    beliefs = _beliefs(monkeypatch)
    ok, out = _rollback(ws, snap)
    assert ok and _status(ws, pid) == "rolled_back", out[-1500:]
    assert beliefs == ["rollback"], beliefs
