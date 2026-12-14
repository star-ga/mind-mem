# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A journal is sealed only after every write it records, and a failed close names a command that closes it.

* the close of an operator rollback writes the Postgres ``apply_status``
  before it seals the journal; when that write raises, the journal stays
  pending and named, the door reports no success, and the command the reply
  names completes it.
* the close of a failed apply writes ``apply_status`` before its status line
  and its seal; when either raises, ``mm apply-undo`` and ``mm wal-replay``
  (the commands the reply names) both close it.
* a close that raised after the journal was sealed never says it stays
  pending; a proposal that is not on file is still named after a close
  that raised.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re

import pytest
from test_rollback_missing_proposal import _erase
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _journal_status, _stopped_rollback
from test_undo_rollback_close import _committed, _rollback

from mind_mem import apply_undo, undo_journal, wal_resolve

_COMMAND = re.compile(r"`mm (apply-undo|wal-replay) ([^`]+)`")


def _pg_raises(monkeypatch, status: str, calls: list[tuple[str, list[str]]]) -> None:
    """``apply_status`` writes that raise for *status*; each call records the journal statuses it saw."""

    def pg_status(ws_: str, _snap_dir: str, wanted: str) -> None:
        calls.append((wanted, _journal_status(ws_)))
        if wanted == status:
            raise RuntimeError(f"planted: the apply_status {wanted} write failed")

    monkeypatch.setattr(apply_undo, "pg_status", pg_status)


def _pg_spy(monkeypatch, calls: list[tuple[str, list[str]]]) -> None:
    def pg_status(ws_: str, _snap_dir: str, wanted: str) -> None:
        calls.append((wanted, _journal_status(ws_)))

    monkeypatch.setattr(apply_undo, "pg_status", pg_status)


def _named(text: str, how: str) -> list[str]:
    """The arguments of the `mm <how> ...` command *text* names."""
    found = [args.split() for name, args in _COMMAND.findall(text) if name == how]
    assert found, f"the reply names no `mm {how}` command: {text}"
    return found[0]


def _run(how: str, args: list[str]) -> tuple[int, str]:
    """Run the named operator command as `mm` does: ``(exit code, stdout)``."""
    ns = argparse.Namespace(workspace=args[0], command=how, snapshot=args[1] if len(args) > 1 else None)
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
        try:
            wal_resolve.run_command(ns)
        except SystemExit as exc:
            return int(exc.code or 0), out.getvalue()
    return 0, out.getvalue()


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_rollback_close_writes_apply_status_before_it_seals_the_journal(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    calls: list[tuple[str, list[str]]] = []
    _pg_spy(monkeypatch, calls)
    ok, out = _rollback(ws, snap)
    assert ok and "ROLLED BACK" in out, out[-1500:]
    seen = [journals for status, journals in calls if status == "rolled_back"]
    assert seen, "positive control: the rollback wrote no apply_status"
    assert seen[0] == ["undone"], f"the journal was sealed before its apply_status write: {seen}"
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_operator_rollback_whose_apply_status_write_raises_fails_and_stays_pending(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    calls: list[tuple[str, list[str]]] = []
    with monkeypatch.context() as patch:
        _pg_raises(patch, "rolled_back", calls)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            ok, out = _rollback(ws, snap)
    assert ("rolled_back", ["undone"]) in calls, f"positive control: no apply_status write ran: {calls}"
    assert ok is False and "ROLLED BACK" not in out.replace("ROLLBACK INCOMPLETE", ""), out[-1500:]
    assert "ROLLBACK INCOMPLETE" in out and "planted" in err.getvalue(), err.getvalue()[-1500:]
    assert _journal_status(ws) == ["undone"], "the journal was sealed before its apply_status write"
    code, text = _run("apply-undo", _named(err.getvalue(), "apply-undo"))
    assert code == 0 and f"rollback of {snap} completed" in text, text
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back"
    assert _receipt(ws, snap).count("RolledBack:") == 1


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_whose_apply_status_write_raises_closes_by_the_named_command(ws, how, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    calls: list[tuple[str, list[str]]] = []
    with monkeypatch.context() as patch:
        _pg_raises(patch, "rolled_back", calls)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert calls, "positive control: no apply_status write ran"
    assert ok is False and "stays pending" in reply and "planted" in reply, reply
    assert _journal_status(ws) == ["undone"], "the journal was sealed before its apply_status write"
    code, text = _run(how, _named(reply, how))
    assert code == 0, text
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back"
    assert _receipt(ws, snap).count("RolledBack:") == 1


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_whose_apply_status_write_raises_closes_by_the_named_command(ws, how, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    calls: list[tuple[str, list[str]]] = []
    with monkeypatch.context() as patch:
        _pg_raises(patch, "undone", calls)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert calls, "positive control: no apply_status write ran"
    assert ok is False and "stays pending" in reply and "planted" in reply, reply
    assert undo_journal.pending(ws), "the journal was sealed before its apply_status write"
    code, text = _run(how, _named(reply, how))
    assert code == 0, text
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back"
    assert _receipt(ws, snap).count("UNDO COMPLETED") == 1


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_failed_apply_close_writes_apply_status_before_its_status_line(ws, monkeypatch) -> None:
    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    calls: list[tuple[str, list[str]]] = []
    _pg_spy(monkeypatch, calls)
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok, reply
    seen = [journals for status, journals in calls if status == "undone"]
    assert seen == [["undo_pending"]], f"the journal said undone before its apply_status write: {seen}"


def _seal_raises_once(monkeypatch, after_move: bool = False) -> None:
    real, fired = undo_journal.seal, []

    def seal(path: str, snap_dir: str) -> None:
        if not fired:
            fired.append(path)
            if after_move:
                real(path, snap_dir)
            raise OSError("planted: the seal failed")
        real(path, snap_dir)

    monkeypatch.setattr(undo_journal, "seal", seal)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_whose_seal_raises_closes_at_the_next_mm_apply_undo(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        _seal_raises_once(patch)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "planted: the seal failed" in reply and "stays pending" in reply, reply
    assert _journal_status(ws) == ["undone"], "positive control: the status line was not written before the seal"
    code, text = _run("apply-undo", _named(reply, "apply-undo"))
    assert code == 0 and f"undo of {snap} done" in text, text
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_close_that_raised_after_the_seal_does_not_say_the_journal_stays_pending(ws, monkeypatch) -> None:
    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    _seal_raises_once(monkeypatch, after_move=True)
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert undo_journal.pending(ws) == [], "positive control: the seal did not move the journal"
    assert ok is False and "planted: the seal failed" in reply, reply
    assert "stays pending" not in reply and "closed" in reply, reply


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_proposal_not_on_file_is_named_after_a_close_that_raised(ws, how, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    _erase(ws, pid)
    with monkeypatch.context() as patch:
        _seal_raises_once(patch)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "planted: the seal failed" in reply, reply
    code, text = _run(how, _named(reply, how))
    assert code == 1 and pid in text and "not found" in text, f"the second close hid the missing proposal: {text}"
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_operator_rollback_whose_sealed_state_write_raises_fails_and_stays_pending(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    real, fired = undo_journal.mark_sealed, []

    def mark_sealed(snap_dir: str, status: str) -> None:
        if not fired:
            fired.append(status)
            raise OSError("planted: the sealed state write failed")
        real(snap_dir, status)

    with monkeypatch.context() as patch:
        patch.setattr(undo_journal, "mark_sealed", mark_sealed)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            ok, out = _rollback(ws, snap)
    assert fired, "positive control: the sealed state write did not run"
    assert ok is False and "ROLLBACK INCOMPLETE" in out, out[-1500:]
    assert len(undo_journal.pending(ws)) == 1, "the journal left the WAL folder while its sealed state was not written"
    code, text = _run("wal-replay", _named(err.getvalue(), "wal-replay"))
    assert code == 0, text
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back"
    assert os.path.isfile(os.path.join(ws, "intelligence", "applied", snap, "APPLIED_STATE.json"))


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_committed_journal_whose_close_raises_in_the_replay_is_named_and_kept(ws, monkeypatch) -> None:
    from test_undo_journal_crash_points import _stage

    from mind_mem import apply_engine

    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with monkeypatch.context() as patch:
        patch.setattr(undo_journal, "seal", _seal_fails)
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(OSError, match="planted"):
            apply_engine.apply_proposal(ws, pid)
        assert _journal_status(ws) == ["committed"], "positive control: the commit close did not raise at its seal"
        settled, still = apply_undo.replay_pending(ws)
    assert (settled, len(still)) == (0, 1) and "planted: the seal failed" in still[0], still
    assert _journal_status(ws) == ["committed"] and _status(ws, pid) == "applied"
    ok, reply = wal_resolve.wal_replay(ws)
    assert ok and undo_journal.pending(ws) == [], reply


def _seal_fails(*_args, **_kwargs) -> None:
    raise OSError("planted: the seal failed")


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_vanished_receipt_and_a_raised_close_keep_a_crashed_rollback_pending(ws, monkeypatch) -> None:
    _pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    os.remove(os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md"))
    calls: list[tuple[str, list[str]]] = []
    with monkeypatch.context() as patch:
        _pg_raises(patch, "rolled_back", calls)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ok, reply = wal_resolve.apply_undo(ws, snap)
    assert calls, "positive control: no apply_status write ran"
    assert ok is False and "receipt is missing" in reply and "planted" in reply and "stays pending" in reply, reply
    assert _journal_status(ws) == ["undone"]
    code, text = _run("apply-undo", _named(reply, "apply-undo"))
    assert code == 1 and "receipt is missing" in text and undo_journal.pending(ws) == [], text


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_operator_rollback_whose_close_raises_after_the_move_says_the_journal_is_closed(ws, monkeypatch) -> None:
    _pid, snap = _committed(ws, monkeypatch)
    real = undo_journal.close_rollback

    def close_rollback(path: str, snap_dir: str, status: str) -> None:
        real(path, snap_dir, status)
        raise OSError("planted: the close raised after the move")

    with monkeypatch.context() as patch:
        patch.setattr(undo_journal, "close_rollback", close_rollback)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            ok, out = _rollback(ws, snap)
    assert undo_journal.pending(ws) == [], "positive control: the close did not move the journal"
    assert ok is False and "ROLLBACK INCOMPLETE" in out and "its journal is closed" in out, out[-1500:]
    assert "planted" in err.getvalue() and "stays pending" not in err.getvalue(), err.getvalue()[-1500:]


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_of_a_missing_proposal_names_it_when_its_close_raises(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    _erase(ws, pid)
    calls: list[tuple[str, list[str]]] = []
    with monkeypatch.context() as patch:
        _pg_raises(patch, "rolled_back", calls)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ok, reply = wal_resolve.apply_undo(ws, snap)
    assert calls, "positive control: no apply_status write ran"
    assert ok is False and f"proposal {pid} was not found" in reply and "planted" in reply, reply
    assert "stays pending" in reply and _journal_status(ws) == ["undone"], reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_replay_closes_an_undone_failed_apply_without_a_second_undo(ws, monkeypatch) -> None:
    from test_undo_operator_steps import _undo_window_held

    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        _seal_raises_once(patch)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and _journal_status(ws) == ["undone"], "positive control: the seal did not raise after the status line"
    with _undo_window_held(ws):  # a second undo would wait for this window and keep the journal pending
        settled, still = apply_undo.replay_pending(ws)
    assert (settled, still) == (1, []) and undo_journal.pending(ws) == [], still
