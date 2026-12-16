# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""More operator replies whose named commands are RUN in the state the reply describes (see ``test_undo_named_commands_run``).

* a close that raised after the undo of a failed apply (``mm apply-undo`` or ``mm wal-replay``);
* a crashed rollback whose close raised, in the reply of ``mm apply-undo`` and on the stderr of the rollback;
* an undo journal of an unknown status and an unreadable journal of a failed apply (``mm wal-status``);
* an undo whose snapshot folder is gone (``mm wal-resolve --keep-live``, or ``mm apply-undo`` once the folder is back).

Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil

import pytest
from test_undo_failed_apply_no_journal import _failed
from test_undo_named_commands_run import _mm, _named, _settled
from test_undo_operator_steps import _busy_failed_apply, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_names_working_command import _failed_apply, _once
from test_undo_report_truth import _not_persisted, _stopped_rollback
from test_undo_rollback_close import _committed

from mind_mem import apply_engine, apply_undo, proposal_status, undo_journal
from mind_mem.apply_writes import with_pending_note


@pytest.mark.parametrize("verb", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_close_that_raised_after_the_undo_names_two_commands_that_each_settle_it(ws, monkeypatch, verb) -> None:
    _pid, first = _failed_apply(ws, monkeypatch, "undone")
    monkeypatch.setattr(apply_undo, "_close", _once(apply_undo._close, lambda *_a, **_k: True))  # the settle's own close raises once
    code, reply = _mm("apply-undo", _named(first, "apply-undo"))
    assert code == 1 and "its journal stays pending" in reply, reply
    code, out = _mm(verb, _named(reply, verb))
    _settled(ws, code, out)


@pytest.mark.parametrize("verb", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_rollback_whose_close_failed_names_two_commands_that_each_complete_it(ws, monkeypatch, capsys, verb) -> None:
    pid, snap = _committed(ws, monkeypatch)
    monkeypatch.setattr(undo_journal, "close_rollback", _once(undo_journal.close_rollback, lambda *_a: True))
    with contextlib.redirect_stdout(io.StringIO()):
        done = apply_engine.rollback(ws, snap, reason="the close fails once")
    err = capsys.readouterr().err
    assert done is False and "its journal stays pending" in err and len(undo_journal.pending(ws)) == 1, err
    code, out = _mm(verb, _named(err, verb))
    _settled(ws, code, out)
    assert _status(ws, pid) == "rolled_back", "the named command left the rollback incomplete"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_whose_close_raised_in_the_retry_names_commands_that_complete_it(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    monkeypatch.setattr(undo_journal, "close_rollback", _once(undo_journal.close_rollback, lambda *_a: True))
    code, reply = _mm("apply-undo", [ws, snap])
    assert code == 1 and "stays pending" in reply, reply
    code, out = _mm("wal-replay", _named(reply, "wal-replay"))
    _settled(ws, code, out)
    assert _status(ws, pid) == "rolled_back"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_journal_of_an_unknown_status_names_a_wal_status_that_lists_it(ws, monkeypatch) -> None:
    _failed_apply(ws, monkeypatch, "undone")
    (path,) = undo_journal.pending(ws)
    undo_journal.set_status(path, "planted_status")
    code, reply = _mm("apply-undo", [ws, undo_journal.load(path).snap_id])  # type: ignore[union-attr]
    assert code == 1 and "planted_status" in reply, reply
    code, out = _mm("wal-status", _named(reply, "wal-status"))
    assert code == 0 and [row["entry"] for row in json.loads(out)] == [os.path.basename(path)], out


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_unreadable_journal_of_a_failed_apply_is_listed_by_the_wal_status_its_reply_names(ws) -> None:
    folder = os.path.join(ws, ".mind-mem-wal")
    os.makedirs(folder, exist_ok=True)
    journal = os.path.join(folder, "apply-x" + undo_journal.SUFFIX)
    with open(journal, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    done, reply, _receipt = _failed(ws, journal)
    assert not done and "empty or unreadable" in reply, reply
    code, out = _mm("wal-status", _named(reply, "wal-status"))
    assert code == 0 and [(r["entry"], r["status"]) for r in json.loads(out)] == [("apply-x" + undo_journal.SUFFIX, "unreadable")], out


@pytest.mark.parametrize("verb", ["wal-resolve", "apply-undo"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_undo_whose_snapshot_folder_is_gone_names_two_commands_that_each_settle_it(ws, monkeypatch, tmp_path, verb) -> None:
    _pid, first = _failed_apply(ws, monkeypatch, "undone")
    (path,) = undo_journal.pending(ws)
    snap = undo_journal.load(path).snap_id  # type: ignore[union-attr]
    folder = os.path.join(ws, "intelligence", "applied", snap)
    away = os.path.join(str(tmp_path), "away")
    shutil.move(folder, away)
    code, reply = _mm("apply-undo", _named(first, "apply-undo"))
    assert code == 1 and "is missing" in reply, reply
    if verb == "apply-undo":
        shutil.move(away, folder)  # "put the folder back and run it again"
    code, out = _mm(verb, _named(reply, verb))
    _settled(ws, code, out)


@pytest.mark.parametrize("verb", ["apply-undo", "wal-resolve"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_pending_note_of_an_apply_reply_names_commands_that_each_settle_the_journal(ws, monkeypatch, verb) -> None:
    _failed_apply(ws, monkeypatch, "undone")
    note = with_pending_note(ws, "")
    assert "still pending" in note, note
    code, out = _mm(verb, _named(note, verb))
    _settled(ws, code, out)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_retry_whose_proposal_status_was_not_written_names_the_command_that_completes_it(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        code, reply = _mm("apply-undo", [ws, snap])
    assert code == 1 and "run `mm apply-undo" in reply and undo_journal.pending(ws), reply
    code, out = _mm("apply-undo", _named(reply, "apply-undo"))  # the status write works now
    _settled(ws, code, out)
    assert _status(ws, pid) == "rolled_back"
