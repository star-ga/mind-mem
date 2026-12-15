# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""A line of the undo doors that nothing watched: each one, once dropped, changed what an operator is told or what runs later.

* a journal whose proposal id is not in its source has no readable commit point: the replay keeps it pending and
  undoes nothing (a dead apply is never guessed);
* a replay that finds the undo window busy keeps the journal ``undo_pending``, so ``mm apply-undo`` still finds it;
* the apply door names a journal whose header cannot be read, on stderr;
* a rollback refused because the undo window was busy is closed ``refused``: a later replay never rolls it back.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from test_undo_operator_steps import _status, _undo_window_held
from test_undo_operator_steps import ws as store_ws  # noqa: F401  (a fixture)
from test_undo_rollback_close import _committed, _rollback
from test_wal_replay_per_record import (
    OP,
    SNAP,
    _crashed_apply,
    _get,
    ws,  # noqa: F401  (a fixture)
)

from mind_mem import apply_engine, record_undo, undo_journal, wal_resolve, write_ahead_log
from mind_mem.backup_restore import WAL
from mind_mem.record_undo import UndoWindowBusy


def test_a_proposal_that_is_not_in_its_source_keeps_the_dead_applys_journal_pending(ws) -> None:
    """N52: the commit point of an id the source does not hold is unknown, never 'not applied'; the replay undoes nothing."""
    source = _crashed_apply(ws, "the crashed op's text")
    (path,) = undo_journal.pending(ws)
    pid = str(undo_journal.load(path).header["proposal_id"])
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    assert pid in text, "positive control: the source names the proposal"
    with open(source, "w", encoding="utf-8") as handle:
        handle.write(text.replace(pid, "P-20990101-999"))
    assert WAL(ws).replay() == 0
    assert _get(ws, OP)["Rationale"] == "the crashed op's text", "the replay undid a dead apply whose commit point it cannot read"
    assert undo_journal.pending(ws) == [path], "the journal was closed or lost"


def test_a_busy_undo_window_in_the_replay_keeps_the_journal_for_mm_apply_undo(ws, monkeypatch) -> None:
    """N30: the replay that finds the window held leaves the journal ``undo_pending``; ``mm apply-undo`` then runs the undo."""
    _crashed_apply(ws, "the crashed op's text")
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.3)
    with _undo_window_held(ws):
        ok, message = wal_resolve.wal_replay(ws)
    assert not ok and "still pending" in message, message
    (path,) = undo_journal.pending(ws)
    assert undo_journal.load(path).status == undo_journal.UNDO_PENDING, "the busy replay left the journal in another state"
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 30.0)
    _done, reply = wal_resolve.apply_undo(ws, SNAP)  # the stand-in apply wrote no receipt, so the close is named, not done
    assert "no pending undo" not in reply and "the undo of" in reply, reply
    assert _get(ws, OP)["Rationale"] != "the crashed op's text", "mm apply-undo did not put the record back"


def test_the_apply_door_names_a_journal_whose_header_cannot_be_read(ws, capsys) -> None:
    """N32: ``unreadable header`` is on stderr at the replay the apply runs; the journal stays and nothing else changes."""
    path = undo_journal.journal_path(ws, "apply-1-20261204-010101")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("not json\n")
    capsys.readouterr()
    write_ahead_log.replay_reported(ws)
    err = capsys.readouterr().err
    assert "unreadable header" in err and os.path.basename(path) in err, err
    assert os.path.isfile(path)


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_a_rollback_refused_for_a_busy_window_is_not_rolled_back_by_a_later_replay(store_ws, monkeypatch) -> None:
    """E19: the refusal closes its journal ``refused``; the replay then settles nothing and the apply stays committed."""
    pid, snap = _committed(store_ws, monkeypatch)
    before = {bid: _lineage(store_ws, bid) for bid in ("c1", "c2")}

    def busy(*_args, **_kwargs):
        raise UndoWindowBusy("planted busy window")

    with monkeypatch.context() as patch:
        patch.setattr(record_undo, "_execute_md", busy)
        ok, reply = _rollback(store_ws, snap)
    assert not ok and "no undo is pending and the apply stays committed" in reply, reply
    assert undo_journal.pending(store_ws) == [], "a refused rollback left its journal in the WAL folder"
    with contextlib.redirect_stdout(io.StringIO()):
        replayed = wal_resolve.wal_replay(store_ws)
    assert replayed == (True, "settled 0; nothing is pending"), replayed
    assert _status(store_ws, pid) == "applied", "a later replay rolled back a rollback the operator was told did not run"
    assert before == {bid: _lineage(store_ws, bid) for bid in ("c1", "c2")}
    assert apply_engine.find_proposal(store_ws, pid)[0] is not None


def _lineage(path: str, nonce: str) -> bool:
    from write_class.harness import RECORDS, lineage

    from mind_mem.storage import get_block_store

    return any(nonce in lineage(get_block_store(path).get_by_id(bid)) for bid in RECORDS[:2])
