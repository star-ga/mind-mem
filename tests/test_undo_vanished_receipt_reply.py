# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""The exact reply of ``mm apply-undo`` for a rollback whose receipt vanished: the proposal part and the close part.

Four cases (the proposal is on file or not, the close of the journal lands or raises). Each reply names its parts
once and in order, so a part that is dropped, or one that is added for nothing, changes the text.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from test_close_order_truth import _pg_raises
from test_rollback_missing_proposal import _erase
from test_undo_operator_steps import ws  # noqa: F401  (a fixture)
from test_undo_report_truth import _journal_status, _stopped_rollback
from test_undo_rollback_close import _committed

from mind_mem import undo_journal, wal_resolve

GONE = "its receipt is missing: no rollback record was appended"
PLANTED = "RuntimeError: planted: the apply_status rolled_back write failed"


def _reply(ws: str, snap: str, monkeypatch, *, erase: str, raises: bool) -> str:
    _stopped_rollback(ws, snap)
    os.remove(os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md"))
    if erase:
        _erase(ws, erase)
    with monkeypatch.context() as patch:
        if raises:
            _pg_raises(patch, "rolled_back", [])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False
    return reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
@pytest.mark.parametrize("erased", [False, True])
def test_a_vanished_receipt_with_a_close_that_lands_names_the_receipt_and_the_proposal_once(ws, monkeypatch, erased) -> None:
    pid, snap = _committed(ws, monkeypatch)
    reply = _reply(ws, snap, monkeypatch, erase=pid if erased else "", raises=False)
    proposal = "; proposal P-20261205-777 was not found, so its status rolled_back was not written" if erased else ""
    assert reply == f"the rollback of {snap} completed, but {GONE}{proposal}", reply
    assert undo_journal.pending(ws) == [] and _journal_status(ws) == [], "the journal was not closed"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
@pytest.mark.parametrize("erased", [False, True])
def test_a_vanished_receipt_with_a_close_that_raises_adds_the_failed_close_and_the_commands(ws, monkeypatch, erased) -> None:
    pid, snap = _committed(ws, monkeypatch)
    reply = _reply(ws, snap, monkeypatch, erase=pid if erased else "", raises=True)
    proposal = "; proposal P-20261205-777 was not found, so its status rolled_back was not written" if erased else ""
    again = f"`mm apply-undo {ws} {snap}` or `mm wal-replay {ws}`"
    close = f"its close failed ({PLANTED}), so its journal stays pending: run {again} again"
    want = f"the undo of the rollback of {snap} ran; {GONE}{proposal}; {close}"
    assert reply == want, reply
    assert _journal_status(ws) == ["undone"] and len(undo_journal.pending(ws)) == 1
