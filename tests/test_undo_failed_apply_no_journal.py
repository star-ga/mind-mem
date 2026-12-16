# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""A failed apply whose undo journal is missing or unreadable is never reported as undone: the reply names the journal.

The receipt says ``RESTORE NOT RUN`` and its current state is ``restore_pending``.
"""

from __future__ import annotations

import os

import pytest
from test_undo_operator_steps import ws  # noqa: F401  (a fixture)

from mind_mem import apply_engine
from mind_mem.failed_apply_undo import undo_failed_apply
from mind_mem.rollback_rows import _APPLY


def _failed(ws: str, journal: str | None) -> tuple[bool, str, str]:
    snap_dir = os.path.join(ws, "intelligence", "applied", "20261204-040404")
    os.makedirs(snap_dir)
    proposal = {"ProposalId": "P-20261204-001", "Ops": [{"op": "append_list_item"}], "Rollback": "restore"}
    receipt = apply_engine.write_receipt(snap_dir, proposal, "20261204-040404", ["ok"])
    state = None if journal is None else {"ws": ws, "snap_id": "20261204-040404", "proposal_id": "P-20261204-001", "journal": journal}
    token = _APPLY.set(state)
    try:
        done, reply = undo_failed_apply(ws, snap_dir, receipt, ["ABORTED: op failure"], {}, "Op 0 failed: planted")
    finally:
        _APPLY.reset(token)
    return done, reply, receipt


def _tail(receipt: str) -> str:
    with open(receipt, encoding="utf-8") as handle:
        return handle.read()


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_with_no_journal_says_so_and_is_not_undone(ws) -> None:
    done, reply, receipt = _failed(ws, "")
    snap_dir = os.path.dirname(receipt)
    settle = f"check the records against snapshot {snap_dir}"  # no journal: wal-status has nothing to name
    assert (done, reply) == (
        False,
        f"Apply failed and its undo did NOT run: it has no undo journal, so the apply's writes are still in place; {settle}",
    )
    assert "RESTORE NOT RUN: it has no undo journal" in _tail(receipt) and apply_engine._receipt_result(receipt) == "restore_pending"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_with_an_unreadable_journal_names_the_journal_file(ws) -> None:
    journal = os.path.join(ws, "gone.undo.jsonl")  # a path with no file behind it
    done, reply, receipt = _failed(ws, journal)
    what = "its undo journal gone.undo.jsonl is empty or unreadable"
    assert not done and f"Apply failed and its undo did NOT run: {what}, so the apply's writes are still in place" in reply, reply
    assert f"RESTORE NOT RUN: {what}" in _tail(receipt) and apply_engine._receipt_result(receipt) == "restore_pending"
    assert f"`mm wal-status {ws}` names it" in reply, reply  # an unreadable journal is listed by wal-status


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_outside_an_apply_state_is_not_undone_and_does_not_raise(ws) -> None:
    done, reply, receipt = _failed(ws, None)
    assert not done and "it has no undo journal" in reply, reply
    assert apply_engine._receipt_result(receipt) == "restore_pending"
