# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""``restore_snapshot`` refuses with the reason of each snapshot it cannot undo: committed, closed, or without a journal."""

from __future__ import annotations

import os

import pytest
from test_undo_operator_steps import ws  # noqa: F401  (a fixture)
from test_undo_rollback_close import _committed

from mind_mem import apply_engine, undo_journal
from mind_mem.apply_undo import RestoreRefused


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_committed_apply_is_refused_and_the_reply_names_rollback(ws, monkeypatch) -> None:
    _pid, snap = _committed(ws, monkeypatch)
    with pytest.raises(RestoreRefused) as refused:
        apply_engine.restore_snapshot(ws, os.path.join(ws, "intelligence", "applied", snap))
    assert str(refused.value) == f"the apply of {snap} is committed; undo it with rollback (all or nothing, per record)"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_snapshot_with_no_journal_is_refused_and_the_reply_names_the_explicit_rewind(ws) -> None:
    snap = "20261204-030303"
    snap_dir = os.path.join(ws, "intelligence", "applied", snap)
    os.makedirs(snap_dir)
    assert undo_journal.load_sealed(snap_dir)[0] is None and undo_journal.pending(ws) == [], "positive control: no journal"
    with pytest.raises(RestoreRefused) as refused:
        apply_engine.restore_snapshot(ws, snap_dir)
    why = f"the snapshot has no {undo_journal.SEALED}, so it does not record what an apply wrote"
    assert str(refused.value) == f"{why}; for an explicit rewind of the whole snapshot call apply_engine.rewind_snapshot"
