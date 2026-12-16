# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A reply that says "undo it with rollback" names a rollback that works in the state the reply describes.

An apply that stopped after its proposal said ``applied`` and before its receipt said so leaves the receipt at
``in_progress``; the rollback refuses such a receipt. Every door that settles that apply (``mm apply-undo``, ``mm
wal-replay``, ``restore_snapshot``) now completes the receipt, so the rollback its reply names runs. Each test runs
the rollback after the reply and checks what the reply promised: the records are put back and the proposal is
``rolled_back``. Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from test_undo_journal_crash_points import NONCES, R1, R2, _stage
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from write_class.harness import lineage

from mind_mem import _fault_points, apply_engine, apply_undo, undo_journal, wal_resolve
from mind_mem.storage import get_block_store


class _Crash(Exception):
    pass


def _applied_then_stopped(ws: str, monkeypatch, point: str = "after_status") -> tuple[str, str]:
    """An apply that stops at fault point *point* (after the proposal says ``applied``); returns ``(id, snapshot)``."""
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))

    def stop(name: str) -> None:
        if name == point:
            raise _Crash(name)

    _fault_points.arm(stop)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(_Crash):
            apply_engine.apply_proposal(ws, pid)
    finally:
        _fault_points.arm(None)
    assert _status(ws, pid) == "applied", "positive control: the proposal does not say applied"
    snap = sorted(os.listdir(os.path.join(ws, "intelligence", "applied")))[-1]
    assert "Result: in_progress" in _receipt(ws, snap), "positive control: the receipt is not in_progress"
    return pid, snap


def _kept(ws: str) -> dict[str, list[str]]:
    store = get_block_store(ws)
    return {bid: lineage(store.get_by_id(bid)) for bid in (R1, R2)}


def _rollback_works(ws: str, pid: str, snap: str) -> None:
    """Run the rollback a reply names: the apply's writes are there before it and gone after it."""
    assert all(n in _kept(ws)[bid] for bid, ns in NONCES.items() for n in ns), "positive control: the apply's writes are not kept"
    with contextlib.redirect_stdout(io.StringIO()):
        done = apply_engine.rollback(ws, snap, reason="the reply said so")
    assert done is True, "the rollback its reply names refused"
    assert not any(n in _kept(ws)[bid] for bid, ns in NONCES.items() for n in ns), "the rollback did not put the records back"
    assert _status(ws, pid) == "rolled_back" and "Result: rolled_back" in _receipt(ws, snap)


def _named_rollback(message: str) -> None:
    assert "rollback" in message, message


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_mm_apply_undo_of_a_running_journal_of_an_applied_proposal_names_a_rollback_that_works(ws, monkeypatch) -> None:
    pid, snap = _applied_then_stopped(ws, monkeypatch)
    assert [undo_journal.load(p).status for p in undo_journal.pending(ws)] == ["running"]  # type: ignore[union-attr]
    ok, message = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "nothing was undone" in message, message
    _named_rollback(message)
    _rollback_works(ws, pid, snap)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_mm_wal_replay_of_a_running_journal_of_an_applied_proposal_leaves_a_receipt_the_rollback_accepts(ws, monkeypatch) -> None:
    pid, snap = _applied_then_stopped(ws, monkeypatch)
    ok, message = wal_resolve.wal_replay(ws)
    assert ok and undo_journal.pending(ws) == [], message
    assert apply_engine._receipt_result(os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")) == "applied"
    _rollback_works(ws, pid, snap)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_restore_snapshot_of_a_committed_apply_names_a_rollback_that_works(ws, monkeypatch) -> None:
    pid, snap = _applied_then_stopped(ws, monkeypatch)
    assert apply_undo.replay_pending(ws) == (1, [])  # the journal is sealed `committed` into the snapshot
    snap_dir = os.path.join(ws, "intelligence", "applied", snap)
    with pytest.raises(apply_undo.RestoreRefused) as refused:
        apply_engine.restore_snapshot(ws, snap_dir)
    _named_rollback(str(refused.value))
    _rollback_works(ws, pid, snap)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_restore_snapshot_of_an_apply_whose_receipt_was_never_completed_names_a_rollback_that_works(ws, monkeypatch) -> None:
    """The process stopped after the journal was sealed `committed` and before the receipt said applied."""
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))

    def stop(*_args, **_kwargs) -> None:
        raise _Crash("receipt")

    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", stop)
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(_Crash):
            apply_engine.apply_proposal(ws, pid)
    snap = sorted(os.listdir(os.path.join(ws, "intelligence", "applied")))[-1]
    snap_dir = os.path.join(ws, "intelligence", "applied", snap)
    assert undo_journal.pending(ws) == [] and "Result: in_progress" in _receipt(ws, snap), "positive control"
    with pytest.raises(apply_undo.RestoreRefused) as refused:
        apply_engine.restore_snapshot(ws, snap_dir)
    _named_rollback(str(refused.value))
    _rollback_works(ws, pid, snap)


def _receipt_write_fails(*_args, **_kwargs) -> None:
    raise OSError("planted: the receipt write failed")


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_receipt_that_cannot_be_completed_keeps_the_journal_pending_and_names_why(ws, monkeypatch) -> None:
    pid, snap = _applied_then_stopped(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", _receipt_write_fails)
        ok, message = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "could not be completed" in message and "undo it with rollback" not in message, message
    assert [undo_journal.load(p).status for p in undo_journal.pending(ws)] == ["running"], "the journal closed over an in_progress receipt"  # type: ignore[union-attr]
    ok, message = wal_resolve.apply_undo(ws, snap)  # the retry completes it
    assert ok is False and "nothing was undone" in message, message
    _rollback_works(ws, pid, snap)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_restore_snapshot_does_not_promise_a_rollback_while_the_receipt_is_in_progress(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", lambda *_a, **_k: (_ for _ in ()).throw(_Crash("receipt")))
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(_Crash):
            apply_engine.apply_proposal(ws, pid)
    snap = sorted(os.listdir(os.path.join(ws, "intelligence", "applied")))[-1]
    snap_dir = os.path.join(ws, "intelligence", "applied", snap)
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", _receipt_write_fails)
        with pytest.raises(apply_undo.RestoreRefused) as refused:
            apply_engine.restore_snapshot(ws, snap_dir)
    assert "could not be completed" in str(refused.value) and "undo it with rollback" not in str(refused.value), refused.value
