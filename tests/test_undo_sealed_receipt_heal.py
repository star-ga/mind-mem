# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""An apply that ended after its journal was sealed ``committed`` and before its receipt said ``applied``.

The rollback refuses a receipt that reads ``in_progress``. The normal path now heals it: ``mm wal-replay``, the replay that
starts the next apply, and ``mm apply-undo <snapshot>`` complete the receipt from the sealed journal, and a reply names a
rollback only when that rollback runs. Each test RUNS the named command, then the rollback. Markdown only: the Postgres legs are
not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from operator_cli import mm
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_rollback_works import _applied_then_stopped, _Crash, _rollback_works

from mind_mem import apply_engine, apply_undo, undo_journal, wal_resolve, write_ahead_log
from mind_mem.receipt_complete import heal_sealed_receipts

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


def _sealed_gap(ws: str, monkeypatch) -> tuple[str, str]:
    """The process ends after ``commit_apply`` and before the receipt update; returns ``(proposal id, snapshot)``."""
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", lambda *_a, **_k: (_ for _ in ()).throw(_Crash("receipt")))
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(_Crash):
            apply_engine.apply_proposal(ws, pid)
    snap = sorted(os.listdir(os.path.join(ws, "intelligence", "applied")))[-1]
    assert undo_journal.pending(ws) == [], "positive control: the journal is not sealed"
    assert os.path.isfile(os.path.join(ws, "intelligence", "applied", snap, undo_journal.SEALED)), "positive control: not sealed"
    assert "Result: in_progress" in _receipt(ws, snap), "positive control: the receipt is not in_progress"
    return pid, snap


def _snap_dir(ws: str, snap: str) -> str:
    return os.path.join(ws, "intelligence", "applied", snap)


def _write_fails(*_args, **_kwargs) -> None:
    raise OSError("planted: the receipt write failed")


@MD
def test_mm_wal_replay_heals_a_sealed_apply_whose_receipt_never_said_applied(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    result = mm("wal-replay", ws)
    assert result.code == 0 and "settled 1" in result.out and "completed from its sealed journal" in result.out, result
    assert "Result: applied" in _receipt(ws, snap)
    _rollback_works(ws, pid, snap)


@MD
def test_the_replay_that_starts_the_next_apply_heals_it(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert write_ahead_log.replay_reported(ws) == 1
    assert "Replayed 1" in out.getvalue()
    _rollback_works(ws, pid, snap)


def _stage_second(ws: str) -> str:
    """A second staged proposal (id ``P-20261205-778``): the first one's block, as the helper stages it, under its own id."""
    from test_undo_journal_crash_points import CORPUS, OUTSIDE

    path = os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md")
    before = open(path, encoding="utf-8").read()
    _stage(ws, ((CORPUS, OUTSIDE, "d9"),))  # a record the first apply did not write
    added = open(path, encoding="utf-8").read()[len(before) :]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(before + added.replace("P-20261205-777", "P-20261205-778"))
    return "P-20261205-778"


@MD
def test_a_real_next_apply_heals_the_receipt_of_the_one_before(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    second = _stage_second(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        apply_engine.apply_proposal(ws, second)
    assert _status(ws, second) == "applied", "positive control: the next apply ran"
    assert "Result: applied" in _receipt(ws, snap), "the next apply did not heal the receipt of the one before"
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason="the next apply healed it") is True
    assert _status(ws, pid) == "rolled_back"


@MD
def test_mm_apply_undo_of_a_sealed_gap_heals_it_and_names_a_rollback_that_works(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    result = mm("apply-undo", ws, snap)
    assert result.code != 0 and "no pending undo" in result.err + result.out and "undo it with rollback" in result.err + result.out, result
    _rollback_works(ws, pid, snap)


@MD
def test_a_receipt_that_cannot_be_completed_is_named_by_replay_and_apply_undo_and_a_retry_heals_it(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", _write_fails)
        replay = mm("wal-replay", ws)
        undo = mm("apply-undo", ws, snap)
    assert replay.code != 0 and "could not be completed" in replay.out and "still pending" in replay.out, replay
    with monkeypatch.context() as patch, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        patch.setattr(apply_engine, "update_receipt", _write_fails)
        assert write_ahead_log.replay_reported(ws) == 0  # the replay that starts an apply: it goes on, and says so
    assert "still pending" in err.getvalue() and "could not be completed" in err.getvalue(), err.getvalue()
    assert undo.code != 0 and "could not be completed" in undo.out + undo.err and "undo it with rollback" not in undo.out + undo.err, undo
    assert "Result: in_progress" in _receipt(ws, snap)
    assert mm("wal-replay", ws).code == 0
    _rollback_works(ws, pid, snap)


@MD
def test_the_sweep_leaves_a_sealed_journal_that_is_not_committed_and_a_snapshot_with_no_seal(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    sealed = os.path.join(_snap_dir(ws, snap), undo_journal.SEALED)
    undo_journal.mark_sealed(_snap_dir(ws, snap), "undone")
    assert heal_sealed_receipts(ws, []) == (0, []) and "Result: in_progress" in _receipt(ws, snap), "a refused apply was completed"
    undo_journal.mark_sealed(_snap_dir(ws, snap), "committed")
    os.rename(sealed, sealed + ".gone")
    assert heal_sealed_receipts(ws, []) == (0, []) and "Result: in_progress" in _receipt(ws, snap), "a snapshot with no seal was completed"
    os.rename(sealed + ".gone", sealed)
    notes: list[str] = []
    assert heal_sealed_receipts(ws, notes) == (1, []) and len(notes) == 1, "positive control: the committed seal heals"
    _rollback_works(ws, pid, snap)


@MD
def test_the_sweep_never_writes_through_a_symlinked_receipt(ws, monkeypatch, tmp_path) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    receipt = os.path.join(_snap_dir(ws, snap), "APPLY_RECEIPT.md")
    outside = tmp_path / "outside.md"
    outside.write_text(open(receipt, encoding="utf-8").read(), encoding="utf-8")
    os.remove(receipt)
    os.symlink(str(outside), receipt)
    before = outside.read_text(encoding="utf-8")
    assert heal_sealed_receipts(ws, []) == (0, [])
    assert outside.read_text(encoding="utf-8") == before, "the completion wrote through a symlinked receipt"


@MD
def test_the_sweep_never_writes_through_a_symlinked_snapshot_folder(ws, monkeypatch, tmp_path) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    moved = tmp_path / "moved"
    os.rename(_snap_dir(ws, snap), moved)
    os.symlink(str(moved), _snap_dir(ws, snap))
    assert heal_sealed_receipts(ws, []) == (0, [])
    assert "Result: in_progress" in (moved / "APPLY_RECEIPT.md").read_text(encoding="utf-8"), "the sweep completed through a folder link"


@MD
@pytest.mark.parametrize("how", ["symlink", "missing"])
def test_a_reply_that_names_rollback_has_a_receipt_it_accepts_and_else_says_it_refuses(ws, monkeypatch, tmp_path, how) -> None:
    """Journal running, proposal applied, receipt a symlink or gone: no completion can make the rollback run."""
    pid, snap = _applied_then_stopped(ws, monkeypatch)
    receipt = os.path.join(_snap_dir(ws, snap), "APPLY_RECEIPT.md")
    outside = tmp_path / "outside.md"
    outside.write_text(open(receipt, encoding="utf-8").read(), encoding="utf-8")
    os.remove(receipt)
    if how == "symlink":
        os.symlink(str(outside), receipt)
    ok, message = wal_resolve.apply_undo(ws, snap)
    with contextlib.redirect_stdout(io.StringIO()):
        rolled = apply_engine.rollback(ws, snap, reason="the reply said so")
    assert ok is False and "nothing was undone" in message and rolled is False, (message, rolled)
    assert "rollback refuses it" in message and "undo it with rollback" not in message, message
    assert ("symlink" if how == "symlink" else "no APPLY_RECEIPT.md") in message, message
    assert _status(ws, pid) == "applied" and undo_journal.pending(ws) == []


@MD
@pytest.mark.parametrize("how", ["symlink", "missing"])
def test_restore_snapshot_without_a_usable_receipt_says_rollback_refuses(ws, monkeypatch, tmp_path, how) -> None:
    _pid, snap = _applied_then_stopped(ws, monkeypatch)
    assert apply_undo.replay_pending(ws)[1] == []  # sealed committed
    receipt = os.path.join(_snap_dir(ws, snap), "APPLY_RECEIPT.md")
    outside = tmp_path / "outside.md"
    outside.write_text(open(receipt, encoding="utf-8").read(), encoding="utf-8")
    os.remove(receipt)
    if how == "symlink":
        os.symlink(str(outside), receipt)
    with pytest.raises(apply_undo.RestoreRefused) as refused:
        apply_engine.restore_snapshot(ws, _snap_dir(ws, snap))
    assert "rollback refuses it" in str(refused.value) and "undo it with rollback" not in str(refused.value), refused.value
