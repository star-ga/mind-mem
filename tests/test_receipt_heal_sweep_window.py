# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Which snapshots the receipt heal reads, and what its replies say about the rollback.

* the replay that starts an apply reads the newest snapshots (by name, so by time), more than one of them;
* ``mm wal-replay`` and ``mm wal-status`` read every snapshot: neither says "nothing is pending" while a receipt waits;
* every heal reply names the rollback only when the rollback runs, and else says why it refuses.

Each test RUNS the step a reply names. Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import pytest
from operator_cli import mm
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_rollback_works import _rollback_works
from test_undo_sealed_receipt_heal import _sealed_gap, _stage_second

from mind_mem import apply_engine, receipt_complete, write_ahead_log

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


def _folders(ws: str, names: list[str]) -> None:
    """Snapshot folders with no sealed journal (what refused applies leave)."""
    for name in names:
        os.makedirs(os.path.join(ws, "intelligence", "applied", name))


def _older(count: int) -> list[str]:
    return [f"20000101-{i:06d}" for i in range(count)]


def _newer(count: int) -> list[str]:
    return [f"20991231-{i:06d}" for i in range(count)]


def _apply_start_replay(ws: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return write_ahead_log.replay_reported(ws)


@MD
def test_the_apply_start_replay_reads_the_newest_snapshots_not_the_oldest(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    _folders(ws, _older(receipt_complete._SWEEP))
    assert _apply_start_replay(ws) == 1 and "Result: applied" in _receipt(ws, snap), "the newest snapshot was not read"
    _rollback_works(ws, pid, snap)


@MD
def test_the_apply_start_replay_orders_by_name_whatever_order_the_folder_lists(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    _folders(ws, _older(receipt_complete._SWEEP + 8))
    root, listdir = os.path.realpath(os.path.join(ws, "intelligence", "applied")), os.listdir

    def newest_first(path=".") -> list[str]:
        names = listdir(path)
        return sorted(names, reverse=True) if os.path.realpath(path) == root else names

    monkeypatch.setattr(os, "listdir", newest_first)
    assert _apply_start_replay(ws) == 1 and "Result: applied" in _receipt(ws, snap), "the sweep did not sort the snapshot names"
    monkeypatch.setattr(os, "listdir", listdir)
    _rollback_works(ws, pid, snap)


@MD
def test_a_receipt_one_apply_could_not_complete_is_completed_by_the_apply_after_it(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    real, gap = apply_engine.update_receipt, os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")

    def fails_on_gap(path, *args, **kwargs):
        if os.path.realpath(path) == os.path.realpath(gap):
            raise OSError("planted: the receipt write failed")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patch, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        patch.setattr(apply_engine, "update_receipt", fails_on_gap)
        ok, reply = apply_engine.apply_proposal(ws, _stage_second(ws))
    assert ok is True and "Result: in_progress" in _receipt(ws, snap), "positive control: the next apply did not leave it"
    assert _apply_start_replay(ws) == 1 and "Result: applied" in _receipt(ws, snap), "the apply after it did not read it"
    _rollback_works(ws, pid, snap)


@MD
def test_wal_replay_and_wal_status_read_every_snapshot(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    _folders(ws, _newer(receipt_complete._SWEEP + 1))
    assert _apply_start_replay(ws) == 0, "positive control: the gap is outside the window of the apply-start replay"
    rows = json.loads(mm("wal-status", ws).out)
    assert [row["snapshot"] for row in rows if row.get("kind") == "receipt"] == [snap], rows
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and "settled 1" in replay.out and "completed from its sealed journal" in replay.out, replay
    _rollback_works(ws, pid, snap)


def _rejected(ws: str, pid: str) -> None:
    source = apply_engine.find_proposal(ws, pid)[1]
    assert apply_engine._mark_proposal_status(source, pid, "rejected") and _status(ws, pid) == "rejected"


def _rollback_refuses(ws: str, snap: str) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason="the reply said so") is False, "positive control: the rollback ran"


@MD
@pytest.mark.parametrize("verb", ["wal-replay", "apply-undo"])
def test_a_heal_reply_says_the_rollback_refuses_when_it_refuses(ws, monkeypatch, verb) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    _rejected(ws, pid)
    result = mm(verb, *((ws,) if verb == "wal-replay" else (ws, snap)))
    text = result.out + result.err
    assert "completed from its sealed journal" in text, result
    assert f"rollback refuses it: proposal {pid} is 'rejected'" in text, result
    assert "undo it with rollback" not in text and "accepts" not in text, result
    _rollback_refuses(ws, snap)


@MD
def test_a_heal_reply_names_the_rollback_when_it_runs(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and f"receipt of {snap} completed from its sealed journal (undo it with rollback)" in replay.out, replay
    _rollback_works(ws, pid, snap)


@MD
def test_the_reply_of_an_apply_never_reads_every_receipt(ws, monkeypatch) -> None:
    """Only ``mm wal-status`` reads every receipt: the pending note of each apply reply reads the WAL folder alone."""
    from test_undo_journal_crash_points import _stage

    calls: list[str] = []
    monkeypatch.setattr(receipt_complete, "receipt_rows", lambda path: calls.append(path) or [])
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, _stage(ws))
    assert ok is True and calls == [], (reply, calls)
    assert json.loads(mm("wal-status", ws).out) == [] and calls == [ws], "positive control: wal-status reads the receipts"
