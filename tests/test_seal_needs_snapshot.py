# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A journal is sealed into its snapshot folder; with no folder it is never reported closed.

* the retry of a failed apply whose snapshot folder is gone fails, names the
  snapshot, writes nothing and keeps its journal pending; ``mm apply-undo``
  exits 1 and the replay names it, until the folder is back.
* the replay of a committed journal or of an undone one whose folder is gone
  keeps it pending and names the snapshot (it was counted as settled for ever).
* the precondition door names a snapshot that is gone in its reply.
* ``cleanup_snapshots`` never removes a snapshot that a pending journal names,
  also when that journal cannot be read.
* the undo of an apply that wrote a receipt reports a receipt that is gone.
* a journal that cannot be read is never sealed, and the seal says so.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
from datetime import datetime

import pytest
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _journal_status

from mind_mem import _fault_points, apply_engine, apply_undo, compaction, undo_journal, wal_resolve


def _snap_dir(ws: str, snap: str) -> str:
    return os.path.join(ws, "intelligence", "applied", snap)


def _away(ws: str, snap: str, tmp_path) -> str:
    """Move the snapshot folder of *snap* out of the workspace; returns where it went."""
    away = os.path.join(str(tmp_path), f"away-{snap}")
    shutil.move(_snap_dir(ws, snap), away)
    return away


def _mm_apply_undo(ws: str, snap: str) -> tuple[int, str]:
    args = argparse.Namespace(workspace=ws, command="apply-undo", snapshot=snap)
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
        try:
            wal_resolve.run_command(args)
        except SystemExit as exc:
            return int(exc.code or 0), out.getvalue()
    return 0, out.getvalue()


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_retry_of_an_undo_whose_snapshot_is_gone_fails_and_keeps_the_journal(ws, monkeypatch, tmp_path) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    away = _away(ws, snap, tmp_path)
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and snap in reply and "missing" in reply, reply
    code, out = _mm_apply_undo(ws, snap)
    assert code == 1 and "missing" in out, "mm apply-undo exited 0 with no snapshot to seal the journal into: " + out
    settled, still = apply_undo.replay_pending(ws)
    assert (settled, len(still)) == (0, 1) and snap in still[0] and "missing" in still[0], (settled, still)
    assert _journal_status(ws) == ["undo_pending"] and _status(ws, pid) == "deferred", "a step ran with no snapshot folder"
    shutil.move(away, _snap_dir(ws, snap))
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and f"undo of {snap} done" in reply, reply
    assert _status(ws, pid) == "rolled_back" and _receipt(ws, snap).count("UNDO COMPLETED") == 1
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_undone_journal_whose_snapshot_is_gone_is_named_by_the_replay(ws, monkeypatch, tmp_path) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(undo_journal, "seal", _seal_raises)
        ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and _journal_status(ws) == ["undone"], "positive control: the seal did not raise: " + reply
    away = _away(ws, snap, tmp_path)
    for _ in range(2):  # every replay names it; none counts it as settled
        settled, still = apply_undo.replay_pending(ws)
        assert (settled, len(still)) == (0, 1) and snap in still[0] and "missing" in still[0], (settled, still)
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and snap in reply and "missing" in reply and _journal_status(ws) == ["undone"], reply
    shutil.move(away, _snap_dir(ws, snap))
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and undo_journal.pending(ws) == [] and _status(ws, pid) == "rolled_back", reply


def _seal_raises(*_args, **_kwargs) -> None:
    raise OSError("planted: the seal failed")


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_committed_journal_whose_snapshot_is_gone_stays_pending_and_named(ws, monkeypatch, tmp_path) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))

    class Crash(Exception):
        pass

    def crash(name: str) -> None:
        if name == "after_status":
            raise Crash(name)

    _fault_points.arm(crash)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(Crash):
            apply_engine.apply_proposal(ws, pid)
    finally:
        _fault_points.arm(None)
    assert _status(ws, pid) == "applied" and _journal_status(ws) == ["running"], "positive control: no crash after the commit point"
    snap = undo_journal.load(undo_journal.pending(ws)[0]).snap_id
    away = _away(ws, snap, tmp_path)
    for _ in range(2):
        settled, still = apply_undo.replay_pending(ws)
        assert (settled, len(still)) == (0, 1) and snap in still[0] and "missing" in still[0], (settled, still)
    shutil.move(away, _snap_dir(ws, snap))
    assert apply_undo.replay_pending(ws) == (1, []) and undo_journal.pending(ws) == []
    assert undo_journal.load_sealed(_snap_dir(ws, snap))[0].status == "committed"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_precondition_door_names_a_snapshot_that_is_gone(ws, monkeypatch) -> None:
    pid, calls = _stage(ws), []

    def checks(_ws: str) -> tuple[bool, list[str]]:
        calls.append(_ws)
        folder = os.path.join(ws, "intelligence", "applied")
        for snap in os.listdir(folder):
            shutil.rmtree(os.path.join(folder, snap))
        return False, ["FAIL: planted precondition"]

    monkeypatch.setattr(apply_engine, "check_preconditions", checks)
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert calls and not ok and "FAIL: planted precondition" in message, message
    assert "missing" in message and "mm apply-undo" in message, "the reply hides a journal that was not sealed: " + message
    assert len(undo_journal.pending(ws)) == 1 and _status(ws, pid) == "staged"


def _old(ws: str, name: str = "20200101-000000") -> str:
    folder = _snap_dir(ws, name)
    os.makedirs(folder)
    return folder


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
@pytest.mark.parametrize("dry_run", [False, True])
def test_cleanup_keeps_a_snapshot_that_a_pending_journal_names(ws, dry_run, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    datetime.strptime(snap, "%Y%m%d-%H%M%S")  # positive control: the sweep reads this snapshot's age
    other = _old(ws)
    actions = compaction.cleanup_snapshots(ws, days=-1, dry_run=dry_run)
    assert any("20200101-000000" in a for a in actions) and os.path.isdir(other) is dry_run, actions  # control: it sweeps
    assert os.path.isdir(_snap_dir(ws, snap)), "the sweep removed the snapshot a pending undo journal names"
    assert [a for a in actions if snap in a] == [f"Kept snapshot {snap}: a pending undo journal names it"], actions
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == [], reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_cleanup_keeps_the_snapshot_of_a_journal_that_cannot_be_read(ws) -> None:
    kept, gone = _old(ws, "20200101-000001"), _old(ws, "20200101-000002")
    folder = os.path.join(ws, ".mind-mem-wal")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "apply-1-20200101-000001" + undo_journal.SUFFIX), "w", encoding="utf-8") as handle:
        handle.write("not a journal\n")
    assert undo_journal.load(undo_journal.pending(ws)[0]) is None, "positive control: the journal is readable"
    compaction.cleanup_snapshots(ws, days=-1)
    assert os.path.isdir(kept) and not os.path.isdir(gone)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_undo_of_an_apply_whose_receipt_is_gone_reports_it(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    os.remove(os.path.join(_snap_dir(ws, snap), "APPLY_RECEIPT.md"))
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok is False and "APPLY_RECEIPT.md" in reply and "missing" in reply, "a receipt that is gone read as done: " + reply
    assert _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == [], "no retry can write a receipt that is gone"


def test_a_journal_that_cannot_be_read_is_never_sealed(tmp_path) -> None:
    path, snap_dir = str(tmp_path / ("j" + undo_journal.SUFFIX)), str(tmp_path / "snap")
    os.makedirs(snap_dir)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("not a journal\n")
    with pytest.raises(ValueError, match="cannot be read"):
        undo_journal.seal(path, snap_dir)
    assert os.path.isfile(path) and not os.listdir(snap_dir)


def test_a_journal_is_never_sealed_into_a_folder_that_is_gone(tmp_path) -> None:
    path = str(tmp_path / ("j" + undo_journal.SUFFIX))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('{"k": "head", "snap_id": "s1"}\n{"k": "status", "status": "undone"}\n')
    assert undo_journal.load(path) is not None, "positive control: the journal is readable"
    with pytest.raises(undo_journal.SnapshotMissing, match="s1"):
        undo_journal.seal(path, str(tmp_path / "s1"))
    assert os.path.isfile(path)
