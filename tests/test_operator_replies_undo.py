# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The exact reply and exit status of ``mm apply-undo`` and ``mm wal-replay`` for every outcome.

No message part and no exit condition of these two operator commands can change unseen: each test names the whole
stdout (and the stderr line that matters) and the exit status. The outcomes are done, pending (a busy receipt lock,
a proposal status that does not persist, a busy undo window), refused (nothing pending), a proposal that is not on file,
a snapshot that is gone, and an apply that holds the lock.
"""

from __future__ import annotations

import os
import shutil

import pytest
from operator_cli import apply_lock_held, mm
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _BusyLock, _not_persisted, _stopped_rollback
from test_undo_rollback_close import _committed

from mind_mem import proposal_status, record_undo, rollback_finish, undo_journal

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
CLAIM = "an apply holds the workspace or database apply lock; nothing was done\n"


def _held(ws: str) -> str:
    """What a command prints when an apply holds the lock: the lock that timed out, then the refusal."""
    return (
        f"ERROR: refusing rollback: an apply holds the lock (Lock timeout (0.3s) for: {os.path.realpath(ws)}/.mind-mem-apply.lock)\n"
        + CLAIM
    )


def _again(ws: str, snap: str) -> str:
    return f"run `mm apply-undo {ws} {snap}` or `mm wal-replay {ws}` again"


def _banner(snap: str) -> str:
    return f"\n═══ ROLLBACK INCOMPLETE for {snap}: its journal stays pending ═══\n"


def _ran(ws: str, snap: str, why: str) -> str:
    """The reply line of a crashed rollback whose close did not write: the step that failed, then the commands that retry."""
    return f"the undo of the rollback of {snap} ran; {why}, so its journal stays pending: {_again(ws, snap)}\n"


RECEIPT_BUSY = "its receipt was not written (the receipt lock was not free)"


def _crashed(ws: str, monkeypatch) -> tuple[str, str]:
    """A rollback that stopped after its undo: its journal stays ``undone``."""
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    assert [undo_journal.load(p).status for p in undo_journal.pending(ws)] == ["undone"]  # positive control
    return pid, snap


def _pending(ws: str) -> int:
    return len(undo_journal.pending(ws))


@MD
def test_apply_undo_done_exits_0_and_names_the_rollback(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    run = mm("apply-undo", ws, snap)
    assert run == (0, f"rollback of {snap} completed\n", ""), run
    assert _pending(ws) == 0 and _status(ws, pid) == "rolled_back" and _receipt(ws, snap).count("RolledBack:") == 1


@MD
def test_apply_undo_with_a_busy_receipt_lock_exits_1_and_names_the_receipt_step(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(rollback_finish, "FileLock", _BusyLock)
        run = mm("apply-undo", ws, snap)
    assert run.code == 1, run
    assert run.out == _banner(snap) + _ran(ws, snap, RECEIPT_BUSY), run.out
    assert run.err.count("WARNING: Could not acquire lock for rollback receipt") == 1, run.err
    assert "WARNING: rollback completed on workspace but its receipt was not written (the receipt lock was not free)." in run.err
    assert _pending(ws) == 1 and "RolledBack:" not in _receipt(ws, snap)


@MD
def test_apply_undo_with_a_status_that_does_not_persist_exits_1_and_names_the_status_step(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        run = mm("apply-undo", ws, snap)
    why = f"the proposal status rolled_back of {pid} was not written (it did not persist)"
    assert run.code == 1 and run.out == _banner(snap) + _ran(ws, snap, why), run
    assert f"WARNING: {why}\n" in run.err and "WARNING: rollback completed on workspace but proposal status update failed" in run.err
    assert _pending(ws) == 1 and _status(ws, pid) == "applied"


@MD
def test_apply_undo_with_both_steps_failed_names_both(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(rollback_finish, "FileLock", _BusyLock)
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        run = mm("apply-undo", ws, snap)
    why = f"{RECEIPT_BUSY}; the proposal status rolled_back of {pid} was not written (it did not persist)"
    assert (run.code, run.out) == (1, _banner(snap) + _ran(ws, snap, why)), run


@MD
def test_apply_undo_names_a_proposal_that_is_not_on_file_and_closes_the_journal(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    path = os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(pid, "P-00000000-000"))
    run = mm("apply-undo", ws, snap)
    why = f"proposal {pid} was not found, so its status rolled_back was not written"
    assert (run.code, run.out) == (
        1,
        f"\n═══ ROLLBACK INCOMPLETE for {snap}: {why}; its journal is closed ═══\nthe rollback of {snap} completed, but {why}\n",
    ), run
    assert f"WARNING: {why}\n" in run.err and _pending(ws) == 0
    assert mm("apply-undo", ws, snap) == (1, f"no pending undo for snapshot {snap}\n", "")  # reported once


@MD
def test_apply_undo_with_nothing_pending_exits_1(ws, monkeypatch) -> None:
    _pid, snap = _committed(ws, monkeypatch)
    assert mm("apply-undo", ws, snap) == (1, f"no pending undo for snapshot {snap}\n", "")
    assert mm("apply-undo", ws, "20200101-000000") == (1, "no pending undo for snapshot 20200101-000000\n", "")


@MD
def test_apply_undo_when_an_apply_holds_the_lock_exits_1_and_changes_nothing(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    with apply_lock_held(ws, monkeypatch):
        run = mm("apply-undo", ws, snap)
    assert (run.code, run.out, run.err) == (1, _held(ws), ""), run
    assert _pending(ws) == 1 and _status(ws, pid) == "applied"


@MD
def test_apply_undo_of_a_failed_apply_names_a_busy_window_then_completes(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.3)
    from test_undo_operator_steps import _undo_window_held

    with _undo_window_held(ws):
        run = mm("apply-undo", ws, snap)
    assert run.code == 1 and run.out.startswith(f"the undo of {snap} is still pending: "), run
    assert _pending(ws) == 1
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 30.0)
    done = mm("apply-undo", ws, snap)
    assert done.code == 0 and done.out.startswith(f"undo of {snap} done"), done
    assert _pending(ws) == 0 and _status(ws, pid) == "rolled_back"


@MD
def test_apply_undo_of_a_failed_apply_whose_snapshot_is_gone_exits_1_and_names_it(ws, monkeypatch) -> None:
    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    shutil.rmtree(os.path.join(ws, "intelligence", "applied", snap))
    name = os.path.basename(undo_journal.pending(ws)[0])
    run = mm("apply-undo", ws, snap)
    folder = os.path.join(os.path.realpath(ws), "intelligence", "applied", snap)
    want = (
        f"the undo of {snap} ran, but the snapshot folder of {snap} is missing ({folder}), so its journal is not sealed and stays pending: "
        f"put the folder back and run `mm apply-undo {ws} {snap}` again, or close the journal with `mm wal-resolve {ws} {name} --keep-live`"
    )
    assert run.code == 1 and run.out.strip().endswith(want), run
    assert _pending(ws) == 1


@MD
def test_wal_replay_done_exits_0(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    run = mm("wal-replay", ws)
    assert (run.code, run.out) == (0, "settled 1; nothing is pending\n"), run
    assert _pending(ws) == 0 and _status(ws, pid) == "rolled_back"
    assert mm("wal-replay", ws) == (0, "settled 0; nothing is pending\n", "")


@MD
def test_wal_replay_with_a_busy_receipt_lock_exits_1_and_names_the_journal(ws, monkeypatch) -> None:
    _pid, snap = _crashed(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(rollback_finish, "FileLock", _BusyLock)
        run = mm("wal-replay", ws)
    assert run.code == 1, run
    assert run.out == _banner(snap) + "settled 0; still pending: 0 entry(ies), 1 undo journal(s), 0 unreadable — see wal-status\n", run.out
    assert "nothing is pending" not in run.out and _pending(ws) == 1


@MD
def test_wal_replay_with_a_status_that_does_not_persist_exits_1_not_nothing_pending(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        run = mm("wal-replay", ws)
    assert run.code == 1 and "nothing is pending" not in run.out, run
    assert run.out.endswith("settled 0; still pending: 0 entry(ies), 1 undo journal(s), 0 unreadable — see wal-status\n"), run.out
    assert _pending(ws) == 1 and _status(ws, pid) == "applied"


@MD
def test_wal_replay_of_a_failed_apply_with_a_status_that_does_not_persist_exits_1(ws, monkeypatch) -> None:

    pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        run = mm("wal-replay", ws)
    assert run.code == 1 and "nothing is pending" not in run.out, run
    assert run.out.endswith("1 undo journal(s), 0 unreadable — see wal-status\n"), run.out
    assert _pending(ws) == 1 and _status(ws, pid) != "rolled_back"
    assert mm("wal-replay", ws).code == 0 and _pending(ws) == 0


@MD
def test_wal_replay_of_a_proposal_not_on_file_reports_the_failure_once(ws, monkeypatch) -> None:
    pid, snap = _crashed(ws, monkeypatch)
    path = os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(pid, "P-00000000-000"))
    run = mm("wal-replay", ws)
    assert run.code == 1 and f"proposal {pid} was not found, so its status rolled_back was not written" in run.out, run
    assert run.out.endswith("; nothing is pending\n") and _pending(ws) == 0
    assert mm("wal-replay", ws) == (0, "settled 0; nothing is pending\n", "")


@MD
def test_wal_replay_when_an_apply_holds_the_lock_exits_1(ws, monkeypatch) -> None:
    _pid, _snap = _crashed(ws, monkeypatch)
    with apply_lock_held(ws, monkeypatch):
        run = mm("wal-replay", ws)
    assert (run.code, run.out, run.err) == (1, _held(ws), ""), run
    assert _pending(ws) == 1


@MD
def test_wal_replay_with_a_pending_entry_it_cannot_settle_exits_1(ws) -> None:
    folder = os.path.join(ws, ".mind-mem-wal")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "bad.json"), "w", encoding="utf-8") as handle:
        handle.write("{not json")
    run = mm("wal-replay", ws)
    assert run.code == 1 and "nothing is pending" not in run.out and "see wal-status" in run.out, run


@MD
def test_wal_replay_names_a_pending_entry_it_will_not_write_back_and_exits_1(ws) -> None:
    import json

    from write_class.harness import RECORDS

    from mind_mem.backup_restore import WAL

    target = os.path.join(ws, "decisions", "DECISIONS.md")
    entry = WAL(ws).begin("update_field", target, json.dumps({"target": RECORDS[0]}))  # a per-op entry with its copy
    with open(target, encoding="utf-8") as handle:
        text = handle.read()
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(text.replace("Statement:", "Statement: changed", 1))  # a raw writer rewrote the record
    run = mm("wal-replay", ws)
    assert (run.code, run.out) == (1, "settled 0; still pending: 1 entry(ies), 0 undo journal(s), 0 unreadable — see wal-status\n"), run
    assert os.path.isfile(os.path.join(ws, ".mind-mem-wal", entry + ".json")), "the entry left the WAL folder"
    assert mm("wal-replay", ws).code == 1, "the second replay reported a pending entry as settled"


@MD
def test_apply_undo_of_a_failed_apply_with_a_status_that_does_not_persist_names_it_and_stays_pending(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(proposal_status, "_mark_proposal_status", _not_persisted)
        run = mm("apply-undo", ws, snap)
    lost = f"the proposal status rolled_back of {pid} was not written (it did not persist)"
    want = f"the undo of {snap} ran, but {lost}; the undo stays pending and its journal open: run `mm apply-undo {ws} {snap}` again\n"
    assert (run.code, run.out, run.err) == (1, want, f"WARNING: {lost}\n"), run
    assert _pending(ws) == 1


@MD
@pytest.mark.parametrize("sealed", [False, True])
def test_apply_undo_names_a_close_that_raised_and_whether_the_journal_is_still_pending(ws, monkeypatch, sealed) -> None:
    from mind_mem import apply_undo

    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    real = apply_undo.finish_undone

    def raises(workspace, path, journal, result):
        if sealed:
            real(workspace, path, journal, result)  # the close wrote and sealed the journal, then raised
        raise RuntimeError("planted")

    monkeypatch.setattr(apply_undo, "finish_undone", raises)
    run = mm("apply-undo", ws, snap)
    if sealed:
        want = f"the close of {snap} raised after its journal was closed (RuntimeError: planted)\n"
    else:
        want = f"the close of {snap} failed (RuntimeError: planted); its journal stays pending: {_again(ws, snap)}\n"
    assert (run.code, run.out) == (1, want), run
    assert _pending(ws) == (0 if sealed else 1)


@MD
@pytest.mark.parametrize("moved", [False, True])
def test_apply_undo_of_a_crashed_rollback_names_a_close_that_raised(ws, monkeypatch, moved) -> None:
    _pid, snap = _crashed(ws, monkeypatch)
    real = undo_journal.close_rollback

    def raises(path, snap_dir, status):
        if moved:
            real(path, snap_dir, status)  # the journal moved into the snapshot, then the close raised
        raise RuntimeError("planted")

    monkeypatch.setattr(undo_journal, "close_rollback", raises)
    run = mm("apply-undo", ws, snap)
    if moved:
        banner = f"\n═══ ROLLBACK INCOMPLETE for {snap}: its close raised; its journal is closed ═══\n"
        want = banner + f"the rollback of {snap} completed, but its close raised after its journal was closed (RuntimeError: planted)\n"
    else:
        banner = f"\n═══ ROLLBACK INCOMPLETE for {snap}: its close failed; its journal stays pending ═══\n"
        want = banner + _ran(ws, snap, "its close failed (RuntimeError: planted)")
    assert (run.code, run.out) == (1, want), run
    assert _pending(ws) == (0 if moved else 1)
