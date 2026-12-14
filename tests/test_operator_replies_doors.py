# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The exact reply and exit status of the apply door and the rollback door (``python -m mind_mem.apply_engine``).

Every outcome is named: done, refused, a proposal that is not on file, a snapshot that is not on file, a busy apply
lock, a failed op, a rollback whose receipt or restored corpus is not sound. The whole text of the part that can change
(the tail of the apply, the whole of the rollback) and the exit status are asserted, so none can change unseen.
"""

from __future__ import annotations

import os

import pytest
from operator_cli import apply_lock_held, engine
from test_undo_journal_crash_points import CORPUS, R1, _stage
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _BusyLock
from test_undo_rollback_close import _committed

from mind_mem import _fault_points, apply_engine, rollback_finish, undo_journal

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
ROLLBACK = ("-", "--rollback")


def _snapdir(ws: str, snap: str) -> str:
    return os.path.join(os.path.realpath(ws), "intelligence", "applied", snap)


def _rolled(snap: str) -> str:
    return f"\n═══ ROLLED BACK from {snap} ═══\n"


def _restoring(ws: str, snap: str, checks: str = "  ok\n") -> str:
    return f"Restoring from snapshot: {_snapdir(ws, snap)}\n\n--- Post-rollback checks ---\n{checks}"


@MD
def test_the_apply_door_done_exits_0_and_names_the_receipt(ws, monkeypatch) -> None:
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    pid = _stage(ws)
    run = engine(ws, pid)
    receipt = run.out.split("═══ APPLIED: ", 1)[1].split("Receipt: ", 1)[1].split("\n", 1)[0]
    assert receipt.endswith("/APPLY_RECEIPT.md") and os.path.isfile(receipt), run.out[-600:]
    assert run.code == 0 and run.out.endswith(
        f"\n═══ APPLIED: {pid} ═══\nReceipt: {receipt}\n\nApplied successfully. Receipt: {receipt}\n"
    ), run.out[-700:]
    assert _status(ws, pid) == "applied"


@MD
def test_the_apply_door_refuses_a_proposal_that_is_not_staged(ws, monkeypatch) -> None:
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    pid = _stage(ws)
    assert engine(ws, pid).code == 0
    run = engine(ws, pid)
    tail = "\nVALIDATION ERRORS (1):\n  - Status must be 'staged' to apply (got 'applied')\n\nValidation failed: 1 error(s)\n"
    assert run.code == 1 and run.out.endswith(tail) and "APPLIED" not in run.out, run.out[-500:]


@MD
def test_the_apply_door_names_a_proposal_that_is_not_on_file(ws) -> None:
    run = engine(ws, "P-19990101-001")
    assert run.code == 1 and run.out.endswith(
        "Mode: propose\nERROR: Proposal P-19990101-001 not found in proposed/ files.\n\nProposal not found\n"
    ), run.out


@MD
def test_the_apply_door_names_a_busy_workspace_lock(ws, monkeypatch) -> None:
    pid = _stage(ws)
    with apply_lock_held(ws, monkeypatch):
        run = engine(ws, pid)
    assert run.code == 1 and run.out.endswith(
        "ERROR: Could not acquire workspace lock; see the server log\n\nWorkspace lock timeout; see the server log\n"
    ), run.out[-400:]
    assert _status(ws, pid) == "staged" and undo_journal.pending(ws) == []


@MD
def test_the_apply_door_with_a_failed_op_exits_1_rolls_back_and_names_the_op(ws) -> None:
    pid = _stage(ws, ((CORPUS, R1, "c1"), (CORPUS, "D-20261205-499", "c2")))
    run = engine(ws, pid)
    tail = "\nOP FAILED at step 1 — rolling back.\n\nOp 1 failed: append_list_item: block D-20261205-499 not found\n"
    assert run.code == 1 and run.out.endswith(tail) and "APPLIED" not in run.out, run.out[-500:]
    assert undo_journal.pending(ws) == [] and _status(ws, pid) == "staged"


@MD
def test_the_rollback_door_done_exits_0(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    run = engine(ws, *ROLLBACK, snap)
    assert (run.code, run.out, run.err) == (0, _restoring(ws, snap) + _rolled(snap), ""), run
    assert _status(ws, pid) == "rolled_back" and _receipt(ws, snap).count("RolledBack:") == 1 and undo_journal.pending(ws) == []


@MD
def test_the_rollback_door_names_a_restored_corpus_that_fails_its_checks_and_exits_1(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (False, ["FAIL: planted"]))
    run = engine(ws, *ROLLBACK, snap)
    warning = (
        "WARNING: post-rollback validation FAILED — the workspace was restored, "
        "but the restored corpus does not pass the precondition checks above."
    )
    banner = f"\n═══ ROLLED BACK from {snap} — POST-ROLLBACK VALIDATION FAILED ═══\n"
    assert run.code == 1 and run.out == _restoring(ws, snap, "  FAIL: planted\n") + warning + "\n" + banner, run
    assert run.err == warning + "\n" and _status(ws, pid) == "rolled_back"


@MD
def test_the_rollback_door_refuses_a_second_rollback_on_both_streams(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    assert engine(ws, *ROLLBACK, snap).code == 0
    run = engine(ws, *ROLLBACK, snap)
    line = f"ERROR: refusing rollback of {snap}: receipt state is 'rolled_back', not 'applied'\n"
    assert (run.code, run.out, run.err) == (1, line, line), run


@MD
@pytest.mark.parametrize(
    ("ts", "line"),
    [
        ("xx", "ERROR: Invalid receipt timestamp format: xx (expected YYYYMMDD-HHMMSS)\n"),
        ("20200101-000000", "ERROR: Snapshot directory not found: {ws}/intelligence/applied/20200101-000000\n"),
    ],
)
def test_the_rollback_door_names_a_bad_timestamp_and_a_missing_snapshot(ws, ts, line) -> None:
    run = engine(ws, *ROLLBACK, ts)
    assert (run.code, run.out, run.err) == (1, line.format(ws=os.path.realpath(ws)), ""), run


@MD
def test_the_rollback_door_names_a_busy_apply_lock(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    with apply_lock_held(ws, monkeypatch):
        run = engine(ws, *ROLLBACK, snap)
    lock = os.path.join(os.path.realpath(ws), ".mind-mem-apply.lock")
    assert (run.code, run.out, run.err) == (
        1,
        f"ERROR: refusing rollback: an apply holds the lock (Lock timeout (0.3s) for: {lock})\n",
        "",
    ), run
    assert _status(ws, pid) == "applied" and undo_journal.pending(ws) == []


@MD
def test_the_rollback_door_with_a_busy_receipt_lock_exits_1_and_names_the_receipt_step(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    monkeypatch.setattr(rollback_finish, "FileLock", _BusyLock)
    run = engine(ws, *ROLLBACK, snap)
    receipt = os.path.join(_snapdir(ws, snap), "APPLY_RECEIPT.md")
    banner = f"\n═══ ROLLBACK INCOMPLETE for {snap}: its journal stays pending ═══\n"
    assert run.code == 1 and run.out == _restoring(ws, snap) + banner, run
    assert run.err == (
        f"WARNING: Could not acquire lock for rollback receipt {receipt}: planted: another process holds the receipt lock\n"
        "WARNING: rollback completed on workspace but its receipt was not written (the receipt lock was not free). "
        "The rollback journal stays pending until a replay (mm wal-replay) writes it.\n"
    ), run.err
    assert len(undo_journal.pending(ws)) == 1 and "RolledBack:" not in _receipt(ws, snap)


@MD
def test_the_rollback_door_names_a_proposal_that_is_not_on_file_and_exits_1(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    path = os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md")

    def erase(name: str) -> None:
        if name == "rollback_undone":
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text.replace(pid, "P-20990101-000"))

    _fault_points.arm(erase)
    try:
        run = engine(ws, *ROLLBACK, snap)
    finally:
        _fault_points.arm(None)
    why = f"proposal {pid} was not found, so its status rolled_back was not written"
    banner = f"\n═══ ROLLBACK INCOMPLETE for {snap}: {why}; its journal is closed ═══\n"
    assert run.code == 1 and run.out == _restoring(ws, snap) + banner, run
    assert run.err == f"WARNING: {why}\n" and undo_journal.pending(ws) == []
