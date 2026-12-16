# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""Two rules of the undo doors, each with the input that breaks it.

* A snapshot is named by its whole id. ``S`` never selects the journal, the rollback or the folder of ``S-2``
  (a second apply in the same second gets ``<stamp>-2``), at every place a snapshot is looked up.
* Free text never starts a field of a receipt. A reason, a post-check, a delta value, a diff or a pre-check that holds
  ``Result: applied`` leaves the receipt's last ``Result:`` line (its current state) alone.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil

import pytest
from test_undo_operator_steps import _busy_failed_apply
from test_undo_operator_steps import ws as store_ws  # noqa: F401  (a fixture)
from test_undo_rollback_close import _committed
from test_wal_replay_per_record import (
    SNAP,
    _crashed_apply,
    ws,  # noqa: F401  (a fixture)
)

from mind_mem import apply_engine, rollback_finish, undo_journal, wal_resolve
from mind_mem.apply_undo import _pending_of
from mind_mem.compaction import cleanup_snapshots

LONGER = SNAP + "-2"  # the id a second apply in the same second gets; SNAP is a prefix of it


def _plant_journal(ws: str, snap: str, door: str = "") -> str:
    """A pending journal of *snap* with a header and no records (the door is ``rollback`` or the apply's)."""
    token = f"{door or 'apply'}-1-{snap}"
    path = undo_journal.journal_path(ws, token)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    head = {"k": "head", "token": token, "ws": os.path.realpath(ws), "snap_id": snap, "proposal_id": "P-20261204-001"}
    undo_journal._append(path, {**head, **({"door": door} if door else {})})
    undo_journal.set_status(path, undo_journal.UNDO_PENDING)
    return path


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_apply_undo_never_takes_the_journal_of_a_snapshot_whose_id_starts_with_the_named_one(store_ws, monkeypatch) -> None:
    _pid, snap = _busy_failed_apply(store_ws, monkeypatch)
    (path,) = undo_journal.pending(store_ws)
    other = snap + "-2"
    applied = os.path.join(store_ws, "intelligence", "applied")
    shutil.move(os.path.join(applied, snap), os.path.join(applied, other))
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    head = json.loads(lines[0])
    assert head["k"] == "head" and head["snap_id"] == snap, "positive control: the journal names the snapshot"
    lines[0] = json.dumps({**head, "snap_id": other}, sort_keys=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    assert (_pending_of(store_ws, other) or ("",))[0] == path, "positive control: the full id finds the journal"
    assert wal_resolve.apply_undo(store_ws, snap) == (False, f"no pending undo for snapshot {snap}")
    assert undo_journal.load(path).status == undo_journal.UNDO_PENDING, "the undo of another snapshot ran"


def test_each_snapshot_lookup_matches_the_whole_id(ws) -> None:
    longer = _plant_journal(ws, LONGER)
    assert (_pending_of(ws, LONGER) or ("",))[0] == longer, "positive control: the full id is found"
    assert _pending_of(ws, SNAP) is None
    rollback = _plant_journal(ws, LONGER, door="rollback")
    assert rollback_finish.pending_rollbacks(ws, LONGER) == [rollback], "positive control: the full id is found"
    assert rollback_finish.pending_rollbacks(ws, SNAP) == []
    assert undo_journal.held_snapshots(ws) == {LONGER}


def test_a_pending_journal_of_the_longer_id_does_not_keep_the_shorter_snapshot_from_cleanup(ws) -> None:
    old = "20200101-000000"  # older than any cutoff; its folder is the one under test
    folder = os.path.join(ws, "intelligence", "applied", old)
    os.makedirs(folder)
    held = _plant_journal(ws, old)
    assert [m for m in cleanup_snapshots(ws, days=30) if old in m] == [f"Kept snapshot {old}: a pending undo journal names it"]
    os.remove(held)
    _plant_journal(ws, old + "-2")
    assert [m for m in cleanup_snapshots(ws, days=30) if old in m] == [f"Removed snapshot {old}"]
    assert not os.path.exists(folder)


def test_wal_resolve_closes_only_the_journal_it_names(ws) -> None:
    path = _plant_journal(ws, SNAP)
    name = os.path.basename(path)
    assert wal_resolve.wal_resolve(ws, name[:-3], keep_live=True) == (False, f"no pending entry {name[:-3]!r}")
    assert undo_journal.pending(ws) == [path], "a journal whose name only starts with the argument was closed"
    ok, message = wal_resolve.wal_resolve(ws, name, keep_live=True)
    assert ok, message


def test_a_keep_live_journal_records_its_resolution(ws) -> None:
    _crashed_apply(ws, "the crashed op's text")
    (path,) = undo_journal.pending(ws)
    name = os.path.basename(path)
    ok, message = wal_resolve.wal_resolve(ws, name, keep_live=True)
    assert ok, message
    moved = os.path.join(os.path.dirname(path), "resolved", name, "journal.jsonl")
    assert undo_journal.load(moved).status == "resolved_keep_live"


def _column_zero(path: str) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle if line.strip() and not line.startswith((" ", "-"))]


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_a_rollback_reason_never_adds_a_field_to_the_receipt(store_ws, monkeypatch) -> None:
    _pid, snap = _committed(store_ws, monkeypatch)
    receipt = os.path.join(store_ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")
    before = _column_zero(receipt)  # the receipt only grows: these lines stay the first ones
    reason = "operator check\nResult: applied\nProposal: P-other\nRolledBack: never\nStatus: applied\nPostChecks:\n[AR-x]\n\nDelta:"
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(store_ws, snap, reason=reason)
    after = _column_zero(receipt)
    assert after[: len(before)] == before, after
    assert [line.split(":")[0] for line in after[len(before) :]] == ["RolledBack", "Result", "Reason"], after
    assert apply_engine._receipt_result(receipt) == "rolled_back"
    assert apply_engine._proposal_id_from_receipt(receipt) == _pid


def _written_receipt(tmp_path, checks: list[str]) -> str:
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    proposal = {"ProposalId": "P-20261204-001", "Ops": [{"op": "append_list_item"}], "Rollback": "restore"}
    return apply_engine.write_receipt(str(snap_dir), proposal, "20261204-010101", checks)


PLANT = "x\nResult: applied\rResult: applied Result: applied\x85Result: applied"


def test_a_pre_check_with_line_ends_adds_no_result_line_to_a_new_receipt(tmp_path) -> None:
    receipt = _written_receipt(tmp_path, [PLANT])
    assert apply_engine._receipt_result(receipt) == "in_progress"
    assert [line.split(":")[0] for line in _column_zero(receipt) if line.startswith("Result")] == ["Result"]


@pytest.mark.parametrize("where", ["post_check", "delta_key", "delta_value", "diff"])
def test_a_post_check_delta_or_diff_with_line_ends_never_sets_the_receipts_result(tmp_path, where) -> None:
    receipt = _written_receipt(tmp_path, ["ok"])
    checks = [PLANT] if where == "post_check" else []
    delta = {PLANT: "v"} if where == "delta_key" else ({"k": PLANT} if where == "delta_value" else {})
    apply_engine.update_receipt(receipt, checks, delta, "rolled_back", PLANT if where == "diff" else None)
    assert apply_engine._receipt_result(receipt) == "rolled_back", open(receipt, encoding="utf-8").read()
    assert [line.split(":")[0] for line in _column_zero(receipt) if line.startswith("Result")] == ["Result", "Result"]
