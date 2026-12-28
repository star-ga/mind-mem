# Copyright 2026 STARGA, Inc.
"""The next sweep writes the lifecycle rows of a change whose process ended before it wrote them, each one time."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _ended import run_until
from test_lifecycle_evidence import _age_tier_row, _evidence, _make_workspace, _seed_task, _sidecar, _tier_manager, _tier_state

from mind_mem.audit_chain import AuditChain
from mind_mem.compaction import archive_completed_blocks
from mind_mem.evidence_objects import EvidenceChain
from mind_mem.governance_gate import evict_gate
from mind_mem.memory_tiers import MemoryTier

BID = "D-20260101-001"
NEITHER = "mind_mem.lifecycle_evidence:LifecycleRecorder.record"
ONLY_EVIDENCE = "mind_mem.lifecycle_evidence:LifecycleRecorder._append_sidecar"
STOPS = pytest.mark.parametrize(("end", "evidence"), [(NEITHER, 0), (ONLY_EVIDENCE, 1)], ids=["before both rows", "between the rows"])
OPEN = """
from mind_mem.memory_tiers import *
mgr = TierManager(os.path.join(sys.argv[1], "intelligence", "tiers.db"), workspace=sys.argv[1])
"""
DEMOTE = OPEN + f"mgr.demote('{BID}', MemoryTier.SHARED, DemotionReason.LOW_CONFIDENCE)\n"
EVICT = OPEN + "mgr.run_decay_cycle()\n"
ARCHIVE = "from mind_mem.compaction import archive_completed_blocks\narchive_completed_blocks(sys.argv[1])\n"


@pytest.fixture
def ws(tmp_path: Path):
    path = _make_workspace(tmp_path, lifecycle=True)
    yield path
    evict_gate(path)


def _rows(ws: str, verb: str, operation: str) -> tuple[list[dict], list[dict]]:
    evidence = [row for row in _evidence(ws) if (row.get("metadata") or {}).get("lifecycle_verb") == verb]
    return evidence, [row for row in _sidecar(ws) if row.get("operation") == operation]


def _is_late(evidence: dict, sidecar: dict, *, evidence_too: bool) -> None:
    assert sidecar["late_for"] in sidecar["reason"] and "written later" in sidecar["reason"]
    assert evidence["metadata"]["change_id"] in sidecar["reason"], "both rows name one change"
    if evidence_too:
        assert evidence["metadata"]["recorded_late"] is True and evidence["metadata"]["changed_at"] == sidecar["late_for"]
    else:
        assert "recorded_late" not in evidence["metadata"], "the row that was there stays as it was"


def _chains_hold(ws: str) -> None:
    assert AuditChain(ws).verify() == (True, [])
    assert EvidenceChain(store_path=os.path.join(ws, "memory", "evidence_chain.jsonl")).verify_chain()[0]


@STOPS
def test_a_demotion_gets_the_rows_that_are_missing(ws: str, end: str, evidence: int) -> None:
    mgr = _tier_manager(ws)
    mgr._register_block(BID, MemoryTier.LONG_TERM)
    run_until(end, DEMOTE, ws)
    assert _tier_state(ws, BID) == MemoryTier.SHARED
    assert [len(rows) for rows in _rows(ws, "DEMOTE", "demote_block")] == [evidence, 0]
    for _ in range(2):
        mgr.run_decay_cycle()
        (said,), (sidecar,) = _rows(ws, "DEMOTE", "demote_block")
        _is_late(said, sidecar, evidence_too=not evidence)
    _chains_hold(ws)
    mgr.close()


@STOPS
def test_an_eviction_gets_the_rows_that_are_missing(ws: str, end: str, evidence: int) -> None:
    mgr = _tier_manager(ws)
    mgr._register_block(BID)
    _age_tier_row(ws, BID, days=30)
    run_until(end, EVICT, ws)
    assert mgr._all_tracked_ids() == []
    for _ in range(2):
        mgr.run_decay_cycle()
        (said,), (sidecar,) = _rows(ws, "FORGET", "forget_block")
        _is_late(said, sidecar, evidence_too=not evidence)
    mgr.close()


@STOPS
def test_an_archived_block_gets_the_rows_that_are_missing(ws: str, end: str, evidence: int) -> None:
    ids = [_seed_task(ws, f"T-20200101-00{n}") for n in (1, 2)]
    run_until(end, ARCHIVE, ws)
    assert not any(bid in Path(ws, "tasks", "TASKS.md").read_text(encoding="utf-8") for bid in ids)
    assert [len(rows) for rows in _rows(ws, "ARCHIVE", "archive_block")] == [evidence, 0]
    for _ in range(2):
        archive_completed_blocks(ws)
        said, sidecar = _rows(ws, "ARCHIVE", "archive_block")
        assert sorted(row["target_block_id"] for row in said) == sorted(row["target"] for row in sidecar) == ids
        by_id = {row["target"]: row for row in sidecar}
        for row in said:
            _is_late(row, by_id[row["target_block_id"]], evidence_too="recorded_late" in row["metadata"])
        assert sum("recorded_late" not in row["metadata"] for row in said) == evidence
    assert os.listdir(os.path.join(ws, "memory", "lifecycle_pending")) == []
    _chains_hold(ws)


def test_a_run_that_ended_before_the_block_left_its_file_archives_it_one_time(ws: str) -> None:
    bid = _seed_task(ws, "T-20200101-001")
    second_write = (
        "import mind_mem.compaction as c, os\nreal, calls = c._atomic_write, []\n"
        "def write(*args):\n    calls.append(1)\n    return os._exit(7) if len(calls) == 2 else real(*args)\nc._atomic_write = write\n"
    )
    run_until("mind_mem.compaction:", second_write + ARCHIVE, ws)
    archive_completed_blocks(ws)
    archive_completed_blocks(ws)
    assert Path(ws, "tasks", "TASKS_ARCHIVE.md").read_text(encoding="utf-8").count(f"[{bid}]") == 1
    said, sidecar = _rows(ws, "ARCHIVE", "archive_block")
    assert len(said) == len(sidecar) == 1 and "recorded_late" not in said[0]["metadata"]


def test_a_receipt_that_could_not_be_written_is_written_by_the_next_sweep(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.memory_tiers import DemotionReason

    def full(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    mgr = _tier_manager(ws)
    mgr._register_block(BID, MemoryTier.LONG_TERM)
    with monkeypatch.context() as patch:
        patch.setattr(EvidenceChain, "create", full)
        assert mgr.demote(BID, MemoryTier.SHARED, DemotionReason.MANUAL) is True
    assert _rows(ws, "DEMOTE", "demote_block") == ([], [])
    mgr.run_decay_cycle()
    assert [len(rows) for rows in _rows(ws, "DEMOTE", "demote_block")] == [1, 1]
    mgr.close()


def test_a_change_whose_note_fails_is_taken_back(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    from mind_mem import memory_tiers

    def full(*_args: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    mgr = _tier_manager(ws)
    mgr._register_block(BID, MemoryTier.LONG_TERM)
    mgr._register_block("D-20260101-002")
    _age_tier_row(ws, "D-20260101-002", days=30)
    with monkeypatch.context() as patch:
        patch.setattr(memory_tiers, "note", full)
        assert mgr.demote(BID, MemoryTier.SHARED, memory_tiers.DemotionReason.MANUAL) is False
        assert mgr._evict("D-20260101-002") is False
    mgr._register_block("D-20260101-003")  # the next write commits
    assert _tier_state(ws, BID) == MemoryTier.LONG_TERM and "D-20260101-002" in mgr._all_tracked_ids()
    mgr.close()


def test_one_unreadable_note_does_not_stop_the_others(ws: str) -> None:
    _seed_task(ws, "T-20200101-001")
    mgr = _tier_manager(ws)
    mgr._register_block(BID, MemoryTier.LONG_TERM)
    run_until(NEITHER, ARCHIVE, ws)
    run_until(NEITHER, DEMOTE, ws)
    Path(ws, "memory", "lifecycle_pending", "0.json").write_text("{", encoding="utf-8")
    with mgr._conn_mgr.write_lock:
        conn = mgr._conn_mgr.get_write_connection()
        conn.execute("INSERT INTO lifecycle_pending (rowid, change_id, change) VALUES (0, 'x', '{')")
        conn.commit()
    archive_completed_blocks(ws)
    mgr.run_decay_cycle()
    for verb, operation in (("ARCHIVE", "archive_block"), ("DEMOTE", "demote_block")):
        assert [len(rows) for rows in _rows(ws, verb, operation)] == [1, 1]
    mgr.close()


def test_a_block_that_another_hand_took_out_gets_no_receipt(ws: str) -> None:
    from mind_mem.lifecycle_pending import not_known

    bid = _seed_task(ws, "T-20200101-001")
    second_write = (
        "import mind_mem.compaction as c, os\nreal, calls = c._atomic_write, []\n"
        "def write(*args):\n    calls.append(1)\n    return os._exit(7) if len(calls) == 2 else real(*args)\nc._atomic_write = write\n"
    )
    run_until("mind_mem.compaction:", second_write + ARCHIVE, ws)
    Path(ws, "tasks", "TASKS.md").write_text("# Tasks\n\n", encoding="utf-8")
    archive_completed_blocks(ws)
    assert _rows(ws, "ARCHIVE", "archive_block") == ([], []) and not_known(ws) == [bid]


def test_nothing_is_noted_while_the_receipts_are_off(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path, lifecycle=None)
    _seed_task(ws, "T-20200101-001")
    mgr = _tier_manager(ws)
    mgr._register_block(BID)
    _age_tier_row(ws, BID, days=30)
    assert mgr.run_decay_cycle()[1] == [BID] and archive_completed_blocks(ws)
    assert not mgr._conn_mgr.get_read_connection().execute("SELECT 1 FROM sqlite_master WHERE name = 'lifecycle_pending'").fetchall()
    assert not os.path.exists(os.path.join(ws, "memory", "lifecycle_pending"))
    assert "lifecycle_verb" not in json.dumps(_evidence(ws))
    mgr.close()
    evict_gate(ws)
