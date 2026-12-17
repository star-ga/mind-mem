# Copyright 2026 STARGA, Inc.
"""A writer that loses the race for an id takes the next one; it never replaces the winner.

Each test lets a rival writer claim the very id the door has just chosen,
between the door's read of the store and its write (the window two clients
or two hosts share). Without a create-only write the door would replace the
rival's record and report success. The rival's record must survive untouched,
the door's own record must land under a fresh id, and the count it reports
must match the records that exist.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest

from mind_mem import capture, intel_scan
from mind_mem.block_create import BlockExistsError, land_batch
from mind_mem.init_workspace import init
from mind_mem.skill_opt._types import Mutation, ValidationResult
from mind_mem.skill_opt.validator import submit_to_governance


class _RivalStore:
    """Dict store whose first create loses to a rival that took the same id a moment earlier."""

    def __init__(self) -> None:
        self.blocks: dict[str, dict[str, Any]] = {}
        self.rival: dict[str, Any] | None = None
        self.create_calls = 0

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        block = self.blocks.get(block_id)
        return dict(block) if block is not None else None

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(b) for b in self.blocks.values()]

    def write_block(self, block: dict[str, Any]) -> str:  # a replace: the doors must never call it
        raise AssertionError("a minting door replaced instead of creating")

    def create_block(self, block: dict[str, Any]) -> str:
        from mind_mem.admission import require_admission

        require_admission(str(block["_id"]), status=block.get("Status"))
        self.create_calls += 1
        if self.create_calls == 1 and self.rival is not None:
            self.blocks[str(self.rival["_id"])] = dict(self.rival)  # the rival wins the id
        if str(block["_id"]) in self.blocks:
            raise BlockExistsError(str(block["_id"]))
        self.blocks[str(block["_id"])] = dict(block)
        return str(block["_id"])


@pytest.fixture
def ws(tmp_path) -> str:
    from mind_mem.governance_gate import evict_gate

    path = str(tmp_path / "ws")
    init(path)
    evict_gate(path)
    return path


def test_signal_door_moves_to_the_next_id_and_keeps_the_rival(ws) -> None:
    store = _RivalStore()
    store.rival = {"_id": "SIG-20261115-001", "Excerpt": "rival record", "ContentHash": "ee"}
    sig = {"line": 1, "type": "decision", "text": "We decided to keep the old schema", "pattern": ".*"}
    with mock.patch("mind_mem.storage.get_block_store", return_value=store):
        landing = capture.land_signals(ws, [sig], "2026-11-15")
    assert [b["_id"] for b in landing.landed] == ["SIG-20261115-002"]
    assert store.blocks["SIG-20261115-001"]["Excerpt"] == "rival record"
    assert sorted(store.blocks) == ["SIG-20261115-001", "SIG-20261115-002"]


def test_a_batch_that_loses_its_second_id_lands_the_rest_under_fresh_ids(ws) -> None:
    store = _RivalStore()
    store.rival = {"_id": "SIG-20261115-001", "Excerpt": "rival record", "ContentHash": "ee"}
    sigs = [{"line": 1, "type": "decision", "text": f"We decided plan {n}", "pattern": ".*"} for n in "ABC"]
    with mock.patch("mind_mem.storage.get_block_store", return_value=store):
        landing = capture.land_signals(ws, sigs, "2026-11-15")
    assert len(landing.landed) == 3
    assert len(store.blocks) == 4 and len({b["_id"] for b in landing.landed}) == 3
    assert {str(b["Excerpt"]) for b in store.blocks.values()} == {
        "rival record",
        "We decided plan A",
        "We decided plan B",
        "We decided plan C",
    }


def test_detector_findings_move_to_the_next_id_and_keep_the_rival(ws) -> None:
    store = _RivalStore()
    store.rival = {"_id": "C-20261115-001", "Statement": "rival finding"}
    blocks = [{"_id": "C-20261115-001", "Statement": "our finding", "Status": intel_scan._finding_status()}]
    with mock.patch.object(intel_scan, "datetime") as clock:
        clock.now.return_value.strftime.return_value = "20261115"
        intel_scan._write_findings(
            ws,
            store,
            blocks,
            action="CONTRADICT",
            label="contradictions",
            target_file="intelligence/CONTRADICTIONS.md",
            report=intel_scan.IntelReport(),
            summary="s",
        )
    assert store.blocks["C-20261115-001"]["Statement"] == "rival finding"
    assert store.blocks["C-20261115-002"]["Statement"] == "our finding"


def test_skill_door_moves_to_the_next_id_and_keeps_the_rival(ws) -> None:
    store = _RivalStore()
    mutation = Mutation(mutation_id="m1", skill_id="skill-alpha", original_hash="0" * 64, proposed_content="body", rationale="tighter")
    validation = ValidationResult(
        mutation_id="m1", skill_id="skill-alpha", score_before=0.5, score_after=0.75, improved=True, critic_votes={"a": True}
    )
    with mock.patch("mind_mem.storage.get_block_store", return_value=store):
        # The first probe answers "free" for an id the rival takes before the write.
        store.rival = {"_id": "SIG-20261115-001", "Excerpt": "rival"}
        with mock.patch("mind_mem.skill_opt.validator._next_signal_id", side_effect=["SIG-20261115-001", "SIG-20261115-002"]):
            got = submit_to_governance(mutation, validation, ws)
    assert got == "SIG-20261115-002"
    assert store.blocks["SIG-20261115-001"]["Excerpt"] == "rival"


def test_land_batch_gives_up_loudly_when_every_id_is_taken() -> None:
    class _Always(_RivalStore):
        def create_block(self, block: dict[str, Any]) -> str:
            raise BlockExistsError(str(block["_id"]))

    from contextlib import nullcontext

    with pytest.raises(Exception, match="could not find free ids"):
        land_batch(_Always(), ["x"], lambda pending: [(pending[0], {"_id": "SIG-1"})], lambda ids: nullcontext(), max_rounds=3)


def test_a_store_that_loses_the_write_is_reported_not_counted(ws) -> None:
    """The write call returns normally but the record is not there: the landing call must fail loudly."""
    from mind_mem.block_create import WriteVerificationError

    class _Lossy(_RivalStore):
        def create_block(self, block: dict[str, Any]) -> str:
            from mind_mem.admission import require_admission

            require_admission(str(block["_id"]), status=block.get("Status"))
            return str(block["_id"])  # claims success, stores nothing

    sig = {"line": 1, "type": "decision", "text": "We decided to keep the old schema", "pattern": ".*"}
    with mock.patch("mind_mem.storage.get_block_store", return_value=_Lossy()):
        with pytest.raises(WriteVerificationError, match="not in the store"):
            capture.land_signals(ws, [sig], "2026-11-15")
