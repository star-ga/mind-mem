# Copyright 2026 STARGA, Inc.
"""The receipt of a single-block delete: its kind and the frozen set of ids it covers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem.admission import BATCH, BLOCK
from mind_mem.governance_gate import PHASE_REMOVED, evict_gate, get_gate
from mind_mem.storage import get_block_store


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[str]:
    ws = tmp_path / "ws"
    for sub in ("memory", "decisions", "tasks", "entities", "intelligence"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    (ws / "mind-mem.json").write_text(
        json.dumps({"workspace_path": str(ws), "block_store": {"backend": "markdown"}}),
        encoding="utf-8",
    )
    try:
        yield str(ws)
    finally:
        evict_gate(str(ws))


def test_a_single_block_delete_receipt_is_of_the_block_kind_and_covers_a_frozen_set(workspace: str) -> None:
    with get_gate(workspace).admit_delete("D-20260901-001", rationale="operator cleanup") as receipt:
        assert receipt.kind == BLOCK
        assert receipt.covers == frozenset({"D-20260901-001"})
        assert isinstance(receipt.covers, frozenset), "a delete receipt handed out a set a caller can still change"


def test_a_batch_delete_receipt_is_of_the_batch_kind(workspace: str) -> None:
    with get_gate(workspace).admit_delete_batch("clear-1", ["D-20260901-001", "D-20260901-002"], rationale="operator cleanup") as receipt:
        assert receipt.kind == BATCH
        assert receipt.covers == frozenset({"D-20260901-001", "D-20260901-002"})


def test_both_records_of_a_batch_delete_name_the_batch_id(workspace: str) -> None:
    ids = ["D-20260901-001", "D-20260901-002"]
    with open(os.path.join(workspace, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        for bid in ids:
            handle.write(f"[{bid}]\nStatement: the block {bid}\nDate: 2026-09-01\nStatus: active\n\n---\n\n")
    gate = get_gate(workspace)
    store = get_block_store(workspace)
    with gate.admit_delete_batch("clear-1", ids, rationale="operator cleanup") as receipt:
        entry = gate.chain.get_by_entry_id(receipt.entry_id)
        assert entry is not None and entry.block_id == "clear-1", "the authorisation record does not name the batch"
        for bid in ids:
            assert store.delete_block(bid), f"positive control: {bid} was not removed"
    with open(os.path.join(workspace, "memory", "evidence_chain.jsonl"), encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    removed = [r for r in records if r.get("metadata", {}).get("delete_phase") == PHASE_REMOVED]
    assert [r["target_block_id"] for r in removed] == ["clear-1"], "the removal record does not name the batch"
