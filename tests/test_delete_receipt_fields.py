# Copyright 2026 STARGA, Inc.
"""The receipt of a single-block delete: its kind and the frozen set of ids it covers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem.admission import BATCH, BLOCK
from mind_mem.governance_gate import evict_gate, get_gate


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
