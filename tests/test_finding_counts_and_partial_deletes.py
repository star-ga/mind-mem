# Copyright 2026 STARGA, Inc.
"""The contradictions of a database store are counted there, and a delete that stops names what is gone."""

from __future__ import annotations

import pytest

from mind_mem.block_cas import delete_unchanged
from mind_mem.mcp.tools._helpers import _store_contradiction_count


def test_the_contradictions_of_a_store_are_counted() -> None:
    rows = [
        {"_id": "C-1", "_source_file": "intelligence/CONTRADICTIONS.md"},
        {"_id": "C-2", "_source_file": "intelligence\\CONTRADICTIONS.md"},
        {"_id": "C-3"},
        {"_id": "C-4", "_source_file": "shared/intelligence/CONTRADICTIONS.md"},
        {"_id": "D-1", "_source_file": "decisions/DECISIONS.md"},
    ]
    assert _store_contradiction_count(rows) == 3


def test_a_receipt_that_fails_names_what_was_removed_before() -> None:
    class Store:
        def delete_block(self, block_id: str) -> bool:
            if block_id == "D-2":
                raise PermissionError("the ledger cannot be written")
            return block_id == "D-1"

        def get_by_id(self, block_id: str) -> None:
            return None

    with pytest.raises(PermissionError) as said:
        delete_unchanged(Store(), {"D-1": None, "D-2": None})
    assert any("already removed in this call: ['D-1']" in note for note in said.value.__notes__)
