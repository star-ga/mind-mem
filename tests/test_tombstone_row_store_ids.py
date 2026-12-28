# Copyright 2026 STARGA, Inc.
"""The tombstone write reaches a row-store copy whatever text its id has, also a text spelled like an ingest tier.

A row store holds any id text. Here the store is a stand-in row store: one record per id (as a primary key
gives), read and written by id, and listed whole. Each planned id is written once and read back as a tombstone.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest

from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ErasePlan, tombstone_closure
from mind_mem.derivation_corpora import Copy, Corpus
from mind_mem.enums import IngestTier


class _Gate:
    def admit_batch(self, **_: Any) -> Any:
        return nullcontext()


class _RowStore:
    """A row store: one record per id."""

    def __init__(self, ids: list[str]) -> None:
        self.rows = {bid: {"_id": bid, "Status": "active", "Statement": f"s {bid}"} for bid in ids}

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        row = self.rows.get(block_id)
        return dict(row) if row is not None else None

    def write_block(self, block: dict[str, Any]) -> str:
        self.rows[block["_id"]] = dict(block)
        return str(block["_id"])

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(row) for row in self.rows.values()]


@pytest.mark.parametrize("block_id", [IngestTier.RESTAMP.value, IngestTier.EXTERNAL_INGEST.value, "R-1"])
def test_a_row_store_copy_is_tombstoned_whatever_text_its_id_has(block_id: str) -> None:
    store = _RowStore([block_id, "R-2"])
    corpus = Corpus("", store, None)
    plan = ErasePlan(frozenset({"R-0"}), ERASE, {block_id: RELATION_FIELD}, {}, {block_id: (Copy(corpus, None, "active"),)})
    assert tombstone_closure(_Gate(), plan, "ops", "rows") == (block_id,)
    assert store.rows[block_id]["Status"] == "tombstoned"
    assert store.rows["R-2"]["Status"] == "active"
