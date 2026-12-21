# Copyright 2026 STARGA, Inc.
"""An id that the plan tombstones in one corpus and that stays live in another corpus refuses the erase.

Two row-store corpora with two namespaces. The id X is live in both. The plan holds X with its copy in corpus A
only, and a second id Y with its copy in corpus B (a plan that misread where X is stored). The tombstone write
reaches X in A and Y in B. The check after the writes reads both corpora again, finds X live in B and refuses
the erase, naming X: a derived block that is still served must not let the source go.

X is spelled three ways, each a text a row store can hold: an ingest tier value, a field name of the stored
record, and one character of the digest of Y's record. Y sorts after X, so Y's record is the last one read.
The control: with X tombstoned in B too, the erase goes on and returns the ids it wrote.

The stores are stand-in row stores: one record per id, read and written by id, listed whole. The gate is the
real gate of an empty workspace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_cas import read_for_write
from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ClosureRefused, ErasePlan, tombstone_closure
from mind_mem.derivation_corpora import Copy, Corpus
from mind_mem.enums import IngestTier
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

Y = "y-1"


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


def _digest_char() -> str:
    """One character of the digest that a read for a write gives for Y's record (Y alone decides it)."""
    _block, seen = read_for_write(_RowStore([Y]), Y)
    return seen[0]


SPELLINGS = {
    "ingest-tier": lambda: IngestTier.RESTAMP.value,
    "record-field": lambda: "Status",
    "digest-char": _digest_char,
}


def _setup(tmp_path: Path, x: str, *, x_live_in_b: bool) -> tuple[Any, ErasePlan, _RowStore, _RowStore]:
    store_a, store_b = _RowStore([x]), _RowStore([x, Y])
    if not x_live_in_b:
        store_b.rows[x]["Status"] = "tombstoned"
    a, b = Corpus("ns-a", store_a, None), Corpus("ns-b", store_b, None)
    reached = {x: RELATION_FIELD, Y: RELATION_FIELD}
    plan = ErasePlan(frozenset({"S-1"}), ERASE, reached, {}, {x: (Copy(a, None, "active"),), Y: (Copy(b, None, "active"),)})
    ws = tmp_path / "ws"
    init(str(ws))
    return get_gate(str(ws)), plan, store_a, store_b


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_an_id_live_in_a_corpus_the_plan_missed_refuses_the_erase(tmp_path: Path, spelling: str) -> None:
    x = SPELLINGS[spelling]()
    assert sorted([x, Y])[-1] == Y  # Y's record is the last one read
    _block, seen = read_for_write(_RowStore([x, Y]), Y)
    assert {"ingest-tier": x in {t.value for t in IngestTier}, "record-field": x in {"_id", "Status", "Statement"}}.get(
        spelling, x in seen
    )
    gate, plan, store_a, store_b = _setup(tmp_path, x, x_live_in_b=True)
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(gate, plan, "ops", "rows")
    assert f"derived block(s) {x} keep a live copy" in str(caught.value)
    assert store_a.rows[x]["Status"] == "tombstoned" and store_b.rows[Y]["Status"] == "tombstoned"
    assert store_b.rows[x]["Status"] == "active"  # the copy the plan missed


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_with_the_id_tombstoned_in_both_corpora_the_erase_returns_the_ids(tmp_path: Path, spelling: str) -> None:
    x = SPELLINGS[spelling]()
    gate, plan, store_a, store_b = _setup(tmp_path, x, x_live_in_b=False)
    assert set(tombstone_closure(gate, plan, "ops", "rows")) == {x, Y}
    assert {store_a.rows[x]["Status"], store_b.rows[x]["Status"], store_b.rows[Y]["Status"]} == {"tombstoned"}
