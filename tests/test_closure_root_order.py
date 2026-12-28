# Copyright 2026 STARGA, Inc.
"""The walk starts from the sources in id order, so the relation that first reaches a block is the same in every run.

Each derived block X_i is reached from two sources at the same depth: by an edge from A_i and by the field from
B_i, with A_i before B_i in id order. The walk takes A_i first, so every X_i is reached by the edge, whatever order
the caller's set of sources iterates in. Twenty pairs make a walk that does not start in id order fail here.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from mind_mem.derivation_closure import RELATION_EDGE, derivation_closure
from mind_mem.init_workspace import init

PAIRS = [(f"D-20260101-{100 + n:03d}", f"D-20260101-{500 + n:03d}", f"D-20260101-{800 + n:03d}") for n in range(20)]


def test_every_block_reached_from_two_sources_at_one_depth_is_reached_by_the_first_source_in_id_order(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
    with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:
        con.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT)")
        con.executemany("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from')", [(x, a) for a, _b, x in PAIRS])
    blocks = [{"_id": x, "DerivedFrom": b} for _a, b, x in PAIRS]
    sources = frozenset(source for a, b, _x in PAIRS for source in (a, b))
    assert derivation_closure(ws, sources, blocks) == {x: RELATION_EDGE for _a, _b, x in PAIRS}
