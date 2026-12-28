# Copyright 2026 STARGA, Inc.
"""The closure walk on caller values at their edges: a block mapping that looks like an index, an edge source
id that is a relation name, a workspace path that holds a relation name, and sources and blocks given as
one-shot iterators. Each walk must reach the same blocks as the plain form does."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from mind_mem.derivation_closure import EDGE_KIND, RELATION_EDGE, RELATION_FIELD, derivation_closure

CHILD = {"_id": "D-20260101-001", "DerivedFrom": "S-20260101-001"}


def _edges(ws: str, edges: list[tuple[str, str]]) -> None:
    """``co_retrieval`` rows ``(derived, source)`` of the lineage kind, as the closure reader reads them."""
    path = Path(ws) / ".mind-mem-index" / "recall.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT, PRIMARY KEY (mem1_id, mem2_id))")
        conn.executemany("INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)", [(d, s, EDGE_KIND) for d, s in edges])
        conn.commit()
    finally:
        conn.close()


def test_a_block_mapping_equal_to_the_field_index_does_not_hide_the_field_relation(tmp_path: Path) -> None:
    lookalike = {"S-20260101-001": {"D-20260101-001"}}  # a mapping with no _id: it names no block
    assert derivation_closure(str(tmp_path), ["S-20260101-001"], [CHILD, lookalike]) == {"D-20260101-001": RELATION_FIELD}


def test_an_edge_source_named_like_a_relation_does_not_hide_that_relation(tmp_path: Path) -> None:
    ws = str(tmp_path)
    _edges(ws, [("E-20260101-001", RELATION_FIELD)])
    assert derivation_closure(ws, ["S-20260101-001"], [CHILD]) == {"D-20260101-001": RELATION_FIELD}
    assert derivation_closure(ws, [RELATION_FIELD], [CHILD]) == {"E-20260101-001": RELATION_EDGE}


def test_a_workspace_path_that_holds_a_relation_name_walks_every_relation(tmp_path: Path) -> None:
    ws = os.path.join(str(tmp_path), f"ws-{RELATION_FIELD}-{RELATION_EDGE}")  # never created: no edge database
    assert derivation_closure(ws, ["S-20260101-001"], [CHILD]) == {"D-20260101-001": RELATION_FIELD}


def test_one_shot_sources_and_blocks_reach_what_lists_reach(tmp_path: Path) -> None:
    ws = str(tmp_path)
    _edges(ws, [("E-20260101-002", "D-20260101-002")])
    blocks = [
        CHILD,
        {"_id": "D-20260101-002", "DerivedFrom": "S-20260101-002"},
        {"_id": "D-20260101-003", "DerivedFrom": "D-20260101-001"},
    ]
    sources = ["S-20260101-001", "S-20260101-002"]
    expected = {
        "D-20260101-001": RELATION_FIELD,
        "D-20260101-002": RELATION_FIELD,
        "D-20260101-003": RELATION_FIELD,
        "E-20260101-002": RELATION_EDGE,
    }
    assert derivation_closure(ws, sources, blocks) == expected
    assert derivation_closure(ws, iter(sources), (block for block in blocks)) == expected
    assert derivation_closure(ws, (s for s in reversed(sources)), iter(blocks)) == expected
