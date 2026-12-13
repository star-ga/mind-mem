"""Every explicit lineage kind of a block pair is kept, so ``derived_from`` is never lost.

Review reproduction: ``co_retrieval`` holds one row per pair and its first
explicit kind won, so ``cites`` then ``derived_from`` on the same pair kept
only ``cites`` and corroboration counted the derived block as a second
source. :mod:`mind_mem.lineage_kinds` keeps every kind of a pair; the
corroboration, lineage, adjacency and contradiction readers read it.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Iterator

import pytest

from mind_mem.block_lineage import add_block_edge, block_lineage, lineage_adjacency
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.retrieval_graph import graph_db_path

CLAIM = ("starga", "depends_on", "mindc")
A, B = "D-20261212-301", "D-20261212-302"


@pytest.fixture
def ws(tmp_path: Any, admitted: None) -> Iterator[str]:
    path = str(tmp_path / "ws")
    init(path)
    yield path


def _sources(ws: str) -> tuple[int, int]:
    kg = KnowledgeGraph(default_db_path(ws))
    try:
        kg.add_edge(*CLAIM, source_block_id=A, confidence=0.6)
        kg.add_edge(*CLAIM, source_block_id=B, confidence=0.6)
        return kg.corroboration_of(*CLAIM).sources, kg.corroboration_index()[CLAIM].sources
    finally:
        kg.close()


@pytest.mark.parametrize("order", [("cites", "derived_from"), ("derived_from", "cites"), ("supports", "derived_from")])
def test_review_repro_derived_from_is_kept_in_either_order(ws: str, order: tuple[str, str]) -> None:
    for kind in order:
        add_block_edge(ws, B, A, kind)
    assert _sources(ws) == (1, 1)
    assert [(e.block_id, e.kind) for e in block_lineage(ws, B, kind_filter="derived_from").edges] == [(A, "derived_from")]
    assert lineage_adjacency(ws, kind_filter="derived_from") == {B: [A], A: [B]}


def test_positive_control_a_cites_edge_alone_is_two_sources(ws: str) -> None:
    add_block_edge(ws, B, A, "cites")
    assert _sources(ws) == (2, 2)
    assert block_lineage(ws, B, kind_filter="derived_from").edges == []


def test_every_kind_of_the_pair_is_stored_once(ws: str) -> None:
    for kind in ("cites", "derived_from", "cites", "contradicts"):
        add_block_edge(ws, B, A, kind)
    with sqlite3.connect(graph_db_path(ws)) as conn:
        kinds = sorted(r[0] for r in conn.execute("SELECT kind FROM lineage_kinds WHERE mem1_id = ? AND mem2_id = ?", (B, A)))
        row = conn.execute("SELECT kind FROM co_retrieval WHERE mem1_id = ? AND mem2_id = ?", (B, A)).fetchall()
    assert kinds == ["cites", "contradicts", "derived_from"] and row == [("cites",)]  # the row keeps its first kind


def test_a_store_written_before_the_table_is_seeded_from_its_rows(ws: str) -> None:
    from mind_mem.block_lineage import ensure_lineage_schema
    from mind_mem.lineage_kinds import kind_pairs

    add_block_edge(ws, B, A, "derived_from")
    with sqlite3.connect(graph_db_path(ws)) as conn:
        conn.execute("DROP TABLE lineage_kinds")
        assert kind_pairs(conn, "derived_from") == [(B, A)]  # a store with no table reads co_retrieval alone
    ensure_lineage_schema(ws)
    with sqlite3.connect(graph_db_path(ws)) as conn:
        assert conn.execute("SELECT mem1_id, mem2_id, kind FROM lineage_kinds").fetchall() == [(B, A, "derived_from")]


def test_the_contradiction_readers_see_a_later_contradicts_kind(ws: str) -> None:
    from mind_mem.lineage_kinds import kind_pairs

    add_block_edge(ws, B, A, "cites")
    add_block_edge(ws, B, A, "contradicts")
    with sqlite3.connect(graph_db_path(ws)) as conn:
        assert kind_pairs(conn, "contradicts") == [(B, A)]
