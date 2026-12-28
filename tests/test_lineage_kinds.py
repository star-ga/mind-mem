"""Every explicit lineage kind of a block pair is kept, so ``derived_from`` is never lost.

Regression: ``co_retrieval`` holds one row per pair and its first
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
def test_regression_derived_from_is_kept_in_either_order(ws: str, order: tuple[str, str]) -> None:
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


def test_the_consolidation_gate_sees_a_contradiction_written_after_a_cites(ws: str) -> None:
    from mind_mem.consolidation_maturity_gate import collect_contradicted_block_ids

    add_block_edge(ws, B, A, "cites")
    assert not {A, B} & collect_contradicted_block_ids(ws)  # positive control: cites is no contradiction
    add_block_edge(ws, B, A, "contradicts")
    assert {A, B} <= collect_contradicted_block_ids(ws)


def test_the_contradicts_first_kernel_sees_a_contradiction_written_after_a_cites(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.v4 import kernels
    from mind_mem.v4.cognitive_kernel import KernelHit, KernelKind, KernelResult

    base = KernelResult(kernel=KernelKind.DEFAULT, hits=[KernelHit(block_id=A, score=0.5, reason="b"), KernelHit("C-1", 0.4, "b")])
    monkeypatch.setattr(kernels, "_base_kernel", lambda *a, **k: base)
    add_block_edge(ws, B, A, "cites")
    assert kernels.contradicts_first_kernel(ws, "tool").metadata == {"contradicts_count": 0}  # positive control
    add_block_edge(ws, B, A, "contradicts")
    out = kernels.contradicts_first_kernel(ws, "tool")
    assert out.metadata == {"contradicts_count": 2} and out.hits[0].block_id == A and out.hits[0].score == 1.5


def test_every_statement_is_a_fixed_literal_and_names_the_table() -> None:
    """No SQL of the module is built from a value: every ``execute`` takes a constant, never an f-string."""
    import ast
    import inspect

    from mind_mem import lineage_kinds as lk

    tree = ast.parse(inspect.getsource(lk))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "execute"]
    assert calls, "positive control: the module runs SQL"
    built = [ast.unparse(c.args[0]) for c in calls if isinstance(c.args[0], (ast.JoinedStr, ast.BinOp))]
    assert built == [], f"SQL built from a value: {built}"
    for sql in (lk._CREATE, lk._INDEX, lk._SEED, lk._INSERT, lk._PAIRS, lk._NEIGHBOURS[lk.KINDS_TABLE]):
        assert lk.KINDS_TABLE in sql, sql
    assert sorted(lk._NEIGHBOURS) == ["co_retrieval", lk.KINDS_TABLE]


def _bare_store(rows: list[tuple[str, str, str]]) -> sqlite3.Connection:
    """An in-memory store with only the columns ``lineage_kinds`` reads from ``co_retrieval``."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT)")
    conn.executemany("INSERT INTO co_retrieval VALUES (?, ?, ?)", rows)
    return conn


def test_the_seed_keeps_explicit_kinds_and_never_a_cooccurrence_row() -> None:
    from mind_mem.lineage_kinds import KINDS_TABLE, ensure_kinds_table

    conn = _bare_store([(A, B, "cooccurrence"), (B, A, "cites")])
    ensure_kinds_table(conn)
    assert conn.execute(f"SELECT mem1_id, mem2_id, kind FROM {KINDS_TABLE}").fetchall() == [(B, A, "cites")]


@pytest.mark.parametrize("where", ["co_retrieval", "lineage_kinds"])
def test_a_neighbour_is_found_from_either_end_of_the_edge(where: str) -> None:
    from mind_mem.lineage_kinds import ensure_kinds_table, kind_neighbours, record_kind

    conn = _bare_store([(B, A, "derived_from")] if where == "co_retrieval" else [])
    if where == "lineage_kinds":
        ensure_kinds_table(conn)
        record_kind(conn, B, A, "derived_from")
    assert kind_neighbours(conn, B, "derived_from") == [(A, "derived_from")]
    assert kind_neighbours(conn, A, "derived_from") == [(B, "derived_from")], "the reverse half of the query was not read"
