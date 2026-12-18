# Copyright 2026 STARGA, Inc.
"""The prune clause of the co-retrieval graph: only co-occurrence rows when the table has a kind column, else none."""

from __future__ import annotations

import sqlite3

import pytest

from mind_mem.lineage_kinds import untyped_edge_filter


@pytest.mark.parametrize(
    "columns",
    ["kind TEXT, mem1_id TEXT, mem2_id TEXT", "mem1_id TEXT, mem2_id TEXT, kind TEXT", "mem1_id TEXT, kind TEXT"],
    ids=["first", "last", "middle"],
)
def test_a_table_with_a_kind_column_prunes_only_co_occurrence_rows(columns: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE co_retrieval ({columns})")
    clause = untyped_edge_filter(conn)
    assert clause == " AND kind = 'cooccurrence'"
    conn.executemany("INSERT INTO co_retrieval (mem1_id, kind) VALUES (?, ?)", [("a", "cooccurrence"), ("b", "derived_from")])
    conn.execute("DELETE FROM co_retrieval WHERE 1 = 1" + clause)  # nosec B608 - a constant clause
    assert [row[0] for row in conn.execute("SELECT mem1_id FROM co_retrieval")] == ["b"]


def test_a_table_with_no_kind_column_gets_no_clause() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, updated_at TEXT)")
    assert untyped_edge_filter(conn) == ""
