# Copyright 2026 STARGA, Inc.
"""The retention prune of the co-retrieval graph takes old co-occurrence rows only; a table with no kind column loses every old row."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mind_mem import retrieval_graph
from mind_mem.lineage_kinds import edges_have_kinds

AGES = {"old": "-31 days", "new": "-29 days"}
RESULTS = [{"_id": "D-20260101-001", "score": 1.0}]  # one result: this call writes no pair of its own


@pytest.mark.parametrize(
    "columns",
    ["kind TEXT, mem1_id TEXT, mem2_id TEXT", "mem1_id TEXT, mem2_id TEXT, kind TEXT", "mem1_id TEXT, kind TEXT"],
    ids=["first", "last", "middle"],
)
def test_a_kind_column_is_found_at_any_place(columns: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE co_retrieval ({columns})")
    assert edges_have_kinds(conn) is True


@pytest.mark.parametrize("columns", ["mem1_id TEXT, mem2_id TEXT, updated_at TEXT", "kinds TEXT, mem1_id TEXT"], ids=["none", "other-name"])
def test_a_table_with_no_kind_column_is_told(columns: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE co_retrieval ({columns})")
    assert edges_have_kinds(conn) is False


@pytest.mark.parametrize("typed", [True, False], ids=["kind-column", "no-kind-column"])
def test_the_hundredth_log_prunes_the_old_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed: bool) -> None:
    ws = str(tmp_path)
    retrieval_graph.ensure_graph_tables(ws)
    conn = sqlite3.connect(retrieval_graph._db_path(ws))
    if typed:
        conn.execute("ALTER TABLE co_retrieval ADD COLUMN kind TEXT NOT NULL DEFAULT 'cooccurrence'")
    for age, days in AGES.items():
        for name in ("cooccurrence", "derived_from", "cites"):
            conn.execute(
                "INSERT INTO co_retrieval (mem1_id, mem2_id, updated_at) VALUES (?, 'x', datetime('now', ?))", (f"{name}-{age}", days)
            )
            if typed:
                conn.execute("UPDATE co_retrieval SET kind = ? WHERE mem1_id = ?", (name, f"{name}-{age}"))
    conn.commit()
    monkeypatch.setattr(retrieval_graph, "_retention_counter", 99)
    retrieval_graph.log_retrieval(ws, "a query", RESULTS)
    left = [row[0] for row in conn.execute("SELECT mem1_id FROM co_retrieval ORDER BY mem1_id")]
    conn.close()
    new = ["cites-new", "cooccurrence-new", "derived_from-new"]
    assert left == (sorted([*new, "cites-old", "derived_from-old"]) if typed else new)
