# Copyright 2026 STARGA, Inc.
"""The prune of the co-retrieval graph: of the old rows, only co-occurrence rows when the table has a kind column, else all."""

from __future__ import annotations

import sqlite3

import pytest

from mind_mem.lineage_kinds import prune_co_retrieval

DAYS = {"old": "-31 days", "new": "-29 days"}


def _left(conn: sqlite3.Connection) -> list[str]:
    return [row[0] for row in conn.execute("SELECT mem1_id FROM co_retrieval ORDER BY mem1_id")]


@pytest.mark.parametrize(
    "columns",
    [
        "kind TEXT, mem1_id TEXT, mem2_id TEXT, updated_at TEXT",
        "mem1_id TEXT, mem2_id TEXT, updated_at TEXT, kind TEXT",
        "mem1_id TEXT, kind TEXT, updated_at TEXT",
    ],
    ids=["first", "last", "middle"],
)
def test_a_table_with_a_kind_column_prunes_only_co_occurrence_rows(columns: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE co_retrieval ({columns})")
    for kind in ("cooccurrence", "derived_from", "cites"):
        for age, days in DAYS.items():
            conn.execute(
                "INSERT INTO co_retrieval (mem1_id, kind, updated_at) VALUES (?, ?, datetime('now', ?))", (f"{kind}-{age}", kind, days)
            )
    prune_co_retrieval(conn)
    assert _left(conn) == ["cites-new", "cites-old", "cooccurrence-new", "derived_from-new", "derived_from-old"]


def test_a_table_with_no_kind_column_prunes_every_old_row() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, updated_at TEXT)")
    for age, days in DAYS.items():
        conn.execute("INSERT INTO co_retrieval (mem1_id, updated_at) VALUES (?, datetime('now', ?))", (age, days))
    prune_co_retrieval(conn)
    assert _left(conn) == ["new"]
