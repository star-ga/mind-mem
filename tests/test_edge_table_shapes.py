# Copyright 2026 STARGA, Inc.
"""The closure walk over lineage edge tables of other shapes: the edge database is stored data, read as it is.

A table built by another version or by hand can put ``kind`` first, can hold the edge table alone, and can store
ids as integers in a ``derives`` row. Each still names the same derived block, as text. The walk also closes the
database it opened.
"""

from __future__ import annotations

import gc
import sqlite3
import warnings
from pathlib import Path

from mind_mem.derivation_closure import EDGE_KIND, RELATION_EDGE, derivation_closure


def _edge_db(tmp_path: Path, create: str, rows: list[tuple[object, ...]], insert: str) -> str:
    ws = tmp_path / "ws"
    db = ws / ".mind-mem-index" / "recall.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    try:
        conn.execute(create)
        conn.executemany(insert, rows)
        conn.commit()
    finally:
        conn.close()
    return str(ws)


def test_a_table_with_the_kind_column_first_still_gives_its_edges(tmp_path: Path) -> None:
    ws = _edge_db(
        tmp_path,
        "CREATE TABLE co_retrieval (kind TEXT, mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL)",
        [(EDGE_KIND, "D-20260101-902", "D-20260101-901")],
        "INSERT INTO co_retrieval (kind, mem1_id, mem2_id) VALUES (?, ?, ?)",
    )
    assert derivation_closure(ws, ["D-20260101-901"], []) == {"D-20260101-902": RELATION_EDGE}


def test_the_edge_table_alone_in_its_database_gives_its_edges(tmp_path: Path) -> None:
    ws = _edge_db(
        tmp_path,
        "CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT)",
        [("D-20260101-912", "D-20260101-911", EDGE_KIND)],
        "INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)",
    )
    assert derivation_closure(ws, ["D-20260101-911"], []) == {"D-20260101-912": RELATION_EDGE}


def test_integer_ids_of_a_derives_row_are_read_as_text(tmp_path: Path) -> None:
    ws = _edge_db(
        tmp_path,
        "CREATE TABLE co_retrieval (mem1_id INTEGER NOT NULL, mem2_id INTEGER NOT NULL, kind TEXT, derives INTEGER)",
        [(7, 42, None, 1), (8, 7, None, 1)],
        "INSERT INTO co_retrieval (mem1_id, mem2_id, kind, derives) VALUES (?, ?, ?, ?)",
    )
    closure = derivation_closure(ws, ["42"], [])
    assert closure == {"7": RELATION_EDGE, "8": RELATION_EDGE}
    assert all(type(key) is str for key in closure), "an integer id came back as a closure key"


def test_the_walk_closes_the_edge_database_it_opened(tmp_path: Path) -> None:
    ws = _edge_db(
        tmp_path,
        "CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT)",
        [("D-20260101-922", "D-20260101-921", EDGE_KIND)],
        "INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)",
    )
    gc.collect()  # connections that earlier tests left for the collector are not the walk's
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert derivation_closure(ws, ["D-20260101-921"], []) == {"D-20260101-922": RELATION_EDGE}
        gc.collect()
    leaked = [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]
    assert leaked == [], f"the walk left its edge database open: {leaked}"
