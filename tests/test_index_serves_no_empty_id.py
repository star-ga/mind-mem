# Copyright 2026 STARGA, Inc.
"""No index door serves a hit with an empty id.

The build indexes no block with an empty id, and no delete door can name one, so no erase can reach such a row
and no status map can correct it by id. A hand-made index can still hold one. Here an index row with the id ``""``
and an admissible status is planted with ``sqlite3`` and made reachable from the admitted block A: as a graph
neighbour of A (an index edge to it) and as the chain head of block B (a supersede edge to it). The query
answers, and no hit has an empty id. The control gives a real block of its file the same edges, and each door serves it:
a door serves a row only for a block that its file holds, so the control's block is in its file.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

import pytest
from _status_forms import A_ID, B_ID, markdown_workspace

from mind_mem.sqlite_index import DB_REL_PATH, build_index, query_index

REAL_ID = "IMP-20260101-077"


def _plant(ws: str, new_id: str, *, edge: bool, head: bool, copy: bool = True) -> None:
    """A copy of A's index row under *new_id* (at its own line; none when *copy* is false), an index edge A -> *new_id*,
    and a supersede edge B -> *new_id*."""
    with sqlite3.connect(os.path.join(ws, DB_REL_PATH)) as con:
        cols = [row[1] for row in con.execute("PRAGMA table_info(blocks)")]
        picks = ", ".join("?" if c in ("id", "line") else c for c in cols)  # its own line: not a repeat of A's file and line
        values = [new_id if c == "id" else 9001 for c in cols if c in ("id", "line")]
        if copy:
            con.execute(f"INSERT INTO blocks ({', '.join(cols)}) SELECT {picks} FROM blocks WHERE id = ?", (*values, A_ID))  # noqa: S608
        if edge:
            ecols = [row[1] for row in con.execute("PRAGMA table_info(xref_edges)")]
            epicks = ", ".join("?" if c == "dst" else c for c in ecols)
            sql = f"INSERT INTO xref_edges ({', '.join(ecols)}) SELECT {epicks} FROM xref_edges WHERE src = ? LIMIT 1"  # noqa: S608
            assert con.execute(sql, (new_id, A_ID)).rowcount == 1
        if head:
            file = con.execute("SELECT file FROM blocks WHERE id = ?", (B_ID,)).fetchone()[0]
            con.execute(
                "INSERT INTO supersede_edges (target_id, superseder_id, source_file, namespace) VALUES (?, ?, ?, '')",
                (B_ID, new_id, file),
            )


def _workspace(tmp_path: Any) -> str:
    ws = markdown_workspace(tmp_path / "ws", "text-active", released=False)
    build_index(ws, incremental=False)
    return ws


@pytest.mark.parametrize(("edge", "head"), [(True, False), (False, True)], ids=["graph-neighbour", "chain-head"])
def test_a_planted_index_row_with_an_empty_id_is_not_served(tmp_path: Any, edge: bool, head: bool) -> None:
    ws = _workspace(tmp_path)
    _plant(ws, "", edge=edge, head=head)
    hits = query_index(ws, "zebras", graph_boost=True) + query_index(ws, "owls")
    assert A_ID in {h["_id"] for h in hits}  # control: the queries answer
    assert "" not in {h["_id"] for h in hits}


@pytest.mark.parametrize(("edge", "head"), [(True, False), (False, True)], ids=["graph-neighbour", "chain-head"])
def test_the_same_row_with_a_real_id_is_served(tmp_path: Any, edge: bool, head: bool) -> None:
    ws = _workspace(tmp_path)
    with open(os.path.join(ws, "memory", "IMPORTED.md"), "a", encoding="utf-8") as fh:
        fh.write(f"\n[{REAL_ID}]\nStatus: active\nStatement: kestrel note\n")  # a real block, which neither query names
    build_index(ws, incremental=False)
    _plant(ws, REAL_ID, edge=edge, head=head, copy=False)
    hits = query_index(ws, "zebras", graph_boost=True) + query_index(ws, "owls")
    assert REAL_ID in {h["_id"] for h in hits}
