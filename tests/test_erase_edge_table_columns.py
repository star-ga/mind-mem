# Copyright 2026 STARGA, Inc.
"""The erase plan reads the edge table as its columns stand.

An edge table from before the ``kind`` column holds no typed edge: the plan reads no edge from it and does
not refuse. With both ``kind`` and the ``derives`` custody column, a ``derives = 1`` row of another kind joins
the closure beside the ``derived_from`` rows.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from mind_mem.derivation_closure import RELATION_EDGE, plan_delete
from mind_mem.init_workspace import init

S, X1, X2 = "D-20260101-971", "D-20260101-972", "D-20260101-973"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n\n"


def _workspace(tmp_path: Path, ddl: str, rows: list[tuple[object, ...]]) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S) + BLOCK.format(X1) + BLOCK.format(X2))
    os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
    with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:
        con.execute(ddl)
        marks = ", ".join("?" for _ in rows[0])
        con.executemany(f"INSERT INTO co_retrieval VALUES ({marks})", rows)  # nosec B608 — placeholders only
    return ws


def test_an_edge_table_without_the_kind_column_gives_no_edge_and_no_refusal(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, weight REAL)", [(X1, S, 1.0)])
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {}
    assert dict(plan.absent) == {}


def test_a_derives_row_of_another_kind_joins_the_derived_from_rows(tmp_path: Path) -> None:
    ws = _workspace(
        tmp_path,
        "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT, derives INTEGER)",
        [(X1, S, "derived_from", 0), (X2, S, "supports", 1)],
    )
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X1: RELATION_EDGE, X2: RELATION_EDGE}
