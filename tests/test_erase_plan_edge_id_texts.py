# Copyright 2026 STARGA, Inc.
"""The erase plan keeps every id the edge table reaches, whatever its text.

The edge table is stored data, so an edge can name an empty id or an id spelled
like a relation name (``edge:derived_from``). The plan still lists such an id
(as absent when no corpus holds it), walks on from it, and keeps the blocks it
reaches. The late pass treats an id of the frozen plan the same way: it leaves
out what the plan already reached and keeps what is new.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from mind_mem.derivation_closure import ERASE, RELATION_EDGE, ErasePlan, late_derivations, plan_delete
from mind_mem.init_workspace import init

S, X1 = "D-20260101-981", "D-20260101-982"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n\n"
DDL = "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT, derives INTEGER)"


def _workspace(tmp_path: Path, edges: list[tuple[str, str]]) -> str:
    """S and X1 in the decisions file; each edge (derived, source) a ``derived_from`` row of the edge table."""
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S) + BLOCK.format(X1))
    os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
    with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:
        con.execute(DDL)
        con.executemany("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from', 0)", edges)
    return ws


def test_an_empty_id_on_an_edge_is_absent_and_the_walk_goes_on_from_it(tmp_path: Path) -> None:
    plan = plan_delete(_workspace(tmp_path, [("", S), (X1, "")]), [S])
    assert dict(plan.reached) == {X1: RELATION_EDGE}
    assert dict(plan.absent) == {"": RELATION_EDGE}


def test_an_id_spelled_like_the_edge_relation_is_kept_beside_the_others(tmp_path: Path) -> None:
    plan = plan_delete(_workspace(tmp_path, [(RELATION_EDGE, S), (X1, S)]), [S])
    assert dict(plan.reached) == {X1: RELATION_EDGE}
    assert dict(plan.absent) == {RELATION_EDGE: RELATION_EDGE}


def test_the_late_pass_leaves_out_a_planned_id_spelled_like_the_relation_and_keeps_a_new_one(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [(RELATION_EDGE, S), (X1, S)])
    frozen = ErasePlan(frozenset({S}), ERASE, reached={RELATION_EDGE: RELATION_EDGE})
    late = late_derivations(ws, frozen)
    assert dict(late.reached) == {X1: RELATION_EDGE}
    assert dict(late.absent) == {}
