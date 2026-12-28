# Copyright 2026 STARGA, Inc.
"""An erase plan in a workspace whose path holds the ids it reaches.

A block id is not a path: a derived block whose id is a part of the workspace path is held, copied and
reached by the late pass like any other, and an id the walk reached that no corpus holds is still named.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mind_mem.derivation_closure import EDGE_KIND, RELATION_EDGE, RELATION_FIELD, ClosureRefused, late_derivations, plan_delete
from mind_mem.init_workspace import init

S, X, E = "D-20260101-901", "D-20260101-902", "D-20260101-903"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


def _workspace(tmp_path: Path) -> str:
    ws = str(tmp_path / f"ws-{X}-{E}")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    db = Path(ws) / ".mind-mem-index" / "recall.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT, PRIMARY KEY (mem1_id, mem2_id))")
        conn.execute("INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)", (E, S, EDGE_KIND))
        conn.commit()
    finally:
        conn.close()
    return ws


def test_a_derived_id_inside_the_workspace_path_is_held_and_copied(tmp_path: Path) -> None:
    plan = plan_delete(_workspace(tmp_path), [S])
    assert dict(plan.reached) == {X: RELATION_FIELD}
    assert dict(plan.absent) == {E: RELATION_EDGE}, "a reached id that no corpus holds was dropped from the plan"
    held = plan.copies[X]
    assert len(held) == 1 and held[0].status == "active", "the plan lost the copy it must tombstone"
    assert set(plan.copies) == {X}


def test_the_late_pass_still_reaches_a_live_copy_whose_id_is_in_the_workspace_path(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    late = late_derivations(ws, plan)
    assert dict(late.reached) == {X: RELATION_FIELD}, "the late pass dropped a planned id whose copy is still live"
    assert len(late.copies[X]) == 1


def test_a_derived_id_inside_the_workspace_path_is_still_checked_for_a_second_copy(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(X, f"DerivedFrom: {S}\n"))
    with pytest.raises(ClosureRefused, match=f"derived block {X} in the workspace root has more than one copy there"):
        plan_delete(ws, [S])
