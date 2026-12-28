# Copyright 2026 STARGA, Inc.
"""The erase plan and its late pass when a part of the input is empty.

No block in any corpus, no source id, nothing derived, no live copy left, an empty earlier plan: each is an
input a caller can meet, and each gives the plan that the same rules give for a full input.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from mind_mem.derivation_closure import ERASE, RELATION_EDGE, RELATION_FIELD, ErasePlan, late_derivations, plan_delete
from mind_mem.init_workspace import init

S, A, X = "D-20260101-931", "D-20260101-932", "D-20260101-933"


def _blk(block_id: str, extra: str = "", status: str = "active") -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}\nStatus: {status}\n{extra}\n"


def _workspace(tmp_path: Path, text: str = "", edges: tuple[tuple[str, str], ...] = ()) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(text)
    if edges:
        os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
        with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:
            con.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT)")
            con.executemany("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from')", edges)
    return ws


def _parts(plan: ErasePlan) -> tuple[object, ...]:
    return plan.sources, plan.delete_class, dict(plan.reached), dict(plan.absent), {bid: len(held) for bid, held in plan.copies.items()}


def test_no_block_in_any_corpus_gives_only_absent_ids(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, edges=((A, S), (X, A)))
    plan = plan_delete(ws, [S])
    assert _parts(plan) == (frozenset({S}), ERASE, {}, {A: RELATION_EDGE, X: RELATION_EDGE}, {})
    assert _parts(late_derivations(ws, plan)) == _parts(plan)


def test_no_source_id_gives_an_empty_plan(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _blk(S) + _blk(X, f"DerivedFrom: {S}\n"), edges=((A, S),))
    plan = plan_delete(ws, [])
    assert _parts(plan) == (frozenset(), ERASE, {}, {}, {})
    assert _parts(late_derivations(ws, plan)) == _parts(plan)


def test_nothing_derived_gives_an_empty_plan_and_an_empty_late_pass(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _blk(S) + _blk(X))
    plan = plan_delete(ws, [S])
    assert _parts(plan) == (frozenset({S}), ERASE, {}, {}, {})
    assert _parts(late_derivations(ws, plan)) == _parts(plan)


def test_with_no_live_copy_left_the_late_pass_keeps_only_new_ids(tmp_path: Path) -> None:
    text = _blk(S, status="tombstoned") + _blk(X, f"DerivedFrom: {S}\n", status="tombstoned")
    ws = _workspace(tmp_path, text, edges=((A, S),))
    plan = plan_delete(ws, [S])
    assert _parts(plan) == (frozenset({S}), ERASE, {X: RELATION_FIELD}, {A: RELATION_EDGE}, {X: 1})
    late = late_derivations(ws, plan)
    assert _parts(late) == (frozenset({S}), ERASE, {}, {A: RELATION_EDGE}, {})
