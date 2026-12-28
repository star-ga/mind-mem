# Copyright 2026 STARGA, Inc.
"""Which ids an erase plan keeps, and the late pass after the door body.

An id that only an edge reaches and that no corpus holds is ``absent``: the plan names it and writes no
tombstone for it, in the first pass and in the late pass. The late pass keeps a planned id while one of its
copies is live, drops it once no copy is live, and adds each new id. Two copies of an id in one corpus refuse
the erase, and the refusal names the first such id in id order.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from mind_mem.derivation_closure import RELATION_EDGE, RELATION_FIELD, ClosureRefused, late_derivations, plan_delete
from mind_mem.init_workspace import init

S, A, X, Z = "D-20260101-981", "D-20260101-974", "D-20260101-985", "D-20260101-989"


def _blk(block_id: str, extra: str = "", status: str = "active") -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}\nStatus: {status}\n{extra}\n"


def _decisions(ws: str) -> Path:
    return Path(ws) / "decisions" / "DECISIONS.md"


def _workspace(tmp_path: Path, text: str) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(_decisions(ws), "a", encoding="utf-8") as handle:
        handle.write(text)
    return ws


def _edges(ws: str, *pairs: tuple[str, str]) -> None:
    """``derived_from`` edge rows ``(derived, source)`` in the edge table of *ws*."""
    os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
    with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:
        con.execute("CREATE TABLE IF NOT EXISTS co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT)")
        con.executemany("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from')", pairs)


def test_an_id_that_only_an_edge_reaches_and_no_corpus_holds_is_absent(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _blk(S))
    _edges(ws, (A, S))
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {}
    assert dict(plan.absent) == {A: RELATION_EDGE}


def test_the_late_pass_keeps_a_live_planned_id_and_adds_a_new_absent_id(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _blk(X, f"DerivedFrom: {S}\n") + _blk(S))
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X: RELATION_FIELD} and dict(plan.absent) == {}
    _edges(ws, (A, S))
    late = late_derivations(ws, plan)
    assert dict(late.reached) == {X: RELATION_FIELD}
    assert dict(late.absent) == {A: RELATION_EDGE}


def test_a_plan_over_tombstoned_copies_still_names_each_reached_id(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _blk(S, status="tombstoned") + _blk(X, f"DerivedFrom: {S}\n", status="tombstoned"))
    _edges(ws, (A, S))
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X: RELATION_FIELD}
    assert dict(plan.absent) == {A: RELATION_EDGE}


def test_the_late_pass_drops_a_planned_id_that_no_corpus_holds_any_more(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _blk(S) + _blk(X))
    _edges(ws, (X, S))
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X: RELATION_EDGE}
    for path in Path(ws).rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        if f"[{S}]" in text or f"[{X}]" in text:
            path.write_text(text.replace(_blk(S), "").replace(_blk(X), ""), encoding="utf-8")
    late = late_derivations(ws, plan)
    assert dict(late.reached) == {}
    assert dict(late.absent) == {}


def test_two_copies_in_one_corpus_refuse_and_the_refusal_names_the_first_id_in_order(tmp_path: Path) -> None:
    # Z is one step from S and A two steps, so the walk reaches Z first; the refusal still names A
    twin_z, twin_a = _blk(Z, f"DerivedFrom: {S}\n"), _blk(A, f"DerivedFrom: {Z}\n")
    ws = _workspace(tmp_path, _blk(S) + twin_z + twin_z + twin_a + twin_a)
    with pytest.raises(ClosureRefused) as caught:
        plan_delete(ws, [S])
    assert str(caught.value) == (
        f"refusing the erase of 1 block(s): derived block {A} in the workspace root has more than one copy there, "
        "and one write reaches only one; nothing was removed"
    )
