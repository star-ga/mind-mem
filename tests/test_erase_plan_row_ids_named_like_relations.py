# Copyright 2026 STARGA, Inc.
"""A row store may hold block ids spelled like the relation names; the erase plan still keeps every block it reaches.

The row store is stored data, so a row id can be any text, also ``field:DerivedFrom`` or ``edge:derived_from``
(the relation names of the plan). Such a row is a block like any other: it does not hide the blocks the walk
reaches by that relation, held or absent, in the plan and in the late pass. Here the driver of the store is the
stand-in of ``test_erase_plan_schema_as_it_stands`` (no database needed).
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from test_erase_plan_schema_as_it_stands import _Pool, _postgres_workspace

from mind_mem.derivation_closure import ERASE, RELATION_EDGE, RELATION_FIELD, ErasePlan, late_derivations, plan_delete

S, X, A = "D-20261001-001", "D-20261001-002", "D-20261001-009"


class _Rows(_Pool):
    """The source S, X derived from it, a row whose id is the field relation, and a row whose id is the edge relation."""

    ROWS = (
        {"id": S, "metadata": {"Status": "active"}},
        {"id": X, "metadata": {"Status": "active", "DerivedFrom": S}},
        {"id": RELATION_FIELD, "metadata": {"Status": "active"}},
        {"id": RELATION_EDGE, "metadata": {"Status": "active", "DerivedFrom": S}},
    )

    def fetchall(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.ROWS]


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    ws, _bootstraps = _postgres_workspace(tmp_path, monkeypatch, _Rows())
    os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
    with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:  # A: derived from S by an edge, held nowhere
        con.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT, derives INTEGER)")
        con.execute("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from', 0)", (A, S))
    return ws


def test_rows_named_like_the_relations_hide_no_held_or_absent_block_of_the_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = plan_delete(_workspace(tmp_path, monkeypatch), [S])
    assert dict(plan.reached) == {X: RELATION_FIELD, RELATION_EDGE: RELATION_FIELD}
    assert dict(plan.absent) == {A: RELATION_EDGE}


def test_a_planned_row_named_like_the_edge_relation_hides_no_absent_block_of_the_late_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path, monkeypatch)
    late = late_derivations(ws, ErasePlan(frozenset({S}), ERASE, {RELATION_EDGE: RELATION_FIELD}))
    assert dict(late.absent) == {A: RELATION_EDGE}
    assert dict(late.reached) == {X: RELATION_FIELD, RELATION_EDGE: RELATION_FIELD}
