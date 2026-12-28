# Copyright 2026 STARGA, Inc.
"""The text of the workspace path never filters the erase plan.

A workspace whose directory name holds a namespace name, the two relation names and the edge ids still gets each reached
id, held or absent, in the root corpus and in the namespace corpus. (A colon cannot stand in a Windows
directory name, so the case runs where it can.)
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from mind_mem.derivation_closure import RELATION_EDGE, RELATION_FIELD, plan_delete
from mind_mem.init_workspace import init

S, A, X, Y = "D-20260101-941", "D-20260101-942", "D-20260101-943", "D-20260101-944"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


@pytest.mark.skipif(os.name == "nt", reason="a colon cannot stand in a Windows directory name")
def test_a_workspace_path_that_holds_the_namespace_and_relation_names_filters_nothing(tmp_path: Path) -> None:
    ws = str(tmp_path / f"shared-{RELATION_FIELD}-{RELATION_EDGE}-{A}-{S}" / "ws")
    init(ws)
    assert all(text in ws for text in ("shared", RELATION_FIELD, RELATION_EDGE, A, S))
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    shared = Path(ws) / "shared" / "decisions"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "DECISIONS.md").write_text(BLOCK.format(Y, f"DerivedFrom: {S}\n"), encoding="utf-8")
    os.makedirs(Path(ws) / ".mind-mem-index", exist_ok=True)
    with sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db") as con:
        con.execute("CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT)")
        con.execute("INSERT INTO co_retrieval VALUES (?, ?, 'derived_from')", (A, S))
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X: RELATION_FIELD, Y: RELATION_FIELD}
    assert dict(plan.absent) == {A: RELATION_EDGE}
    assert plan.namespaces() == {X: [""], Y: ["shared"]}
