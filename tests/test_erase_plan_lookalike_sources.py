# Copyright 2026 STARGA, Inc.
"""A source id that reads like a relation name is still only an id.

A delete door passes the ids it was given. An id equal to the text of a relation (``field:DerivedFrom`` or
``edge:derived_from``) must not hide the blocks that the other sources reach by that relation.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mind_mem.derivation_closure import EDGE_KIND, RELATION_EDGE, RELATION_FIELD, plan_delete
from mind_mem.init_workspace import init

S, X, E = "D-20260101-941", "D-20260101-942", "D-20260101-943"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


def _workspace(tmp_path: Path) -> str:
    ws = tmp_path / "ws"
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    db = ws / ".mind-mem-index" / "recall.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT, PRIMARY KEY (mem1_id, mem2_id))")
        conn.execute("INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)", (E, S, EDGE_KIND))
        conn.commit()
    finally:
        conn.close()
    return str(ws)


def test_a_source_named_like_each_relation_hides_no_reached_block(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    plain = plan_delete(ws, [S])
    lookalike = plan_delete(ws, [S, RELATION_FIELD, RELATION_EDGE])
    assert dict(plain.reached) == {X: RELATION_FIELD} and dict(plain.absent) == {E: RELATION_EDGE}
    assert dict(lookalike.reached) == dict(plain.reached)
    assert dict(lookalike.absent) == dict(plain.absent)
    assert set(lookalike.copies) == {X} and len(lookalike.copies[X]) == 1
    assert lookalike.sources == frozenset({S, RELATION_FIELD, RELATION_EDGE})
