# Copyright 2026 STARGA, Inc.
"""An erase planned and written with empty names: the workspace ``""`` is the current directory, and an empty
actor or target file still writes every tombstone.

Each empty value is one a caller can pass, so the plan, the late pass and the tombstone write must give the same
answer as with the full names.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import (
    EDGE_KIND,
    RELATION_EDGE,
    RELATION_FIELD,
    derivation_closure,
    late_derivations,
    plan_delete,
    tombstone_closure,
)
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, X, E = "D-20260101-971", "D-20260101-972", "D-20260101-973"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


class _Gate:
    """The workspace gate, with a record of each batch scope it opens."""

    def __init__(self, workspace: Path) -> None:
        self.inner = get_gate(str(workspace))
        self.scopes: list[dict[str, Any]] = []

    def admit_batch(self, **kwargs: Any) -> Any:
        self.scopes.append(kwargs)
        return self.inner.admit_batch(**kwargs)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ws"
    init(str(root))
    with open(root / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    db = root / ".mind-mem-index" / "recall.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT, PRIMARY KEY (mem1_id, mem2_id))")
        conn.execute("INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)", (E, S, EDGE_KIND))
        conn.commit()
    finally:
        conn.close()
    monkeypatch.chdir(root)
    return root


def test_the_empty_workspace_name_plans_the_current_directory(ws: Path) -> None:
    named = plan_delete(str(ws), [S])
    plan = plan_delete("", [S])
    assert dict(plan.reached) == dict(named.reached) == {X: RELATION_FIELD}
    assert dict(plan.absent) == dict(named.absent) == {E: RELATION_EDGE}
    assert len(plan.copies[X]) == 1 and set(plan.copies) == {X}
    assert derivation_closure("", [S], []) == {E: RELATION_EDGE}


def test_the_late_pass_over_the_empty_workspace_name_keeps_a_live_copy(ws: Path) -> None:
    late = late_derivations("", plan_delete("", [S]))
    assert dict(late.reached) == {X: RELATION_FIELD}
    assert dict(late.absent) == {E: RELATION_EDGE}
    assert len(late.copies[X]) == 1


@pytest.mark.parametrize("actor,target_file", [("", ""), ("", "decisions/DECISIONS.md"), ("ops", "")])
def test_empty_actor_or_target_file_still_writes_every_tombstone(ws: Path, actor: str, target_file: str) -> None:
    gate = _Gate(ws)
    plan = plan_delete("", [S])
    assert tombstone_closure(gate, plan, actor, target_file) == (X,)
    assert len(gate.scopes) == 1
    scope = gate.scopes[0]
    assert scope["actor"] == actor and scope["target_file"] == target_file and scope["block_ids"] == [X]
    text = (ws / "decisions" / "DECISIONS.md").read_text(encoding="utf-8")
    assert "Status: tombstoned" in text.split(f"[{X}]")[1], "the derived copy was not tombstoned"
    assert late_derivations("", plan).reached == {}, "a tombstoned copy came back in the late pass"


def test_the_tombstone_scope_names_every_source_and_every_derived_block(ws: Path) -> None:
    sources = [f"D-20260102-{n:03d}" for n in range(15)]  # 224 characters joined: over the 200-character batch id cap
    derived = ["D-20260103-001", "D-20260103-002"]
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write("".join(BLOCK.format(s, "") for s in sources))
        handle.write("".join(BLOCK.format(d, f"DerivedFrom: {', '.join(sources)}\n") for d in derived))
    gate = _Gate(ws)
    plan = plan_delete("", reversed(sources))
    assert tombstone_closure(gate, plan, "ops", "decisions/DECISIONS.md") == tuple(derived)
    (scope,) = gate.scopes
    assert scope["batch_id"] == "tombstone:" + ",".join(sources)[:200] and len(scope["batch_id"]) == len("tombstone:") + 200
    assert scope["block_ids"] == derived and scope["content"] == "\n".join(derived)
    assert scope["metadata"] == {
        "door": "derivation_closure.tombstone",
        "sources": sources,
        "closure_relations": {d: RELATION_FIELD for d in derived},
        "closure_namespaces": {d: [""] for d in derived},
    }
    assert type(scope["metadata"]["closure_relations"]) is dict
