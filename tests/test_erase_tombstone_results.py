# Copyright 2026 STARGA, Inc.
"""What the tombstone write gives back and records: an empty tuple when it has nothing to write, a plain dict of
relations in its batch scope, and the full refusal text when a planned copy cannot be read as text.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from mind_mem.derivation_closure import (
    ERASE,
    RELATION_FIELD,
    RETIRE,
    ClosureRefused,
    ErasePlan,
    plan_delete,
    tombstone_closure,
)
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, X = "D-20260101-981", "D-20260101-982"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


class _Gate:
    """The workspace gate (or none, for a plan that writes nothing), with the arguments of each scope it opens."""

    def __init__(self, workspace: str | None = None) -> None:
        self.inner = get_gate(workspace) if workspace else None
        self.scopes: list[dict[str, Any]] = []

    def admit_batch(self, **kwargs: Any) -> Any:
        self.scopes.append(kwargs)
        return self.inner.admit_batch(**kwargs) if self.inner else nullcontext()


def _workspace(tmp_path: Path) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    return ws


@pytest.mark.parametrize("plan", [ErasePlan(frozenset({S}), RETIRE, {X: RELATION_FIELD}), ErasePlan(frozenset({S}), ERASE)])
def test_a_plan_with_nothing_to_write_gives_an_empty_tuple_and_opens_no_scope(plan: ErasePlan) -> None:
    gate = _Gate()
    result = tombstone_closure(gate, plan, "ops", "decisions/DECISIONS.md")
    assert type(result) is tuple and result == ()
    assert gate.scopes == []


def test_the_scope_records_the_relations_as_a_plain_dict(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    planned = plan_delete(ws, [S])
    plan = ErasePlan(planned.sources, ERASE, MappingProxyType(dict(planned.reached)), {}, planned.copies)
    gate = _Gate(ws)
    assert tombstone_closure(gate, plan, "ops", "decisions/DECISIONS.md") == (X,)
    relations = gate.scopes[0]["metadata"]["closure_relations"]
    assert type(relations) is dict and relations == {X: RELATION_FIELD}


def test_a_copy_that_is_no_longer_text_refuses_with_the_reader_error(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    path = Path(ws) / "decisions" / "DECISIONS.md"
    path.write_bytes(path.read_bytes().replace(b"Statement: s " + X.encode(), b"Statement: s \xff\xfe " + X.encode()))
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_Gate(ws), plan, "ops", "decisions/DECISIONS.md")
    text, cause = str(caught.value), caught.value.__cause__
    assert isinstance(cause, ValueError) and str(cause)
    assert text == f"refusing the erase: derived block {X} in the workspace root cannot be tombstoned ({cause}); the source was not removed"
    assert b"\xff\xfe" in path.read_bytes(), "the unreadable copy was rewritten"
