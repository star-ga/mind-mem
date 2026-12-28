# Copyright 2026 STARGA, Inc.
"""The early returns of the erase plan: a retire plan and an empty plan write nothing, whatever the gate, actor or file.

Also the one-shot inputs: a generator of source ids is read once and every id is kept.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import (
    ERASE,
    RETIRE,
    ErasePlan,
    current_derivation,
    deriving_from,
    late_derivations,
    plan_delete,
    tombstone_closure,
)

S, X = "D-20260101-801", "D-20260101-802"


class _Gate:
    """A gate that records each batch scope it opens."""

    def __init__(self) -> None:
        self.scopes: list[dict[str, Any]] = []

    def admit_batch(self, **kwargs: Any) -> Any:
        self.scopes.append(kwargs)
        return nullcontext()


def _retire_plan_with_ids() -> ErasePlan:
    return ErasePlan(frozenset({S}), RETIRE, {X: "field:DerivedFrom"})


@pytest.mark.parametrize("actor,target_file", [("", ""), ("ops", "decisions/DECISIONS.md")])
def test_a_retire_plan_writes_no_tombstone_and_opens_no_scope(actor: str, target_file: str) -> None:
    gate = _Gate()
    assert tombstone_closure(gate, _retire_plan_with_ids(), actor, target_file) == ()
    assert gate.scopes == [], "a retire plan opened a tombstone batch scope"


@pytest.mark.parametrize("actor,target_file", [("", ""), ("ops", "decisions/DECISIONS.md")])
def test_a_retire_plan_needs_no_gate(actor: str, target_file: str) -> None:
    assert tombstone_closure(None, _retire_plan_with_ids(), actor, target_file) == ()


@pytest.mark.parametrize("actor", ["", "ops"])
def test_an_erase_plan_that_reached_nothing_writes_nothing(actor: str) -> None:
    gate = _Gate()
    empty = ErasePlan(frozenset({S}), ERASE)
    assert tombstone_closure(gate, empty, actor, "") == ()
    assert tombstone_closure(None, empty, actor, "") == ()
    assert gate.scopes == []


def test_a_late_pass_over_a_retire_plan_returns_that_plan_unread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    plan = _retire_plan_with_ids()
    assert late_derivations("", plan) is plan
    assert late_derivations(str(tmp_path), plan) is plan


def test_a_generator_of_sources_is_read_once_and_kept_whole() -> None:
    with deriving_from(item for item in ["B-1", "A-2", "B-1"]) as sources:
        assert sources == ("B-1", "A-2")
        assert current_derivation() == ("B-1", "A-2")
    assert current_derivation() == ()


def test_a_plan_over_a_generator_of_covers_keeps_every_source(tmp_path: Path) -> None:
    from mind_mem.init_workspace import init

    ws = str(tmp_path / "ws")
    init(ws)
    plan = plan_delete(ws, (item for item in [S, X]))
    assert plan.sources == frozenset({S, X}) and plan.delete_class == ERASE


def test_a_frozen_plan_holds_each_copy_list_as_a_tuple(tmp_path: Path) -> None:
    from mind_mem.init_workspace import init

    ws = str(tmp_path / "ws")
    init(ws)
    block = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(block.format(S, "") + block.format(X, f"DerivedFrom: {S}\n"))
    plan = plan_delete(ws, [S])
    assert list(plan.reached) == [X]
    held = plan.copies[X]
    assert isinstance(held, tuple) and len(held) == 1, "a frozen plan handed out a copy list a caller can still change"
