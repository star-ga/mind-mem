# Copyright 2026 STARGA, Inc.
"""The tombstone write with a gate object that is false in a truth test, and with a gap in the planned copies.

The gate is used only for its batch scope, so a gate object that tests false writes the same tombstones. A
planned id with no stored copy refuses the erase also after another id was written, and so does a copy that
can no longer be read, and a copy the write did not reach and that stays live.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_closure import ClosureRefused, plan_delete, tombstone_closure
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, X1, X2 = "D-20260101-991", "D-20260101-992", "D-20260101-993"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


class _Gate:
    """The workspace gate, used for its batch scope."""

    def __init__(self, workspace: str) -> None:
        self.inner = get_gate(workspace)

    def admit_batch(self, **kwargs: Any) -> Any:
        return self.inner.admit_batch(**kwargs)


class _FalseGate(_Gate):
    """A gate whose truth value is false (an empty-sized object): only its batch scope is used."""

    def __len__(self) -> int:
        return 0


def _decisions(ws: str) -> Path:
    return Path(ws) / "decisions" / "DECISIONS.md"


def _workspace(tmp_path: Path) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(_decisions(ws), "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X1, f"DerivedFrom: {S}\n") + BLOCK.format(X2, f"DerivedFrom: {S}\n"))
    return ws


def _statuses(ws: str) -> list[str]:
    return [line for line in _decisions(ws).read_text(encoding="utf-8").splitlines() if line.startswith("Status:")]


@pytest.mark.parametrize("make", [_Gate, _FalseGate], ids=["gate", "false-gate"])
def test_a_planned_id_with_no_copy_refuses_after_another_id_was_written(tmp_path: Path, make: type[_Gate]) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    assert sorted(plan.reached) == [X1, X2]
    gap = replace(plan, copies={X1: plan.copies[X1]})
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(make(ws), gap, "ops", "decisions/DECISIONS.md")
    assert str(caught.value) == f"refusing the erase: derived block {X2} has no stored copy to tombstone"
    assert _statuses(ws) == ["Status: active", "Status: tombstoned", "Status: active"]


def test_a_gate_that_tests_false_writes_every_tombstone(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    assert tombstone_closure(_FalseGate(ws), plan, "ops", "decisions/DECISIONS.md") == (X1, X2)
    assert _statuses(ws) == ["Status: active", "Status: tombstoned", "Status: tombstoned"]


def test_a_gate_that_tests_false_still_refuses_a_copy_that_is_gone(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    path = _decisions(ws)
    path.write_text(path.read_text(encoding="utf-8").replace(BLOCK.format(X1, f"DerivedFrom: {S}\n"), ""), encoding="utf-8")
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_FalseGate(ws), plan, "ops", "decisions/DECISIONS.md")
    assert str(caught.value) == (
        f"refusing the erase: derived block {X1} in the workspace root can no longer be read; the source was not removed"
    )
    assert _statuses(ws) == ["Status: active", "Status: active"]


class _Dropping(MarkdownBlockStore):
    """A store that keeps each write in memory and reads it back from there: the file keeps the live copy."""

    def __init__(self, workspace: str) -> None:
        super().__init__(workspace)
        self.kept: dict[str, dict[str, Any]] = {}

    def write_block(self, block: dict[str, Any]) -> str:
        self.kept[str(block["_id"])] = dict(block)
        return str(block["_id"])

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        return dict(self.kept[block_id]) if block_id in self.kept else super().get_by_id(block_id)


@pytest.mark.parametrize("make", [_Gate, _FalseGate], ids=["gate", "false-gate"])
def test_a_copy_that_stays_live_after_the_write_refuses_the_erase(tmp_path: Path, make: type[_Gate]) -> None:
    ws = _workspace(tmp_path)
    planned = plan_delete(ws, [S])
    store = _Dropping(ws)
    held = tuple(replace(copy, corpus=replace(copy.corpus, store=store)) for copy in planned.copies[X1])
    plan = replace(planned, reached={X1: planned.reached[X1]}, copies={X1: held})
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(make(ws), plan, "ops", "decisions/DECISIONS.md")
    assert str(caught.value) == f"refusing the erase: derived block(s) {X1} keep a live copy after the tombstone write"
    assert store.kept[X1]["Status"] == "tombstoned"
    assert _statuses(ws) == ["Status: active", "Status: active", "Status: active"]
