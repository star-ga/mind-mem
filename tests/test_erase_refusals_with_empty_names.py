# Copyright 2026 STARGA, Inc.
"""Every erase refusal of the tombstone write holds with an empty actor or an empty target file.

An empty name is a value a caller can pass. It names nobody, but it must not turn a refusal into a write that
leaves a derived block unread, uncopied or still live.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ClosureRefused, ErasePlan, plan_delete, tombstone_closure
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, X = "D-20260101-961", "D-20260101-962"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"
NAMES = [("", "decisions/DECISIONS.md"), ("ops", ""), ("", "")]


class _Gate:
    def admit_batch(self, **_: Any) -> Any:
        return nullcontext()


def _workspace(tmp_path: Path) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    return ws


@pytest.mark.parametrize("actor,target_file", NAMES)
def test_a_copy_gone_before_the_tombstone_refuses_with_empty_names(tmp_path: Path, actor: str, target_file: str) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(BLOCK.format(S, ""), encoding="utf-8")
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_Gate(), plan, actor, target_file)
    assert str(caught.value) == (
        f"refusing the erase: derived block {X} in the workspace root can no longer be read; the source was not removed"
    )


@pytest.mark.parametrize("actor,target_file", NAMES)
@pytest.mark.parametrize("copies", [{}, {X: ()}])
def test_a_reached_id_with_no_stored_copy_refuses_with_empty_names(
    copies: dict[str, tuple[Any, ...]], actor: str, target_file: str
) -> None:
    plan = ErasePlan(frozenset({S}), ERASE, {X: RELATION_FIELD}, copies=copies)
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_Gate(), plan, actor, target_file)
    assert str(caught.value) == f"refusing the erase: derived block {X} has no stored copy to tombstone"


@pytest.mark.parametrize("actor,target_file", NAMES)
def test_a_copy_made_after_the_plan_stops_the_erase_with_empty_names(tmp_path: Path, actor: str, target_file: str) -> None:
    ws = _workspace(tmp_path)
    plan = plan_delete(ws, [S])
    with open(Path(ws) / "decisions" / "LATE.md", "w", encoding="utf-8") as handle:
        handle.write(BLOCK.format(X, f"DerivedFrom: {S}\n"))
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(get_gate(ws), plan, actor, target_file)
    assert str(caught.value) == f"refusing the erase: derived block(s) {X} keep a live copy after the tombstone write"
    text = (Path(ws) / "decisions" / "LATE.md").read_text(encoding="utf-8")
    assert "Status: active" in text, "the copy made after the plan was written although no plan named it"
