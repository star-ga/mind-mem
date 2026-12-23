# Copyright 2026 STARGA, Inc.
"""The tombstone write treats each planned id the same, whatever text the actor and the target file name.

The actor and the target file are free texts of the caller, so each may hold a planned id. Every
planned id is still written, and every planned id is still read back after the writes: a copy the
write did not reach stops the erase, also when the write reached a tombstoned twin of it. A planned
id with no stored copy, the empty id too, stops the erase.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ClosureRefused, ErasePlan, plan_delete, tombstone_closure
from mind_mem.derivation_corpora import Copy, corpora
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, X = "D-20260101-971", "D-20260101-972"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"
NAMES = [(f"ops {X}", "decisions/DECISIONS.md"), ("ops", f"decisions/{X}.md")]


def _workspace(tmp_path: Path, twin: bool) -> str:
    """S and X; with *twin*, X has a tombstoned copy first and a live copy after it in the same file."""
    ws = str(tmp_path / "ws")
    init(ws)
    derived = BLOCK.format(X, f"DerivedFrom: {S}\n")
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + (derived.replace("Status: active", "Status: tombstoned") if twin else "") + derived)
    return ws


def _statuses(ws: str) -> list[str]:
    text = (Path(ws) / "decisions" / "DECISIONS.md").read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line.startswith("Status:")]


@pytest.mark.parametrize(("actor", "target_file"), NAMES, ids=["actor", "target-file"])
def test_a_planned_id_named_in_the_actor_or_the_target_file_is_tombstoned(tmp_path: Path, actor: str, target_file: str) -> None:
    ws = _workspace(tmp_path, twin=False)
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X: RELATION_FIELD}
    assert tombstone_closure(get_gate(ws), plan, actor, target_file) == (X,)
    assert _statuses(ws) == ["Status: active", "Status: tombstoned"]


@pytest.mark.parametrize(("actor", "target_file"), NAMES, ids=["actor", "target-file"])
def test_a_live_copy_the_write_missed_stops_the_erase_whatever_the_actor_and_target_file_name(
    tmp_path: Path, actor: str, target_file: str
) -> None:
    ws = _workspace(tmp_path, twin=True)  # the plan names only the tombstoned copy (a misread plan)
    root = corpora(ws)[0]
    path = str(Path(ws) / "decisions" / "DECISIONS.md")
    plan = ErasePlan(frozenset({S}), ERASE, {X: RELATION_FIELD}, {}, {X: (Copy(root, path, "tombstoned"),)})
    with pytest.raises(ClosureRefused, match=f"derived block\\(s\\) {X} keep a live copy after the tombstone write"):
        tombstone_closure(get_gate(ws), plan, actor, target_file)
    assert _statuses(ws) == ["Status: active", "Status: tombstoned", "Status: active"]


def test_a_planned_empty_id_with_no_stored_copy_refuses_the_erase(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, twin=False)
    plan = ErasePlan(frozenset({S}), ERASE, {"": RELATION_FIELD})  # an id the walk reached that no corpus holds
    with pytest.raises(ClosureRefused, match="derived block  has no stored copy to tombstone"):
        tombstone_closure(get_gate(ws), plan, "ops", "decisions/DECISIONS.md")
    assert _statuses(ws) == ["Status: active", "Status: active"]
