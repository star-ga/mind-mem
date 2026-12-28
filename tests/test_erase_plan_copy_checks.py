# Copyright 2026 STARGA, Inc.
"""The copy checks of an erase plan and of its late pass, for each way a caller can name the scope.

A workspace named as ``""`` (the working directory) gets the same refusal as its full path. The late
pass checks a planned id again when it has a live copy, and keeps it while any of its copies is live,
in any corpus. A derived block that is already a tombstone everywhere is planned with no refusal.
A source set given as one text is read as its items.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mind_mem.derivation_closure import (
    RELATION_FIELD,
    ClosureRefused,
    derivation_closure,
    late_derivations,
    plan_delete,
)
from mind_mem.init_workspace import init

S, X = "D-20260101-961", "D-20260101-962"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: {1}\n{2}\n"


def _workspace(tmp_path: Path, text: str) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(text)
    return ws


def _derived(status: str = "active") -> str:
    return BLOCK.format(X, status, f"DerivedFrom: {S}")


def test_two_copies_in_one_corpus_refuse_the_plan_of_a_workspace_named_as_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path, BLOCK.format(S, "active", "") + _derived() + _derived())
    with pytest.raises(ClosureRefused, match="more than one copy"):
        plan_delete(str(ws), [S])  # positive control: the full path refuses
    monkeypatch.chdir(ws)
    with pytest.raises(ClosureRefused, match=f"derived block {X} in the workspace root has more than one copy"):
        plan_delete("", [S])


def test_the_late_pass_checks_a_planned_id_again_when_it_has_live_copies_again(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, BLOCK.format(S, "active", "") + _derived())
    plan = plan_delete(str(ws), [S])
    assert dict(plan.reached) == {X: RELATION_FIELD}
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(_derived())  # a second live copy of the planned id, written after the plan
    with pytest.raises(ClosureRefused, match=f"derived block {X} in the workspace root has more than one copy"):
        late_derivations(str(ws), plan)


def test_the_late_pass_keeps_a_planned_id_whose_first_copy_is_live_and_last_copy_a_tombstone(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, BLOCK.format(S, "active", "") + _derived())
    plan = plan_delete(str(ws), [S])
    shared = ws / "shared" / "decisions" / "DECISIONS.md"
    shared.parent.mkdir(parents=True, exist_ok=True)
    shared.write_text(_derived("tombstoned"), encoding="utf-8")  # the namespace copy reads after the root copy
    late = late_derivations(str(ws), plan)
    assert dict(late.reached) == {X: RELATION_FIELD}
    assert late.namespaces() == {X: ["", "shared"]}


def test_a_derived_block_that_is_a_tombstone_everywhere_is_planned_with_no_refusal(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, _derived("tombstoned") + _derived("tombstoned"))  # the source is not stored
    plan = plan_delete(str(ws), [S])
    assert dict(plan.reached) == {X: RELATION_FIELD}
    assert [copy.status for copy in plan.copies[X]] == ["tombstoned", "tombstoned"]


def test_a_source_set_given_as_one_text_is_read_as_its_characters(tmp_path: Path) -> None:
    blocks = [{"_id": "AB", "DerivedFrom": "A"}, {"_id": "C", "DerivedFrom": "AB"}]
    assert derivation_closure(str(tmp_path), "AB", blocks) == {"AB": RELATION_FIELD, "C": RELATION_FIELD}
    assert derivation_closure(str(tmp_path), ["AB"], blocks) == {"C": RELATION_FIELD}
