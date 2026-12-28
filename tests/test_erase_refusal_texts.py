# Copyright 2026 STARGA, Inc.
"""The whole text of each erase refusal a caller can meet, and the refusal type itself.

A refusal names the step that refused, the block and the corpus, the cause, and what was not done, so an
operator can act on it without reading the code.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import (
    ERASE,
    RELATION_FIELD,
    ClosureRefused,
    ErasePlan,
    derivation_closure,
    plan_delete,
    tombstone_closure,
)
from mind_mem.init_workspace import init

S, X = "D-20260101-951", "D-20260101-952"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


class _Gate:
    def admit_batch(self, **_: Any) -> Any:
        return nullcontext()


def _workspace(tmp_path: Path, *texts: str) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write("".join(texts))
    return ws


def test_an_unreadable_edge_database_refuses_with_its_cause(tmp_path: Path) -> None:
    db = tmp_path / ".mind-mem-index" / "recall.db"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"this is not a database file, it is plain text" * 50)
    with pytest.raises(ClosureRefused) as caught:
        derivation_closure(str(tmp_path), [S], [])
    text = str(caught.value)
    assert text.startswith("refusing the erase: the lineage edges cannot be read (")
    assert text.endswith("), so its closure is unknown")
    assert str(caught.value.__cause__) in text and str(caught.value.__cause__), "the refusal hid the reader's own error"


def test_two_copies_in_one_corpus_refuse_the_plan_with_the_count_and_the_corpus(tmp_path: Path) -> None:
    derived = BLOCK.format(X, f"DerivedFrom: {S}\n")
    ws = _workspace(tmp_path, BLOCK.format(S, ""), derived, derived)
    with pytest.raises(ClosureRefused) as caught:
        plan_delete(ws, [S])
    assert str(caught.value) == (
        f"refusing the erase of 1 block(s): derived block {X} in the workspace root has more than one copy there, "
        "and one write reaches only one; nothing was removed"
    )


def test_a_copy_gone_before_the_tombstone_refuses_and_keeps_the_source(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, BLOCK.format(S, ""), BLOCK.format(X, f"DerivedFrom: {S}\n"))
    plan = plan_delete(ws, [S])
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(BLOCK.format(S, ""), encoding="utf-8")
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_Gate(), plan, "ops", "decisions/DECISIONS.md")
    assert str(caught.value) == (
        f"refusing the erase: derived block {X} in the workspace root can no longer be read; the source was not removed"
    )


@pytest.mark.parametrize("copies", [{}, {X: ()}])
def test_a_reached_id_with_no_stored_copy_refuses_the_tombstone(copies: dict[str, tuple[Any, ...]]) -> None:
    plan = ErasePlan(frozenset({S}), ERASE, {X: RELATION_FIELD}, copies=copies)
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_Gate(), plan, "ops", "decisions/DECISIONS.md")
    assert str(caught.value) == f"refusing the erase: derived block {X} has no stored copy to tombstone"
