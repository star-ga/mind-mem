# Copyright 2026 STARGA, Inc.
"""Two corpora holding byte-equal files: each copy of a derived block is planned and tombstoned in its own corpus.

The parser gives equal dicts for equal text at equal lines, so a copy in the namespace file must not be taken
for the copy in the root file.
"""

from __future__ import annotations

from pathlib import Path

from mind_mem.derivation_closure import RELATION_FIELD, plan_delete, tombstone_closure
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, X = "D-20260101-951", "D-20260101-952"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


def test_equal_files_in_two_corpora_give_two_planned_copies_and_two_tombstones(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    root = Path(ws) / "decisions" / "DECISIONS.md"
    with open(root, "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(X, f"DerivedFrom: {S}\n"))
    twin = Path(ws) / "shared" / "decisions" / "DECISIONS.md"
    twin.parent.mkdir(parents=True, exist_ok=True)
    twin.write_bytes(root.read_bytes())
    plan = plan_delete(ws, [S])
    assert dict(plan.reached) == {X: RELATION_FIELD}
    assert plan.namespaces() == {X: ["", "shared"]}
    assert tombstone_closure(get_gate(ws), plan, "ops", "decisions/DECISIONS.md") == (X,)
    for path in (root, twin):
        statuses = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("Status:")]
        assert statuses == ["Status: active", "Status: tombstoned"], path
