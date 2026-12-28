"""The v4 self-edit store takes the proposer stamp and the one approval rule.

Regression: ``propose_edit`` recorded no proposer and
``approve_edit`` let the same identity approve its own edit. The door walk
of ``test_staging_doors_stamp`` read only registered transport tools, so it
did not see this library door. The walk below reads every function in the
package that approves (a name that starts with ``approve`` or an
``approver`` argument) and every function that proposes or stages; each
must reach the approval rule or the proposer stamp, or carry a reviewed
reason.
"""

from __future__ import annotations

import ast
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from _door_walk import APPROVAL_SEEDS, SEEDS
from _door_walk import staging_names as _staging_names

import mind_mem
from mind_mem.audit_context import bind_current_agent

SRC = Path(mind_mem.__file__).resolve().parent
#: Functions with an approver argument that approve nothing (each reviewed).
NOT_AN_APPROVAL = {
    "resolve_approver": "names the approver; the rule that reads it is approval_refusal",
    "self_approval_refusal": "the pure comparison the approval rule calls",
    "same_party_refusal": "the comparison by key issuer the approval rule calls",
    "reject_edit": "a rejection: the proposer may withdraw its own edit",
    "_transition_edit": "the status write behind approve_edit (checked) and reject_edit",
}
#: Functions named propose*/stage* that stage no approvable proposal (each reviewed).
NOT_A_STAGE = {
    "propose_mutations": "skill optimiser candidates in memory, no store",
}


def _functions() -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    return [
        (str(path.relative_to(SRC)), node)
        for path in SRC.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _takes_approver(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(a.arg == "approver" for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs))


def test_every_library_approval_door_reaches_the_approval_rule() -> None:
    reach = _staging_names(APPROVAL_SEEDS)
    doors = {node.name for _rel, node in _functions() if node.name.startswith("approve") or _takes_approver(node)}
    doors -= set(APPROVAL_SEEDS)
    assert "approve_edit" in doors  # positive control: the door the transport walk missed
    assert {d for d in doors - set(NOT_AN_APPROVAL) if d not in reach} == set(), "an approval door skips approval_refusal"
    assert set(NOT_AN_APPROVAL) <= doors, "a NOT_AN_APPROVAL entry the walk no longer finds is stale"


def test_every_library_staging_door_reaches_the_proposer_stamp() -> None:
    reach = _staging_names(SEEDS | {"proposer_stamp"})
    doors = {node.name for _rel, node in _functions() if node.name.startswith(("propose", "stage")) and node.name != "proposer_stamp"}
    assert "propose_edit" in doors
    assert {d for d in doors - set(NOT_A_STAGE) if d not in reach} == set(), "a staging door records no proposer stamp"


def test_positive_control_the_walk_misses_a_door_that_skips_the_rule() -> None:
    assert "approve_edit" in _staging_names(APPROVAL_SEEDS)
    assert "reject_edit" not in _staging_names(APPROVAL_SEEDS)  # a door that skips the rule is not in the reach


@pytest.fixture
def se_ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    from mind_mem.v4 import self_editing

    monkeypatch.setattr(self_editing, "require_enabled", lambda *a, **k: None)
    return str(tmp_path)


def _stamp(ws: str, edit_id: int) -> Any:
    with sqlite3.connect(Path(ws) / "index.db") as conn:
        return conn.execute("SELECT proposed_by FROM block_edits WHERE edit_id = ?", (edit_id,)).fetchone()[0]


def _status(ws: str, edit_id: int) -> str:
    with sqlite3.connect(Path(ws) / "index.db") as conn:
        return str(conn.execute("SELECT status FROM block_edits WHERE edit_id = ?", (edit_id,)).fetchone()[0])


def test_regression_the_proposer_of_an_edit_cannot_approve_it(se_ws: str) -> None:
    from mind_mem.v4.self_editing import approve_edit, propose_edit

    with bind_current_agent("alice"):
        eid = propose_edit(se_ws, "D-20261212-201", "the build uses tool C", "alice wants C")
        with pytest.raises(PermissionError, match="Self-approval refused: alice proposed edit-"):
            approve_edit(se_ws, eid, approver="alice")
        with pytest.raises(PermissionError, match="alice proposed"):
            approve_edit(se_ws, eid)  # no approver: the bound identity, not a default name
    assert _stamp(se_ws, eid) == "alice" and _status(se_ws, eid) == "pending"  # refused before any write
    edit = approve_edit(se_ws, eid, approver="bob")  # positive control: a second identity approves
    assert edit is not None and (edit.status, edit.approver) == ("applied", "bob")


def test_an_unbound_proposal_is_stamped_blank_and_needs_a_named_approver(se_ws: str) -> None:
    from mind_mem.approval_identity import transport_call
    from mind_mem.v4.self_editing import approve_edit, propose_edit

    eid = propose_edit(se_ws, "D-20261212-201", "new", "reason")
    assert _stamp(se_ws, eid) == "anonymous"
    with transport_call(), pytest.raises(PermissionError, match="blank \\(unattributed\\) identity proposed"):
        approve_edit(se_ws, eid, approver="carol")  # inside a transport call a passed name is not the approver
    assert approve_edit(se_ws, eid, approver="carol") is not None


def test_a_legacy_row_with_no_stamp_needs_the_operator_door(se_ws: str) -> None:
    from mind_mem.approval_identity import approving_as
    from mind_mem.v4.self_editing import approve_edit, propose_edit

    eid = propose_edit(se_ws, "D-20261212-201", "new", "reason")
    with sqlite3.connect(Path(se_ws) / "index.db") as conn:
        conn.execute("UPDATE block_edits SET proposed_by = NULL WHERE edit_id = ?", (eid,))
    with pytest.raises(PermissionError, match="Unstamped proposal refused"):
        approve_edit(se_ws, eid, approver="carol")
    with approving_as("operator-local"):
        assert approve_edit(se_ws, eid) is not None


def test_an_older_table_gains_the_column_and_its_rows_stay_legacy(se_ws: str) -> None:
    from mind_mem.v4.self_editing import approve_edit, ensure_edit_schema

    with sqlite3.connect(Path(se_ws) / "index.db") as conn:
        conn.execute(
            "CREATE TABLE block_edits (edit_id INTEGER PRIMARY KEY AUTOINCREMENT, block_id TEXT NOT NULL, old_content TEXT, "
            "new_content TEXT NOT NULL, reason TEXT NOT NULL, proposed_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', "
            "approved_at TEXT, approver TEXT)"
        )
        conn.execute("INSERT INTO block_edits (block_id, new_content, reason, proposed_at) VALUES ('B-1', 'n', 'r', 't')")
    with pytest.raises(PermissionError, match="Unstamped"):  # no column yet: legacy, read without a migration
        approve_edit(se_ws, 1, approver="carol")
    ensure_edit_schema(se_ws)
    assert _stamp(se_ws, 1) is None


def test_the_recorded_approver_is_the_resolved_identity(se_ws: str) -> None:
    from mind_mem.approval_identity import approving_as, transport_call
    from mind_mem.v4.self_editing import approve_edit, propose_edit

    with bind_current_agent("alice"):
        first = propose_edit(se_ws, "D-20261212-201", "new", "reason")
        second = propose_edit(se_ws, "D-20261212-202", "new", "reason")
    with approving_as("operator-local"):
        edit = approve_edit(se_ws, first)
    assert edit is not None and edit.approver == "operator-local"
    with transport_call(), bind_current_agent("carol"):
        edit = approve_edit(se_ws, second, approver="bob")  # inside a transport call the bound caller approves
    assert edit is not None and edit.approver == "carol"
