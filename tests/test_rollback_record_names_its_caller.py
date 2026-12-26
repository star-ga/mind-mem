# Copyright 2026 STARGA, Inc.
"""The audit record of a rollback names the caller that withdrew an approved proposal, or says that it has no name."""

from __future__ import annotations

import contextlib
import io
import json
import os
from typing import Any

import pytest
from test_apply_rollback_rows import _stage, folders  # noqa: F401  (a fixture)

from mind_mem.apply_engine import apply_proposal
from mind_mem.approval_identity import approving_as, transport_call
from mind_mem.storage import get_block_store

OLD = "D-20261201-001"
REASON = "the decision was withdrawn"
MARKDOWN = pytest.mark.parametrize("folders", ["markdown"], indirect=True)


@pytest.fixture
def applied(folders: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str, str]:  # noqa: F811
    ws = str(folders[0])
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    pid, new_id = _stage(ws, OLD, "alpha")
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(ws, pid)
    assert ok, message
    return ws, os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip())), new_id


def _rollback(receipt: str) -> dict[str, Any]:
    from mind_mem.mcp.tools.governance import rollback_proposal

    return dict(json.loads(rollback_proposal(receipt, REASON)))


def _recorded(ws: str) -> list[str]:
    with open(os.path.join(ws, "memory", "evidence_chain.jsonl"), encoding="utf-8") as handle:
        rows = [json.loads(line).get("metadata", {}) for line in handle if line.strip()]
    return [row["rolled_back_by"] for row in rows if "rolled_back_by" in row]


@MARKDOWN
@pytest.mark.parametrize(("name", "recorded"), [("reviewer-7", "reviewer-7"), ("", "anonymous")])
def test_the_audit_record_of_a_rollback_names_the_caller(applied: tuple[str, str, str], name: str, recorded: str) -> None:
    ws, receipt, new_id = applied
    with transport_call(), approving_as(name):
        assert _rollback(receipt)["status"] == "rolled_back"
    assert get_block_store(ws).get_by_id(new_id) is None
    assert _recorded(ws) == [recorded]


@MARKDOWN
def test_a_rollback_at_the_terminal_records_the_operator(applied: tuple[str, str, str]) -> None:
    from mind_mem.apply_engine import rollback
    from mind_mem.approval_identity import local_operator

    ws, receipt, _new_id = applied
    with contextlib.redirect_stdout(io.StringIO()):
        assert rollback(ws, receipt, reason=REASON)
    assert _recorded(ws) == [local_operator()]
