# Copyright 2026 STARGA, Inc.
"""Retry-safe proposals (``operation_id``, ``v4.agent_ergonomics``), entered through the served MCP door."""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, set_flag, tree_digest, workspace_env

os.environ.setdefault("HF_HUB_OFFLINE", "1")

D1 = "D-20261201-001"
ARGS = {"block_type": "decision", "statement": "Cache invoices for an hour.", "rationale": "the billing service is slow this week"}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return make_workspace(tmp_path)


def _call(workspace: str, tool: str, args: dict) -> dict:
    from mind_mem.mcp.server import mcp

    with workspace_env(workspace):
        result = asyncio.run(mcp.call_tool(tool, args))
    return json.loads(result.content[0].text)


def _signals(workspace: str) -> str:
    return Path(workspace, "intelligence", "SIGNALS.md").read_text(encoding="utf-8")


def test_the_schema_lists_operation_id_on_the_proposal_doors_only_when_on(ws: str) -> None:
    from mind_mem.mcp.server import mcp

    with workspace_env(ws):
        on = {t.name: t.parameters for t in asyncio.run(mcp.list_tools())}
    set_flag(ws, False)
    with workspace_env(ws):
        off = {t.name: t.parameters for t in asyncio.run(mcp.list_tools())}
    for tool in ("propose_update", "propose_slot_update", "propose_edge"):
        assert "operation_id" in on[tool]["properties"]
        assert "operation_id" not in off[tool]["properties"]
    assert "operation_id" not in on["recall"]["properties"]


def test_an_exact_replay_returns_the_first_answer_and_stages_once(ws: str) -> None:
    first = _call(ws, "propose_update", {**ARGS, "operation_id": "op-1"})
    assert first["status"] == "proposed"
    after_first = _signals(ws)
    again = _call(ws, "propose_update", {**ARGS, "operation_id": "op-1"})
    assert again == first
    assert _signals(ws) == after_first
    assert _signals(ws).count("Cache invoices for an hour.") == 1


def test_the_same_id_with_another_payload_is_a_conflict(ws: str) -> None:
    _call(ws, "propose_update", {**ARGS, "operation_id": "op-2"})
    before = _signals(ws)
    clash = _call(ws, "propose_update", {**ARGS, "statement": "Cache invoices for a day.", "operation_id": "op-2"})
    assert "already used with a different payload" in clash["error"]
    assert _signals(ws) == before


def test_a_rejected_proposal_returns_that_outcome(ws: str) -> None:
    staged = _call(
        ws, "propose_update", {**ARGS, "statement": "Use MySQL for the billing ledger.", "supersedes": D1, "operation_id": "op-3"}
    )
    assert staged["status"] == "staged", staged
    _call(ws, "reject_proposal", {"proposal_id": staged["proposal_id"], "reason": "kept the current ledger store"})
    replay = _call(
        ws, "propose_update", {**ARGS, "statement": "Use MySQL for the billing ledger.", "supersedes": D1, "operation_id": "op-3"}
    )
    assert replay == {
        "_schema_version": "1.0",
        "operation_id": "op-3",
        "proposal_id": staged["proposal_id"],
        "status": "rejected",
        "replay": True,
    }


def test_an_edge_proposal_is_retry_safe_and_a_rejected_one_says_so(ws: str) -> None:
    args = {"subject": D1, "predicate": "depends_on", "object": "D-20261201-002", "source_block_id": D1, "operation_id": "edge-1"}
    first = _call(ws, "propose_edge", args)
    assert _call(ws, "propose_edge", args) == first
    _call(ws, "reject_edge", {"proposal_id": first["proposal_id"]})
    assert _call(ws, "propose_edge", args)["status"] == "rejected"


def test_a_refusal_is_not_recorded_so_a_fixed_retry_runs(ws: str) -> None:
    refused = _call(ws, "propose_update", {**ARGS, "rationale": "short", "operation_id": "op-4"})
    assert "rationale" in refused["error"]
    fixed = _call(ws, "propose_update", {**ARGS, "operation_id": "op-4"})
    assert fixed["status"] == "proposed"


def test_a_malformed_operation_id_is_refused(ws: str) -> None:
    before = tree_digest(ws)
    body = _call(ws, "propose_update", {**ARGS, "operation_id": "bad id with spaces"})
    assert "operation_id must be" in body["error"]
    assert tree_digest(ws) == before


class _FrozenClock(datetime.datetime):
    """``now()`` at one instant, so two workspaces stamp the same ``Captured:`` second."""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return cls(2026, 12, 1, 12, 0, 0, tzinfo=tz) if tz else cls(2026, 12, 1, 12, 0, 0)


def test_off_operation_id_is_refused_and_a_plain_call_is_unchanged(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datetime, "datetime", _FrozenClock)
    set_flag(ws, False)
    with pytest.raises(Exception, match="operation_id"):
        _call(ws, "propose_update", {**ARGS, "operation_id": "op-5"})
    plain = _call(ws, "propose_update", ARGS)
    other = make_workspace(tmp_path / "other", enabled=False)
    assert plain == _call(other, "propose_update", ARGS)
    assert not Path(ws, "memory", "operation_ids.jsonl").exists()
