# Copyright 2026 STARGA, Inc.
"""Sighting counts (``v4.agent_ergonomics``): a re-observed statement is counted, not staged again.

Every test enters through the served MCP door (``propose_update``).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, set_flag, workspace_env

os.environ.setdefault("HF_HUB_OFFLINE", "1")

D1 = "D-20261201-001"
QUARANTINED = "D-20261201-003"
ARGS = {"block_type": "decision", "rationale": "seen again in the billing review"}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return make_workspace(tmp_path)


def _call(workspace: str, args: dict) -> dict:
    from mind_mem.mcp.server import mcp

    with workspace_env(workspace):
        result = asyncio.run(mcp.call_tool("propose_update", args))
    return json.loads(result.content[0].text)


def _read(workspace: str, *parts: str) -> str:
    path = Path(workspace, *parts)
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _sightings(workspace: str) -> dict:
    text = _read(workspace, "memory", "sightings.json")
    return json.loads(text) if text else {}


def _verify_rows(workspace: str, block_id: str) -> list:
    from mind_mem.evidence_objects import EvidenceAction
    from mind_mem.governance_gate import get_gate

    rows = get_gate(workspace).evidence.get_evidence_for_block(block_id)
    return [row for row in rows if row.action == EvidenceAction.VERIFY and row.metadata.get("verify_kind") == "sighting"]


def test_a_restated_active_block_is_sighted_and_nothing_is_staged(ws: str) -> None:
    signals, decisions = _read(ws, "intelligence", "SIGNALS.md"), _read(ws, "decisions", "DECISIONS.md")
    first = _call(ws, {**ARGS, "statement": "use postgresql for the  billing ledger.", "actor_id": "agent-a"})
    second = _call(ws, {**ARGS, "statement": "Use PostgreSQL for the billing ledger.", "actor_id": "agent-b"})
    assert first["status"] == second["status"] == "sighted"
    assert (first["block_id"], first["written"], first["staged"]) == (D1, 0, 0)
    assert second["seen_count"] == 2
    assert _read(ws, "intelligence", "SIGNALS.md") == signals
    assert _read(ws, "decisions", "DECISIONS.md") == decisions
    row = _sightings(ws)[D1]
    assert row["seen_count"] == 2 and row["agents"] == ["agent-a", "agent-b"]
    assert row["last_seen_at"].endswith("+00:00")


def test_each_sighting_is_a_verify_record_in_the_evidence_chain(ws: str) -> None:
    from mind_mem.governance_gate import get_gate

    _call(ws, {**ARGS, "statement": "Use PostgreSQL for the billing ledger.", "actor_id": "agent-a"})
    _call(ws, {**ARGS, "statement": "Use PostgreSQL for the billing ledger.", "session_id": "s-9"})
    rows = _verify_rows(ws, D1)
    assert [r.metadata["seen_count"] for r in rows] == [1, 2]
    assert [r.actor for r in rows] == ["agent-a", "s-9"]
    ok, problems = get_gate(ws).evidence.verify_chain()
    assert ok, problems


def test_a_new_statement_is_still_proposed(ws: str) -> None:
    answer = _call(ws, {**ARGS, "statement": "Archive ledger rows after seven years."})
    assert answer["status"] == "proposed"
    assert "Archive ledger rows after seven years." in _read(ws, "intelligence", "SIGNALS.md")
    assert _sightings(ws) == {}


def test_a_quarantined_block_is_never_sighted(ws: str) -> None:
    answer = _call(ws, {**ARGS, "statement": "Quarantined import says drop the ledger."})
    assert answer["status"] != "sighted"
    assert QUARANTINED not in _sightings(ws)
    assert _verify_rows(ws, QUARANTINED) == []


def test_a_correction_that_names_supersedes_is_not_a_sighting(ws: str) -> None:
    answer = _call(ws, {**ARGS, "statement": "Use PostgreSQL for the billing ledger.", "supersedes": D1})
    assert answer["status"] != "sighted"
    assert _sightings(ws) == {}


def test_a_caller_who_may_not_propose_cannot_record_a_sighting(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    from mind_mem.mcp.server import mcp

    with workspace_env(ws):
        result = asyncio.run(mcp.call_tool("propose_update", {**ARGS, "statement": "Use PostgreSQL for the billing ledger."}))
    assert "sighted" not in result.content[0].text
    assert _sightings(ws) == {}
    assert _verify_rows(ws, D1) == []


def test_off_a_restated_statement_takes_the_ordinary_path(ws: str) -> None:
    set_flag(ws, False)
    answer = _call(ws, {**ARGS, "statement": "Use PostgreSQL for the billing ledger."})
    assert answer["status"] != "sighted"
    assert not Path(ws, "memory", "sightings.json").exists()
    assert _verify_rows(ws, D1) == []
