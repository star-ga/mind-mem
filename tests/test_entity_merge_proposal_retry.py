# Copyright 2026 STARGA, Inc.
"""An entity-merge pair has one proposal: a retry says so, a changed rationale is refused by name."""

from __future__ import annotations

import json

import pytest

from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.tools.graph import graph_add_edge, propose_entity_merge


@pytest.fixture
def ws(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "decisions").mkdir(parents=True)
    (workspace / "decisions" / "DECISIONS.md").write_text("# decisions\n", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(workspace))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    monkeypatch.delenv("MIND_MEM_SCOPE", raising=False)
    return str(workspace)


def test_a_merge_proposal_sent_twice_is_one_record_and_the_second_reply_says_so(ws):
    first = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
    retry = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
    assert "duplicate" not in first
    assert retry["duplicate"] is True and retry["proposal_id"] == first["proposal_id"]
    with KnowledgeGraph(default_db_path(ws)) as kg:
        assert len(kg.list_entity_merge_proposals()) == 1


def test_a_merge_proposal_resent_with_another_rationale_is_refused_not_dropped(ws):
    first = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
    changed = json.loads(propose_entity_merge("winner", "loser", "a different rationale entirely"))
    assert "another rationale" in changed["error"] and first["proposal_id"] in changed["error"]
    with KnowledgeGraph(default_db_path(ws)) as kg:
        assert [p.rationale for p in kg.list_entity_merge_proposals()] == ["same record by review"]
