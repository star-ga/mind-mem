"""Separation of duties on the graph doors: a proposer never approves its own proposal.

``propose_edge`` and ``propose_entity_merge`` stamp ``metadata.proposer``
from the authenticated principal; a relation signal carries ``ProposedBy``
from the proposal sink. ``approve_edge``, ``approve_entity_merge`` and
``approve_relation_signals`` refuse an approver equal to that stamp,
before any write.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from mind_mem.audit_context import bind_current_agent
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools.graph import approve_edge, approve_entity_merge, graph_add_edge, propose_edge, propose_entity_merge

CLAIM = ("starga", "depends_on", "mindc")
BLOCK_A, BLOCK_B = "D-20261212-401", "D-20261212-402"


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    workspace = tmp_path / "workspace"
    (workspace / "decisions").mkdir(parents=True)
    (workspace / "decisions" / "DECISIONS.md").write_text("# decisions\n", encoding="utf-8")
    every = ["shared", "agents", "decisions", "tasks", "entities", "intelligence", "memory"]
    grants = {"namespaces": every, "read": every, "write": every}
    agents = {name: grants for name in ("alice", "carol")}
    (workspace / "mind-mem-acl.json").write_text(json.dumps({"default_policy": "deny", "agents": agents}), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(workspace))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    with use_workspace(str(workspace)):
        yield str(workspace)


def _edges(ws: str) -> list[tuple[str, ...]]:
    with KnowledgeGraph(default_db_path(ws)) as kg:
        return [tuple(row) for row in kg._conn.execute("SELECT subject, predicate, object, source_block_id FROM edges ORDER BY 1, 2, 3, 4")]


def _sources(ws: str) -> int:
    with KnowledgeGraph(default_db_path(ws)) as kg:
        return kg.corroboration_of(*CLAIM).sources


class TestApproveEdge:
    def test_the_proposer_cannot_approve_its_own_edge(self, ws: str) -> None:
        """Review reproduction: alice proposes, then approves as alice."""
        with bind_current_agent("alice"):
            pid = json.loads(propose_edge("STARGA", "supports", "MIND", BLOCK_A, 0.8))["proposal_id"]
            before = _edges(ws)
            out = json.loads(approve_edge(pid))
        assert "Self-approval refused: alice proposed" in out["error"] and "approved" not in out
        assert _edges(ws) == before
        with bind_current_agent("carol"):
            assert json.loads(approve_edge(pid))["approved"] == pid

    def test_an_unidentified_caller_cannot_approve_an_unstamped_edge(self, ws: str) -> None:
        pid = json.loads(propose_edge("STARGA", "supports", "MIND", BLOCK_A, 0.8))["proposal_id"]
        out = json.loads(approve_edge(pid))
        assert "blank (unattributed)" in out["error"]
        with bind_current_agent("carol"):
            assert json.loads(approve_edge(pid))["approved"] == pid

    def test_a_self_approved_derivation_never_reaches_the_lineage_rule(self, ws: str) -> None:
        for block in (BLOCK_A, BLOCK_B):
            assert "error" not in json.loads(graph_add_edge(*CLAIM, block, 0.6))
        assert _sources(ws) == 2
        with bind_current_agent("alice"):
            pid = json.loads(propose_edge(BLOCK_B, "derived_from", BLOCK_A, BLOCK_B, 1.0))["proposal_id"]
            assert "Self-approval refused" in json.loads(approve_edge(pid))["error"]
        assert _sources(ws) == 2  # the refused derivation does not merge the two sources
        with bind_current_agent("carol"):
            assert json.loads(approve_edge(pid))["approved"] == pid
        assert _sources(ws) == 1  # positive control: an approved derivation does

    def test_the_tool_hands_the_bound_caller_to_the_store(self, ws: str) -> None:
        """Called in process with no transport marker, the store still approves as the bound caller."""
        pid = json.loads(propose_edge("STARGA", "supports", "MIND", BLOCK_A, 0.8))["proposal_id"]
        with bind_current_agent("carol"):
            assert json.loads(approve_edge.__wrapped__(pid))["approved"] == pid


class TestApproveEntityMerge:
    def _seed(self, ws: str) -> None:
        assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
        assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))

    def test_the_proposer_cannot_approve_its_own_merge(self, ws: str) -> None:
        self._seed(ws)
        with bind_current_agent("alice"):
            staged = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
            before = _edges(ws)
            out = json.loads(approve_entity_merge(staged["proposal_id"]))
        assert "Self-approval refused: alice proposed" in out["error"]
        assert _edges(ws) == before
        with bind_current_agent("carol"):
            assert json.loads(approve_entity_merge(staged["proposal_id"]))["status"] == "applied"

    def test_the_tool_hands_the_bound_caller_to_the_store(self, ws: str) -> None:
        self._seed(ws)
        staged = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
        with bind_current_agent("carol"):
            assert json.loads(approve_entity_merge.__wrapped__(staged["proposal_id"]))["status"] == "applied"


class TestApproveRelationSignals:
    def test_the_stager_cannot_approve_its_own_signal(self, ws: str) -> None:
        from mind_mem.graph_ingest import RelationTriple, approve_relation_signals, pending_relation_signals, stage_relation_signals
        from mind_mem.init_workspace import init

        init(ws)
        with bind_current_agent("alice"):
            assert stage_relation_signals(ws, [RelationTriple("STARGA", "supports", "MIND", BLOCK_A, 0.8)]) == 1
            sig = pending_relation_signals(ws)[0]["signal_id"]
            own = approve_relation_signals(ws, [sig])  # the default approver is the bound caller
        assert own["applied"] == [] and "Self-approval refused: alice proposed" in own["errors"][sig]
        assert _edges(ws) == []
        assert approve_relation_signals(ws, [sig], approver="Alice")["applied"] == []
        assert approve_relation_signals(ws, [sig], approver="carol")["applied"] == [sig]

    def test_an_unbound_stage_is_approved_by_the_local_operator(self, ws: str) -> None:
        from mind_mem.graph_ingest import RelationTriple, approve_relation_signals, pending_relation_signals, stage_relation_signals
        from mind_mem.init_workspace import init

        init(ws)
        stage_relation_signals(ws, [RelationTriple("STARGA", "supports", "MIND", BLOCK_A, 0.8)])
        sig = pending_relation_signals(ws)[0]["signal_id"]
        assert approve_relation_signals(ws, [sig], approver="")["applied"] == []  # blank approves no blank proposal
        assert approve_relation_signals(ws, [sig])["applied"] == [sig]
