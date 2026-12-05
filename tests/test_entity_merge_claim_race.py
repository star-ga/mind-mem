# Copyright 2026 STARGA, Inc.
"""Processes that stage one entity-merge pair at once: one record, and every other caller is told why.

Each call opens its own graph, as each MCP call does, so the instance lock
cannot order them. The store's primary key decides: one caller creates the
row, a caller with the same rationale is told ``duplicate``, and a caller
with another rationale is refused with a reason. No caller gets a success
reply that carries another writer's rationale.
"""

from __future__ import annotations

import json
import multiprocessing

import pytest
from _write_workers import entity_merge_worker

from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.tools.graph import graph_add_edge, propose_entity_merge

_WRITERS = 8


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    path = tmp_path / "ws"
    (path / "decisions").mkdir(parents=True)
    (path / "decisions" / "DECISIONS.md").write_text("# decisions\n", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(path))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    return str(path)


@pytest.fixture
def graph(workspace):
    return default_db_path(workspace)


def _race(path: str, rationales: list[str]) -> list[tuple[str, str, str]]:
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        barrier = manager.Barrier(len(rationales))
        with ctx.Pool(len(rationales)) as pool:
            return pool.map(entity_merge_worker, [(path, text, barrier) for text in rationales])


def test_processes_sending_other_rationales_at_once_store_one_and_refuse_the_rest(graph) -> None:
    rationales = [f"merge reason number {i} from writer {i}" for i in range(_WRITERS)]
    results = _race(graph, rationales)
    created = [r for r in results if r[0] == "created"]
    assert len(created) == 1, results
    assert all(r[0] == "refused" and "another rationale" in r[2] for r in results if r[0] != "created"), results
    with KnowledgeGraph(graph) as kg:
        stored = kg.list_entity_merge_proposals()
    assert [p.rationale for p in stored] == [created[0][1]]


def test_processes_sending_one_rationale_at_once_create_one_and_the_rest_say_duplicate(graph) -> None:
    results = _race(graph, ["one merge reason for all writers"] * _WRITERS)
    assert sorted(r[0] for r in results) == ["created"] + ["duplicate"] * (_WRITERS - 1), results
    with KnowledgeGraph(graph) as kg:
        assert len(kg.list_entity_merge_proposals()) == 1


def test_the_merge_door_reply_carries_the_verified_id_and_record_digest(workspace) -> None:
    reply = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
    assert reply["verified"] is True and len(reply["record_digest"]) == 16 and reply["proposal_id"].startswith("EMP-")
    with KnowledgeGraph(default_db_path(workspace)) as kg:
        assert kg.get_entity_merge_proposal(reply["proposal_id"]).rationale == "same record by review"


def _claim(graph: str, monkeypatch, read_back) -> None:
    from mind_mem.entity_merge_claim import claim_entity_merge

    real = KnowledgeGraph.get_entity_merge_proposal
    monkeypatch.setattr(KnowledgeGraph, "get_entity_merge_proposal", lambda self, pid: read_back(real(self, pid)))
    with KnowledgeGraph(graph) as kg:
        claim_entity_merge(kg, "winner", "loser", "same record by review", {})


def test_a_read_back_that_finds_no_row_raises_a_verification_error(graph, monkeypatch) -> None:
    from mind_mem.block_create import WriteVerificationError

    with pytest.raises(WriteVerificationError, match="is not in the store"):
        _claim(graph, monkeypatch, lambda found: None)


def test_a_read_back_that_holds_another_rationale_on_a_created_row_raises_a_verification_error(graph, monkeypatch) -> None:
    from mind_mem.block_create import WriteVerificationError

    def other_rationale(found):
        return type(found)(**{**found.__dict__, "rationale": "another text stored by someone"})

    with pytest.raises(WriteVerificationError):
        _claim(graph, monkeypatch, other_rationale)
