# Copyright 2026 STARGA, Inc.
"""A retried edge proposal is one record that says so; changed content is never dropped.

The same edge tuple sent twice with the same confidence and validity window
stores ONE proposal and the second reply says ``duplicate``. The same tuple
with another confidence or window is a second proposal under its own id, and
sending that again is again a retry.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import pytest

from mind_mem.knowledge_graph import KnowledgeGraph, Predicate
from mind_mem.mcp.tools.graph import propose_edge

_SPAWN = multiprocessing.get_context("spawn")


@pytest.fixture
def kg(tmp_path):
    with KnowledgeGraph(str(tmp_path / "kg.db")) as graph:
        yield graph


def _stage(kg: KnowledgeGraph, confidence: float = 0.4, **extra):
    return kg.propose_edge_ex("A", Predicate.SUPPORTS, "B", source_block_id="s1", confidence=confidence, **extra)


def test_the_same_edge_proposal_sent_twice_is_one_record_and_says_so(kg) -> None:
    first, created = _stage(kg)
    again, created_again = _stage(kg)
    assert created and not created_again
    assert again.proposal_id == first.proposal_id
    assert len(kg.list_edge_proposals()) == 1


def test_a_retry_with_another_confidence_is_a_second_record_with_its_own_content(kg) -> None:
    first, _ = _stage(kg, 0.4)
    second, created = _stage(kg, 0.9)
    assert created and second.proposal_id != first.proposal_id
    assert (first.confidence, second.confidence) == (0.4, 0.9)
    assert kg.get_edge_proposal(first.proposal_id).confidence == 0.4  # the first record is untouched
    assert _stage(kg, 0.9)[1] is False  # and the changed content, sent again, is a retry
    assert len(kg.list_edge_proposals()) == 2


def test_a_retry_with_another_validity_window_is_a_second_record(kg) -> None:
    first, _ = _stage(kg)
    second, created = _stage(kg, valid_from="2026-01-01T00:00:00Z")
    assert created and second.proposal_id != first.proposal_id and second.valid_from == "2026-01-01T00:00:00Z"


def test_a_decided_proposal_keeps_its_status_when_the_same_content_is_sent_again(kg) -> None:
    first, _ = _stage(kg)
    kg.reject_edge(first.proposal_id)
    again, created = _stage(kg)
    assert not created and again.status == "rejected"


def test_propose_edge_returns_the_proposal_alone(kg) -> None:
    assert kg.propose_edge("A", Predicate.SUPPORTS, "B", source_block_id="s1").proposal_id == _stage(kg, 1.0)[0].proposal_id


def _send(args: tuple[str, float]) -> str:
    path, confidence = args
    with KnowledgeGraph(path) as graph:
        proposal, created = graph.propose_edge_ex("A", Predicate.SUPPORTS, "B", source_block_id="s1", confidence=confidence)
    return f"{proposal.proposal_id}:{created}"


def test_processes_sending_one_edge_proposal_at_once_create_one_record(tmp_path) -> None:
    path = str(tmp_path / "kg.db")
    KnowledgeGraph(path).close()
    with ProcessPoolExecutor(max_workers=4, mp_context=_SPAWN) as pool:
        replies = list(pool.map(_send, [(path, 0.4)] * 8))
    assert len({r.split(":")[0] for r in replies}) == 1
    assert sum(r.endswith("True") for r in replies) == 1
    with KnowledgeGraph(path) as graph:
        assert len(graph.list_edge_proposals()) == 1


@pytest.fixture
def ws(tmp_path, monkeypatch):
    d = tmp_path / "ws"
    (d / "decisions").mkdir(parents=True)
    (d / "decisions" / "DECISIONS.md").write_text("# DECISIONS\n", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(d))
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    monkeypatch.delenv("MIND_MEM_SCOPE", raising=False)
    return str(d)


def test_the_mcp_reply_says_duplicate_for_a_retry_and_not_for_changed_content(ws) -> None:
    first = json.loads(propose_edge("A", "supports", "B", "s1", 0.4))
    retry = json.loads(propose_edge("A", "supports", "B", "s1", 0.4))
    changed = json.loads(propose_edge("A", "supports", "B", "s1", 0.9))
    assert "duplicate" not in first and "duplicate" not in changed
    assert retry["duplicate"] is True and retry["proposal_id"] == first["proposal_id"]
    assert changed["proposal_id"] != first["proposal_id"] and changed["confidence"] == 0.9
