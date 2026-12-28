# Copyright 2026 STARGA, Inc.
"""Every door the 5.0.4 branch routes reads its record back through one helper.

Each test gives a door a store (or a file) that keeps other text than the
door wrote. The door must fail loudly with ``WriteVerificationError``; it
never reports success for a record that is not what it wrote. The MCP doors
also carry the verified id and the record digest in their reply.
"""

from __future__ import annotations

import os

import pytest

from mind_mem import storage
from mind_mem.block_create import WriteVerificationError, land_batch, verify_text_block
from mind_mem.block_parser import parse_file
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init


class _Tampering:
    """A store that keeps another Statement than the one written."""

    def __init__(self, store):
        self._store = store

    def get_by_id(self, block_id):
        found = self._store.get_by_id(block_id)
        return None if found is None else {**found, "Statement": "text the writer never sent"}

    def __getattr__(self, name):
        return getattr(self._store, name)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


def _tamper(monkeypatch):
    real = storage.get_block_store
    monkeypatch.setattr(storage, "get_block_store", lambda ws: _Tampering(real(ws)))


def test_land_batch_reads_each_block_back(workspace) -> None:
    store = _Tampering(storage.get_block_store(workspace))
    block = {"_id": "D-20261204-001", "Statement": "sent", "Status": "active", "Type": "decision"}
    with pytest.raises(WriteVerificationError):
        land_batch(store, [block], lambda pending: [(b, b) for b in pending], lambda ids: get_gate(workspace).admit_proposal("P", "[]"))


def test_an_apply_reads_its_new_decision_back(workspace) -> None:
    from mind_mem.apply_create import create_new_blocks

    store = _Tampering(storage.get_block_store(workspace))
    with get_gate(workspace).admit_proposal(proposal_id="P-1", content="[]", actor="test"):
        with pytest.raises(WriteVerificationError):
            create_new_blocks(store, [{"_id": "D-20261204-001", "Statement": "sent", "Status": "active"}], "append_block")


def test_the_inbox_reads_its_drop_back(workspace, tmp_path, monkeypatch) -> None:
    from mind_mem import inbox

    _tamper(monkeypatch)
    drop = tmp_path / "notes.txt"
    drop.write_text("Alpha notes.", encoding="utf-8")
    with pytest.raises(WriteVerificationError):
        inbox.ingest_text_file(workspace, str(drop))


def test_the_dream_cycle_reads_its_entity_back(workspace, monkeypatch) -> None:
    from mind_mem.dream_cycle import EntityProposal, _create_entity_block

    _tamper(monkeypatch)
    with pytest.raises(WriteVerificationError):
        _create_entity_block(workspace, EntityProposal("person", "alice", "p", "Alice said so.", "log.md"))


def test_migrate_store_reports_a_row_that_reads_back_wrong(workspace) -> None:
    from mind_mem.migrate_copy import copy_blocks

    store = _Tampering(storage.get_block_store(workspace))
    with get_gate(workspace).admit_proposal(proposal_id="P-1", content="[]", actor="test"):
        result = copy_blocks(store, [{"_id": "D-20261204-001", "Statement": "sent", "Status": "active"}])
    assert result.written == [] and result.errors and "read-after-write" in result.errors[0]["error"]


def test_the_edge_reply_compares_the_stored_row(workspace) -> None:
    from mind_mem.edge_proposal_claim import edge_reply
    from mind_mem.knowledge_graph import EdgeProposal, Predicate

    stored = EdgeProposal("EP-1", "A", Predicate.SUPPORTS, "B", "s1", confidence=0.5)
    reply = edge_reply(stored, True, subject="A", predicate="supports", object="B", confidence=0.5)
    assert reply["verified"] is True and len(reply["record_digest"]) == 16 and reply["proposal_id"] == "EP-1"
    with pytest.raises(WriteVerificationError):
        edge_reply(stored, True, subject="A", predicate="supports", object="B", confidence=0.9)


def test_the_entity_merge_claim_reads_its_row_back(workspace, monkeypatch) -> None:
    import json

    from mind_mem.entity_merge_claim import claim_entity_merge
    from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
    from mind_mem.mcp.tools.graph import graph_add_edge

    monkeypatch.setenv("MIND_MEM_WORKSPACE", workspace)
    assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    real = KnowledgeGraph.get_entity_merge_proposal

    def other_text(self, proposal_id):
        found = real(self, proposal_id)
        return None if found is None else type(found)(**{**found.__dict__, "winner_id": "someone-else"})

    monkeypatch.setattr(KnowledgeGraph, "get_entity_merge_proposal", other_text)
    with KnowledgeGraph(default_db_path(workspace)) as kg, pytest.raises(WriteVerificationError):
        claim_entity_merge(kg, "winner", "loser", "same record by review", {})


def test_a_trajectory_is_read_back_from_its_file(workspace, monkeypatch) -> None:
    from datetime import date

    from mind_mem import trajectory
    from mind_mem.trajectory_claim import write_claiming_id

    monkeypatch.setattr(trajectory, "parse_trajectory_md", lambda text: {"_id": "x", "Task": "another task"})
    with pytest.raises(WriteVerificationError):
        write_claiming_id(workspace, date(2026, 12, 4), {"task": "Deploy", "outcome": "success"}, {})


def test_a_file_block_is_read_back_and_a_second_holder_of_its_id_fails(tmp_path) -> None:
    path = tmp_path / "S.md"
    block = "[SESS-20261204-001]\nStatement: One session.\nStatus: active\n"
    path.write_text(block, encoding="utf-8")
    assert len(verify_text_block(str(path), block, read=parse_file)) == 16
    path.write_text(block + "\n---\n\n[SESS-20261204-001]\nStatement: Another session.\n", encoding="utf-8")
    with pytest.raises(WriteVerificationError, match="held by 2 blocks"):
        verify_text_block(str(path), block, read=parse_file)
    path.write_text("[SESS-20261204-001]\nStatement: Other text.\nStatus: active\n", encoding="utf-8")
    with pytest.raises(WriteVerificationError):
        verify_text_block(str(path), block, read=parse_file)


def test_the_apply_door_reply_names_each_new_record_with_its_digest(workspace) -> None:
    import json

    import mind_mem.mcp.tools.governance as gov
    from mind_mem.apply_engine import stage_supersede_decision
    from mind_mem.governance_gate import config_path_for
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.spec_binding import SpecBindingManager

    config = config_path_for(workspace)
    with open(config, encoding="utf-8") as handle:
        data = json.load(handle)
    with open(config, "w", encoding="utf-8") as handle:
        json.dump({**data, "governance_mode": "propose"}, handle, indent=2)
    SpecBindingManager(config).rebind(config)
    seed = {"_id": "D-20261201-001", "Statement": "The alpha service uses plan 1.", "Date": "2026-12-01", "Status": "active"}
    with get_gate(workspace).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
        extra = {"Type": "decision", "Scope": "global", "Rationale": "seed", "Supersedes": "none", "Tags": "seed", "Sources": ["seed"]}
        storage.get_block_store(workspace).write_block({**seed, **extra})
    statement = "The alpha service now uses plan nine."
    proposal = stage_supersede_decision(workspace, target="D-20261201-001", statement=statement, rationale="alpha rationale", tags=["x"])
    with use_workspace(workspace):
        reply = json.loads(gov.approve_apply(proposal["ProposalId"], dry_run=False))
    assert reply["status"] == "applied", reply.get("message")
    [record] = reply["verified_records"]
    assert record["block_id"].startswith("D-") and len(record["record_digest"]) == 16 and record["verified"] is True


def test_the_dream_repair_reply_names_the_entity_with_its_record_digest(workspace) -> None:
    from mind_mem.block_create import block_digest
    from mind_mem.dream_cycle import DreamCycleReport, EntityProposal, pass_auto_repair

    found = EntityProposal("person", "alice", "p", "Alice.", "log.md")
    report = DreamCycleReport(timestamp="t", workspace=workspace, entity_proposals=(found,))
    [action] = [a for a in pass_auto_repair(workspace, report) if a.action_type == "entity_created"]
    digest = block_digest(storage.get_block_store(workspace).get_by_id("PER-alice"))
    assert action.target == "PER-alice" and f"record digest {digest}" in action.detail


def test_a_staged_supersede_reply_carries_the_verified_id_and_digest(workspace) -> None:
    import json

    import mind_mem.mcp.tools.governance as gov
    from mind_mem.mcp.infra.workspace import use_workspace

    seed = {"_id": "D-20261201-001", "Statement": "The alpha service uses plan 1.", "Date": "2026-12-01", "Status": "active"}
    with get_gate(workspace).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
        storage.get_block_store(workspace).write_block({**seed, "Type": "decision", "Rationale": "seed"})
    with use_workspace(workspace):
        raw = gov.propose_update(block_type="decision", statement="Plan nine now.", rationale="r" * 12, supersedes="D-20261201-001")
    reply = json.loads(raw)
    assert reply["status"] == "staged" and reply["verified"] is True and len(reply["record_digest"]) == 16, reply
