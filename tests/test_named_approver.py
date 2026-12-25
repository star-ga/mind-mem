"""An approval needs a named approver.

A blank approver has no name, so it cannot show that it is not the
proposer. Regression: a credential holder staged a proposal over an
authenticated transport (stamp ``mind-mem-admin``) and approved it over
stdio MCP as the blank identity, and the proposal was applied. Every door
now refuses a blank approver for every record; ``mm review`` (the operator
door, which names the local operator) still approves the same proposal.
A blank ACL ``agent_id`` names nobody, so it never replaces the identity a
transport bound.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterator

import pytest
import test_staging_doors_stamp as stamp_tests

import mind_mem.approval_identity as ai
from mind_mem.apply_engine import apply_proposal, find_proposal
from mind_mem.audit_context import bind_current_agent
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path

ws = stamp_tests.ws  # the shared staging workspace fixture (bound proposer "alice" has every grant)
TARGET = stamp_tests.TARGET
BLANKS = ["", "   ", "anonymous", " Anonymous "]
UNNAMED = "Unnamed approver refused"


@pytest.fixture
def operator(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(ai.getpass, "getuser", lambda: "op-local")
    yield "op-local"


# --- the rule ---


@pytest.mark.parametrize("blank", BLANKS)
@pytest.mark.parametrize("stamp", ["alice", "mind-mem-admin", "anonymous"])
def test_a_blank_approver_is_refused_for_every_record(blank: str, stamp: str) -> None:
    refusal = ai.approval_refusal({"ProposedBy": stamp}, blank, "P-1")
    assert refusal and ("Self-approval refused" in refusal if stamp == "anonymous" else UNNAMED in refusal), refusal
    assert ai.graph_approval_refusal({"proposer": stamp}, blank, "P-1")
    with pytest.raises(PermissionError):
        ai.require_approval({"ProposedBy": stamp}, blank, "P-1")


@pytest.mark.parametrize("blank", BLANKS)
def test_a_blank_door_is_no_door_and_a_blank_approver_approves_no_legacy_record(blank: str) -> None:
    with ai.approving_as(blank) as door:
        assert door == "" and "Unstamped proposal refused" in str(ai.approval_refusal({}, blank, "P-1"))
        with bind_current_agent("carol"):
            assert ai.bound_identity() == "carol"  # a blank door does not replace the bound identity
    with ai.approving_as("op-door"):
        assert "refused" in str(ai.approval_refusal({}, blank, "P-1"))
        assert ai.approval_refusal({}, "op-door", "P-1") is None  # control: the named door approves a legacy record


def test_control_a_named_approver_approves_a_named_or_blank_stamp() -> None:
    assert ai.approval_refusal({"ProposedBy": "alice"}, "bob", "P-1") is None
    assert ai.approval_refusal({"ProposedBy": "anonymous"}, "bob", "P-1") is None


# --- a blank ACL agent_id never unbinds the bound approver ---


@pytest.mark.parametrize("agent_id", [None, "", "   "])
def test_a_blank_acl_agent_id_names_nobody(operator: str, agent_id: Any) -> None:
    assert ai.resolve_approver(None, agent_id) == operator
    with bind_current_agent("carol"):
        assert ai.resolve_approver(None, agent_id) == "carol"
    assert ai.resolve_approver(None, " dave ") == "dave"  # control: a named agent_id is the approver


@pytest.mark.parametrize("agent_id", ["", "   "])
def test_a_bound_proposer_with_a_blank_acl_agent_id_is_still_the_proposer(ws: str, agent_id: str) -> None:
    with bind_current_agent("alice"):
        pid = json.loads(stamp_tests._supersede())["proposal_id"]
        ok, message = apply_proposal(ws, pid, dry_run=False, agent_id=agent_id)
    assert ok is False and "Self-approval refused: alice" in message, message
    assert find_proposal(ws, pid)[0]["Status"] == "staged"


# --- every approval door of the walk refuses an unnamed caller (stdio: nothing bound) ---


def _snapshot(ws: str) -> tuple[bytes, list[Any]]:
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "rb") as handle:
        corpus = handle.read()
    with KnowledgeGraph(default_db_path(ws)) as kg:
        edges = sorted(repr(tuple(row)) for row in kg._conn.execute("SELECT * FROM edges").fetchall())
    return corpus, edges


def _named_supersede() -> str:
    with bind_current_agent("alice"):
        return str(json.loads(stamp_tests._supersede())["proposal_id"])


def _door_approve_apply(pid: str) -> str:
    from mind_mem.mcp.tools.governance import approve_apply

    return str(approve_apply(pid, dry_run=False))


def _door_staged_change(pid: str) -> str:
    from mind_mem.mcp.tools.public import staged_change

    return str(staged_change("approve", proposal_id=pid, dry_run=False))


def _named_edge() -> str:
    from mind_mem.mcp.tools.graph import propose_edge

    with bind_current_agent("alice"):
        return str(json.loads(propose_edge("STARGA", "supports", "MIND", "D-20261212-401", 0.8))["proposal_id"])


def _named_merge() -> str:
    from mind_mem.mcp.tools.graph import graph_add_edge, propose_entity_merge

    assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    with bind_current_agent("alice"):
        return str(json.loads(propose_entity_merge("winner", "loser", "same record by review"))["proposal_id"])


def _door_approve_edge(pid: str) -> str:
    from mind_mem.mcp.tools.graph import approve_edge

    return str(approve_edge(pid))


def _door_approve_entity_merge(pid: str) -> str:
    from mind_mem.mcp.tools.graph import approve_entity_merge

    return str(approve_entity_merge(pid))


#: Each approval door of the walk: (stage a proposal as "alice", approve it as the caller).
DOORS: dict[str, tuple[Callable[[], str], Callable[[str], str]]] = {
    "approve_apply": (_named_supersede, _door_approve_apply),
    "staged_change": (_named_supersede, _door_staged_change),
    "approve_edge": (_named_edge, _door_approve_edge),
    "approve_entity_merge": (_named_merge, _door_approve_entity_merge),
}


def test_every_approval_door_of_the_walk_is_driven() -> None:
    assert set(DOORS) == set(stamp_tests.APPROVERS)


@pytest.mark.parametrize("door", sorted(DOORS))
def test_an_unnamed_stdio_caller_cannot_approve_a_named_proposal(ws: str, door: str) -> None:
    stage, approve = DOORS[door]
    pid = stage()
    before = _snapshot(ws)
    reply = approve(pid)
    assert UNNAMED in reply and '"applied"' not in reply, reply
    assert _snapshot(ws) == before
    path = os.path.join(ws, "mind-mem-acl.json")
    with open(path, encoding="utf-8") as handle:
        acl = json.load(handle)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({**acl, "agents": {**acl["agents"], "bob": acl["agents"]["alice"]}}, handle)
    with bind_current_agent("bob"):  # control: a named transport caller approves the same proposal
        out = json.loads(approve(pid))
    assert "error" not in out and out.get("status") not in ("failed", "refused"), out
    assert _snapshot(ws) != before


def test_unauthenticated_grpc_approves_nothing(ws: str) -> None:
    from mind_mem.api.grpc_server import GovernanceRequest, handle_governance

    pid = _named_supersede()
    before = _snapshot(ws)
    reply = handle_governance(GovernanceRequest(operation="approve", args={"proposal_id": pid, "dry_run": False}))
    assert UNNAMED in reply.payload + str(reply.error), reply
    assert _snapshot(ws) == before and find_proposal(ws, pid)[0]["Status"] == "staged"


def test_the_rest_loopback_opt_in_approves_nothing(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import _enforce_fail_closed, create_app

    for name in ("MIND_MEM_ADMIN_TOKEN", "MIND_MEM_TOKEN", "MIND_MEM_API_KEY_DB", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    os.remove(os.path.join(ws, "mind-mem-acl.json"))  # the loopback opt-in serves no namespace ACL
    pid = _named_supersede()
    before = _snapshot(ws)
    app = create_app(ws, _local_anonymous_capability=_enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, base_url="http://127.0.0.1:8080", raise_server_exceptions=False) as client:
        reply = client.post("/v1/approve_apply", json={"proposal_id": pid, "dry_run": False})
    assert reply.status_code == 200 and UNNAMED in reply.text, reply.text
    assert _snapshot(ws) == before and find_proposal(ws, pid)[0]["Status"] == "staged"


def test_control_mm_review_applies_the_same_proposal(ws: str, operator: str) -> None:
    from mind_mem.review_batch import governed_approve

    pid = _named_supersede()
    assert UNNAMED in _door_approve_apply(pid)
    ok, message = governed_approve(ws, pid, dry_run=False)
    assert ok, message
    assert find_proposal(ws, pid)[0]["Status"] == "applied"
