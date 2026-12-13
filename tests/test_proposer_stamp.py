"""The proposer of a staged proposal is the identity the transport bound.

``propose_update`` and ``propose_slot_update`` stamp the bound principal
on the proposal as ``ProposedBy``; a bound caller that declares another
``actor_id`` is refused before any write. ``approve_apply`` compares the
approver with that stamp only, so a caller-declared ``ActorId`` can never
turn one principal into two keys.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import pytest

from mind_mem import apply_engine
from mind_mem.apply_engine import find_proposal
from mind_mem.approval_identity import PROPOSER_FIELD, approval_refusal, approving_as, declared_actor
from mind_mem.audit_context import bind_current_agent
from mind_mem.governance_gate import evict_gate
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.spec_binding import SpecBindingManager

TARGET = "D-20261212-201"


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["validate: PASS (patched)"]))
    path = str(tmp_path / "ws")
    init(path)
    cfg_path = os.path.join(path, "mind-mem.json")
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["governance_mode"] = "propose"
    with open(cfg_path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)
    SpecBindingManager(cfg_path).rebind(cfg_path)
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(
            f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\n"
            "Rationale: chosen in review\nTags: build\n"
        )
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    with use_workspace(path):
        yield path
    evict_gate(path)


def _propose(**extra: str) -> dict[str, Any]:
    from mind_mem.mcp.tools import governance

    raw = governance.propose_update.__wrapped__(
        block_type="decision",
        statement="the build uses tool B",
        rationale="tool B replaced tool A in review",
        supersedes=TARGET,
        **extra,
    )
    return dict(json.loads(raw))


def _approve(pid: str) -> dict[str, Any]:
    from mind_mem.mcp.tools import governance

    return dict(json.loads(governance.approve_apply.__wrapped__(pid, dry_run=False)))


def _staged_text(ws: str) -> str:
    path = os.path.join(ws, "intelligence", "proposed", "EDITS_PROPOSED.md")
    if not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class TestDeclaredActor:
    def test_a_bound_caller_cannot_declare_another_actor(self, ws: str) -> None:
        with bind_current_agent("alice"):
            staged = _propose(actor_id="bob")
        assert staged["field"] == "actor_id" and "does not match the authenticated caller" in staged["error"]
        assert "ProposalId" not in _staged_text(ws)  # refused before any write

    def test_the_forged_actor_flow_never_reaches_an_apply(self, ws: str) -> None:
        """Review reproduction: alice declares 'bob', then approves as alice."""
        with bind_current_agent("alice"):
            staged = _propose(actor_id="bob")
            assert "proposal_id" not in staged
            # The same principal declaring itself is accepted and stamped.
            own = _propose(actor_id="ALICE ")
            result = _approve(own["proposal_id"])
        assert result["status"] == "failed" and "Self-approval refused: alice proposed" in result["message"]

    def test_unbound_callers_keep_their_declared_actor(self) -> None:
        assert declared_actor(" bob ") == "bob"
        assert declared_actor(None) == ""

    def test_a_bound_caller_reports_as_its_principal(self) -> None:
        with bind_current_agent("alice"):
            assert declared_actor("") == "alice"
            assert declared_actor("", fill=False) == ""
            assert declared_actor("Alice") == "alice"
            with pytest.raises(ValueError, match="does not match"):
                declared_actor("bob")


class TestStampedProposer:
    def test_bound_proposer_without_actor_id_cannot_approve_its_own(self, ws: str) -> None:
        """Review reproduction: no actor_id, approve as the same bound principal."""
        with bind_current_agent("alice"):
            staged = _propose()
            pid = staged["proposal_id"]
            proposal, _source = find_proposal(ws, pid)
            assert proposal is not None and proposal[PROPOSER_FIELD] == "alice"
            assert not proposal.get("ActorId")  # the declared field stays blank: the stamp is the proposer
            before = _staged_text(ws)
            result = _approve(pid)
        assert result["status"] == "failed" and "Self-approval refused: alice proposed" in result["message"]
        assert _staged_text(ws) == before

    def test_a_different_bound_reviewer_applies_it(self, ws: str) -> None:
        with bind_current_agent("alice"):
            pid = _propose()["proposal_id"]
        with bind_current_agent("carol"):
            result = _approve(pid)
        assert result["status"] == "applied", result

    def test_the_operator_door_is_a_different_identity(self, ws: str) -> None:
        with bind_current_agent("alice"):
            pid = _propose()["proposal_id"]
        with approving_as("operator-local"):
            assert _approve(pid)["status"] == "applied"

    def test_an_unbound_proposal_carries_the_blank_stamp(self, ws: str) -> None:
        pid = _propose(actor_id="bob")["proposal_id"]
        proposal, _source = find_proposal(ws, pid)
        assert proposal is not None and proposal[PROPOSER_FIELD] == "anonymous" and proposal["ActorId"] == "bob"
        # A declared ActorId is never read by the check: 'bob' may approve, the blank caller may not.
        with bind_current_agent("bob"):
            assert approval_refusal(proposal, "bob") is None
        result = _approve(pid)
        assert result["status"] == "failed" and "blank (unattributed)" in result["message"]

    def test_the_check_reads_only_the_stamp(self) -> None:
        assert approval_refusal({PROPOSER_FIELD: "anonymous", "ActorId": "alice", "ProposalId": "P-1"}, "alice") is None
        assert approval_refusal({PROPOSER_FIELD: "alice", "ActorId": "bob", "ProposalId": "P-1"}, "alice")
        # Padding and case are not a second identity (an unstripped bound value included).
        assert approval_refusal({PROPOSER_FIELD: "alice", "ProposalId": "P-1"}, " alice")
        assert approval_refusal({PROPOSER_FIELD: " Alice ", "ProposalId": "P-1"}, "ALICE")


class TestSlotDoor:
    def _slot_ws(self, ws: str) -> None:
        cfg_path = os.path.join(ws, "mind-mem.json")
        with open(cfg_path, encoding="utf-8") as handle:
            cfg = json.load(handle)
        cfg["closed_slots"] = {"version": 1, "namespaces": {"build": {"version": 1, "slots": ["toolchain"]}}}
        with open(cfg_path, "w", encoding="utf-8") as handle:
            json.dump(cfg, handle, indent=2)
        SpecBindingManager(cfg_path).rebind(cfg_path)

    def _propose_slot(self, **extra: str) -> dict[str, Any]:
        from mind_mem.mcp.tools import governance

        raw = governance.propose_slot_update.__wrapped__("build", "toolchain", "tool C", "chosen in the review", **extra)
        return dict(json.loads(raw))

    def test_slot_proposals_are_stamped_and_forged_actors_refused(self, ws: str) -> None:
        self._slot_ws(ws)
        with bind_current_agent("alice"):
            forged = self._propose_slot(actor_id="bob")
            assert forged["field"] == "actor_id", forged
            staged = self._propose_slot()
            assert staged["status"] == "staged", staged
            proposal, _source = find_proposal(ws, staged["proposal_id"])
            assert proposal is not None and proposal[PROPOSER_FIELD] == "alice"
            result = _approve(staged["proposal_id"])
        assert result["status"] == "failed" and "Self-approval refused: alice proposed" in result["message"]


def test_an_anonymous_audit_identity_is_no_principal() -> None:
    """An unauthenticated REST deployment records ``anonymous``: that names nobody."""
    from mind_mem.approval_identity import bound_principal, proposer_stamp
    from mind_mem.audit_context import AuditContext, bind_audit_context

    with bind_audit_context(AuditContext(request_id="r-1", agent_authenticated="anonymous")):
        assert bound_principal() == "" and proposer_stamp() == {PROPOSER_FIELD: "anonymous"}
        assert declared_actor("local-cli") == "local-cli"
    with bind_audit_context(AuditContext(request_id="r-2", agent_authenticated="dana")):
        assert bound_principal() == "dana" and proposer_stamp() == {PROPOSER_FIELD: "dana"}
