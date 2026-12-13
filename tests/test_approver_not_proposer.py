"""Separation of duties: the identity that proposed a change cannot approve it.

``apply_proposal`` compares the proposal's ``ProposedBy`` stamp (the
identity the transport bound when the proposal was staged) with the
approving identity. Equal identities (after strip and casefold) are refused with an
explicit error, and the refusal returns before any write, so the workspace
is byte-for-byte unchanged. A proposal the sink stamped with the blank
identity is refused only when the approver is that same blank identity. A
proposal with no ``ProposedBy`` field at all (legacy or hand-written) is
approved only through an operator door, never by a transport caller.

The transport door (MCP ``approve_apply``) approves as the identity the
transport bound, or as the blank identity when it bound none; it never
falls back to the server's OS account.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Iterator, Optional

import pytest

from mind_mem import apply_engine
from mind_mem.apply_engine import apply_proposal, compute_fingerprint
from mind_mem.audit_context import bind_current_agent
from mind_mem.governance_gate import evict_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager

PROPOSAL_ID = "P-20261212-001"
TARGET_ID = "D-20261212-001"
DECISION_FILE = "decisions/DECISIONS.md"


def _write(path: str, text: str, mode: str = "a") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode, encoding="utf-8") as handle:
        handle.write(text)


def _stage(ws: str, proposer: Optional[str]) -> None:
    ops = [{"op": "set_status", "file": DECISION_FILE, "target": TARGET_ID, "status": "superseded"}]
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": TARGET_ID, "Ops": ops})
    # None: no ProposedBy field (legacy). "": the sink's blank stamp. A name: that principal.
    actor = f"ActorId: {proposer}\n" if proposer else ""
    stamp = f"ProposedBy: {proposer or 'anonymous'}\n" if proposer is not None else ""
    _write(
        os.path.join(ws, "intelligence/proposed/DECISIONS_PROPOSED.md"),
        f"\n[{PROPOSAL_ID}]\nProposalId: {PROPOSAL_ID}\nType: edit\nTargetBlock: {TARGET_ID}\n"
        f"Risk: low\nStatus: staged\nEvidence:\n- the fixture stages this proposal\n"
        f"Rollback: restore the snapshot\nFingerprint: {fingerprint}\n{stamp}"
        f"Ops:\n- op: set_status\n  file: {DECISION_FILE}\n  target: {TARGET_ID}\n  status: superseded\n",
    )
    # The edited block carries the proposer's provenance, as a block that
    # proposer wrote does: the apply's admission checks the two agree.
    _write(os.path.join(ws, DECISION_FILE), f"\n[{TARGET_ID}]\nId: {TARGET_ID}\nStatus: active\nTitle: fixture decision\n{actor}")


def _workspace(tmp_path: Any, proposer: Optional[str], name: str) -> str:
    ws = str(tmp_path / name)
    init(ws)
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["governance_mode"] = "propose"
    _write(path, json.dumps(config, indent=2), mode="w")
    SpecBindingManager(path).rebind(path)
    _stage(ws, proposer)
    return ws


@pytest.fixture
def make_ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["validate: PASS (patched)"]))
    made: list[str] = []

    def factory(proposer: Optional[str]) -> str:
        ws = _workspace(tmp_path, proposer, f"ws{len(made)}")
        made.append(ws)
        return ws

    yield factory
    for ws in made:
        evict_gate(ws)


def _snapshot(ws: str) -> dict[str, str]:
    """Every file under the workspace and the digest of its bytes."""
    digests: dict[str, str] = {}
    for root, _dirs, files in os.walk(ws):
        for name in files:
            full = os.path.join(root, name)
            with open(full, "rb") as handle:
                digests[os.path.relpath(full, ws)] = hashlib.sha256(handle.read()).hexdigest()
    return digests


def _target_status(ws: str) -> str:
    with open(os.path.join(ws, DECISION_FILE), encoding="utf-8") as handle:
        text = handle.read()
    block = text[text.index(f"[{TARGET_ID}]") :]
    return next(line.split(":", 1)[1].strip() for line in block.splitlines() if line.startswith("Status:"))


class TestNamedProposer:
    def test_self_approval_is_refused_and_the_store_is_unchanged(self, make_ws: Any) -> None:
        ws = make_ws("alice")
        before = _snapshot(ws)
        ok, message = apply_proposal(ws, PROPOSAL_ID, approver="alice")
        assert ok is False
        assert message.startswith("Self-approval refused: alice proposed")
        assert _snapshot(ws) == before
        assert _target_status(ws) == "active"

    def test_case_and_padding_are_not_a_second_identity(self, make_ws: Any) -> None:
        ws = make_ws("alice")
        before = _snapshot(ws)
        ok, message = apply_proposal(ws, PROPOSAL_ID, approver="  ALICE ")
        assert ok is False and "Self-approval refused" in message
        assert _snapshot(ws) == before

    def test_a_self_approval_dry_run_is_refused_too(self, make_ws: Any) -> None:
        ws = make_ws("alice")
        ok, message = apply_proposal(ws, PROPOSAL_ID, dry_run=True, approver="alice")
        assert ok is False and "Self-approval refused" in message

    def test_a_different_approver_is_accepted(self, make_ws: Any) -> None:
        ws = make_ws("alice")
        ok, message = apply_proposal(ws, PROPOSAL_ID, approver="bob")
        assert ok is True, message
        assert _target_status(ws) == "superseded"

    def test_the_acl_agent_id_is_the_approver_by_default(self, make_ws: Any) -> None:
        ws = make_ws("alice")
        ok, message = apply_proposal(ws, PROPOSAL_ID, agent_id="alice")
        assert ok is False and "Self-approval refused" in message


class TestBlankProposer:
    def test_blank_approver_of_a_blank_proposal_is_refused(self, make_ws: Any) -> None:
        ws = make_ws("")
        before = _snapshot(ws)
        ok, message = apply_proposal(ws, PROPOSAL_ID, approver="")
        assert ok is False
        assert "the blank (unattributed) identity" in message
        assert _snapshot(ws) == before

    def test_unattributed_sentinel_is_the_blank_identity(self, make_ws: Any) -> None:
        ws = make_ws("anonymous")
        ok, message = apply_proposal(ws, PROPOSAL_ID, approver="")
        assert ok is False and "blank (unattributed)" in message

    def test_named_approver_of_a_blank_proposal_is_accepted(self, make_ws: Any) -> None:
        ws = make_ws("")
        ok, message = apply_proposal(ws, PROPOSAL_ID, approver="bob")
        assert ok is True, message
        assert _target_status(ws) == "superseded"

    def test_an_in_process_call_approves_as_the_local_operator(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        import mind_mem.approval_identity as approval_identity

        monkeypatch.setattr(approval_identity.getpass, "getuser", lambda: "operator-local")
        ws = make_ws("operator-local")
        ok, message = apply_proposal(ws, PROPOSAL_ID)
        assert ok is False and "operator-local proposed" in message
        # Positive control: the same local operator approves a blank proposal.
        other = make_ws("")
        ok, message = apply_proposal(other, PROPOSAL_ID)
        assert ok is True, message


class TestTransportDoor:
    def _approve(self, ws: str, monkeypatch: pytest.MonkeyPatch, *, dry_run: bool = False) -> dict[str, Any]:
        from mind_mem.mcp.tools import governance

        monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
        return dict(json.loads(governance.approve_apply.__wrapped__(PROPOSAL_ID, dry_run=dry_run)))

    def test_unidentified_caller_cannot_approve_a_blank_proposal(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        ws = make_ws("")
        before = _snapshot(ws)
        result = self._approve(ws, monkeypatch)
        assert result["status"] == "failed"
        assert "Self-approval refused" in result["message"]
        assert _snapshot(ws) == before
        assert _target_status(ws) == "active"

    def test_bound_proposer_cannot_approve_its_own_proposal(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        ws = make_ws("alice")
        with bind_current_agent("alice"):
            result = self._approve(ws, monkeypatch)
        assert result["status"] == "failed" and "alice proposed" in result["message"]

    def test_bound_reviewer_approves(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        ws = make_ws("alice")
        with bind_current_agent("carol"):
            result = self._approve(ws, monkeypatch)
        assert result["status"] == "applied", result
        assert _target_status(ws) == "superseded"


class TestUnstampedProposal:
    """No ``ProposedBy`` field: the sink did not stage it, so only an operator door may approve it."""

    def _approve(self, ws: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        from mind_mem.mcp.tools import governance

        monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
        return dict(json.loads(governance.approve_apply.__wrapped__(PROPOSAL_ID, dry_run=False)))

    @pytest.mark.parametrize("caller", ["", "carol"])
    def test_a_transport_caller_is_refused(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch, caller: str) -> None:
        ws = make_ws(None)
        before = _snapshot(ws)
        with bind_current_agent(caller):
            result = self._approve(ws, monkeypatch)
        assert result["status"] == "failed" and "Unstamped proposal refused" in result["message"], result
        assert _snapshot(ws) == before

    def test_an_explicit_approver_is_not_an_operator_door(self, make_ws: Any) -> None:
        ok, message = apply_proposal(make_ws(None), PROPOSAL_ID, approver="bob")
        assert ok is False and "Unstamped proposal refused" in message

    def test_a_bound_in_process_caller_is_not_an_operator_door(self, make_ws: Any) -> None:
        ws = make_ws(None)
        with bind_current_agent("carol"):
            ok, message = apply_proposal(ws, PROPOSAL_ID)
        assert ok is False and "Unstamped proposal refused" in message

    def test_the_local_cli_grant_approves_it_and_no_grant_refuses(self, make_ws: Any) -> None:
        """The operator door is a positive grant (the apply CLI wraps its call); a plain library call is not one."""
        from mind_mem.approval_identity import approving_as, local_operator

        ws = make_ws(None)
        ok, message = apply_proposal(ws, PROPOSAL_ID)
        assert ok is False and "Unstamped proposal refused" in message
        with approving_as(local_operator() or "operator-local"):
            ok, message = apply_proposal(ws, PROPOSAL_ID)
        assert ok is True, message
        assert _target_status(ws) == "superseded"

    def test_the_review_door_approves_it(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        from mind_mem.approval_identity import approving_as

        ws = make_ws(None)
        with approving_as("operator-local"):
            assert self._approve(ws, monkeypatch)["status"] == "applied"


class TestOperatorDoor:
    """``mm review`` approves as the operator at the terminal, through the MCP entry point."""

    def test_the_operator_cannot_approve_their_own_proposal(self, make_ws: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        import mind_mem.approval_identity as approval_identity
        from mind_mem.review_batch import governed_approve

        monkeypatch.setattr(approval_identity.getpass, "getuser", lambda: "operator-local")
        monkeypatch.setenv("MIND_MEM_SCOPE", "admin")  # what a reviewing operator exports
        own = make_ws("operator-local")
        before = _snapshot(own)
        ok, message = governed_approve(own, PROPOSAL_ID, dry_run=False)
        assert ok is False and "operator-local proposed" in message
        assert _snapshot(own) == before
        # Positive control: the same operator approves an unattributed proposal.
        other = make_ws(None)
        ok, message = governed_approve(other, PROPOSAL_ID, dry_run=False)
        assert ok is True, message
        assert _target_status(other) == "superseded"
