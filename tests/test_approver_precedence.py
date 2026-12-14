"""The approval identity rules: each argument-precedence rule and each comparison is pinned.

:mod:`mind_mem.approval_identity` names the approver of a call and the
proposer of a record. Each test here fixes one rule: which argument wins
when several are given, which identities are the same identity, and what
the check under the apply lock compares. ``apply_proposal`` re-reads its
proposal under the workspace lock and checks the stamp again, so a stamp
that changes between the two reads is refused before any write.
"""

from __future__ import annotations

from typing import Any, Iterator

import pytest

import mind_mem.approval_identity as ai
from mind_mem import apply_engine
from mind_mem.apply_engine import apply_proposal
from mind_mem.audit_context import AuditContext, bind_audit_context, bind_current_agent, current_agent_id
from tests.test_approver_not_proposer import PROPOSAL_ID, _snapshot, _target_status, make_ws  # noqa: F401  (fixture)


@pytest.fixture
def operator(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(ai.getpass, "getuser", lambda: "op-local")
    yield "op-local"


# --- resolve_approver: explicit approver, else ACL agent_id, else bound, else OS operator ---


def test_w08_the_explicit_approver_wins_over_the_acl_agent_id(operator: str) -> None:
    assert ai.resolve_approver("bob", "alice") == "bob"
    assert ai.resolve_approver(None, "alice") == "alice"
    assert ai.resolve_approver("  bob ", None) == "bob"


def test_a_blank_explicit_approver_is_the_blank_identity(operator: str) -> None:
    assert ai.resolve_approver("", "alice") == ""


def test_the_bound_identity_comes_before_the_os_operator(operator: str) -> None:
    assert ai.resolve_approver() == operator
    with bind_current_agent("carol"):
        assert ai.resolve_approver() == "carol"


def test_inside_a_transport_call_only_the_bound_identity_approves(operator: str) -> None:
    with ai.transport_call():
        assert ai.resolve_approver("bob", "alice") == ""
        with bind_current_agent("carol"):
            assert ai.resolve_approver("bob", "alice") == "carol"
        with ai.approving_as("op-door"), bind_current_agent("carol"):
            assert ai.resolve_approver("bob") == "op-door"


def test_the_door_approver_comes_before_the_bound_principal() -> None:
    with bind_current_agent("carol"), ai.approving_as("op-door"):
        assert ai.bound_identity() == "op-door"
        assert ai.bound_principal() == "carol"


def test_the_proposer_stamp_is_never_the_door_approver() -> None:
    with ai.approving_as("op-door"):
        assert ai.proposer_stamp() == {"ProposedBy": "anonymous"}
        with bind_current_agent("carol"):
            assert ai.proposer_stamp() == {"ProposedBy": "carol"}
            assert ai.stamp_graph_proposer({"proposer": "mallory", "x": 1}) == {"proposer": "carol", "x": 1}


def test_the_unattributed_sentinel_binds_nobody() -> None:
    token = current_agent_id.set("anonymous")
    try:
        assert ai.bound_principal() == ""
        assert ai.declared_actor(" bob ") == "bob"
    finally:
        current_agent_id.reset(token)
    with bind_audit_context(AuditContext(request_id="r1", agent_authenticated="anonymous")):
        assert ai.bound_principal() == ""
    with bind_audit_context(AuditContext(request_id="r2", agent_authenticated="dave")):
        assert ai.bound_principal() == "dave"


# --- identity comparisons ---------------------------------------------------


def test_verified_needs_a_bound_principal_and_compares_identities() -> None:
    assert not ai.is_verified_actor("") and not ai.is_verified_actor("anonymous")
    with bind_current_agent("alice"):
        assert ai.is_verified_actor(" ALICE ") and not ai.is_verified_actor("bob")


def test_declared_actor_rules() -> None:
    assert ai.declared_actor(" bob ") == "bob"  # unbound: kept for audit only
    with bind_current_agent("alice"):
        assert ai.declared_actor(" ALICE ") == "alice"
        assert ai.declared_actor(None) == "alice"
        assert ai.declared_actor("", fill=False) == ""
        with pytest.raises(ValueError, match="does not match"):
            ai.declared_actor("bob")


def test_the_self_check_compares_identities() -> None:
    assert ai.self_approval_refusal("alice", " ALICE ", "P-1")
    assert ai.self_approval_refusal("anonymous", "", "P-1")
    assert ai.self_approval_refusal("alice", "bob", "P-1") is None


def test_the_stamp_record_of_a_blank_stamp_is_not_legacy() -> None:
    assert ai.stamp_record(None) == {}
    assert ai.stamp_record("") == {"ProposedBy": ""}
    assert ai.approval_refusal({"ProposedBy": ""}, "bob") is None
    assert ai.approval_refusal({"ProposedBy": ""}, "")
    assert (ai.approval_refusal({}, "bob") or "").startswith("Unstamped proposal refused")


def test_a_restamped_record_is_refused_at_the_operator_door() -> None:
    with ai.approving_as("op-door"):
        refusal = ai.approval_refusal({"ProposedBy": "alice", "_unparsed": ["ProposedBy: bob"]}, "op-door")
        assert (refusal or "").startswith("Restamped proposal refused")
        assert ai.approval_refusal({}, "op-door") is None


def test_the_graph_rule_reads_the_graph_key_only() -> None:
    assert ai.graph_approval_refusal({"proposer": "alice"}, "alice", "E-1")
    assert ai.graph_approval_refusal({"proposer": "alice"}, "bob", "E-1") is None
    assert (ai.graph_approval_refusal({"ProposedBy": "bob"}, "alice", "E-1") or "").startswith("Unstamped")


def test_require_approval_resolves_a_missing_approver(operator: str) -> None:
    with pytest.raises(PermissionError, match="op-local proposed"):
        ai.require_approval({"ProposedBy": operator}, None, "P-1")
    ai.require_approval({"ProposedBy": "alice"}, None, "P-1")


# --- the stamp check under the apply lock ----------------------------------


def test_the_recheck_refuses_a_moved_or_dropped_stamp_and_rereads_the_fresh_copy() -> None:
    first = {"ProposedBy": "alice"}
    assert ai.stamp_recheck_refusal(first, {"ProposedBy": "alice"}, "bob", "P-1") is None
    assert (ai.stamp_recheck_refusal(first, {"ProposedBy": "carol"}, "bob", "P-1") or "").startswith("Restamped")
    with ai.approving_as("bob"):
        dropped = ai.stamp_recheck_refusal({"ProposedBy": "anonymous"}, {}, "bob", "P-1")
        assert (dropped or "").startswith("Restamped")
    again = ai.stamp_recheck_refusal(first, {"ProposedBy": "alice", "_unparsed": ["ProposedBy: alice"]}, "bob", "P-1")
    assert (again or "").startswith("Restamped")


def test_w08_apply_proposal_refuses_the_explicit_approver_that_staged_it(make_ws: Any) -> None:  # noqa: F811
    ws = make_ws("bob")
    before = _snapshot(ws)
    ok, message = apply_proposal(ws, PROPOSAL_ID, agent_id="alice", approver="bob")
    assert ok is False and message.startswith("Self-approval refused: bob proposed")
    assert _snapshot(ws) == before


@pytest.mark.parametrize("moved_to", ["bob", "carol", None])
def test_a_stamp_change_between_the_two_reads_is_refused(make_ws: Any, monkeypatch: pytest.MonkeyPatch, moved_to: Any) -> None:  # noqa: F811
    """The proposal file changes after the first check and before the workspace lock is held."""
    ws = make_ws("alice")
    path = f"{ws}/intelligence/proposed/DECISIONS_PROPOSED.md"
    stamp = "" if moved_to is None else f"ProposedBy: {moved_to}\n"

    class _MovingLock(apply_engine.FileLock):  # type: ignore[misc,name-defined]
        def acquire(self) -> None:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text.replace("ProposedBy: alice\n", stamp))
            super().acquire()

    monkeypatch.setattr(apply_engine, "FileLock", _MovingLock)
    ok, message = apply_proposal(ws, PROPOSAL_ID, approver="bob")
    assert ok is False and message.startswith("Restamped proposal refused"), message
    assert _target_status(ws) == "active"


def test_an_unchanged_stamp_under_the_lock_applies(make_ws: Any) -> None:  # noqa: F811
    ws = make_ws("alice")
    ok, message = apply_proposal(ws, PROPOSAL_ID, approver="bob")
    assert ok is True, message
    assert _target_status(ws) == "superseded"
