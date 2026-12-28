"""Each store-level approval function checks the approver its caller names, in both directions.

A library caller passes ``approver=``. The function must check THAT name
against the proposer stamp, not resolve its own: with the local OS
operator set to ``operator-local``, an approver equal to the proposer is
refused, and a different approver passes the rule even when the OS
operator is the proposer. A function that drops the argument (resolves
``None``) fails one of the two directions.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterator

import pytest

from mind_mem import apply_engine
from mind_mem.audit_context import bind_current_agent
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mm_cli import config_set

TARGET = "D-20261212-501"
OPERATOR = "operator-local"


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    import mind_mem.approval_identity as approval_identity
    from mind_mem.governance_gate import evict_gate
    from mind_mem.mcp.infra import rate_limit
    from mind_mem.v4 import self_editing

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    monkeypatch.setattr(approval_identity.getpass, "getuser", lambda: OPERATOR)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["validate: PASS (patched)"]))
    monkeypatch.setattr(self_editing, "require_enabled", lambda *a, **k: None)
    path = str(tmp_path / "ws")
    init(path)
    config_set(os.path.join(path, "mind-mem.json"), "governance_mode", "propose")
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\n")
        handle.write("Rationale: chosen in review\nTags: build\n")
    every = ["shared", "agents", "decisions", "tasks", "entities", "intelligence", "memory"]
    grants = {name: {"namespaces": every, "read": every, "write": every} for name in ("bob", "carol", OPERATOR)}
    with open(os.path.join(path, "mind-mem-acl.json"), "w", encoding="utf-8") as handle:
        json.dump({"agents": grants, "default_policy": "deny"}, handle)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    with use_workspace(path):
        yield path
    evict_gate(path)


def _ok(raw: str) -> dict[str, Any]:
    out = json.loads(raw)
    assert "error" not in out, out
    return dict(out)


def _stage_edge(ws: str, proposer: str) -> str:
    from mind_mem.mcp.tools.graph import propose_edge

    with bind_current_agent(proposer):
        return str(_ok(propose_edge("STARGA", "supports", "MIND", TARGET, 0.8))["proposal_id"])


def _stage_merge(ws: str, proposer: str) -> str:
    from mind_mem.mcp.tools.graph import graph_add_edge, propose_entity_merge

    _ok(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    _ok(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    with bind_current_agent(proposer):
        return str(_ok(propose_entity_merge("winner", "loser", "same record by review"))["proposal_id"])


def _stage_signal(ws: str, proposer: str) -> str:
    from mind_mem.graph_ingest import RelationTriple, pending_relation_signals, stage_relation_signals

    with bind_current_agent(proposer):
        assert stage_relation_signals(ws, [RelationTriple("STARGA", "supports", "MIND", TARGET, 0.8)]) == 1
    return str(pending_relation_signals(ws)[0]["signal_id"])


def _stage_edit(ws: str, proposer: str) -> str:
    from mind_mem.v4.self_editing import propose_edit

    with bind_current_agent(proposer):
        return str(propose_edit(ws, TARGET, "the build uses tool C", "replaced in review"))


def _stage_apply(ws: str, proposer: str) -> str:
    from mind_mem.mcp.tools.governance import propose_update

    with bind_current_agent(proposer):
        raw = propose_update(block_type="decision", statement="the build uses tool B", rationale="replaced in review", supersedes=TARGET)
    return str(_ok(raw)["proposal_id"])


def _graph(method: str) -> Callable[[str, str, str], str]:
    def approve(ws: str, pid: str, approver: str) -> str:
        from mind_mem.admission import UngatedWriteError

        with KnowledgeGraph(default_db_path(ws)) as kg:
            try:
                getattr(kg, method)(pid, approver=approver)
            except PermissionError as exc:
                return str(exc)
            except UngatedWriteError:
                pass  # the rule passed; admission is the next gate
        return "passed"

    return approve


def _approve_signal(ws: str, pid: str, approver: str) -> str:
    from mind_mem.graph_ingest import approve_relation_signals

    out = approve_relation_signals(ws, [pid], approver=approver)
    return "passed" if out["applied"] == [pid] else str(out["errors"].get(pid, out))


def _approve_edit(ws: str, pid: str, approver: str) -> str:
    from mind_mem.v4.self_editing import approve_edit

    try:
        return "passed" if approve_edit(ws, int(pid), approver=approver) is not None else "no edit"
    except PermissionError as exc:
        return str(exc)


def _approve_apply(ws: str, pid: str, approver: str) -> str:
    ok, message = apply_engine.apply_proposal(ws, pid, dry_run=True, approver=approver)
    return "passed" if ok else str(message)


STORES: dict[str, tuple[Callable[[str, str], str], Callable[[str, str, str], str]]] = {
    "KnowledgeGraph.approve_edge": (_stage_edge, _graph("approve_edge")),
    "KnowledgeGraph.approve_entity_merge": (_stage_merge, _graph("approve_entity_merge")),
    "approve_relation_signals": (_stage_signal, _approve_signal),
    "approve_edit": (_stage_edit, _approve_edit),
    "apply_proposal": (_stage_apply, _approve_apply),
}


@pytest.mark.parametrize("store", sorted(STORES))
@pytest.mark.parametrize(
    ("proposer", "approver", "refused"),
    [("bob", "bob", True), ("bob", " BOB ", True), (OPERATOR, OPERATOR, True), (OPERATOR, "carol", False), ("bob", "carol", False)]
    + [("bob", blank, "Unnamed approver refused") for blank in ("", "   ", "anonymous")],
)
def test_the_named_approver_is_the_one_checked(ws: str, store: str, proposer: str, approver: str, refused: Any) -> None:
    stage, approve = STORES[store]
    pid = stage(ws, proposer)
    result = approve(ws, pid, approver)
    if refused:
        assert (refused if isinstance(refused, str) else f"Self-approval refused: {proposer} proposed") in result
    else:
        assert result == "passed"


def _takes_approver(node: Any) -> bool:
    import ast

    return isinstance(node, ast.FunctionDef) and any(a.arg == "approver" for a in (*node.args.args, *node.args.kwonlyargs))


def test_every_store_level_approval_function_is_covered() -> None:
    """A new store-level function with an ``approver`` argument needs a row here."""
    import ast

    import mind_mem

    src = os.path.dirname(mind_mem.__file__)
    found = set()
    for root, _dirs, files in os.walk(src):
        rel = os.path.relpath(root, src).split(os.sep)
        if rel[0] in ("mcp", "api"):
            continue  # transport tools approve as the bound caller; test_staging_doors_stamp drives them
        for name in (f for f in files if f.endswith(".py")):
            with open(os.path.join(root, name), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            found |= {item.name for item in tree.body if _takes_approver(item)}
            for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
                found |= {f"{cls.name}.{item.name}" for item in cls.body if _takes_approver(item)}
    not_approvals = {"resolve_approver", "self_approval_refusal", "approval_refusal", "graph_approval_refusal", "require_approval"}
    not_approvals |= {"reject_edit", "_transition_edit"}  # a rejection, and the status write behind both doors
    not_approvals |= {"stamp_recheck_refusal", "_apply_proposal_locked"}  # the rule re-run under the lock by apply_proposal
    not_approvals |= {"same_party_refusal"}  # the comparison by key issuer that approval_refusal calls
    assert "KnowledgeGraph.approve_entity_merge" in found  # positive control: the method the review named
    assert found - not_approvals == set(STORES)
