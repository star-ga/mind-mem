"""Every registered tool that stages a proposal records the transport-bound proposer.

The registry of MCP tools (which the REST and gRPC adapters call into) is
read live. Each registered tool that can reach a proposal writer
(:func:`~mind_mem.proposal_sink.stage_proposal_block` for ``*_PROPOSED.md``,
:func:`~mind_mem.approval_identity.stamp_graph_proposer` for graph
proposals, :func:`~mind_mem.graph_ingest.stage_relation_signals` for
relation signals) is found by a call-graph walk over the package source.
Each one must have a driver here, which stages through the tool as a bound
caller and as an unbound caller and checks the recorded proposer. A new
staging door with no driver fails CI, and so does a driver whose door does
not stamp. The same walk, seeded with the approval rule, finds every
approval door; each must refuse an unbound transport caller.
"""

from __future__ import annotations

import ast
import asyncio
import functools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import mind_mem
from mind_mem import apply_engine
from mind_mem.apply_engine import find_proposal
from mind_mem.approval_identity import identity_of
from mind_mem.audit_context import bind_current_agent
from mind_mem.governance_gate import evict_gate
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mm_cli import config_set
from mind_mem.mm_cli import main as mm_main

SRC = Path(mind_mem.__file__).resolve().parent
SEEDS = frozenset({"stage_proposal_block", "stamp_graph_proposer", "stage_relation_signals"})
APPROVAL_SEEDS = frozenset({"approval_refusal", "require_approval", "graph_approval_refusal"})
TARGET = "D-20261212-201"
#: Tools the walk finds that stage nothing, each with the reason (reviewed).
NOT_STAGING = {
    "dream_cycle": "recompaction calls propose_update without supersedes: a SIGNALS.md signal, never a proposal file",
}


@functools.lru_cache(maxsize=None)
def _call_map() -> dict[str, frozenset[str]]:
    """Function name -> the names it calls, over the whole package (parsed once per run)."""
    calls: dict[str, set[str]] = {}
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                refs = calls.setdefault(node.name, set())
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        refs.add(sub.func.id if isinstance(sub.func, ast.Name) else getattr(sub.func, "attr", ""))
    return {name: frozenset(refs) for name, refs in calls.items()}


@functools.lru_cache(maxsize=None)
def _staging_names(seeds: frozenset[str] = SEEDS) -> frozenset[str]:
    """Every function name in the package that can reach a seed by calls (by name: an over-approximation)."""
    calls = _call_map()
    reach = set(seeds)
    grew = True
    while grew:
        grew = False
        for name, refs in calls.items():
            if name not in reach and refs & reach:
                reach.add(name)
                grew = True
    return frozenset(reach)


@functools.lru_cache(maxsize=None)
def _registered() -> frozenset[str]:
    from mind_mem.mcp.server import mcp

    return frozenset(tool.name for tool in asyncio.run(mcp.list_tools()))


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    from mind_mem.mcp.infra import rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["validate: PASS (patched)"]))
    path = str(tmp_path / "ws")
    init(path)
    cfg = os.path.join(path, "mind-mem.json")
    config_set(cfg, "governance_mode", "propose")
    config_set(cfg, "v4.lint", {"enabled": True})
    config_set(cfg, "closed_slots", {"version": 1, "namespaces": {"build": {"version": 1, "slots": ["toolchain"]}}})
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\n")
        handle.write("Rationale: chosen in review\nTags: build\n")
        for bid in ("D-20260101-001", "D-20260104-004"):  # a duplicate pair for the lint repair
            handle.write(f"\n[{bid}]\nDate: 2026-01-0{bid[-1]}\nStatus: active\nScope: global\n")
            handle.write("Statement: Default block store backend is SQLite.\nRationale: onboarding.\nSupersedes: none\nTags: storage\n")
            handle.write("Sources:\n- decisions/DECISIONS.md\n")
    every = ["shared", "agents", "decisions", "tasks", "entities", "intelligence", "memory"]
    grants = {"agents": {"alice": {"namespaces": every, "read": every, "write": every}}, "default_policy": "deny"}
    with open(os.path.join(path, "mind-mem-acl.json"), "w", encoding="utf-8") as handle:
        json.dump(grants, handle)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    with use_workspace(path):
        yield path
    evict_gate(path)


def _staged_proposer(ws: str, raw: str) -> Any:
    reply = json.loads(raw)
    proposal, _source = find_proposal(ws, reply.get("proposal_id", ""))
    assert proposal is not None, reply
    assert "ProposedBy" in proposal, proposal  # the sink always writes the field
    return proposal["ProposedBy"]


def _graph_proposer(ws: str, raw: str, kind: str) -> Any:
    reply = json.loads(raw)
    assert "proposal_id" in reply, reply
    with KnowledgeGraph(default_db_path(ws)) as kg:
        found = kg.get_edge_proposal(reply["proposal_id"]) if kind == "edge" else kg.get_entity_merge_proposal(reply["proposal_id"])
    assert found is not None
    return found.metadata.get("proposer")


def _supersede() -> str:
    from mind_mem.mcp.tools.governance import propose_update

    return str(propose_update(block_type="decision", statement="the build uses tool B", rationale="replaced in review", supersedes=TARGET))


def _propose_update(ws: str, principal: str) -> Any:
    with bind_current_agent(principal):
        raw = _supersede()
    return _staged_proposer(ws, raw)


def _propose_slot_update(ws: str, principal: str) -> Any:
    from mind_mem.mcp.tools.governance import propose_slot_update

    with bind_current_agent(principal):
        raw = propose_slot_update("build", "toolchain", "tool C", "chosen in the review")
    return _staged_proposer(ws, raw)


def _lint_autofix(ws: str, principal: str) -> Any:
    from mind_mem.lint import RULE_DUPLICATE_BLOCK
    from mind_mem.mcp.tools import lint as lint_tools

    report = json.loads(lint_tools.lint(rule=RULE_DUPLICATE_BLOCK))
    finding = next(f["finding_id"] for f in report["findings"] if f["rule"] == RULE_DUPLICATE_BLOCK)
    with bind_current_agent(principal):
        raw = lint_tools.lint_autofix(finding)
    return _staged_proposer(ws, raw)


def _propose_edge(ws: str, principal: str) -> Any:
    from mind_mem.mcp.tools.graph import propose_edge

    with bind_current_agent(principal):
        raw = propose_edge("STARGA", "supports", "MIND", "D-20261212-401", 0.8)
    return _graph_proposer(ws, raw, "edge")


def _propose_entity_merge(ws: str, principal: str) -> Any:
    from mind_mem.mcp.tools.graph import graph_add_edge, propose_entity_merge

    assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    with bind_current_agent(principal):
        raw = propose_entity_merge("winner", "loser", "same record by review")
    return _graph_proposer(ws, raw, "merge")


DRIVERS: dict[str, Callable[[str, str], Any]] = {
    "propose_update": _propose_update,
    "propose_slot_update": _propose_slot_update,
    "lint_autofix": _lint_autofix,
    "propose_edge": _propose_edge,
    "propose_entity_merge": _propose_entity_merge,
}


def test_every_registered_staging_door_has_a_driver() -> None:
    doors = _registered() & _staging_names()
    assert doors - set(NOT_STAGING) == set(DRIVERS), "add a driver (or a reviewed NOT_STAGING reason) for each staging tool"
    assert set(NOT_STAGING) <= doors, "a NOT_STAGING entry the walk no longer finds is stale"


def test_the_rest_and_grpc_doors_call_registered_tools() -> None:
    """The adapters add no staging door of their own: what they call that stages is a driven tool."""
    staging = _staging_names()
    for adapter in ("api/rest.py", "api/grpc_server.py"):
        tree = ast.parse((SRC / adapter).read_text(encoding="utf-8"))
        local = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and "mcp.tools" in (n.module or "") for a in n.names}
        quoted = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert not ((local - set(DRIVERS)) & staging), f"{adapter} stages through a function of its own"
        assert ((imported | quoted) & staging) <= set(DRIVERS), f"{adapter} reaches an undriven staging tool"


def test_positive_control_the_walk_finds_a_new_door() -> None:
    assert {"stage_supersede_decision", "stage_slot_update", "propose_edge_ex", "claim_entity_merge"} <= _staging_names()


@pytest.mark.parametrize("tool", sorted(DRIVERS))
def test_a_bound_caller_is_the_recorded_proposer(ws: str, tool: str) -> None:
    assert DRIVERS[tool](ws, "alice") == "alice"


@pytest.mark.parametrize("tool", sorted(DRIVERS))
def test_an_unbound_caller_is_the_blank_proposer(ws: str, tool: str) -> None:
    assert identity_of(DRIVERS[tool](ws, "")) == ""


def test_the_relation_signal_writer_is_a_seed_and_no_registered_tool_reaches_it_undriven() -> None:
    reach = _staging_names(frozenset({"stage_relation_signals"}))
    assert "stage_relation_signals" in SEEDS and "backfill" in reach  # positive control: the CLI backfill stages
    assert not (_registered() & reach - set(DRIVERS)), "a registered tool stages relation signals: add a driver"


def _unbound_approve_apply(ws: str) -> str:
    from mind_mem.mcp.tools.governance import approve_apply

    reply = json.loads(_supersede())
    return str(json.loads(approve_apply(reply["proposal_id"], dry_run=False)).get("message", ""))


def _unbound_approve_edge(ws: str) -> str:
    from mind_mem.mcp.tools.graph import approve_edge, propose_edge

    reply = json.loads(propose_edge("STARGA", "supports", "MIND", "D-20261212-401", 0.8))
    return str(json.loads(approve_edge(reply["proposal_id"])).get("error", ""))


def _unbound_approve_entity_merge(ws: str) -> str:
    from mind_mem.mcp.tools.graph import approve_entity_merge, graph_add_edge, propose_entity_merge

    assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
    assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
    reply = json.loads(propose_entity_merge("winner", "loser", "same record by review"))
    return str(json.loads(approve_entity_merge(reply["proposal_id"])).get("error", ""))


APPROVERS: dict[str, Callable[[str], str]] = {
    "approve_apply": _unbound_approve_apply,
    "approve_edge": _unbound_approve_edge,
    "approve_entity_merge": _unbound_approve_entity_merge,
}


def test_every_registered_approval_door_has_a_driver() -> None:
    assert _registered() & _staging_names(APPROVAL_SEEDS) == set(APPROVERS), "add an approval driver for each approval tool"


@pytest.mark.parametrize("tool", sorted(APPROVERS))
def test_an_unbound_transport_caller_cannot_approve_an_unbound_proposal(ws: str, tool: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the registered tool, with the OS operator set: no fall back to that operator."""
    import mind_mem.approval_identity as approval_identity

    monkeypatch.setattr(approval_identity.getpass, "getuser", lambda: "operator-local")
    assert "Self-approval refused: the blank (unattributed) identity proposed" in APPROVERS[tool](ws)


@pytest.fixture
def operator_local(monkeypatch: pytest.MonkeyPatch) -> str:
    import mind_mem.approval_identity as approval_identity

    monkeypatch.setattr(approval_identity.getpass, "getuser", lambda: "operator-local")
    return "operator-local"


def test_the_tool_dispatch_is_the_transport_marker() -> None:
    from mind_mem.approval_identity import in_transport, resolve_approver, transport_call
    from mind_mem.mcp.infra.observability import mcp_tool_observe

    def recall() -> str:  # a user tool name, so the ACL admits the probe
        return json.dumps(in_transport())

    assert in_transport() is False and json.loads(mcp_tool_observe(recall)()) is True
    assert in_transport() is False  # the marker ends with the call
    with transport_call():
        assert resolve_approver("bob", "carol") == ""  # a passed name is not the approver inside a transport call
        with bind_current_agent("alice"):
            assert resolve_approver("bob") == "alice"


def test_apply_proposal_in_a_transport_call_refuses_with_no_approver(ws: str, operator_local: str) -> None:
    from mind_mem.apply_engine import apply_proposal
    from mind_mem.approval_identity import transport_call

    pid = json.loads(_supersede())["proposal_id"]
    with transport_call():
        ok, message = apply_proposal(ws, pid, dry_run=True)
    assert ok is False and "blank (unattributed) identity proposed" in message
    assert apply_proposal(ws, pid, dry_run=True)[0] is True  # positive control: outside, the OS operator approves


@pytest.mark.parametrize("kind", ["edge", "merge"])
def test_the_graph_store_refuses_in_a_transport_call_with_no_approver(ws: str, operator_local: str, kind: str) -> None:
    from mind_mem.admission import UngatedWriteError
    from mind_mem.approval_identity import transport_call
    from mind_mem.mcp.tools.graph import graph_add_edge, propose_edge, propose_entity_merge

    if kind == "edge":
        pid = json.loads(propose_edge("STARGA", "supports", "MIND", "D-20261212-401", 0.8))["proposal_id"]
    else:
        assert "error" not in json.loads(graph_add_edge("loser", "depends_on", "target", "SRC-L"))
        assert "error" not in json.loads(graph_add_edge("winner", "supports", "anchor", "SRC-W"))
        pid = json.loads(propose_entity_merge("winner", "loser", "same record by review"))["proposal_id"]
    with KnowledgeGraph(default_db_path(ws)) as kg:
        approve = kg.approve_edge if kind == "edge" else kg.approve_entity_merge
        with transport_call(), pytest.raises(PermissionError, match="blank \\(unattributed\\) identity proposed"):
            approve(pid)
        with bind_current_agent("carol"):
            own = json.loads(propose_edge("A", "supports", "B", "D-20261212-402", 0.8))["proposal_id"]
        with pytest.raises(PermissionError, match="carol proposed"):  # the explicit approver of a library call is checked
            kg.approve_edge(own, approver="carol")
        with pytest.raises(UngatedWriteError):  # positive control: outside, the refusal passes and admission is next
            approve(pid)


def test_relation_signals_take_the_stamp_and_the_one_rule(ws: str, operator_local: str) -> None:
    from mind_mem.approval_identity import transport_call
    from mind_mem.block_parser import parse_file
    from mind_mem.graph_ingest import RelationTriple, approve_relation_signals, pending_relation_signals, stage_relation_signals

    with bind_current_agent("alice"):
        assert stage_relation_signals(ws, [RelationTriple("STARGA", "supports", "MIND", TARGET, 0.8)]) == 1
    assert stage_relation_signals(ws, [RelationTriple("STARGA", "depends_on", "MIND", TARGET, 0.8)]) == 1
    path = os.path.join(ws, "intelligence", "SIGNALS.md")
    stamps = {b["_id"]: b.get("ProposedBy") for b in parse_file(path) if b.get("Type") == "auto-capture-relation"}
    alice, blank = (next(sid for sid, who in stamps.items() if who == name) for name in ("alice", "anonymous"))
    assert len(stamps) == 2
    with bind_current_agent("alice"):
        assert "alice proposed" in approve_relation_signals(ws, [alice])["errors"][alice]
    with transport_call():
        assert "blank (unattributed) identity proposed" in approve_relation_signals(ws, [blank])["errors"][blank]
    with open(path, encoding="utf-8") as handle:  # make the blank one a legacy signal: no stamp line
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace("ProposedBy: anonymous\n", ""))
    assert "Unstamped proposal refused" in approve_relation_signals(ws, [blank])["errors"][blank]
    assert mm_main(["graph-backfill", "--approve", blank, alice]) == 0  # the CLI is the operator door
    assert pending_relation_signals(ws) == []


def _strip_stamp(path: str, stamp: str) -> None:
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(stamp, "", 1))


def test_a_legacy_proposal_needs_the_apply_cli_door(ws: str, operator_local: str) -> None:
    from mind_mem.apply_engine import apply_proposal

    pid = json.loads(_supersede())["proposal_id"]
    _strip_stamp(find_proposal(ws, pid)[1] or "", "ProposedBy: anonymous\n")
    assert "Unstamped proposal refused" in apply_proposal(ws, pid, dry_run=True)[1]  # a library call is no door
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    cli = subprocess.run(
        [sys.executable, "-m", "mind_mem.apply_engine", pid, ws, "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
    )
    assert cli.returncode == 0 and "Dry run OK" in cli.stdout, cli.stdout[-800:]


def test_a_legacy_graph_proposal_is_refused_without_the_door(ws: str, operator_local: str) -> None:
    from mind_mem.admission import UngatedWriteError
    from mind_mem.approval_identity import approving_as
    from mind_mem.mcp.tools.graph import approve_edge, propose_edge

    pid = json.loads(propose_edge("STARGA", "supports", "MIND", "D-20261212-401", 0.8))["proposal_id"]
    with KnowledgeGraph(default_db_path(ws)) as kg:
        kg._conn.execute("UPDATE edge_proposals SET metadata = '{}' WHERE proposal_id = ?", (pid,))
        kg._conn.commit()
        with bind_current_agent("carol"):
            assert "Unstamped proposal refused" in json.loads(approve_edge(pid))["error"]
        with pytest.raises(PermissionError, match="Unstamped"):
            kg.approve_edge(pid, approver="carol")
        with approving_as(operator_local), pytest.raises(UngatedWriteError):  # the door passes the refusal
            kg.approve_edge(pid)
