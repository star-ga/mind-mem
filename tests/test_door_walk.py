"""The door walk follows every indirection a tool uses to reach a staging or approval function.

Regression: ``staged_change`` called ``approve_apply.__wrapped__``
and ``propose_update.__wrapped__``, the walk read only direct calls, and so
a registered approval door had no driver. The walk now follows a call
through ``.__wrapped__``, ``functools.partial``, a literal ``getattr``, a
local alias and a module dispatch table. Two guards cover what it cannot
read: a lookup by a computed name, and a door held as a value (a callback
or a handler) by a function that does not call it. Each one needs a
reviewed reason here, so a new indirection fails CI.
"""

from __future__ import annotations

import ast
import json
import os
import textwrap

import pytest
import test_staging_doors_stamp as stamp_tests
from _door_walk import (
    APPROVAL_SEEDS,
    SEEDS,
    SRC,
    call_map,
    call_map_of,
    callee_name,
    dynamic_lookups,
    held_doors,
    package_modules,
    reach_of,
    registered,
    staging_names,
)

from mind_mem.audit_context import bind_current_agent

APPROVERS, NOT_STAGING, _staged_proposer = stamp_tests.APPROVERS, stamp_tests.NOT_STAGING, stamp_tests._staged_proposer
ws = stamp_tests.ws  # the shared staging workspace fixture

_CONTROL = """
import functools, operator
from x import governance
SEED_TABLE = {"approve": governance.seed}
def direct(): seed()
def wrapped(): governance.seed.__wrapped__(1)
def twice(): governance.seed.__wrapped__.__wrapped__(1)
def part(): return functools.partial(governance.seed, 1)()
def bare_part(): return partial(seed)()
def lookup(): return getattr(governance, "seed")()
def getter(): return operator.attrgetter("seed")(governance)()
def alias():
    handler = governance.seed.__wrapped__
    return handler()
def table(k): return SEED_TABLE[k]()
def table_get(k): return SEED_TABLE.get(k)()
def remote_table(k): return governance.SEED_TABLE[k]()
def local_table(k):
    ops = {"a": governance.seed}
    return ops[k]()
def shadow(seed): return run(seed)
def shadow_alias(seed):
    handler = seed
    return handler()
def shadow_partial(seed): return functools.partial(seed, 1)()
def other(): return governance.other()
"""


def _control_reach() -> frozenset[str]:
    return reach_of(call_map_of([ast.parse(textwrap.dedent(_CONTROL))]), frozenset({"seed"}))


@pytest.mark.parametrize(
    "door",
    ["direct", "wrapped", "twice", "part", "bare_part", "lookup", "getter", "alias", "table", "table_get", "remote_table", "local_table"],
)
def test_the_walk_follows_each_indirection(door: str) -> None:
    assert door in _control_reach()


@pytest.mark.parametrize("name", ["shadow", "shadow_alias", "shadow_partial", "other"])
def test_the_walk_does_not_follow_a_local_name_or_another_function(name: str) -> None:
    assert name not in _control_reach()  # a parameter named like a door is a local, not that door


def test_the_staged_change_tool_is_both_a_staging_and_an_approval_door() -> None:
    assert "staged_change" in registered() & staging_names(SEEDS)
    assert "staged_change" in registered() & staging_names(APPROVAL_SEEDS)
    assert "staged_change" in APPROVERS and "staged_change" in NOT_STAGING


def _proposal_blocks(ws: str) -> int:
    path = os.path.join(ws, "intelligence", "proposed", "EDITS_PROPOSED.md")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as handle:
        return handle.read().count("\nProposalId:")


@pytest.mark.parametrize("who", ["alice", ""])
def test_the_staged_change_propose_phase_stages_no_proposal(ws: str, who: str) -> None:
    """The reason NOT_STAGING gives for staged_change, driven: a signal, never a proposal file."""
    from mind_mem.mcp.tools.public import staged_change

    before = _proposal_blocks(ws)
    with bind_current_agent(who):
        reply = json.loads(
            staged_change("propose", block_type="decision", statement="the build uses tool D", rationale="chosen in the review")
        )
    assert "error" not in reply and "proposal_id" not in reply, reply
    assert _proposal_blocks(ws) == before


def test_the_staged_change_approve_phase_refuses_a_bound_self_approval(ws: str) -> None:
    from mind_mem.apply_engine import find_proposal
    from mind_mem.mcp.tools.governance import propose_update
    from mind_mem.mcp.tools.public import staged_change

    with bind_current_agent("alice"):
        raw = propose_update(
            block_type="decision", statement="the build uses tool B", rationale="replaced in review", supersedes="D-20261212-201"
        )
        assert _staged_proposer(ws, raw) == "alice"
        reply = json.loads(staged_change("approve", proposal_id=json.loads(raw)["proposal_id"], dry_run=False))
    assert reply.get("status") != "applied" and "Self-approval refused: alice proposed" in str(reply), reply
    assert find_proposal(ws, json.loads(raw)["proposal_id"])[0]["Status"] == "staged"


def _closure(roots: set[str]) -> set[str]:
    calls, seen, todo = call_map(), set(roots), list(roots)
    while todo:
        for ref in calls.get(todo.pop(), frozenset()):
            if ref in calls and ref not in seen:
                seen.add(ref)
                todo.append(ref)
    return seen


#: Lookups by a computed name in code a transport can reach (module, function), each reviewed.
COMPUTED_LOOKUPS = {
    (
        "api/grpc_server.py",
        "handle_governance",
    ): "reads module and tool from its ops table of quoted pairs; the adapter test reads each quoted name",
    (
        "block_store_postgres_replica.py",
        "_run_on_replica",
    ): "routes the block store reads its own methods name; no store read stages or approves",
    ("compliance/detectors.py", "load_external_detector"): "loads an operator-configured detector class, which only classifies text",
    ("event_fanout.py", "publish"): "picks the log level method of the logger",
    ("served_ledger.py", "_hashed_values"): "reads the dataclass fields of a ledger row",
    ("served_ledger.py", "to_row"): "reads the dataclass fields of a ledger row",
    ("skill_opt/fleet_bridge.py", "_ensure_init"): "picks a provider class from its configured vendor table",
    ("streaming.py", "as_dict"): "reads the counters of the stream status",
}


def test_every_computed_lookup_a_transport_reaches_is_reviewed() -> None:
    adapters = {
        n.name
        for a in ("api/rest.py", "api/grpc_server.py")
        for n in ast.walk(ast.parse((SRC / a).read_text(encoding="utf-8")))
        if isinstance(n, ast.FunctionDef)
    }
    reach = _closure(set(registered()) | adapters)
    found = {(rel, fn) for rel, tree in package_modules() for fn, _line in dynamic_lookups(tree) if fn in reach}
    assert ("api/grpc_server.py", "handle_governance") in found  # positive control
    assert found == set(COMPUTED_LOOKUPS), "review each computed lookup (and drop a stale entry)"


#: Functions that hold a door as a value without calling it, each reviewed.
HELD_BY = {
    "register": "an MCP tool registration: every registered tool is read from the live registry above",
    "build_parser": "a mm CLI subcommand handler: the CLI is the operator door, not a transport",
    "start": "the daemon thread target: the operator starts it, and its dream cycle stages signals only (see NOT_STAGING)",
    "add_parsers": "the ergonomics mm subcommand handlers (sync, inline): the CLI is the operator door, not a transport",
    "_observed_sight": "the sighting leg of propose_update, under that tool's own ACL decorator (test_ergonomics_sightings drives it)",
}


def test_every_door_held_as_a_value_is_reviewed() -> None:
    held = held_doors(staging_names(SEEDS) | staging_names(APPROVAL_SEEDS))
    assert ("mcp/tools/public.py", "register", "staged_change") in held  # positive control
    assert {fn for _mod, fn, _door in held} == set(HELD_BY), sorted(held)
    for mod, fn, door in held:
        assert fn != "register" or (mod.startswith("mcp/tools/") and door in registered()), (mod, fn, door)
        assert fn != "build_parser" or mod == "mm_cli.py", (mod, fn, door)
        assert fn != "start" or (mod, door) == ("daemon.py", "_run_loop"), (mod, fn, door)
        assert fn != "add_parsers" or (mod, door) in {("ergonomics/cli.py", "_sync"), ("ergonomics/cli.py", "_inline")}, (mod, fn, door)
        assert fn != "_observed_sight" or (mod, door) == ("ergonomics/hooks.py", "propose_update"), (mod, fn, door)
    assert "_run_loop" not in staging_names(APPROVAL_SEEDS)  # the daemon approves nothing


def test_positive_control_a_held_callback_is_found() -> None:
    probe = ("zz_probe.py", ast.parse("def wire(bus):\n    bus.on('x', approve_apply)\n"))
    assert ("zz_probe.py", "wire", "approve_apply") in held_doors(staging_names(APPROVAL_SEEDS), (*package_modules(), probe))
    calling = ("zz_probe.py", ast.parse("def wire(bus):\n    bus.on('x', approve_apply)\n    approve_apply('p')\n"))
    assert not any(fn == "wire" for _m, fn, _d in held_doors(staging_names(APPROVAL_SEEDS), (*package_modules(), calling)))


def test_positive_control_a_computed_lookup_is_found() -> None:
    tree = ast.parse("def door(mod, name):\n    return getattr(mod, name)()\ndef fixed(mod):\n    return getattr(mod, 'x')()\n")
    assert [fn for fn, _line in dynamic_lookups(tree)] == ["door"]


#: Stdlib HTTP routes that reach a stamp writer, each driven with each static token.
HTTP_STAGING_ROUTES = {
    "_handle_consolidate": "binds the canonical principal of the credential (test_one_credential_one_principal drives it)",
}


def test_the_stdlib_http_transport_approves_nothing_and_each_staging_route_is_reviewed() -> None:
    """The stdlib HTTP transport names a token ``http:tok:<digest>``: no route of it may approve, and a staging route is reviewed."""
    tree = ast.parse((SRC / "http_transport.py").read_text(encoding="utf-8"))
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and callee_name(c.func) == "Route" and len(c.args) > 2]
    routes = {callee_name(c.args[2]) for c in calls}
    functions = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert {"_handle_consolidate", "_handle_delete_memory", "_handle_clear"} <= routes  # positive control: the route table is read
    assert not _closure(functions) & staging_names(APPROVAL_SEEDS), "a stdlib HTTP route reaches an approval function"
    assert routes & staging_names(SEEDS) == set(HTTP_STAGING_ROUTES)
