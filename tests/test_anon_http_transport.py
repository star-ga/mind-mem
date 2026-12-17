# Copyright 2026 STARGA, Inc.
"""Anonymous loopback MCP HTTP under a namespace ACL, through real server processes.

``--allow-unauthenticated-localhost`` with no token: while a namespace ACL is
configured (or invalid) every tool call and resource read answers the refusal
and no canary class; the start logs one event. Controls: no ACL serves the
pinned unbound reach, a bound token reads ``shared`` only, a stdio server that
inherits the opt-in variable stays unbound, and a launcher with the gate
removed serves the canaries again.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from anon_http_harness import EVENT, GATE_REMOVED, INVALID_EVENT, SRC, STDIO_EVENT, Probes, http_server, probe, text_of
from stdio_reach_fixture import add_custom_namespace, classes_in, server_env
from test_read_surface_acl_enumeration import QUERY
from test_read_surface_acl_tools import ws  # noqa: F401
from test_stdio_unbound_reach import SELECTOR_PROBES, SELECTOR_ROW, UNBOUND_ID_REACH, UNBOUND_REACH

from mind_mem.mcp.infra.http_auth import ALLOW_UNAUTH_ENV
from mind_mem.read_authz import WORKSPACE_LEVEL_TRANSPORT_REFUSAL

REFUSAL = json.dumps([json.dumps({"error": WORKSPACE_LEVEL_TRANSPORT_REFUSAL})])
ACL = "mind-mem-acl.json"


@pytest.fixture
def uws(ws: Path) -> Path:  # noqa: F811
    add_custom_namespace(ws)
    return ws


def _assert_refused(got: Probes, stderr: str) -> None:
    for body in got.bodies():
        assert body == REFUSAL, body[:300]
        assert classes_in(body) == frozenset(), body[:300]
    assert classes_in(got.tools) == frozenset() and classes_in(got.resources) == frozenset()
    assert len(json.loads(got.tools)) > 100, "the tool list answers"
    assert stderr.count(EVENT) == 1, stderr[-3000:]


def _assert_unbound_reach(got: Probes) -> None:
    assert classes_in(got.recall) == UNBOUND_REACH["recall"], got.recall[:300]
    assert classes_in(got.decisions) == UNBOUND_REACH["mind-mem://decisions"], got.decisions[:300]
    reach = {cls: classes_in(body) for cls, body in got.selected.items() if classes_in(body)}
    assert reach == UNBOUND_ID_REACH[SELECTOR_ROW], got.selected


@pytest.mark.parametrize(
    "extra",
    [{"MIND_MEM_SCOPE": "admin"}, {"MIND_MEM_SCOPE": "admin", "MIND_MEM_ACL_DISABLED": "1"}],
    ids=["admin-scope", "admin-scope-acl-disabled"],
)
def test_every_call_is_refused_under_an_acl(uws: Path, tmp_path: Path, extra: dict[str, str]) -> None:
    with http_server(uws, tmp_path, extra) as server:
        [got] = probe(server)
        _assert_refused(got, server.stderr())
        assert "acl_denied" in server.stderr() and "introspection_failed" not in server.stderr()


def test_positive_control_without_an_acl_serves_the_unbound_reach(uws: Path, tmp_path: Path) -> None:
    (uws / ACL).unlink()
    with http_server(uws, tmp_path, {"MIND_MEM_SCOPE": "admin"}) as server:
        [got] = probe(server)
        _assert_unbound_reach(got)
        assert WORKSPACE_LEVEL_TRANSPORT_REFUSAL not in got.admin, got.admin[:300]
        assert EVENT not in server.stderr()


def test_a_bound_token_reads_shared_only_and_is_not_refused(uws: Path, tmp_path: Path) -> None:
    acl = json.loads((uws / ACL).read_text(encoding="utf-8"))
    acl["agents"]["mind-mem-user"] = {"namespaces": ["shared"], "read": ["shared"], "write": []}
    (uws / ACL).write_text(json.dumps(acl), encoding="utf-8")
    token = "t" * 40
    with http_server(uws, tmp_path, {"MIND_MEM_TOKEN": token}) as server:
        [got] = probe(server, token=token)
        assert classes_in(got.recall) == {"shared"}, got.recall[:300]
        assert {cls for cls, body in got.selected.items() if classes_in(body)} == {"shared"}, got.selected
        assert WORKSPACE_LEVEL_TRANSPORT_REFUSAL not in got.recall + "".join(got.selected.values())
        assert EVENT not in server.stderr()


@pytest.mark.parametrize("state", ["agents-list", "dangling-link"])
def test_an_invalid_acl_is_refused_and_logged(uws: Path, tmp_path: Path, state: str) -> None:
    (uws / ACL).unlink()
    if state == "agents-list":
        (uws / ACL).write_text(json.dumps({"agents": []}), encoding="utf-8")
    else:
        os.symlink(uws / "no-such-acl.json", uws / ACL)
    with http_server(uws, tmp_path) as server:
        [got] = probe(server)
        _assert_refused(got, server.stderr())
        assert server.stderr().count(INVALID_EVENT) >= 1, server.stderr()[-3000:]


def test_an_acl_written_after_the_start_refuses_the_next_call(uws: Path, tmp_path: Path) -> None:
    text = (uws / ACL).read_text(encoding="utf-8")
    (uws / ACL).unlink()
    with http_server(uws, tmp_path) as server:
        before, after = probe(server, rounds=2, between=lambda: (uws / ACL).write_text(text, encoding="utf-8"))
        _assert_unbound_reach(before)
        assert after.bodies() == [REFUSAL] * len(after.bodies()), after.recall[:300]
        assert EVENT not in server.stderr(), "no ACL at the start: no start event"


def test_planted_fault_gate_removed_serves_the_canaries_again(uws: Path, tmp_path: Path) -> None:
    with http_server(uws, tmp_path, launcher=GATE_REMOVED) as server:
        [got] = probe(server)
    assert classes_in(got.recall), "mutation had no effect: the gate-removed server still returned no canary"
    _assert_unbound_reach(got)


async def _stdio(ws: Path, errlog: object) -> tuple[str, dict[str, str]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {**server_env(SRC), "MIND_MEM_WORKSPACE": str(ws), ALLOW_UNAUTH_ENV: "1"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "mind_mem.mcp.server"], env=env, cwd=str(ws))
    async with stdio_client(params, errlog=errlog) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            recall = text_of(await session.call_tool("recall", {"query": QUERY, "limit": 50}))
            selected = {
                cls: text_of(await session.call_tool("get_block", {"block_id": bid, "namespace": sel})).replace(bid, "")
                for cls, (sel, bid) in SELECTOR_PROBES.items()
            }
    return recall, selected


def test_a_stdio_server_with_the_opt_in_variable_stays_unbound(uws: Path, tmp_path: Path) -> None:
    log = tmp_path / "stdio.err"
    with log.open("w", encoding="utf-8") as errlog:
        recall, selected = asyncio.run(asyncio.wait_for(_stdio(uws, errlog), timeout=240))
    stderr = log.read_text(encoding="utf-8")
    assert classes_in(recall) == UNBOUND_REACH["recall"], recall[:300]
    assert {c: classes_in(b) for c, b in selected.items() if classes_in(b)} == UNBOUND_ID_REACH[SELECTOR_ROW]
    assert WORKSPACE_LEVEL_TRANSPORT_REFUSAL not in recall
    assert stderr.count(STDIO_EVENT) == 1 and EVENT not in stderr, stderr[-3000:]
