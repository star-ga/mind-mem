# Copyright 2026 STARGA, Inc.
"""The edge door that can grow an erase closure is admin scope, and the erase keeps its fail-closed refusal.

* USER scope: an MCP ``add_block_edge(X, S, "derived_from")`` call is denied,
  writes no table row and no chain row, and the erase plan of S (ids and count)
  is the same before and after. No HTTP route mirrors the tool at USER scope.
* Positive control: the same call at admin scope adds X to the plan.
* Refusal kept: admin edges above the ceiling refuse the erase, remove nothing
  and name the count; one admin edge from a copy that cannot be tombstoned
  refuses and names the block.
"""

from __future__ import annotations

import os
import sqlite3

import pytest
from test_derivation_closure import DERIVED, S, _append, _blk, _chain, _mcp_erase, _status, ws  # noqa: F401
from test_erase_class_and_bounds import _configure

X = "IMP-D6N-EDGEX"
LEGACY = "D-20260101-651"


def _plan_ids(workspace: str) -> list[str]:
    from mind_mem.derivation_closure import plan_delete

    return sorted(plan_delete(workspace, [S]).reached)


def _edge_rows(workspace: str, src: str) -> int:
    with sqlite3.connect(os.path.join(workspace, ".mind-mem-index", "recall.db")) as con:
        return int(con.execute("SELECT COUNT(*) FROM co_retrieval WHERE mem1_id = ?", (src,)).fetchone()[0])


def _mcp_edge(workspace: str, src: str) -> str:
    from test_read_surface_acl_enumeration import _call, _tools

    return _call(_tools()["add_block_edge"], workspace, None, src=src, dst=S, kind="derived_from")


@pytest.fixture
def with_x(ws: str) -> str:  # noqa: F811
    _append(ws, "memory/IMPORTED.md", _blk(X, "a block with no derivation"))
    return ws


def test_a_user_scope_edge_call_is_denied_and_leaves_the_erase_plan_unchanged(with_x: str, monkeypatch: pytest.MonkeyPatch) -> None:
    before, rows = _plan_ids(with_x), len(_chain(with_x))
    assert before == sorted(DERIVED) and len(before) == 4
    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    reply = _mcp_edge(with_x, X)
    assert "Permission denied" in reply and "requires admin scope" in reply, reply
    assert _edge_rows(with_x, X) == 0, "a denied call wrote an edge row"
    assert len(_chain(with_x)) == rows, "a denied call wrote a chain row"
    assert _plan_ids(with_x) == before, "a USER-scope caller changed the erase closure"


def test_no_http_route_mirrors_the_edge_door_at_user_scope() -> None:
    from mind_mem.http_transport import ROUTES
    from mind_mem.mcp.infra.acl import ADMIN_TOOLS, USER_TOOLS

    assert "add_block_edge" in ADMIN_TOOLS and "add_block_edge" not in USER_TOOLS
    assert [route.path for route in ROUTES if route.mirrors == "add_block_edge" and route.scope != "admin"] == []


def test_the_same_call_at_admin_scope_adds_the_block_to_the_plan(with_x: str) -> None:
    assert X not in _plan_ids(with_x)
    assert '"ok": true' in _mcp_edge(with_x, X)
    assert X in _plan_ids(with_x), "positive control: an admin edge reaches the closure"


def test_admin_edges_above_the_ceiling_refuse_the_erase_and_name_the_count(with_x: str) -> None:
    _configure(with_x, {"max_closure": len(DERIVED)})
    assert '"ok": true' in _mcp_edge(with_x, X)
    rows = len(_chain(with_x))
    reply = _mcp_erase(with_x)
    assert reply.get("error") == "Delete refused by governance.", reply
    assert f"{len(DERIVED) + 1} derived blocks exceed the configured ceiling of {len(DERIVED)}" in reply["detail"], reply
    assert len(_chain(with_x)) == rows and _status(with_x, S) == "active" and _status(with_x, X) == "active"


def test_an_admin_edge_from_a_copy_that_cannot_be_tombstoned_refuses_and_names_it(ws: str) -> None:  # noqa: F811
    _append(ws, "shared/decisions/LEGACY.md", _blk(LEGACY, "a copy outside its canonical file"))
    assert '"ok": true' in _mcp_edge(ws, LEGACY)
    rows = len(_chain(ws))
    reply = _mcp_erase(ws)
    assert reply.get("error") == "Delete refused by governance.", reply
    assert f"{LEGACY} in shared is outside the canonical file" in reply["detail"], reply
    assert len(_chain(ws)) == rows and _status(ws, S) == "active"
