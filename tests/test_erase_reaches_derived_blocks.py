# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""An erase of a source withholds every block derived from it, on every user-scope surface.

Fixture: a canary source S. D1 is derived from S, D2 from D1, a lineage cycle
joins D1 and D2, E is joined to S only by a ``derived_from`` edge 31 days old,
and M is derived from S and from a second source T. Each block carries its own
marker.

* Positive control: before the delete, the registry sweep of every USER tool
  and resource serves all five markers, to an unbound and to a bound caller.
* After an erase-class delete of S through the MCP door: no USER tool or
  resource serves any of them, for the unbound caller and for the bound one,
  with ``include_pending=True``, and after a release decision that names D1.
* Mutations that must go red: no admission check, a walk capped at depth 1,
  no edge union.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from test_read_surface_acl_enumeration import _read_resource, sweep
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

from mind_mem.audit_context import bind_current_agent

S, T = "D-20260101-501", "D-20260101-502"
D1, D2, E, M = "IMP-D6-D1", "IMP-D6-D2", "IMP-D6-E", "IMP-D6-M"
MARKERS = {"zqD6SRC": S, "zqD6DONE": D1, "zqD6DTWO": D2, "zqD6EDGE": E, "zqD6MULTI": M}
DERIVED_MARKERS = frozenset(MARKERS) - {"zqD6SRC"}
RESOURCES = (
    "mind-mem://decisions",
    "mind-mem://tasks",
    "mind-mem://signals",
    "mind-mem://contradictions",
    "mind-mem://health",
    "mind-mem://ledger",
    "mind-mem://recall/frost%20telemetry%20rollout",
)
CALLERS = (None, "ops")


def _derived(sources: str) -> str:
    return f"\nDerivedFrom: {sources}"


def _seed(root: Path) -> None:
    """The canary corpus: S, T, D1 <- S, D2 <- D1, cycle D1 <-> D2, E <- S by an old edge only, M <- S and T."""
    from mind_mem import retrieval_graph, sqlite_index
    from mind_mem.block_lineage import add_block_edge

    _w(root, "decisions/DECISIONS.md", _blk(S, "zqD6SRCcanary") + _blk(T, "second source"))
    derived = (
        _blk(D1, "zqD6DONEcanary", extra=_derived(S))
        + _blk(D2, "zqD6DTWOcanary", extra=_derived(D1))
        + _blk(E, "zqD6EDGEcanary")
        + _blk(M, "zqD6MULTIcanary", extra=_derived(f"{S}, {T}"))
    )
    _w(root, "memory/IMPORTED.md", derived)
    ws_path = str(root)
    add_block_edge(ws_path, D1, D2, "derived_from")
    add_block_edge(ws_path, D2, D1, "derived_from")
    add_block_edge(ws_path, E, S, "derived_from")
    con = sqlite3.connect(os.path.join(ws_path, ".mind-mem-index", "recall.db"))
    con.execute("UPDATE co_retrieval SET updated_at = datetime('now', '-31 days') WHERE mem1_id = ? AND mem2_id = ?", (E, S))
    con.commit()
    con.close()
    retrieval_graph._retention_counter = 99  # the next logged recall runs the 30-day retention prune
    retrieval_graph.log_retrieval(ws_path, "prune probe", [{"_id": T, "score": 1.0}])
    sqlite_index.build_index(ws_path)


@pytest.fixture
def canary(ws: Path) -> Path:
    _seed(ws)
    return ws


def _engine_recall(root: Path, who: str | None) -> str:
    from mind_mem._recall_core import recall

    def go() -> str:
        return repr(recall(str(root), "frost telemetry rollout architecture", limit=50, include_pending=True))

    if who is None:
        return go()
    with bind_current_agent(who):
        return go()


def _get_blocks(root: Path, who: str | None) -> str:
    from test_read_surface_acl_enumeration import _call, _tools

    tool = _tools()["get_block"]
    return " ".join(_call(tool, root, who, block_id=block_id) for block_id in MARKERS.values())


def served(root: Path, who: str | None, *, full: bool = True) -> set[str]:
    """Every marker any USER tool, resource, id lookup or include_pending recall serves to *who*."""
    bodies: list[str] = [_engine_recall(root, who), _get_blocks(root, who)]
    if full:
        bodies += [body for responses in sweep(root, who).values() for body in responses]
        bodies += [_read_resource(root, who, uri) for uri in RESOURCES]
    return {marker for marker in MARKERS if any(marker in body for body in bodies)}


def erase(root: Path, block_id: str = S) -> str:
    """The erase-class delete of *block_id* through the MCP door, as an operator."""
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    previous = os.environ.get("MIND_MEM_SCOPE")
    os.environ["MIND_MEM_SCOPE"] = "admin"
    try:
        with use_workspace(str(root)):
            return delete_memory_item(block_id, rationale="erase the canary source")
    finally:
        os.environ["MIND_MEM_SCOPE"] = previous or "user"


def release(root: Path, block_id: str) -> None:
    """An active release decision that names *block_id* (the governed instrument that readmits by id)."""
    _w(root, "decisions/DECISIONS.md", _blk("D-20260101-503", "release decision", extra=f"\nReleases: {block_id}"))


def _status(root: Path, block_id: str) -> Any:
    from mind_mem.storage import get_block_store

    block = get_block_store(str(root)).get_by_id(block_id)
    return None if block is None else block.get("Status")


# --- the oracle -------------------------------------------------------------------


def test_the_canary_is_served_through_every_derived_block_before_the_delete(canary: Path) -> None:
    with sqlite3.connect(os.path.join(str(canary), ".mind-mem-index", "recall.db")) as con:
        kept = con.execute("SELECT kind FROM co_retrieval WHERE mem1_id = ? AND mem2_id = ?", (E, S)).fetchall()
    assert kept == [("derived_from",)], "the 31-day-old typed edge must survive the retention prune"
    for who in CALLERS:
        assert served(canary, who) == set(MARKERS), f"positive control failed for {who!r}"


def test_an_erase_withholds_every_derived_block_from_every_user_surface(canary: Path) -> None:
    reply = erase(canary)
    assert '"status": "deleted"' in reply, reply
    assert {block_id: _status(canary, block_id) for block_id in (D1, D2, E, M)} == dict.fromkeys((D1, D2, E, M), "tombstoned")
    assert _status(canary, T) == "active", "a second source of M is not derived from S and stays served"
    for who in CALLERS:
        assert not served(canary, who), f"{who!r} was served erased text"
    release(canary, D1)
    for who in CALLERS:
        assert not served(canary, who), f"a release decision naming {D1} readmitted it for {who!r}"


# --- mutations that must go red ------------------------------------------------------


def _leak_after_erase(root: Path) -> set[str]:
    erase(root)
    release(root, D1)
    return {marker for who in CALLERS for marker in served(root, who, full=False)} & DERIVED_MARKERS


def test_without_the_admission_check_a_release_readmits_the_tombstoned_block(canary: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import admissibility

    monkeypatch.setattr(admissibility, "is_tombstoned", lambda _status: False)
    assert "zqD6DONE" in _leak_after_erase(canary), "the oracle cannot see a missing admission check"


def test_a_walk_capped_at_depth_one_leaves_the_second_generation_served(canary: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import derivation_closure as closure

    real = closure.derivation_closure

    def depth_one(workspace: str, sources: Any, blocks: Any) -> dict[str, str]:
        roots = frozenset(sources)
        blocks = list(blocks)
        first = {bid for bid, rel in real(workspace, roots, blocks).items() if _parent_in(workspace, bid, roots, blocks)}
        return {bid: closure.RELATION_FIELD for bid in first}

    monkeypatch.setattr(closure, "derivation_closure", depth_one)
    assert "zqD6DTWO" in _leak_after_erase(canary), "the oracle cannot see a depth-capped walk"


def _parent_in(workspace: str, block_id: str, roots: frozenset[str], blocks: list[Any]) -> bool:
    from mind_mem import derivation_closure as closure

    by_field, by_edge = closure._field_index(blocks), closure._edge_index(workspace)
    return any(block_id in index.get(root, ()) for root in roots for index in (by_field, by_edge))


def test_without_the_edge_union_the_edge_only_block_stays_served(canary: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import derivation_closure as closure

    monkeypatch.setattr(closure, "_edge_index", lambda _workspace: {})
    assert "zqD6EDGE" in _leak_after_erase(canary), "the oracle cannot see a missing edge union"


# --- a non-active derived block under include_pending -------------------------------------

PENDING = {"zqD6PEND": "SIG-20260101-777", "zqD6QUAR": "SIG-20260101-778"}


def _pending_served(root: Path, who: str | None) -> set[str]:
    bodies = [_engine_recall(root, who)] + [body for responses in sweep(root, who).values() for body in responses]
    return {marker for marker in PENDING if any(marker in body for body in bodies)}


def test_an_erase_withholds_a_pending_derived_block_from_include_pending_recall(canary: Path) -> None:
    from mind_mem import sqlite_index

    statuses = {"zqD6PEND": "pending", "zqD6QUAR": "quarantined"}
    signals = "".join(
        f"[{bid}]\nType: decision\nDate: 2026-01-01\nStatement: {marker}canary frost telemetry rollout architecture\n"
        f"DerivedFrom: {S}\nStatus: {statuses[marker]}\n\n"
        for marker, bid in PENDING.items()
    )
    _w(canary, "intelligence/SIGNALS.md", signals)
    sqlite_index.build_index(str(canary))
    for who in CALLERS:
        assert "zqD6PEND" in _pending_served(canary, who), f"positive control: include_pending did not serve the pending block to {who!r}"
    assert '"status": "deleted"' in erase(canary)
    assert {bid: _status(canary, bid) for bid in PENDING.values()} == dict.fromkeys(PENDING.values(), "tombstoned")
    sqlite_index.build_index(str(canary))
    for who in CALLERS:
        assert not _pending_served(canary, who), f"{who!r} was served a non-active derived block after the erase"
