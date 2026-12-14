# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""The edge-kind filters and the status reach of the erase closure.

* Prune: the 30-day retention prune drops old co-occurrence rows only. An old
  typed edge of every kind (cites, contradicts, supersedes, derived_from and
  the rest) survives it.
* Edge relation: only a ``derived_from`` edge reaches a derived block. A
  co-occurrence row or a typed edge of any other kind never enters the closure.
* Status reach: a pending or quarantined derived block is in the frozen
  closure ids of the authorisation row and in the ceiling count, and the late
  pass tombstones one written while the delete scope is open.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from typing import Any

import pytest
from test_derivation_closure import DERIVED, S, T, _append, _blk, _chain, _mcp_erase, _status, ws  # noqa: F401
from test_erase_class_and_bounds import _admitted_rows, _configure

from mind_mem.block_lineage import ALLOWED_KINDS

TYPED_KINDS = tuple(sorted(ALLOWED_KINDS - {"cooccurrence"}))
OTHER_TYPED_KINDS = tuple(kind for kind in TYPED_KINDS if kind != "derived_from")
#: One derived block per status the active-only read would drop.
NON_ACTIVE = {"IMP-D6-PEND": "pending", "IMP-D6-QUAR": "quarantined"}


def _db(ws: str) -> str:
    return os.path.join(ws, ".mind-mem-index", "recall.db")


def _kinded(kind: str) -> str:
    return f"IMP-K-{kind.upper()}"


def _row_kind(ws: str, derived: str, source: str) -> Any:
    with sqlite3.connect(_db(ws)) as con:
        row = con.execute("SELECT kind FROM co_retrieval WHERE mem1_id = ? AND mem2_id = ?", (derived, source)).fetchone()
    return None if row is None else row[0]


def _run_prune(ws: str) -> None:
    from mind_mem import retrieval_graph

    retrieval_graph._retention_counter = 99  # the next logged recall runs the 30-day retention prune
    retrieval_graph.log_retrieval(ws, "prune probe", [{"_id": "Z-FRESH-1", "score": 1.0}, {"_id": "Z-FRESH-2", "score": 1.0}])


# --- the prune spares every typed kind ------------------------------------------------------


def test_the_prune_keeps_an_old_typed_edge_of_every_kind_and_drops_only_old_cooccurrence(ws: str) -> None:
    from mind_mem.block_lineage import add_block_edge

    assert {"cites", "contradicts", "supersedes", "derived_from"} <= set(TYPED_KINDS)
    for kind in OTHER_TYPED_KINDS:
        add_block_edge(ws, _kinded(kind), T, kind)
    with sqlite3.connect(_db(ws)) as con:
        old = con.execute("SELECT datetime('now', '-31 days')").fetchone()[0]
        con.execute("UPDATE co_retrieval SET updated_at = ?", (old,))
        insert = "INSERT INTO co_retrieval (mem1_id, mem2_id, weight, hit_count, updated_at) VALUES (?, ?, 1, 1, ?)"
        con.execute(insert, ("A-OLD-1", "B-OLD-1", old))
    _run_prune(ws)
    with sqlite3.connect(_db(ws)) as con:
        rows = con.execute("SELECT mem1_id, kind FROM co_retrieval").fetchall()
    kinds = sorted(kind for _id, kind in rows if not str(_id).startswith("Z-FRESH"))
    expected = sorted([*OTHER_TYPED_KINDS, *["derived_from"] * 3])
    assert kinds == expected, f"the prune removed a typed edge or kept an old co-occurrence: {kinds}"
    assert ("Z-FRESH-1", "cooccurrence") in rows, "the prune removed a fresh co-occurrence row"


# --- only a derived_from edge reaches a derived block ---------------------------------------


def test_no_cooccurrence_row_and_no_other_typed_kind_enters_the_closure(ws: str) -> None:
    from mind_mem import retrieval_graph
    from mind_mem.block_lineage import add_block_edge
    from mind_mem.derivation_closure import derivation_closure
    from mind_mem.storage import get_block_store

    blockers = {kind: _kinded(kind) for kind in OTHER_TYPED_KINDS}
    _append(ws, "memory/IMPORTED.md", "".join(_blk(block_id, f"a {kind} neighbour of the source") for kind, block_id in blockers.items()))
    for kind, block_id in blockers.items():
        add_block_edge(ws, block_id, S, kind)
    # the pair is stored low id first, so "A-CO-ONLY" sits in the derived column and S in the source column
    retrieval_graph.log_retrieval(ws, "co", [{"_id": "A-CO-ONLY", "score": 1.0}, {"_id": S, "score": 1.0}])
    assert _row_kind(ws, "A-CO-ONLY", S) == "cooccurrence", "positive control: the co-occurrence row toward S is missing"
    reached = derivation_closure(ws, {S}, get_block_store(ws).get_all())
    assert set(reached) == set(DERIVED), f"a non-lineage row reached the closure: {sorted(set(reached) - set(DERIVED))}"
    assert _mcp_erase(ws)["status"] == "deleted"
    assert {block_id: _status(ws, block_id) for block_id in blockers.values()} == dict.fromkeys(blockers.values(), "active")
    assert set(_admitted_rows(ws)[-1]["closure_ids"]) == set(DERIVED)


def test_a_cooccurrence_row_never_carries_an_erase_to_the_block_retrieved_with_it(ws: str) -> None:
    from mind_mem import retrieval_graph

    retrieval_graph.log_retrieval(ws, "co", [{"_id": S, "score": 1.0}, {"_id": T, "score": 1.0}])
    assert _row_kind(ws, S, T) == "cooccurrence", "positive control: the co-occurrence row toward T is missing"
    assert _mcp_erase(ws, T)["status"] == "deleted"
    assert _status(ws, S) == "active", "a block only co-retrieved with the erased one was tombstoned"
    assert S not in _admitted_rows(ws)[-1]["closure_ids"]


# --- a non-active derived block is reached ----------------------------------------------------


def _add_non_active(ws: str) -> None:
    text = "".join(_blk(bid, f"a {st} derivation", f"\nDerivedFrom: {S}", status=st) for bid, st in NON_ACTIVE.items())
    _append(ws, "memory/IMPORTED.md", text)


def test_pending_and_quarantined_derived_blocks_are_in_the_frozen_closure_and_tombstoned(ws: str) -> None:
    _add_non_active(ws)
    assert _mcp_erase(ws)["status"] == "deleted"
    frozen = set(_admitted_rows(ws)[-1]["closure_ids"])
    assert frozen == {*DERIVED, *NON_ACTIVE}, "a non-active derived block is missing from the frozen closure"
    assert {bid: _status(ws, bid) for bid in NON_ACTIVE} == dict.fromkeys(NON_ACTIVE, "tombstoned")


@pytest.mark.parametrize("ceiling, refused", [(len(DERIVED) + len(NON_ACTIVE) - 1, True), (len(DERIVED) + len(NON_ACTIVE), False)])
def test_the_ceiling_counts_pending_and_quarantined_derived_blocks(ws: str, ceiling: int, refused: bool) -> None:
    _add_non_active(ws)
    _configure(ws, {"max_closure": ceiling})
    rows = len(_chain(ws))
    reply = _mcp_erase(ws)
    if refused:
        assert reply.get("error") == "Delete refused by governance.", reply
        assert f"{len(DERIVED) + len(NON_ACTIVE)} derived blocks" in reply["detail"], reply
        assert _status(ws, S) == "active" and {bid: _status(ws, bid) for bid in NON_ACTIVE} == NON_ACTIVE
        assert len(_chain(ws)) == rows, "a refused erase wrote a chain row"
    else:
        assert reply["status"] == "deleted", reply


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("block_id", sorted(NON_ACTIVE))
def test_the_late_pass_tombstones_a_non_active_block_derived_while_the_scope_is_open(ws: str, block_id: str, raises: bool) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with pytest.raises(RuntimeError) if raises else contextlib.nullcontext():
        with get_gate(ws).admit_delete(S, rationale="erase the source block"):
            _append(ws, "memory/IMPORTED.md", _blk(block_id, "raced the delete", f"\nDerivedFrom: {S}", status=NON_ACTIVE[block_id]))
            assert get_block_store(ws).delete_block(S)
            if raises:
                raise RuntimeError("after the source went")
    assert _status(ws, block_id) == "tombstoned", "the late pass skipped a non-active derived block"


def test_the_closure_reads_the_corpus_with_no_status_filter(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import storage

    flags: list[Any] = []
    real = storage.get_block_store

    class _Spy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
            flags.append(active_only)
            return list(self._inner.get_all(active_only=active_only))

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(storage, "get_block_store", lambda workspace: _Spy(real(workspace)))
    from mind_mem.derivation_closure import late_derivations, plan_delete

    plan = plan_delete(ws, [S])
    late_derivations(ws, plan)
    assert flags == [False, False], f"the plan or the late pass read only active blocks: {flags}"
