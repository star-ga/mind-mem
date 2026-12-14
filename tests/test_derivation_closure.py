# Copyright 2026 STARGA, Inc.
"""The erase closure: relation, bound, class, write order, op-span journal undo, prune exemption, producer field.

Each test names the behaviour it pins. The user-surface oracle (every USER tool
and resource, bound and unbound) is ``tests/test_erase_reaches_derived_blocks.py``.
"""

from __future__ import annotations

import inspect
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

S, T = "D-20260101-501", "D-20260101-502"
D1, D2, E, M = "IMP-D6-D1", "IMP-D6-D2", "IMP-D6-E", "IMP-D6-M"
DERIVED = (D1, D2, E, M)


def _blk(block_id: str, statement: str, extra: str = "", status: str = "active", date: str = "2026-01-01") -> str:
    return f"[{block_id}]\nType: Decision\nDate: {date}\nStatement: {statement}{extra}\nStatus: {status}\n\n"


def _append(ws: str, rel: str, text: str) -> None:
    path = os.path.join(ws, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """S and T; D1 <- S, D2 <- D1, a D1 <-> D2 edge cycle, E <- S by an edge only, M <- S and T."""
    from mind_mem.block_lineage import add_block_edge

    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    _append(root, "decisions/DECISIONS.md", _blk(S, "source text") + _blk(T, "second source"))
    derived = _blk(D1, "one", f"\nDerivedFrom: {S}") + _blk(D2, "two", f"\nDerivedFrom: {D1}") + _blk(E, "edge only")
    _append(root, "memory/IMPORTED.md", derived + _blk(M, "two sources", f"\nDerivedFrom: {S}, {T}"))
    add_block_edge(root, D1, D2, "derived_from")
    add_block_edge(root, D2, D1, "derived_from")
    add_block_edge(root, E, S, "derived_from")
    return root


def _status(ws: str, block_id: str) -> Any:
    from mind_mem.storage import get_block_store

    block = get_block_store(ws).get_by_id(block_id)
    return None if block is None else block.get("Status")


def _mcp_erase(ws: str, block_id: str = S) -> dict[str, Any]:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    with use_workspace(ws):
        return dict(json.loads(delete_memory_item(block_id, rationale="erase the source block")))


def _http_erase(ws: str, block_id: str = S) -> dict[str, Any]:
    from mind_mem import http_transport

    status, body = http_transport._handle_delete_memory(ws, block_id)
    return {"status": "deleted" if status == 200 else status, **body}


def _chain(ws: str) -> list[dict[str, Any]]:
    with open(os.path.join(ws, "memory", "evidence_chain.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- relation and bound -------------------------------------------------------------


def test_the_closure_follows_both_relations_through_a_cycle_with_no_depth_cap(ws: str) -> None:
    from mind_mem.derivation_closure import RELATION_EDGE, RELATION_FIELD, derivation_closure
    from mind_mem.storage import get_block_store

    chain = "".join(_blk(f"IMP-G{n}", f"generation {n}", f"\nDerivedFrom: {'IMP-G' + str(n - 1) if n > 1 else D2}") for n in range(1, 7))
    _append(ws, "memory/IMPORTED.md", chain)
    reached = derivation_closure(ws, {S}, get_block_store(ws).get_all())
    assert set(reached) == {*DERIVED, *(f"IMP-G{n}" for n in range(1, 7))}, "a walk deeper than three hops was cut"
    assert reached[E] == RELATION_EDGE and reached[D1] == RELATION_FIELD and reached["IMP-G6"] == RELATION_FIELD
    assert S not in reached and T not in reached
    assert derivation_closure(ws, {T}, get_block_store(ws).get_all()) == {M: RELATION_FIELD}, "a later DerivedFrom entry was missed"
    assert "" not in derivation_closure(ws, {S}, [{"DerivedFrom": S}]), "a row with no id entered the closure"


@pytest.mark.parametrize("door", [_mcp_erase, _http_erase])
def test_an_erase_through_a_door_tombstones_the_closure_and_removes_the_source(ws: str, door: Any) -> None:
    assert door(ws)["status"] == "deleted"
    assert _status(ws, S) is None
    assert {block_id: _status(ws, block_id) for block_id in DERIVED} == dict.fromkeys(DERIVED, "tombstoned")
    assert _status(ws, T) == "active"


def test_an_erase_over_the_ceiling_is_refused_with_nothing_written(ws: str) -> None:
    config_path = os.path.join(ws, "mind-mem.json")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["derivation_closure"] = {"max_closure": 3}
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    rows = len(_chain(ws))
    reply = _mcp_erase(ws)
    assert reply["error"] == "Delete refused by governance." and "4 derived blocks" in reply["detail"], reply
    assert _status(ws, S) == "active" and all(_status(ws, block_id) == "active" for block_id in DERIVED)
    assert len(_chain(ws)) == rows, "a refused erase wrote a chain row"
    config["derivation_closure"] = {"max_closure": 4}
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    assert _mcp_erase(ws)["status"] == "deleted", "a closure at the ceiling is allowed"


def test_a_batch_erase_tombstones_the_closure_of_every_id_outside_the_batch(ws: str) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with get_gate(ws).admit_delete_batch("batch-erase", [S, D1], rationale="erase two blocks in one decision"):
        assert all(get_block_store(ws).delete_block(block_id) for block_id in (S, D1))
    assert _status(ws, D1) is None and _status(ws, S) is None
    assert {block_id: _status(ws, block_id) for block_id in (D2, E, M)} == dict.fromkeys((D2, E, M), "tombstoned")


def test_a_workspace_with_no_edge_index_still_erases_through_the_field(ws: str) -> None:
    os.remove(os.path.join(ws, ".mind-mem-index", "recall.db"))
    assert _mcp_erase(ws)["status"] == "deleted"
    assert _status(ws, D2) == "tombstoned" and _status(ws, E) == "active", "only the edge-reached block is out of reach"


def test_an_unreadable_edge_index_refuses_the_erase(ws: str) -> None:
    with open(os.path.join(ws, ".mind-mem-index", "recall.db"), "wb") as handle:
        handle.write(b"not a database" * 100)
    reply = _mcp_erase(ws)
    assert reply["error"] == "Delete refused by governance." and "lineage edges cannot be read" in reply["detail"], reply
    assert _status(ws, S) == "active" and _status(ws, D1) == "active"


# --- receipts and order ----------------------------------------------------------------


def test_the_authorisation_row_comes_first_then_the_tombstones_then_the_source_removal(ws: str) -> None:
    start = len(_chain(ws))
    _mcp_erase(ws)
    rows = [row["metadata"] for row in _chain(ws)[start:]]
    phases = [(meta.get("delete_phase") or meta.get("door") or meta.get("scope_outcome")) for meta in rows]
    assert phases == ["admitted", "derivation_closure.tombstone", "ok", "removed"], phases
    admitted = rows[0]
    assert admitted["delete_class"] == "erase" and admitted["closure_ids"] == sorted(DERIVED)
    assert admitted["closure_relations"][E] == "edge:derived_from" and admitted["closure_relations"][M] == "field:DerivedFrom"
    assert not any(row.get("action") == "FORGET" for row in _chain(ws)), "a door delete adds no FORGET row"


def test_a_second_erase_does_not_rewrite_a_block_already_tombstoned(ws: str) -> None:
    from mind_mem.derivation_closure import plan_delete, tombstone_closure
    from mind_mem.governance_gate import get_gate

    gate = get_gate(ws)
    assert tombstone_closure(gate, plan_delete(ws, {S}), "test", "") == tuple(sorted(DERIVED))
    assert tombstone_closure(gate, plan_delete(ws, {T}), "test", "") == (), "an existing tombstone was written again"
    assert _status(ws, M) == "tombstoned"


# --- class -----------------------------------------------------------------------------


def test_a_retire_door_does_not_propagate(ws: str) -> None:
    from mind_mem import compaction

    signal = "SIG-20200101-001"
    _append(ws, "intelligence/SIGNALS.md", _blk(signal, "an old resolved signal", status="resolved", date="2020-01-01"))
    _append(ws, "memory/IMPORTED.md", _blk("IMP-D6-FROMSIG", "derived from a signal", f"\nDerivedFrom: {signal}"))
    removed = compaction.compact_signals(ws, days=30)
    assert removed == [f"Removed signal {signal} (resolved)"]
    assert _status(ws, "IMP-D6-FROMSIG") == "active", "an expiry sweep tombstoned a derived block"
    admitted = [row["metadata"] for row in _chain(ws) if row["metadata"].get("door") == "compaction.compact_signals"]
    assert admitted and admitted[0]["delete_class"] == "retire" and "closure_ids" not in admitted[0]


def test_no_caller_argument_sets_the_class(ws: str) -> None:
    from mind_mem import http_transport
    from mind_mem.governance_gate import GovernanceGate, get_gate
    from mind_mem.mcp.tools.memory_ops import delete_memory_item
    from mind_mem.storage import get_block_store

    with get_gate(ws).admit_delete(S, rationale="a forged class key", metadata={"delete_class": "retire"}):
        assert get_block_store(ws).delete_block(S)
    assert _status(ws, D1) == "tombstoned", "a metadata key chose the class"
    assert [row["metadata"] for row in _chain(ws) if row["metadata"].get("delete_phase") == "admitted"][-1]["delete_class"] == "erase"
    for fn in (GovernanceGate.admit_delete, GovernanceGate.admit_delete_batch, delete_memory_item, http_transport._handle_delete_memory):
        assert not {"delete_class", "door_class", "propagate"} & set(inspect.signature(fn).parameters), fn


# --- admission check ------------------------------------------------------------------


def test_neither_the_allow_list_nor_a_release_readmits_a_tombstone() -> None:
    from mind_mem.admissibility import admit_corpus, admit_leg

    row = {"_id": D1, "Status": "Tombstoned", "status": "tombstoned"}
    assert admit_leg([row], releases=frozenset({D1}), allow=frozenset({"tombstoned"})) == []
    assert admit_corpus([row], releases=frozenset({D1}), allow=frozenset({"tombstoned"})) == []
    assert admit_leg([{**row, "status": "active"}]) != [], "positive control: the same row with a live status is served"


# --- undo -------------------------------------------------------------------------------


def test_no_apply_op_removes_a_block() -> None:
    """No apply op reaches the delete scope today, so no apply removal round trip exists to test."""
    from mind_mem.apply_engine import VALID_OPS

    removing = {op for op in VALID_OPS if any(word in op for word in ("delete", "remove", "erase", "drop", "purge"))}
    assert not removing, f"an apply op removes blocks ({removing}): add the apply erase-then-rollback round trip"


def test_tombstone_writes_inside_an_apply_op_span_are_journaled_and_restored(ws: str) -> None:
    """Pins the journal mechanism only. The erase is the MCP door, run inside a hand-opened op span, a state no apply reaches."""
    from mind_mem.admission import admit_read_one
    from mind_mem.apply_undo import _target
    from mind_mem.record_undo import BEST_EFFORT, undo_records
    from mind_mem.rollback_rows import _APPLY
    from mind_mem.storage import get_block_store
    from mind_mem.undo_journal import begin_op, end_op, load, open_journal

    token = _APPLY.set({"ws": ws, "snap_id": "20261213-000006"})
    try:
        open_journal(ws, "20261213-000006")
        begin_op(0)  # an apply op span: every store write inside it is journaled
        try:
            assert _mcp_erase(ws)["status"] == "deleted"
        finally:
            end_op()
        journal = load(_APPLY.get()["journal"])
    finally:
        _APPLY.reset(token)
    assert journal is not None and {D1, D2, E, M} <= {key[1] for key in journal.records}, "tombstones were not journaled"
    assert _status(ws, D1) == "tombstoned"
    result = undo_records(ws, journal, BEST_EFFORT, target=_target(ws))
    assert D1 in result.restored, result
    assert _status(ws, D1) == "active"
    assert admit_read_one(get_block_store(ws).get_by_id(D1), workspace=ws).sole is not None, "the rollback did not serve D1 again"


# --- prune exemption and producers ---------------------------------------------------------


def test_the_retention_prune_spares_typed_lineage_edges(ws: str) -> None:
    from mind_mem import retrieval_graph

    db = os.path.join(ws, ".mind-mem-index", "recall.db")
    with sqlite3.connect(db) as con:
        con.execute("UPDATE co_retrieval SET updated_at = datetime('now', '-31 days')")
        old_cooccurrence = "INSERT INTO co_retrieval (mem1_id, mem2_id, weight, hit_count, updated_at) VALUES ('A-1', 'B-1', 1, 1, ?)"
        con.execute(old_cooccurrence, (con.execute("SELECT datetime('now', '-31 days')").fetchone()[0],))
    retrieval_graph._retention_counter = 99
    retrieval_graph.log_retrieval(ws, "prune probe", [{"_id": T, "score": 1.0}])
    with sqlite3.connect(db) as con:
        kinds = sorted(row[0] for row in con.execute("SELECT kind FROM co_retrieval WHERE updated_at < datetime('now', '-30 days')"))
    assert kinds == ["derived_from"] * 3, f"the prune removed a typed edge or kept an old co-occurrence: {kinds}"


def test_a_recompaction_signal_names_every_source_in_its_derived_from_field(ws: str) -> None:
    from mind_mem import recompact_cli
    from mind_mem.block_parser import parse_file
    from mind_mem.recompaction import RecompactionConfig

    ids = [f"D-20260914-{n:03d}" for n in range(1, 21)]
    _append(ws, "decisions/DECISIONS.md", "".join(_blk(bid, f"fact number {bid} with retained context", date="2026-09-14") for bid in ids))
    payload = recompact_cli.make_recompact_proposal(
        ws,
        ids[0],
        compressor=lambda _text, _blocks: "twenty facts recompacted into one reviewed proposal",
        config=RecompactionConfig(min_retention_ratio=0),
        limit=19,
        finder=lambda _id, _limit: {"similar": [{"block_id": bid} for bid in ids[1:]]},
    )
    assert recompact_cli.stage_recompact_proposal(ws, payload)["write"] == "staged"
    signals = [b for b in parse_file(os.path.join(ws, "intelligence", "SIGNALS.md")) if "twenty facts" in str(b.get("Excerpt"))]
    named = sorted(item.strip() for item in str(signals[0].get("DerivedFrom", "")).split(",")) if len(signals) == 1 else []
    assert named == ids, "a source was dropped from the derived block"
    assert signals[0].get("Tags") == "recompaction"
    from mind_mem.derivation_closure import current_derivation

    assert current_derivation() == (), "the derivation scope outlived the producer's write"
