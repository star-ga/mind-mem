# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""The erase class, the closure ceiling, batch members and the write order inside the delete scope.

* Class: gate-owned code keys the class on the code of the door that entered
  the delete scope. Caller metadata never sets it, and never rewrites the
  class or the frozen closure in the authorisation row.
* Ceiling: ``max_closure`` 0 refuses any erase that reaches a derived block. A
  missing or malformed setting is the default ceiling, never unlimited.
* Batch: the members of a batch are sources, never derived blocks.
* Order: the derived blocks are tombstoned before the door body runs, a door
  body that raises leaves them tombstoned, and a block derived while the scope
  is open is tombstoned when the body is done.
"""

from __future__ import annotations

import contextlib
import json
import os
from typing import Any

import pytest
from test_derivation_closure import D1, D2, DERIVED, E, M, S, T, _append, _blk, _chain, _mcp_erase, _status, ws  # noqa: F401


def _admitted_rows(ws: str, start: int = 0) -> list[dict[str, Any]]:
    return [row["metadata"] for row in _chain(ws)[start:] if row["metadata"].get("delete_phase") == "admitted"]


def _configure(ws: str, section: object) -> None:
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["derivation_closure"] = section
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)


def _gate_delete(ws: str, ids: tuple[str, ...], metadata: dict[str, object] | None = None) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    gate = get_gate(ws)
    scope = (
        gate.admit_delete(ids[0], rationale="a direct gate delete", metadata=metadata)
        if len(ids) == 1
        else gate.admit_delete_batch("batch-erase", list(ids), rationale="a batch erase", metadata=metadata)
    )
    with scope:
        assert all(get_block_store(ws).delete_block(block_id) for block_id in ids)


# --- class -------------------------------------------------------------------------------


def test_a_forged_retire_door_key_still_erases(ws: str) -> None:
    _gate_delete(ws, (S,), {"door": "compaction.compact_signals"})
    assert _status(ws, D1) == "tombstoned", "a metadata door key chose the retire class"
    assert _admitted_rows(ws)[-1]["delete_class"] == "erase"


def test_caller_metadata_cannot_rewrite_the_class_or_the_frozen_closure_in_the_authorisation_row(ws: str) -> None:
    forged = {"delete_class": "retire", "closure_ids": [], "closure_relations": {}}
    _gate_delete(ws, (S,), forged)
    row = _admitted_rows(ws)[-1]
    assert row["delete_class"] == "erase", row
    assert row["closure_ids"] == sorted(DERIVED) and set(row["closure_relations"]) == set(DERIVED), row
    assert _status(ws, D1) == "tombstoned"


def test_a_retire_plan_drops_forged_closure_keys_from_the_authorisation_row() -> None:
    from mind_mem.derivation_closure import RETIRE, ErasePlan

    forged = {"door": "x", "delete_class": "erase", "closure_ids": [D1], "closure_relations": {D1: "field:DerivedFrom"}}
    assert ErasePlan(frozenset({S}), RETIRE).stamp(forged) == {"door": "x", "delete_class": "retire"}


def test_the_class_is_keyed_on_the_code_of_the_door_never_on_its_name() -> None:
    from mind_mem import compaction
    from mind_mem.derivation_closure import ERASE, RETIRE, door_class
    from mind_mem.mcp.tools import memory_ops

    def compact_signals() -> None:  # same name as the retire door, different code
        """A forger."""

    assert door_class(compaction.compact_signals.__code__) == RETIRE
    assert door_class(compact_signals.__code__) == ERASE
    assert door_class(memory_ops.delete_memory_item.__code__) == ERASE
    assert door_class(None) == ERASE


def test_a_delete_entered_from_code_named_like_the_retire_door_still_erases(ws: str) -> None:
    def compact_signals() -> None:
        _gate_delete(ws, (S,), {"door": "compaction.compact_signals"})

    compact_signals()
    assert _status(ws, D1) == "tombstoned" and _admitted_rows(ws)[-1]["delete_class"] == "erase"


def test_the_retire_door_leaves_the_block_derived_from_its_signal_served(ws: str) -> None:
    from mind_mem import compaction
    from mind_mem.admission import admit_read_one
    from mind_mem.storage import get_block_store

    signal, derived = "SIG-20200101-001", "IMP-D6-FROMSIG"
    _append(ws, "intelligence/SIGNALS.md", _blk(signal, "an old resolved signal", status="resolved", date="2020-01-01"))
    _append(ws, "memory/IMPORTED.md", _blk(derived, "derived from a signal", f"\nDerivedFrom: {signal}"))
    assert compaction.compact_signals(ws, days=30) == [f"Removed signal {signal} (resolved)"]
    assert _admitted_rows(ws)[-1]["delete_class"] == "retire"
    assert admit_read_one(get_block_store(ws).get_by_id(derived), workspace=ws).sole is not None, "a retire withheld the block"


# --- ceiling -----------------------------------------------------------------------------


def test_a_ceiling_of_zero_refuses_any_erase_that_reaches_a_derived_block(ws: str) -> None:
    _configure(ws, {"max_closure": 0})
    rows = len(_chain(ws))
    reply = _mcp_erase(ws)
    assert reply.get("error") == "Delete refused by governance." and "ceiling of 0" in reply["detail"], reply
    assert len(_chain(ws)) == rows and _status(ws, S) == "active" and _status(ws, D1) == "active", "a refused erase wrote"
    lone = "D-20260101-599"
    _append(ws, "decisions/DECISIONS.md", _blk(lone, "no block is derived from this one"))
    assert _mcp_erase(ws, lone)["status"] == "deleted", "an erase with an empty closure is allowed at ceiling 0"


@pytest.mark.parametrize(
    "setting",
    ["missing file", "malformed json", "section not a mapping", "negative", "boolean", "string", "float"],
)
def test_a_missing_or_malformed_ceiling_is_the_default_never_unlimited(ws: str, setting: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import derivation_closure

    path = os.path.join(ws, "mind-mem.json")
    sections: dict[str, object] = {
        "section not a mapping": "max_closure=1",
        "negative": {"max_closure": -1},
        "boolean": {"max_closure": True},
        "string": {"max_closure": "0"},
        "float": {"max_closure": 0.5},
    }
    if setting == "missing file":
        os.remove(path)
    elif setting == "malformed json":
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{ not json")
    else:
        _configure(ws, sections[setting])
    monkeypatch.setattr(derivation_closure, "DEFAULT_CEILING", 3)
    assert derivation_closure.closure_ceiling(ws) == 3
    with pytest.raises(derivation_closure.ClosureRefused, match="4 derived blocks exceed the configured ceiling of 3"):
        derivation_closure.plan_delete(ws, {S})
    monkeypatch.setattr(derivation_closure, "DEFAULT_CEILING", 4)
    assert derivation_closure.plan_delete(ws, {S}).delete_class == "erase", "a closure at the default ceiling is allowed"


# --- batch members -----------------------------------------------------------------------


def test_batch_members_are_never_counted_as_derived(ws: str) -> None:
    _configure(ws, {"max_closure": 3})
    _gate_delete(ws, (S, D1))
    row = _admitted_rows(ws)[-1]
    assert row["closure_ids"] == sorted((D2, E, M)) and D1 not in row["closure_relations"], row
    assert _status(ws, D1) is None and {_status(ws, block_id) for block_id in (D2, E, M)} == {"tombstoned"}


def test_a_batch_over_the_ceiling_by_one_is_refused_with_nothing_removed(ws: str) -> None:
    from mind_mem.derivation_closure import ClosureRefused

    _configure(ws, {"max_closure": 2})
    rows = len(_chain(ws))
    with pytest.raises(ClosureRefused, match="3 derived blocks exceed the configured ceiling of 2"):
        _gate_delete(ws, (S, D1))
    assert len(_chain(ws)) == rows and _status(ws, S) == "active" and _status(ws, D2) == "active"


def test_a_batch_of_a_whole_cycle_has_an_empty_closure(ws: str) -> None:
    _configure(ws, {"max_closure": 0})
    _gate_delete(ws, (D1, D2))
    assert _admitted_rows(ws)[-1]["closure_ids"] == [], "a batch member was counted as derived"
    assert _status(ws, S) == "active" and _status(ws, E) == "active"


# --- write order inside the delete scope --------------------------------------------------


def test_the_derived_blocks_are_tombstoned_before_the_door_body_deletes_the_source(ws: str) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with get_gate(ws).admit_delete(S, rationale="erase the source block"):
        assert {_status(ws, block_id) for block_id in DERIVED} == {"tombstoned"}, "the door body ran before the tombstones"
        assert _status(ws, S) == "active"
        assert get_block_store(ws).delete_block(S)
    assert _status(ws, S) is None


def test_a_door_body_that_raises_leaves_the_tombstones(ws: str) -> None:
    from mind_mem.governance_gate import get_gate

    with pytest.raises(RuntimeError, match="the door body failed"):
        with get_gate(ws).admit_delete(S, rationale="erase the source block"):
            raise RuntimeError("the door body failed")
    assert _status(ws, S) == "active"
    assert {block_id: _status(ws, block_id) for block_id in DERIVED} == dict.fromkeys(DERIVED, "tombstoned")


def test_a_batch_that_raises_after_a_partial_delete_leaves_the_tombstones(ws: str) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with pytest.raises(RuntimeError, match="half way"):
        with get_gate(ws).admit_delete_batch("partial", [S, T], rationale="erase two sources"):
            assert get_block_store(ws).delete_block(S)
            raise RuntimeError("half way")
    assert _status(ws, S) is None and _status(ws, T) == "active"
    assert {block_id: _status(ws, block_id) for block_id in DERIVED} == dict.fromkeys(DERIVED, "tombstoned")


@pytest.mark.parametrize("raises", [False, True])
def test_a_block_derived_while_the_scope_is_open_is_tombstoned_too(ws: str, raises: bool) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    late = "IMP-D6-LATE"
    with pytest.raises(RuntimeError) if raises else contextlib.nullcontext():
        with get_gate(ws).admit_delete(S, rationale="erase the source block"):
            _append(ws, "memory/IMPORTED.md", _blk(late, "a producer raced the delete", f"\nDerivedFrom: {S}"))
            assert _status(ws, late) == "active"
            assert get_block_store(ws).delete_block(S)
            if raises:
                raise RuntimeError("after the source went")
    assert _status(ws, late) == "tombstoned", "a derivation written after the plan kept serving the erased text"
    assert late not in _admitted_rows(ws)[-1]["closure_ids"], "the authorisation row names the closure frozen before the body"
    tombstone_rows = [row["metadata"] for row in _chain(ws) if row["metadata"].get("door") == "derivation_closure.tombstone"]
    assert list(tombstone_rows[-1]["closure_relations"]) == [late], "the late tombstone write is not its own attributed row"


def test_each_retire_door_name_is_the_code_the_class_keys_on() -> None:
    import importlib
    import inspect

    from mind_mem.derivation_closure import RETIRE_DOORS, _retire_codes

    named = set()
    for door in sorted(RETIRE_DOORS):
        module, _, name = door.partition(":")
        named.add(inspect.unwrap(getattr(importlib.import_module(module), name)).__code__)
    assert named == set(_retire_codes()) and len(named) == len(RETIRE_DOORS)
