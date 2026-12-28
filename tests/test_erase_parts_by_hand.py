# Copyright 2026 STARGA, Inc.
"""The parts of an erase report on hand-made plans, and a clear that is complete although it withheld blocks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, LATE, SRC, TSK, blk, derived, make, refuse_write, rest, write

from mind_mem import block_cas, http_transport
from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ErasePlan
from mind_mem.erase_door import EraseIncomplete, EraseState, _dead_copies, _ledger_state
from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate

SHARED = "shared/decisions/DECISIONS.md"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _copies(*texts: str) -> tuple[Any, ...]:
    return tuple(SimpleNamespace(status=text, corpus=SimpleNamespace(namespace="")) for text in texts)


def test_the_ledger_state_of_a_plan() -> None:
    dead, live = "tombstoned", "active"
    held = {
        "A-1": _copies(dead, dead),
        "A-2": _copies(dead, live),
        "A-3": _copies(live, dead),
        "A-4": (),
        "A-5": _copies(live),
        "A-6": _copies(dead),
    }
    reached = dict.fromkeys(["A-6", "A-5", "A-4", "A-3", "A-2", "A-1", "A-0"], RELATION_FIELD)
    plan = ErasePlan(frozenset({"S-3", "S-1", "S-2"}), ERASE, reached, copies=held, written=["A-5", "A-0", "A-5", "L-1"])
    state = _ledger_state(plan, frozenset({"S-2", "X-1"}))
    assert state == EraseState(False, ("A-0", "A-1", "A-5", "A-6", "L-1"), ("A-2", "A-3", "A-4"), False, ("S-1", "S-3"))
    assert _ledger_state(plan, frozenset({"S-1", "S-2", "S-3"})) == EraseState(True, state.tombstoned, state.still_live, False, ())
    assert all(type(part) is tuple for part in (state.tombstoned, state.still_live, state.sources_left))


def test_every_dead_copy_of_every_id_counts_one_time() -> None:
    copies = {"A-1": _copies("tombstoned", "active", "tombstoned"), "A-2": _copies("active", "tombstoned"), "A-3": _copies("tombstoned")}
    assert _dead_copies(["A-1", "A-2", "A-1", "A-9"], copies) == 3
    assert _dead_copies(["A-3"], copies) == 1 and _dead_copies([], copies) == 0


def test_the_report_types_are_frozen_and_the_error_says_its_detail() -> None:
    state = EraseState(True, (), (), True)
    with pytest.raises(AttributeError):
        state.verified = False  # type: ignore[misc]
    assert str(EraseIncomplete(state, "a reason")) == "the erase stopped after its first write: a reason"


def test_a_live_first_copy_keeps_the_id_live(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, blk(TSK, f"DerivedFrom: {SRC}\n", status="tombstoned") + blk(DER, f"DerivedFrom: {SRC}\n", status="tombstoned"))
    refuse_write(monkeypatch, ws, TSK)
    assert rest(ws)[1]["erase_incomplete"] == {"source_removed": False, "tombstoned": [DER], "still_live": [TSK], "verified": True}


def test_a_complete_clear_that_withheld_a_block_is_a_success(ws: str) -> None:
    write(ws, SHARED, derived(LATE))
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body) == (200, {"ok": True, "deleted": 3, "rationale": CLEAR["rationale"], "admission": body["admission"]})
    assert "Status: tombstoned" in Path(ws, SHARED).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in Path(ws, "memory", "evidence_chain.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["target_block_id"] == http_transport._clear_batch_id([SRC, DER, TSK])


def test_a_clear_compares_each_record_with_its_own_read(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real, path = block_cas.door_read, Path(ws, "decisions", "DECISIONS.md")

    def read_then_race(store: Any, block_id: str) -> str | None:
        seen = real(store, block_id)
        if block_id == DER:
            path.write_text(path.read_text(encoding="utf-8").replace(f"s {DER}", "another writer"), encoding="utf-8")
        return seen

    monkeypatch.setattr(block_cas, "door_read", read_then_race)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["ok"], body["deleted"], body["refused"]) == (200, False, 2, [DER]), body
    assert "another writer" in path.read_text(encoding="utf-8")


def test_a_delete_with_no_text_at_all_and_a_plain_record_of_a_retired_gate_are_refused(ws: str) -> None:
    gate = GovernanceGate(ws)
    with pytest.raises(GovernanceBypassError, match="with no rationale"), gate.admit_delete(SRC, rationale=None):  # type: ignore[arg-type]
        pass
    gate.close()
    with pytest.raises(GovernanceBypassError, match="was retired .*refusing to admit 'D-9'"):
        gate.admit(action="WRITE", block_id="D-9", content="c")
