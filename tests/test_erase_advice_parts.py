# Copyright 2026 STARGA, Inc.
"""The parts of the advice and of the copy names of an erase reply, one by one: on hand-made states and on small stores."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, LATE, SRC, TSK, blk, derived, make, refuse_write, rest, statuses, write

from mind_mem import block_cas, erase_door, http_transport
from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ErasePlan, late_derivations, plan_delete
from mind_mem.derivation_corpora import in_root, other_copies
from mind_mem.erase_door import EraseRequest, EraseState, _ledger_state
from mind_mem.governance_gate import get_gate
from mind_mem.storage import get_block_store

ROOT, SHARED, BOB = "decisions/DECISIONS.md", "shared/decisions/DECISIONS.md", "agents/bob/decisions/DECISIONS.md"
REPAIR = "(repair the cause that detail names first, if it stays)"
SAME, REMOVED, LIVE = "the same call again", "a delete of each id of removed", "a delete of each id of still_live"
FILE = "a removal by hand of each block of still_live that other_copies names (no delete door reaches a namespace file)"
UNSEEN = "a delete of each other live block that names a removed source in DerivedFrom (verified is false)"
BATCH = (
    f"the same call again removes the ids of sources_left, and a delete of each id of removed withholds the blocks of still_live {REPAIR}"
)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _state(
    source_removed: bool, live: tuple[str, ...], *, verified: bool = True, held: tuple[str, ...] = (), by_id: bool = True
) -> EraseState:
    return EraseState(source_removed, (), live, verified, elsewhere={bid: ["shared"] for bid in held}, by_id=by_id)


def _steps(*steps: str) -> str:
    return f"{', then '.join(steps)} finishes the erase {REPAIR}"


@pytest.mark.parametrize(
    ("state", "removed", "words"),
    [
        (_state(True, ("A", "B")), (), _steps(LIVE)),
        (_state(True, ("A", "B"), held=("S",)), (), _steps(LIVE)),
        (_state(True, ("A", "B"), held=("A",)), (), _steps(LIVE, FILE)),
        (_state(True, ("A", "B"), held=("B",)), (), _steps(LIVE, FILE)),
        (_state(False, ("A",)), (), _steps(SAME, LIVE)),
        (_state(True, ("A",)), ("S",), _steps(REMOVED, LIVE)),
        (_state(False, ("A",), verified=False, held=("A",)), ("S",), _steps(SAME, REMOVED, LIVE, FILE, UNSEEN)),
        (_state(True, (), verified=False), (), _steps(LIVE, UNSEEN)),
        (_state(True, ("A",), by_id=False), (), _steps(SAME)),
        (_state(True, ("A",), by_id=False), ("S",), BATCH),
        (_state(False, (), by_id=False), ("S",), _steps(SAME)),
        (_state(True, (), verified=False, by_id=False), (), _steps(SAME)),
    ],
)
def test_the_advice_names_each_step_that_the_state_needs(state: EraseState, removed: tuple[str, ...], words: str) -> None:
    assert state.advice(removed) == f"erase incomplete: {words}"


@pytest.mark.parametrize("by_id", [True, False])
def test_an_erase_that_is_done_needs_no_step(by_id: bool) -> None:
    done = "the blocks are erased, but a step after the erase failed; the server log names it"
    assert _state(True, (), by_id=by_id).advice(("S",)) == done


def _copies(**held: str) -> list[Any]:
    """One copy per ``namespace=status``; ``root`` is the root corpus."""
    return [SimpleNamespace(corpus=SimpleNamespace(namespace="" if ns == "root" else ns), status=status) for ns, status in held.items()]


def test_the_namespaces_of_the_live_copies_and_the_ids_of_the_root() -> None:
    copies = {
        "S-3": [*_copies(shared="active", bob="active"), *_copies(shared="active")],
        "S-1": _copies(root="tombstoned", shared="active"),
        "S-2": _copies(shared="tombstoned", root="active"),
        "S-4": _copies(shared="tombstoned", bob="active"),
        "S-5": _copies(bob="active", shared="tombstoned"),
        "S-6": _copies(eve="active"),
    }
    ids = ["S-9", "S-5", "S-3", "S-1", "S-2", "S-4"]
    named = other_copies(copies, ids)
    assert list(named.items()) == [("S-1", ["shared"]), ("S-3", ["bob", "shared"]), ("S-4", ["bob"]), ("S-5", ["bob"])]
    assert in_root(copies, ids) == ("S-1", "S-2"), "the root holds a tombstoned block too"
    assert in_root({}, ids) == () and other_copies({}, ids) == {}


def test_a_plan_says_where_its_sources_are_and_compares_without_it(ws: str) -> None:
    write(ws, SHARED, blk(SRC))
    write(ws, "agents/bob/tasks/TASKS.md", derived(TSK))
    plan = plan_delete(ws, {SRC, LATE})
    assert (plan.elsewhere, plan.gone, plan.late) == ({SRC: ["shared"]}, False, False), "only a source is named, no derived block"
    assert plan_delete(ws, {LATE}).gone is True
    bare = ErasePlan(plan.sources, ERASE, plan.reached, plan.absent)
    assert (bare.elsewhere, bare.gone, bare.late) == ({}, False, False)
    assert bare == plan and repr(bare) == repr(plan)
    marked = ErasePlan(plan.sources, ERASE, plan.reached, plan.absent, elsewhere={"X": []}, gone=True, late=True)
    assert marked == plan and repr(marked) == repr(plan)


def test_the_late_pass_reads_the_copies_again(ws: str) -> None:
    write(ws, SHARED, blk(SRC))
    plan = plan_delete(ws, {SRC})
    write(ws, SHARED, "")
    write(ws, BOB, blk(SRC))
    late = late_derivations(ws, plan)
    assert late.late is True and plan.elsewhere == {SRC: ["agents/bob"]} == late.elsewhere
    assert late.attempted is plan.attempted and late.written is plan.written


def test_a_copy_made_while_the_scope_was_open_is_named(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real = block_cas.delete_unchanged
    monkeypatch.setattr(block_cas, "delete_unchanged", lambda store, seen: (write(ws, SHARED, blk(SRC)), real(store, seen))[1])
    assert rest(ws)[1]["other_copies"] == {SRC: ["shared"]}


def test_a_source_in_the_root_and_a_namespace_needs_the_same_call_only(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, blk(SRC))
    refuse_write(monkeypatch, ws, TSK)
    body = rest(ws)[1]
    assert body["error"] == f"erase incomplete: {_steps(SAME)}" and body["other_copies"] == {SRC: ["shared"]}, body


@pytest.mark.parametrize(
    ("source", "words"), [(SRC, _steps(REMOVED, LIVE, FILE)), (DER, BATCH), (TSK, BATCH)], ids=["held", "first", "last"]
)
def test_a_clear_knows_which_removed_id_still_reaches_the_block(ws: str, monkeypatch: pytest.MonkeyPatch, source: str, words: str) -> None:
    write(ws, ROOT, blk(SRC) + blk(DER))
    write(ws, "tasks/TASKS.md", blk(TSK))
    write(ws, BOB, blk(SRC))
    real = block_cas.delete_unchanged
    monkeypatch.setattr(block_cas, "delete_unchanged", lambda store, seen: (write(ws, SHARED, derived(LATE, source)), real(store, seen))[1])
    refuse_write(monkeypatch, ws, LATE)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["error"]) == (409, f"erase incomplete: {words}"), body
    assert body["other_copies"] == {SRC: ["agents/bob"], LATE: ["shared"]}


def test_the_ledger_names_the_copies_of_the_plan() -> None:
    held = {"A-1": tuple(_copies(shared="active")), "A-2": tuple(_copies(root="active", bob="active")), "A-3": tuple(_copies(bob="active"))}
    reached = dict.fromkeys(held, RELATION_FIELD)
    names = {"S-1": ["shared"], "S-2": ["bob"]}
    plan = ErasePlan(frozenset({"S-1", "S-2", "S-3"}), ERASE, reached, copies=held, written=["A-3"], elsewhere=names)
    for gone, by_id in (({"S-1"}, True), ({"S-2"}, True), ({"S-3"}, False), (set(), False)):
        state = _ledger_state(plan, frozenset(gone))
        assert state.elsewhere == {**names, "A-1": ["shared"], "A-2": ["bob"]} and state.by_id is by_id, gone


@pytest.mark.parametrize(
    ("left", "tombstoned", "live", "verified", "found"),
    [
        (("S-1", "S-2"), (), ("A",), True, False),  # nothing is done yet
        (("S-1", "S-2"), ("A",), (), True, True),
        (("S-1", "S-2"), ("A",), (), False, False),
        (("S-1",), (), ("A",), True, True),
        (("S-1",), (), (), True, False),
        ((), ("A",), (), True, False),  # the erase is finished
        ((), ("A",), ("B",), True, True),
        ((), ("A",), ("B",), False, False),
    ],
)
def test_an_unfinished_erase_is_one_that_did_a_part(
    monkeypatch: pytest.MonkeyPatch, left: tuple[str, ...], tombstoned: tuple[str, ...], live: tuple[str, ...], verified: bool, found: bool
) -> None:
    state, seen = EraseState(not left, tombstoned, live, verified, left), []
    monkeypatch.setattr(erase_door, "_read_state", lambda ws, plan, gone: (seen.append((ws, plan, gone)), state)[1])
    plan = ErasePlan(frozenset({"S-1", "S-2"}), ERASE, {"A": RELATION_FIELD})
    for request in (EraseRequest(None, {"S-1": None, "S-2": None}), EraseRequest(None, {"S-9": None}, plan)):
        assert request.unfinished("w") is (state if found else None)
    assert [(ws, read.sources, dict(read.reached), gone) for ws, read, gone in seen] == [
        ("w", plan.sources, {}, frozenset()),
        ("w", plan.sources, {"A": RELATION_FIELD}, frozenset()),
    ], "the ids of the call when there is no plan, else the plan"


def test_a_scope_with_no_other_copy_has_no_extra_field(ws: str) -> None:
    from mind_mem.erase_door import Erased

    request = EraseRequest(get_block_store(ws), {SRC: None})
    assert request.others() == {"verified": False}, "no corpus was read yet"
    with get_gate(ws).admit_delete(SRC, rationale="erase the source", request=request) as receipt:
        pass
    assert request.others() == {} and Erased(receipt, True, ()).finished() == {}
    assert statuses(ws, SRC, DER) == ["active", "tombstoned"]


def test_the_log_of_an_absent_block_names_it(ws: str, caplog: pytest.LogCaptureFixture) -> None:
    write(ws, ROOT, derived(DER))
    write(ws, SHARED, blk(SRC))
    with caplog.at_level(logging.ERROR):
        assert rest(ws)[0] == 404
    (record,) = [item.__dict__ for item in caplog.records if item.getMessage() == "delete_memory_failed"]
    assert (record["error"], record["block_id"], record["status"]) == (f"AbsentBlockError: {SRC}", SRC, 404)
    assert record["exc_info"] is None, "an absent block is no fault of the server"
