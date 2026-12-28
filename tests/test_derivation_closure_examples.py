# Copyright 2026 STARGA, Inc.
"""The closure walk and its readers, checked on many generated corpora and on a table of field forms.

The expected closure of each generated case is a breadth-first walk worked out here from the
case's own source lists and edge calls, so a walk that stops early, skips a relation or names
the wrong relation fails on a named seed.
"""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import (
    DEFAULT_CEILING,
    ERASE,
    RETIRE,
    ErasePlan,
    closure_ceiling,
    derivation_closure,
    door_class,
    is_tombstoned,
    source_ids_of,
)
from mind_mem.init_workspace import init

POOL = tuple(f"D-20260101-{n:03d}" for n in range(1, 9))


def _case(rng: random.Random) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], list[str]]:
    """Blocks (each naming its sources), edge calls ``(src, dst, kind)`` and the erased ids of one case."""
    blocks: list[dict[str, Any]] = []
    for bid in rng.sample(POOL, rng.randint(0, len(POOL))):
        for _ in range(rng.choice((1, 1, 2))):
            named = rng.sample(POOL, rng.randint(0, 3))
            form = rng.choice(("text", "list", "none"))
            value: Any = ", ".join(named) if form == "text" else list(named) if form == "list" else None
            block: dict[str, Any] = {"_id": bid}
            if value is not None or named:
                block["DerivedFrom"] = value if value is not None else ", ".join(named)
            blocks.append(block)
    if rng.random() < 0.4:
        blocks.append({"_id": "", "DerivedFrom": rng.choice(POOL)})  # an id-less row names nothing
    edges = [(rng.choice(POOL), rng.choice(POOL), rng.choice(("derived_from", "derived_from", "cites"))) for _ in range(rng.randint(0, 6))]
    edges = [(src, dst, kind) for src, dst, kind in edges if src != dst]
    roots = rng.sample(POOL, rng.randint(1, 3))
    return blocks, edges, roots


def _expected(blocks: list[dict[str, Any]], edges: list[tuple[str, str, str]], roots: list[str]) -> dict[str, str]:
    by_field: dict[str, set[str]] = {}
    for block in blocks:
        if not block["_id"]:
            continue
        raw = block.get("DerivedFrom")
        named = raw if isinstance(raw, list) else [part.strip() for part in (raw or "").split(",") if part.strip()]
        for source in named:
            by_field.setdefault(source, set()).add(block["_id"])
    derives = {(src, dst) for src, dst, kind in edges if kind == "derived_from"}
    by_edge: dict[str, set[str]] = {}
    for src, dst in derives:
        by_edge.setdefault(dst, set()).add(src)
    reached: dict[str, str] = {}
    visited = set(roots)
    queue = deque(sorted(roots))
    while queue:
        current = queue.popleft()
        for relation, index in (("field:DerivedFrom", by_field), ("edge:derived_from", by_edge)):
            for derived in sorted(index.get(current, ())):
                if derived not in visited:
                    visited.add(derived)
                    reached[derived] = relation
                    queue.append(derived)
    return reached


def test_each_level_of_the_walk_is_in_id_order(tmp_path: Path) -> None:
    root, derived = "A-000", [f"B-{n:03d}" for n in range(12, 0, -1)]
    blocks = [{"_id": bid, "DerivedFrom": root} for bid in derived]
    assert list(derivation_closure(str(tmp_path), [root], blocks)) == sorted(derived)


@pytest.mark.parametrize("seed", range(40))
def test_the_closure_is_the_breadth_first_walk_of_both_relations(tmp_path: Path, seed: int) -> None:
    from mind_mem.block_lineage import add_block_edge

    rng = random.Random(seed)
    blocks, edges, roots = _case(rng)
    ws = str(tmp_path / "ws")
    init(ws)
    for src, dst, kind in edges:
        add_block_edge(ws, src, dst, kind)
    got = derivation_closure(ws, iter(roots), iter(blocks))
    assert got == _expected(blocks, edges, roots), (seed, blocks, edges, roots)
    assert list(got) == list(_expected(blocks, edges, roots)), "the walk order is breadth first, each level sorted"
    assert not set(got) & set(roots), "a source is never in its own closure"


def test_a_workspace_with_no_graph_file_walks_the_field_only(tmp_path: Path) -> None:
    a, b, c = POOL[:3]
    blocks = [{"_id": b, "DerivedFrom": a}, {"_id": c, "DerivedFrom": [b]}]
    assert derivation_closure(str(tmp_path), [a], blocks) == {b: "field:DerivedFrom", c: "field:DerivedFrom"}
    assert derivation_closure(str(tmp_path), [c], blocks) == {}
    assert derivation_closure(str(tmp_path), [], blocks) == {}


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"DerivedFrom": "A-1"}, ("A-1",)),
        ({"DerivedFrom": "A-1, B-2,C-3"}, ("A-1", "B-2", "C-3")),
        ({"DerivedFrom": "[A-1, 'B-2', \"C-3\"]"}, ("A-1", "B-2", "C-3")),
        ({"DerivedFrom": "A-1\tB-2\n  C-3  A-1"}, ("A-1", "B-2", "C-3")),
        ({"DerivedFrom": ["A-1", "B-2, C-3", None, 7]}, ("A-1", "B-2", "C-3", "7")),
        ({"DerivedFrom": ("B-2", "A-1")}, ("B-2", "A-1")),
        ({"DerivedFrom": []}, ()),
        ({"DerivedFrom": ""}, ()),
        ({"DerivedFrom": None}, ()),
        ({}, ()),
        ({"DerivedFrom": "A-1", "_unparsed": ["DerivedFrom:B-2, C-3", "Other: D-4", 5, None]}, ("A-1", "B-2", "C-3")),
        ({"_unparsed": ["DerivedFrom: A-1", "DerivedFrom:B-2"]}, ("A-1", "B-2")),
        ({"_unparsed": None, "DerivedFrom": "A-1"}, ("A-1",)),
        ({"_unparsed": ["derivedfrom: A-1", " DerivedFrom: B-2"]}, ()),
    ],
)
def test_every_field_form_names_its_sources_in_first_seen_order(block: dict[str, Any], expected: tuple[str, ...]) -> None:
    assert source_ids_of(block) == expected


def _write_config(ws: Path, config: object) -> str:
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "mind-mem.json").write_text(config if isinstance(config, str) else json.dumps(config), encoding="utf-8")
    return str(ws)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"derivation_closure": {"max_closure": 5}}, 5),
        ({"derivation_closure": {"max_closure": 0}}, 0),
        ({"derivation_closure": {"max_closure": 1}}, 1),
        ({"derivation_closure": {"max_closure": -1}}, DEFAULT_CEILING),
        ({"derivation_closure": {"max_closure": True}}, DEFAULT_CEILING),
        ({"derivation_closure": {"max_closure": False}}, DEFAULT_CEILING),
        ({"derivation_closure": {"max_closure": "5"}}, DEFAULT_CEILING),
        ({"derivation_closure": {"max_closure": 2.0}}, DEFAULT_CEILING),
        ({"derivation_closure": {"other": 5}}, DEFAULT_CEILING),
        ({"derivation_closure": [5]}, DEFAULT_CEILING),
        ({"max_closure": 5}, DEFAULT_CEILING),
        ([{"derivation_closure": {"max_closure": 5}}], DEFAULT_CEILING),
        ("{not json", DEFAULT_CEILING),
        ("", DEFAULT_CEILING),
    ],
    ids=lambda value: None if isinstance(value, int) else "case",
)
def test_the_ceiling_takes_only_a_whole_number_at_or_above_zero(tmp_path: Path, config: object, expected: int) -> None:
    assert closure_ceiling(_write_config(tmp_path / "ws", config)) == expected


def test_an_absent_or_unreadable_config_is_the_default_ceiling(tmp_path: Path) -> None:
    assert closure_ceiling(str(tmp_path / "absent")) == DEFAULT_CEILING
    ws = tmp_path / "bad"
    ws.mkdir()
    (ws / "mind-mem.json").write_bytes(b"\xff\xfe{")
    assert closure_ceiling(str(ws)) == DEFAULT_CEILING
    assert DEFAULT_CEILING == 1000


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("tombstoned", True),
        (" Tombstoned\n", True),
        ("TOMBSTONED", True),
        ("tombstone", False),
        ("active", False),
        ("", False),
        (None, False),
        (1, False),
        (["tombstoned"], True),  # an item of a list is a tombstone too
    ],
    ids=[f"status{n}" for n in range(9)],
)
def test_only_the_tombstone_text_in_any_case_and_spacing_is_a_tombstone(status: object, expected: bool) -> None:
    assert is_tombstoned(status) is expected


def test_only_an_allow_listed_door_retires() -> None:
    from mind_mem.compaction import compact_signals

    assert door_class(None) == ERASE
    assert door_class(test_only_an_allow_listed_door_retires.__code__) == ERASE
    assert door_class(getattr(compact_signals, "__wrapped__", compact_signals).__code__) == RETIRE


class _Corpus:
    def __init__(self, namespace: str) -> None:
        self.namespace = namespace


class _Copy:
    def __init__(self, namespace: str) -> None:
        self.corpus = _Corpus(namespace)


def test_the_stamp_of_an_erase_names_the_closure_and_drops_caller_closure_keys() -> None:
    a, b, c = POOL[:3]
    plan = ErasePlan(
        frozenset({a}),
        ERASE,
        {c: "edge:derived_from", b: "field:DerivedFrom"},
        {"X-1": "field:DerivedFrom"},
        {b: (_Copy("shared"), _Copy("")), c: ()},
    )
    caller = {
        "door": "mcp",
        "closure_ids": ["forged"],
        "closure_relations": {},
        "closure_namespaces": {},
        "closure_absent": ["f"],
        "delete_class": "retire",
    }
    assert plan.stamp(caller) == {
        "door": "mcp",
        "delete_class": ERASE,
        "closure_ids": [b, c],
        "closure_relations": {b: "field:DerivedFrom", c: "edge:derived_from"},
        "closure_namespaces": {b: ["", "shared"], c: []},
        "closure_absent": ["X-1"],
    }
    assert list(plan.stamp(None)) == ["delete_class", "closure_ids", "closure_relations", "closure_namespaces", "closure_absent"]
    assert list(plan.stamp({})["closure_relations"]) == [b, c], "the relations are in id order"


def test_the_stamp_of_a_retire_names_only_its_class() -> None:
    plan = ErasePlan(frozenset({POOL[0]}), RETIRE, {POOL[1]: "field:DerivedFrom"})
    assert plan.stamp({"door": "gc", "closure_ids": ["x"]}) == {"door": "gc", "delete_class": RETIRE}
    assert plan.stamp(None) == {"delete_class": RETIRE}


def test_the_entering_door_is_the_first_caller_outside_the_scope_modules() -> None:
    from mind_mem.derivation_closure import entering_door

    def door() -> object:
        return entering_door()

    assert entering_door() is test_the_entering_door_is_the_first_caller_outside_the_scope_modules.__code__
    assert door() is door.__code__


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_a_plan_made_on_a_bare_thread_with_no_outside_frame_still_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import _thread
    from concurrent.futures import Future

    from mind_mem import derivation_closure as closure

    ws = str(tmp_path / "ws")
    init(ws)
    monkeypatch.setattr(_thread, "_count", lambda: pytest.fail("wait for this plan, not the thread count"), raising=False)
    # The result collector is the bottom frame. Walk past it just as for the scope's own frames.
    monkeypatch.setattr(closure, "_SCOPE_MODULES", closure._SCOPE_MODULES | {__name__})
    result: Future[ErasePlan] = Future()
    doors = []

    def record_door(code):
        doors.append(code)
        return door_class(code)

    def collect_plan() -> None:
        try:
            result.set_result(closure.plan_delete(ws, [POOL[0]]))
        except BaseException as exc:
            result.set_exception(exc)

    monkeypatch.setattr(closure, "door_class", record_door)
    _thread.start_new_thread(collect_plan, ())
    plan = result.result(timeout=60)
    assert doors == [None]
    assert plan.delete_class == ERASE
    assert plan.sources == {POOL[0]}
