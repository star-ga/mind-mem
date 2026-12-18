# Copyright 2026 STARGA, Inc.
"""The closure walk and its readers on inputs at their edges: ids that are parts of other names, ids equal to a relation
name or a field name, ids that are numbers, an empty corpus beside edges, and an empty workspace name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem.derivation_closure import ERASE, ErasePlan, closure_ceiling, derivation_closure, source_ids_of
from mind_mem.init_workspace import init

FIELD, EDGE = "field:DerivedFrom", "edge:derived_from"


def test_an_id_that_is_part_of_another_name_is_matched_whole(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    blocks = [{"_id": "AB-1", "DerivedFrom": "AB-12"}, {"_id": "Derived", "DerivedFrom": "AB-1"}, {"_id": "ws", "DerivedFrom": "Derived"}]
    assert derivation_closure(str(ws), ["AB-12"], blocks) == {"AB-1": FIELD, "Derived": FIELD, "ws": FIELD}
    assert derivation_closure(str(ws), ["w"], [{"_id": "X-1", "DerivedFrom": "w"}]) == {"X-1": FIELD}


def test_an_id_equal_to_a_relation_name_is_an_ordinary_id(tmp_path: Path) -> None:
    blocks = [
        {"_id": "A-1", "DerivedFrom": FIELD},
        {"_id": FIELD, "DerivedFrom": "S-1"},
        {"_id": "B-1", "DerivedFrom": "S-1"},
        {"_id": "C-1", "DerivedFrom": "B-1"},
    ]
    assert derivation_closure(str(tmp_path), ["S-1"], blocks) == {"B-1": FIELD, FIELD: FIELD, "C-1": FIELD, "A-1": FIELD}
    assert derivation_closure(str(tmp_path), ["S-1", FIELD], blocks) == {"B-1": FIELD, "A-1": FIELD, "C-1": FIELD}
    assert derivation_closure(str(tmp_path), (s for s in [EDGE, "S-1"]), blocks) == {"B-1": FIELD, FIELD: FIELD, "C-1": FIELD, "A-1": FIELD}


def test_ids_that_are_numbers_are_read_as_text(tmp_path: Path) -> None:
    assert derivation_closure(str(tmp_path), [5], [{"_id": 7, "DerivedFrom": "5"}]) == {"7": FIELD}
    assert derivation_closure(str(tmp_path), ["S-1"], [{"DerivedFrom": "S-1"}, {"_id": None, "DerivedFrom": "S-1"}]) == {}


def test_a_source_named_like_a_field_of_its_block_is_still_a_source(tmp_path: Path) -> None:
    blocks = [
        {"_id": "A-1", "DerivedFrom": "Status", "Status": "active"},
        {"_id": "B-1", "DerivedFrom": "DerivedFrom:B-0", "_unparsed": ["DerivedFrom:B-0"]},
    ]
    assert derivation_closure(str(tmp_path), ["Status"], blocks) == {"A-1": FIELD}
    assert source_ids_of(blocks[1]) == ("DerivedFrom:B-0", "B-0")
    assert source_ids_of({"DerivedFrom:A-1": 1, "_unparsed": ["DerivedFrom:A-1"]}) == ("A-1",)


def test_edges_are_walked_when_no_block_is_given(tmp_path: Path) -> None:
    from mind_mem.block_lineage import add_block_edge

    ws = str(tmp_path / "ws")
    init(ws)
    add_block_edge(ws, "D-20260101-002", "D-20260101-001", "derived_from")
    add_block_edge(ws, "D-20260101-003", "D-20260101-002", "derived_from")
    expected = {"D-20260101-002": EDGE, "D-20260101-003": EDGE}
    assert derivation_closure(ws, ["D-20260101-001"], []) == expected
    assert derivation_closure(ws, ["D-20260101-001"], iter(())) == expected


def test_an_empty_workspace_name_is_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_lineage import add_block_edge

    ws = tmp_path / "ws"
    init(str(ws))
    add_block_edge(str(ws), "D-20260101-002", "D-20260101-001", "derived_from")
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config["derivation_closure"] = {"max_closure": 3}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.chdir(ws)
    assert derivation_closure("", ["D-20260101-001"], []) == {"D-20260101-002": EDGE}
    assert closure_ceiling("") == 3


def test_the_stamp_keeps_every_caller_key_and_value_outside_the_plan_keys() -> None:
    plan = ErasePlan(frozenset({"S-1"}), ERASE)
    stamped = plan.stamp({"": "empty key", "zero": 0, "none": None, "no": False, "list": []})
    assert {k: stamped[k] for k in ("", "zero", "none", "no", "list")} == {
        "": "empty key",
        "zero": 0,
        "none": None,
        "no": False,
        "list": [],
    }
