# Copyright 2026 STARGA, Inc.
"""The scan leg's DiaID dedup takes every DiaID form.

The scan leg drops a second hit that has the same ``(DiaID, id prefix)`` key
as an earlier one. The key went into a set, so a DiaID that does not hash (a
``DiaID:`` line followed by ``- item`` lines parses to a list) raised
``TypeError`` and the whole recall failed, not only that block.

Now a text DiaID gives the key of before, and two hits whose DiaID values are
equal (text or not), with the same prefix, dedup the same way. No field of a
hit changes.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from _status_forms import new_workspace

from mind_mem._recall_core import recall
from mind_mem.block_parser import parse_file

ONE = "D-20260101-001"
TWO = "D-20260101-002"
THREE = "D-20260101-003"


def _block(bid: str, dia: str) -> str:
    return f"[{bid}]\nStatement: zebras note {bid[-1]}\nStatus: active\n{dia}\n"


def _ws(root: Any, dias: dict[str, str]) -> str:
    text = "".join(_block(bid, dia) for bid, dia in dias.items())
    return new_workspace(root, {"decisions/DECISIONS.md": text})


def _parsed(ws: str) -> dict[str, Any]:
    return {b["_id"]: b.get("DiaID") for b in parse_file(os.path.join(ws, "decisions/DECISIONS.md")) if b["_id"] in {ONE, TWO, THREE}}


def test_a_list_diaid_does_not_stop_recall(tmp_path: Any) -> None:
    """T8: the repro. One block with a list DiaID, one with none."""
    ws = _ws(tmp_path / "ws", {ONE: "DiaID: s1\n- s2", TWO: ""})
    assert _parsed(ws)[ONE] == ["s1", "s2"]  # control: the parser gives a list
    hits = {h["_id"]: h for h in recall(ws, "zebras")}
    assert {ONE, TWO} <= set(hits)
    assert hits[ONE].get("DiaID") == ["s1", "s2"]  # the hit field is not changed


@pytest.mark.parametrize(
    ("dias", "kept"),
    [
        ({ONE: "DiaID: s1\n- s2", TWO: "DiaID: s1\n- s2", THREE: "DiaID: s1\n- s3"}, 2),
        ({ONE: "DiaID: s1", TWO: "DiaID: s1", THREE: "DiaID: s3"}, 2),
        ({ONE: "DiaID: s1\n- s2", TWO: "DiaID: s1", THREE: "DiaID: s2"}, 3),
    ],
    ids=["equal-lists", "equal-text", "list-and-text"],
)
def test_equal_diaid_values_dedup_alike(tmp_path: Any, dias: dict[str, str], kept: int) -> None:
    """T8 and T9: equal values with one prefix dedup to one hit; a list never equals a text."""
    ws = _ws(tmp_path / "ws", dias)
    parsed = _parsed(ws)
    assert len(parsed) == 3  # control: the three blocks parse
    hits = [h for h in recall(ws, "zebras", limit=10) if h["_id"] in parsed]
    assert len(hits) == kept, [(h["_id"], h.get("DiaID")) for h in hits]
    for h in hits:
        assert h.get("DiaID") == parsed[h["_id"]]


@pytest.mark.parametrize("dia", ["DiaID: s1\n- s2", "DiaID: s1"], ids=["equal-lists", "equal-text"])
def test_equal_diaid_values_with_two_prefixes_keep_both(tmp_path: Any, dia: str) -> None:
    """The prefix is part of the key for every DiaID form: a decision and a dialog turn that share a DiaID both stay."""
    text = (
        f"[{ONE}]\nStatement: zebras note one\nStatus: active\n{dia}\n\n[DIA-D1-1]\nStatement: zebras note two\nStatus: active\n{dia}\n\n"
    )
    ws = new_workspace(tmp_path / "ws", {"decisions/DECISIONS.md": text})
    ids = sorted(h["_id"] for h in recall(ws, "zebras", limit=10))
    assert ids == [ONE, "DIA-D1-1"], ids


DIALOG = (
    "[DIA-D1-1]\nStatement: [Alice] Do zebras sleep standing?\nStatus: active\nDiaID: D1:1\n- s9\nTags: session-1, Alice\n\n"
    "[DIA-D1-2]\nStatement: [Bob] Zebras sleep standing up.\nStatus: active\nDiaID: D1:2\nTags: session-1, Bob\n\n"
    "[DIA-D2-1]\nStatement: [Bob] Zebras graze at night too.\nStatus: active\nDiaID: D2:1\n- s8\nTags: session-2, Bob\n\n"
)


@pytest.mark.parametrize(
    ("query", "limit"),
    [("What things did Alice and Bob say about zebras?", 1), ("Do zebras sleep?", 3)],
    ids=["diversity", "adjacency"],
)
def test_the_context_packer_takes_a_list_diaid(tmp_path: Any, query: str, limit: int) -> None:
    """The context packer looks up text DiaIDs; a dialog turn with a list DiaID does not stop it."""
    ws = new_workspace(tmp_path / "ws", {"decisions/DECISIONS.md": DIALOG})
    parsed = {b["_id"]: b.get("DiaID") for b in parse_file(os.path.join(ws, "decisions/DECISIONS.md")) if b["_id"].startswith("DIA-")}
    assert parsed["DIA-D1-1"] == ["D1:1", "s9"]  # control: a list DiaID on a dialog turn
    hits = recall(ws, query, limit=limit)
    assert hits  # control: the query answers
    for h in hits:
        if h["_id"] in parsed:
            assert h.get("DiaID") == parsed[h["_id"]]


ALL_LISTS = (
    "[DIA-D1-1]\nStatement: [Alice] Zebras sleep standing.\nStatus: active\nDiaID: D1:1\n- s9\nTags: session-1, Alice\n\n"
    "[DIA-D1-2]\nStatement: [Bob] Zebras sleep standing up.\nStatus: active\nDiaID: D1:2\n- s8\nTags: session-1, Bob\n\n"
)
SWIM = (
    "[DIA-D3-1]\nStatement: [Alice] Can zebras swim across rivers?\nStatus: active\nDiaID: D3:1\nTags: session-3, Alice\n\n"
    "[DIA-D3-2]\nStatement: [Bob] Zebras swim across rivers well.\nStatus: active\nDiaID: D3:2\nTags: session-3, Bob\n\n"
)


def test_diversity_takes_a_turn_whose_diaid_is_a_list(tmp_path: Any) -> None:
    """Every turn has a list DiaID. The packer adds the turn of the other speaker (the limit then cuts it)."""
    ws = new_workspace(tmp_path / "ws", {"decisions/DECISIONS.md": ALL_LISTS})
    hits = recall(ws, "What things did Alice and Bob say about zebras?", limit=1)
    assert len(hits) == 1, hits
    assert hits[0].get("DiaID") in (["D1:1", "s9"], ["D1:2", "s8"]), hits


def test_adjacency_does_not_add_a_turn_already_present(tmp_path: Any) -> None:
    """The question and its answer are both hits: the answer is not added a second time."""
    ws = new_workspace(tmp_path / "ws", {"decisions/DECISIONS.md": SWIM})
    ids = [h["_id"] for h in recall(ws, "Can zebras swim across rivers?", limit=3)]
    assert {"DIA-D3-1", "DIA-D3-2"} <= set(ids)  # control: both turns answer
    assert len(ids) == len(set(ids)), ids
