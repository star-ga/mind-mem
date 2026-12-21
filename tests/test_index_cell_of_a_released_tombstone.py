# Copyright 2026 STARGA, Inc.
"""A released block whose ``Status`` holds the tombstone word is withheld at every index door.

The index decides admission on the RAW ``Status`` when it builds, and binds one
text per block into its ``status`` cell. Later doors read the cell: the FTS door
with its release query, the graph boost, the admitted counts and recall on the
index backend. A release never readmits a tombstone, so the cell of a status
that holds the word reads as a tombstone too, and not as an unreadable status
that a release admits.

* A Markdown block whose ``Status`` is a list with the word is withheld at each
  door, with a release that names it. The same list with ``pending`` in place of
  the word is served at each door (the control).
* A store row whose ``Status`` is a dict, a tuple or a set with the word is
  withheld, and the index builds.
* The cell of each such value is the tombstone word, and the cell of a value
  without the word is not.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from _status_forms import A_ID, B_ID, new_workspace, release_block, store_workspace

from mind_mem._recall_core import recall
from mind_mem.block_parser import parse_file
from mind_mem.derivation_closure import is_tombstoned
from mind_mem.sqlite_index import build_index, index_status, query_index
from mind_mem.status_cell import status_cell

LISTS = {
    "word-first": ("Status:\n- tombstoned\n- x\n", ["tombstoned", "x"]),
    "word-last": ("Status:\n- x\n- Tombstoned\n", ["x", "Tombstoned"]),
}
PENDING = ("Status:\n- pending\n- x\n", ["pending", "x"])


def _workspace(root: Any, status_lines: str, *, backend: str = "scan") -> str:
    """B names A in ``Sources`` (so the index writes the edge both ways) and a release names B."""
    a = f"[{A_ID}]\nStatus: active\nStatement: zebras note\n\n"
    b = f"[{B_ID}]\nStatement: owls payload\nSources: {A_ID}\n{status_lines}\n"
    files = {"decisions/DECISIONS.md": a + release_block(True), "memory/IMPORTED.md": b}
    return new_workspace(root, files, backend=backend)


def _doors(ws: str) -> dict[str, bool]:
    """Whether each index door serves B (and whether the graph boost reaches A through B)."""
    graph = {h["_id"]: h for h in query_index(ws, "zebras", graph_boost=True)}
    assert A_ID in graph  # control: the graph query answers
    return {
        "fts": B_ID in {h["_id"] for h in query_index(ws, "owls")},
        "graph": B_ID in graph,
        "via_graph": bool(graph[A_ID].get("via_graph")),
        "counted": index_status(ws)["blocks"] == 3,
    }


def _parsed(ws: str) -> object:
    return {b["_id"]: b.get("Status") for b in parse_file(os.path.join(ws, "memory/IMPORTED.md"))}[B_ID]


@pytest.mark.parametrize("label", sorted(LISTS))
def test_a_released_list_status_with_the_tombstone_word_is_withheld_at_each_index_door(tmp_path: Any, label: str) -> None:
    lines, parsed = LISTS[label]
    ws = _workspace(tmp_path / "ws", lines)
    assert _parsed(ws) == parsed  # control: the parser gives a list
    summary = build_index(ws, incremental=False)
    assert (summary["blocks_admitted"], summary["blocks_withheld"]) == (2, 1)
    assert index_status(ws, include_withheld=True)["withheld"] == 1
    assert _doors(ws) == {"fts": False, "graph": False, "via_graph": False, "counted": False}


def test_a_released_list_status_without_the_word_is_served_at_each_index_door(tmp_path: Any) -> None:
    ws = _workspace(tmp_path / "ws", PENDING[0])
    assert _parsed(ws) == PENDING[1]
    summary = build_index(ws, incremental=False)
    assert (summary["blocks_admitted"], summary["blocks_withheld"]) == (3, 0)
    assert _doors(ws) == {"fts": True, "graph": True, "via_graph": True, "counted": True}


@pytest.mark.parametrize(("lines", "served"), [(LISTS["word-first"][0], False), (PENDING[0], True)], ids=["tombstone", "pending"])
def test_recall_on_the_index_backend_serves_a_released_list_status_only_without_the_word(
    tmp_path: Any, lines: str, served: bool
) -> None:
    ws = _workspace(tmp_path / "ws", lines, backend="sqlite")
    build_index(ws, incremental=False)
    hits = {h["_id"] for h in recall(ws, "owls payload")}
    assert (B_ID in hits) is served
    assert A_ID in {h["_id"] for h in recall(ws, "zebras note")}  # control: recall answers


STORE_FORMS = {
    "dict-value": {"state": "tombstoned"},
    "dict-key": {"tombstoned": "x"},
    "tuple": ("x", "tombstoned"),
    "set": {"tombstoned", "x"},
}


@pytest.mark.parametrize("label", sorted(STORE_FORMS))
def test_a_released_store_row_with_the_word_in_a_container_is_withheld(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    ws = store_workspace(tmp_path / "ws", monkeypatch, STORE_FORMS[label], released=True)
    summary = build_index(ws)
    assert summary["source"] == "block_store"
    assert B_ID not in {h["_id"] for h in query_index(ws, "owls")}
    graph = {h["_id"]: h for h in query_index(ws, "zebras", graph_boost=True)}
    assert A_ID in graph and B_ID not in graph
    assert index_status(ws)["blocks"] == 2


CELL_FORMS = {
    "list": (["tombstoned", "x"], True),
    "tuple-spaced": (("x", " Tombstoned "), True),
    "set": ({"tombstoned", "x"}, True),
    "frozenset": (frozenset({"tombstoned"}), True),
    "dict-value": ({"state": "tombstoned"}, True),
    "dict-key": ({"tombstoned": "x"}, True),
    "nested-list": ([["x", "tombstoned"]], True),
    "list-pending": (["pending", "x"], False),
    "list-part-word": (["tombstone", "x"], False),
    "list-longer-word": (["tombstoned-x"], False),
    "dict-active": ({"state": "active"}, False),
    "empty-list": ([], False),
}


@pytest.mark.parametrize("label", sorted(CELL_FORMS))
def test_the_status_cell_of_a_value_is_a_tombstone_exactly_when_the_value_is(label: str) -> None:
    raw, tombstone = CELL_FORMS[label]
    assert is_tombstoned(raw) is tombstone  # control: the raw verdict
    assert is_tombstoned(status_cell(raw)) is tombstone
