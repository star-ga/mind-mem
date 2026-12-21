# Copyright 2026 STARGA, Inc.
"""The bytes each ``status`` and ``dia_id`` bind writes, at each of its three sites.

The index writes a ``status`` and a ``dia_id`` cell at three sites: the root
row of a block, the fact rows of its fact cards, and the row of a namespace
block. Each test here pins one site on the forms that reach it:

* the root and fact cells equal ``status_cell`` of the raw value, so a text
  status keeps its bytes (case, spaces, tabs and newlines) at both;
* a fact row with no ``Status`` key binds ``active``, and its parent ``""``;
* a withheld parent and its fact rows are both counted as withheld;
* a namespace row binds the same cell, and a released list status there binds
  ``UNREADABLE_STATUS``, not the text of its items;
* a text ``DiaID`` keeps its bytes in the cell and in the hit.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

import pytest
from _status_forms import (
    ABSENT,
    B_ID,
    FORM_IDS,
    FORMS,
    MARKDOWN,
    RELEASE_ID,
    StandInStore,
    new_workspace,
    store_workspace,
)

from mind_mem.admissibility import UNREADABLE_STATUS
from mind_mem.block_parser import parse_file
from mind_mem.sqlite_index import _db_path, build_index, index_status, query_index
from mind_mem.status_cell import status_cell

ALICE = "Alice moved to Berlin in 2024 and works at Acme as an engineer near the"  # yields one fact card
FACT = f"{B_ID}::F1"
NS_FILE = "shared/memory/IMPORTED.md"
ACL = {"default_policy": "read", "agents": {"eve": {"namespaces": ["shared"], "read": ["shared"], "write": []}}}


def _cells(ws: str, column: str, table: str = "blocks") -> dict[str, str]:
    con = sqlite3.connect(f"file:{_db_path(ws)}?mode=ro", uri=True)
    try:
        return dict(con.execute(f"SELECT id, {column} FROM {table}").fetchall())  # nosec B608 — test constants
    finally:
        con.close()


def _fact_store(ws_root: Any, monkeypatch: pytest.MonkeyPatch, b: dict[str, Any]) -> str:
    """A store workspace whose B row (released, so every form reaches the index) yields one fact card."""
    ws = store_workspace(ws_root, monkeypatch, ABSENT, True)
    rows = [
        {"_id": RELEASE_ID, "Status": "active", "Releases": B_ID, "Statement": "release", "_source_file": "decisions/DECISIONS.md"},
        {"_id": B_ID, "Statement": f"{ALICE} owls.", "_source_file": "memory/IMPORTED.md", **b},
    ]
    store = StandInStore(rows)
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    return ws


def _expected_cells(label: str, raw: object) -> tuple[str, str]:
    """(root cell, fact cell): the fact row binds ``active`` only when the parent has no Status key."""
    if label == "absent":
        return "", "active"
    cell = status_cell(raw)
    return cell, cell


@pytest.mark.parametrize(("label", "raw"), FORMS, ids=FORM_IDS)
def test_store_fact_row_binds_the_parent_cell(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, label: str, raw: object) -> None:
    b = {} if raw is ABSENT else {"Status": raw}
    ws = _fact_store(tmp_path / "ws", monkeypatch, b)
    build_index(ws)
    cells = _cells(ws, "status")
    assert FACT in cells  # control: the statement really yields a fact row
    assert (cells[B_ID], cells[FACT]) == _expected_cells(label, raw)


@pytest.mark.parametrize("label", sorted(MARKDOWN))
def test_markdown_fact_row_binds_the_parent_cell(tmp_path: Any, label: str) -> None:
    b = f"[{B_ID}]\nStatement: {ALICE} owls.\n{MARKDOWN[label]}\n"
    ws = new_workspace(tmp_path / "ws", {"memory/IMPORTED.md": b})
    raw = dict(FORMS)[label]
    assert [x.get("Status", ABSENT) for x in parse_file(os.path.join(ws, "memory/IMPORTED.md"))] == [raw]  # control
    build_index(ws, incremental=False)
    cells = _cells(ws, "status")
    assert (cells[B_ID], cells[FACT]) == _expected_cells(label, raw)


def test_a_withheld_list_parent_and_its_fact_row_are_counted_as_withheld(tmp_path: Any) -> None:
    """``Status:`` then ``- active``: withheld on the raw value, and so is the fact row of its statement."""
    decisions = f"[D-20260101-002]\nStatement: {ALICE} lions.\nStatus:\n- active\n\n[D-20260101-003]\nStatus: active\nStatement: zebras\n\n"
    ws = new_workspace(tmp_path / "ws", {"decisions/DECISIONS.md": decisions})
    summary = build_index(ws, incremental=False)
    cells = _cells(ws, "status")
    assert cells["D-20260101-002"] == cells["D-20260101-002::F1"] == UNREADABLE_STATUS
    assert (summary["blocks_admitted"], summary["blocks_withheld"]) == (1, 2)
    assert index_status(ws)["blocks"] == 1
    assert query_index(ws, "lions") == []


@pytest.mark.parametrize("dia", [" D1:1 ", "\tD1:1\n", "\nD1:1"], ids=["spaced", "tab-newline", "lead-newline"])
def test_store_text_dia_id_keeps_its_bytes(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, dia: str) -> None:
    ws = _fact_store(tmp_path / "ws", monkeypatch, {"Status": "active", "DiaID": dia})
    build_index(ws)
    assert {k: v for k, v in _cells(ws, "dia_id").items() if k.startswith(B_ID)} == {B_ID: dia, FACT: dia}
    assert [h.get("DiaID") for h in query_index(ws, "owls")] == [dia]


def test_markdown_text_dia_id_keeps_its_bytes(tmp_path: Any) -> None:
    """``DiaID:`` with two spaces after it and an indented next line parses to ``"\\nD1:1"``."""
    b = f"[{B_ID}]\nStatement: {ALICE} owls.\nStatus: active\nDiaID:  \n  D1:1\n\n"
    ws = new_workspace(tmp_path / "ws", {"memory/IMPORTED.md": b})
    assert [x.get("DiaID") for x in parse_file(os.path.join(ws, "memory/IMPORTED.md"))] == ["\nD1:1"]  # control
    build_index(ws, incremental=False)
    assert {k: v for k, v in _cells(ws, "dia_id").items() if k.startswith(B_ID)} == {B_ID: "\nD1:1", FACT: "\nD1:1"}


#: (id, Markdown lines under the Statement, status cell, dia_id cell) of each namespace block.
NS_BLOCKS = (
    ("IMP-20260101-001", "Status:\n- active\n", UNREADABLE_STATUS, ""),  # released below: it reaches the bind
    ("IMP-20260101-002", "", "", ""),  # no Status key
    ("IMP-20260101-003", "Status:  \n  Active\nDiaID:  \n  D1:1\n", "\nActive", "\nD1:1"),
    ("IMP-20260101-004", "Status: active\nDiaID: S1\n- S2\n", "active", "S1\nS2"),
    ("IMP-20260101-005", "Status:\n- active\n", None, None),  # not released: withheld, no row
)


def _namespace_workspace(root: Any) -> str:
    blocks = "".join(f"[{bid}]\nStatement: shared note {n} about badgers\n{lines}\n" for n, (bid, lines, _s, _d) in enumerate(NS_BLOCKS))
    release = f"[{RELEASE_ID}]\nStatus: active\nReleases: IMP-20260101-001\nStatement: release\n\n"
    ws = new_workspace(root, {NS_FILE: blocks, "decisions/DECISIONS.md": release})
    with open(os.path.join(ws, "mind-mem-acl.json"), "w", encoding="utf-8") as handle:
        json.dump(ACL, handle)
    return ws


def test_namespace_rows_bind_the_cell_of_each_form(tmp_path: Any) -> None:
    ws = _namespace_workspace(tmp_path / "ws")
    parsed = {x["_id"]: (x.get("Status", ABSENT), x.get("DiaID", ABSENT)) for x in parse_file(os.path.join(ws, NS_FILE))}
    assert parsed["IMP-20260101-001"] == (["active"], ABSENT)  # control: the forms the parser really gives
    assert parsed["IMP-20260101-003"] == ("\nActive", "\nD1:1")
    assert parsed["IMP-20260101-004"] == ("active", ["S1", "S2"])
    build_index(ws, incremental=False)
    want_status = {bid: s for bid, _l, s, _d in NS_BLOCKS if s is not None}
    want_dia = {bid: d for bid, _l, s, d in NS_BLOCKS if s is not None}
    assert _cells(ws, "status", "ns_blocks") == want_status
    assert _cells(ws, "dia_id", "ns_blocks") == want_dia
    hits = {
        h["_id"]: (h["status"], h.get("DiaID", "")) for h in query_index(ws, "badgers", agent_id="eve", limit=20)
    }  # an empty DiaID is left out of the hit
    assert hits == {bid: (s, want_dia[bid]) for bid, s in want_status.items()}  # the released list row is served
