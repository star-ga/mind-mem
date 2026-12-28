# Copyright 2026 STARGA, Inc.
"""The ``status`` cell itself, and the readers no single door reaches.

``status_cell`` is the one function that turns a raw ``Status`` into the text
the index binds. Its contract, for every raw value:

* C1 the cell gets the same admission verdict as the raw value;
* C2 the cell is text;
* C3 a text status is bound unchanged;
* C4 any other value binds ``""`` or ``UNREADABLE_STATUS``, and neither is in
  an ``allow`` widening;
* C5 the cell is what the live-status map gives for the same raw value, so a
  fresh index and a stale one reach one verdict.
"""

from __future__ import annotations

import inspect
import json
import os
import sqlite3
from typing import Any

import pytest
from _status_forms import (
    B_ID,
    FORM_IDS,
    FORMS,
    MARKDOWN,
    StandInStore,
    markdown_workspace,
    new_workspace,
    raw_status,
    store_blocks,
    store_workspace,
    verdict,
)

import mind_mem._recall_core as recall_core
from mind_mem import admissibility
from mind_mem._recall_core import recall
from mind_mem.admissibility import UNREADABLE_STATUS, is_admissible_status, live_statuses
from mind_mem.sqlite_index import (
    _UNRESTRICTED_VIEW,
    _aggregate_facts_to_parents,
    _db_path,
    _index_head_fetcher,
    build_index,
    query_index,
)
from mind_mem.status_cell import status_cell

#: Each ``allow`` widening of src (found by search: ``_recall_core`` builds the only one).
ALLOW_SETS = (frozenset({"pending"}),)
ALICE = "Alice moved to Berlin in 2024 and works at Acme as an engineer near the"  # yields one fact card


def _cells(ws: str, table: str = "blocks") -> dict[str, str]:
    con = sqlite3.connect(f"file:{_db_path(ws)}?mode=ro", uri=True)
    try:
        return dict(con.execute(f"SELECT id, status FROM {table}").fetchall())  # nosec B608 — a test constant
    finally:
        con.close()


@pytest.mark.parametrize(("label", "raw"), FORMS, ids=FORM_IDS)
def test_the_cell_keeps_the_raw_verdict(label: str, raw: object) -> None:
    value = raw_status(raw)
    cell = status_cell(value)
    assert isinstance(cell, str)  # C2
    assert is_admissible_status(cell) is is_admissible_status(value)  # C1
    if isinstance(value, str):
        assert cell == value  # C3: no strip, no lower
    else:
        assert cell == ("" if is_admissible_status(value) else UNREADABLE_STATUS)  # C4
        assert all(cell not in allow for allow in ALLOW_SETS)


def test_the_allow_set_list_is_current() -> None:
    """Positive control for ``ALLOW_SETS``: the widening the search found is still there."""
    assert 'frozenset({"pending"}) if include_pending' in inspect.getsource(recall_core)


@pytest.mark.parametrize(("label", "raw"), FORMS, ids=FORM_IDS)
def test_the_cell_equals_the_live_status_map(monkeypatch: pytest.MonkeyPatch, label: str, raw: object) -> None:
    """C5, over every form: ``_parse_statuses`` reads the same raw value."""
    block: dict[str, Any] = {"_id": B_ID}
    if label != "absent":
        block["Status"] = raw
    # the reader comes from the started store (``storage.corpus_files.start_reader``): here, one that parses this block
    assert admissibility._parse_statuses(["corpus.md"], lambda path: [dict(block)]) == {B_ID: status_cell(raw_status(raw))}


@pytest.mark.parametrize("label", sorted(MARKDOWN))
def test_a_stale_index_reads_the_same_cell(tmp_path: Any, label: str) -> None:
    """C5 through the door: the built cell equals ``live_statuses`` once the index is stale."""
    ws = markdown_workspace(tmp_path / "ws", label, released=False)
    build_index(ws, incremental=False)
    cell = _cells(ws)[B_ID]
    assert live_statuses(ws) == {}  # control: a fresh index needs no live map
    with open(os.path.join(ws, "tasks/TASKS.md"), "a", encoding="utf-8") as handle:
        handle.write("\n[T-20260101-007]\nStatus: active\nStatement: stale marker\n\n")
    assert live_statuses(ws)[B_ID] == cell


def _reader_verdicts(ws: str) -> tuple[bool, bool]:
    """(fact-parent injection admits B, chain-head fetch admits B), read off the built index."""
    con = sqlite3.connect(_db_path(ws))
    con.row_factory = sqlite3.Row
    try:
        injected = _aggregate_facts_to_parents(con, [{"_id": f"{B_ID}::F1", "score": 1.0}], workspace=ws)
        head = _index_head_fetcher(con, ws, _UNRESTRICTED_VIEW)(B_ID)
    finally:
        con.close()
    return any(r["_id"] == B_ID for r in injected), head is not None


@pytest.mark.parametrize("released", [False, True], ids=["unreleased", "released"])
@pytest.mark.parametrize(("label", "raw"), FORMS, ids=FORM_IDS)
def test_fact_parent_and_chain_head_readers(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, label: str, raw: object, released: bool
) -> None:
    """Lines 1860 and 2083 (the readers), called on the built connection.

    No door hands them a withheld row: a withheld parent's fact cards go to
    ``blocks_fts_facts_withheld`` (the fact surface follows the parent verdict
    in ``_insert_block``), and a chain edge is written only for an admitted
    superseder (``_index_file`` and ``_build_index_from_store``).
    """
    v = verdict(raw, released)
    ws = store_workspace(tmp_path / "store", monkeypatch, raw, released)
    build_index(ws)
    assert _reader_verdicts(ws) == (v, v)
    if label in MARKDOWN:
        md = markdown_workspace(tmp_path / "md", label, released)
        build_index(md, incremental=False)
        assert _reader_verdicts(md) == (v, v)


@pytest.mark.parametrize("label", ["empty-set", "empty-frozenset", "text-active", "text-zzz"])
def test_a_live_chain_head_is_put_above_its_retired_block(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    """The chain-head door: an admitted store row that supersedes a retired block heads it."""
    raw = dict(FORMS)[label]
    ws = store_workspace(tmp_path / "ws", monkeypatch, raw, False)
    blocks = store_blocks(raw, False)
    blocks[2]["Supersedes"] = "D-20260101-002"
    blocks.append(
        {"_id": "D-20260101-002", "Status": "superseded", "Statement": "retired walrus", "_source_file": "decisions/DECISIONS.md"}
    )
    store = StandInStore(blocks)
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    build_index(ws)
    ids = [h["_id"] for h in query_index(ws, "walrus")]
    v = verdict(raw, False)
    assert ids == ([B_ID, "D-20260101-002"] if v else ["D-20260101-002"])


def test_namespace_rows_bind_the_cell(tmp_path: Any) -> None:
    """A bare ``Status:`` namespace block is served with cell ``""``; ``active`` keeps its text."""
    ws = new_workspace(
        tmp_path / "ws",
        {
            "shared/decisions/DECISIONS.md": "[D-20260101-006]\nStatement: shared fact about badgers\nStatus:\n\n"
            "[D-20260101-007]\nStatement: shared fact about badgers too\nStatus: active\n\n",
        },
    )
    acl = {"default_policy": "read", "agents": {"eve": {"namespaces": ["shared"], "read": ["shared"], "write": []}}}
    with open(os.path.join(ws, "mind-mem-acl.json"), "w", encoding="utf-8") as handle:
        json.dump(acl, handle)
    build_index(ws, incremental=False)
    assert _cells(ws, "ns_blocks") == {"D-20260101-006": "", "D-20260101-007": "active"}
    hits = {h["_id"]: h["status"] for h in query_index(ws, "badgers", agent_id="eve")}
    assert hits == {"D-20260101-006": "", "D-20260101-007": "active"}


def test_fact_rows_bind_the_parent_cell(tmp_path: Any) -> None:
    """No Status: the fact cell is ``active`` and the root ``""``. A quarantined parent: both withheld."""
    ws = new_workspace(
        tmp_path / "ws",
        {
            "decisions/DECISIONS.md": f"[D-20260101-002]\nType: Decision\nStatement: {ALICE} lions.\n\n",
            "tasks/TASKS.md": f"[T-20260101-003]\nStatement: {ALICE} pumas.\nStatus: quarantined\n\n",
        },
    )
    summary = build_index(ws, incremental=False)
    cells = _cells(ws)
    assert cells["D-20260101-002"] == "" and cells["D-20260101-002::F1"] == "active"
    assert cells["T-20260101-003"] == cells["T-20260101-003::F1"] == "quarantined"
    assert summary["blocks_withheld"] == 2


def test_a_wip_task_keeps_its_boost_on_the_scan_leg(tmp_path: Any) -> None:
    """``todo`` and ``doing`` each score above the same block with another status."""
    tasks = "".join(
        f"[T-20260101-00{n}]\nStatement: {word} task about tigers\nStatus: {status}\n\n"
        for n, word, status in ((1, "alpha", "todo"), (2, "gamma", "doing"), (3, "delta", "blocked"))
    )
    ws = new_workspace(tmp_path / "ws", {"tasks/TASKS.md": tasks})
    scores = {h["_id"]: h["score"] for h in recall(ws, "tigers")}
    assert scores["T-20260101-001"] == scores["T-20260101-002"] > scores["T-20260101-003"]


@pytest.mark.parametrize(("label", "released", "cell"), [("empty-list", False, ""), ("list-active", True, UNREADABLE_STATUS)])
def test_the_hit_status_of_a_list_status(tmp_path: Any, label: str, released: bool, cell: str) -> None:
    """The index hit carries the cell; ``recall`` on the sqlite backend carries the raw value (measured, no change)."""
    ws = markdown_workspace(tmp_path / "ws", label, released, backend="sqlite")
    build_index(ws, incremental=False)
    assert [(h["_id"], h["status"]) for h in query_index(ws, "owls")] == [(B_ID, cell)]
    assert [(h["_id"], h["status"]) for h in recall(ws, "owls")] == [(B_ID, raw_status(dict(FORMS)[label]))]
