# Copyright 2026 STARGA, Inc.
"""What looks like the edge table is not the edge table, and a live copy whose status is a list is still live."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_closure import derivation_closure
from mind_mem.derivation_corpora import Copy, Corpus, still_live
from mind_mem.init_workspace import init
from mind_mem.retrieval_graph import _db_path

SRC, DER = "D-20260101-001", "IMP-20260101-002"
ROW = f"INSERT INTO {{}} (mem1_id, mem2_id, kind) VALUES ('{DER}', '{SRC}', 'derived_from')"
COLUMNS = "(mem1_id TEXT, mem2_id TEXT, kind TEXT)"


@pytest.fixture
def ws(tmp_path: Path) -> str:
    root = str(tmp_path / "ws")
    init(root)
    return root


def _database(ws: str, *statements: str) -> None:
    path = _db_path(ws)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    with conn:
        for statement in statements:
            conn.execute(statement)
    conn.close()


def test_control_the_edge_table_is_read(ws: str) -> None:
    _database(ws, f"CREATE TABLE co_retrieval {COLUMNS}", ROW.format("co_retrieval"))
    assert list(derivation_closure(ws, [SRC], [])) == [DER]


def test_a_view_named_like_the_edge_table_holds_no_edge(ws: str) -> None:
    _database(ws, f"CREATE TABLE other {COLUMNS}", ROW.format("other"), "CREATE VIEW co_retrieval AS SELECT * FROM other")
    assert derivation_closure(ws, [SRC], []) == {}


def test_a_table_name_in_another_letter_case_holds_no_edge(ws: str) -> None:
    _database(ws, f"CREATE TABLE Co_Retrieval {COLUMNS}", ROW.format("Co_Retrieval"))
    assert derivation_closure(ws, [SRC], []) == {}


def test_a_live_copy_with_a_list_status_is_named(ws: str) -> None:
    """``Status: pending`` with a list item under it parses to a list, and the check after the writes reads it."""
    inbox = Path(ws, "intelligence", "NOTES.md")
    inbox.write_text("[INBOX-20260101-001]\nStatus: pending\n- x\nStatement: a\n\n", encoding="utf-8")
    store = MarkdownBlockStore(ws)
    assert isinstance((store.get_by_id("INBOX-20260101-001") or {})["Status"], list), "positive control: the status is a list"
    held = Copy(Corpus("", store, os.path.realpath(ws)), str(inbox), "tombstoned")
    assert still_live({"INBOX-20260101-001": (held,)}) == ["INBOX-20260101-001"]
