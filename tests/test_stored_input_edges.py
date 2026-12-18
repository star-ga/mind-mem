# Copyright 2026 STARGA, Inc.
"""Stored data at its edges: values a reader accepts that no writer of ours produces.

A store row whose status is ``False``, ``0`` or an empty blob, a lineage edge with an empty end, a co-retrieval
row exactly at the retention age, and a UTF-8 config read under an ASCII locale each reach the code through a
reader that accepts them, so each has a pinned answer here.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mind_mem import retrieval_graph, storage
from mind_mem.block_store import _render_block
from mind_mem.derivation_closure import (
    CEILING_KEY,
    CONFIG_SECTION,
    DEFAULT_CEILING,
    EDGE_KIND,
    RELATION_EDGE,
    derivation_closure,
)
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index, index_status, query_index

RELEASED = "INBOX-20260101-002"
RELEASE = {
    "_id": "D-20260102-001",
    "Statement": "Release approved.",
    "Date": "2026-01-02",
    "Status": "active",
    "Type": "decision",
    "Releases": [RELEASED],
}


class _Rows:
    """A row store: every block is a row, and its cells come back as stored."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows]


def _store_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: object) -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(RELEASE), encoding="utf-8")
    rows = [
        dict(RELEASE),
        {"_id": RELEASED, "Statement": "the quokka ledger note", "Date": "2026-01-01", "Status": status, "Type": "inbox"},
    ]
    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: _Rows(rows))
    build_index(ws, incremental=False)
    return ws


@pytest.mark.parametrize("status", [False, 0, b""], ids=["false", "zero", "empty-blob"])
def test_a_released_store_row_with_an_unreadable_empty_status_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: object
) -> None:
    ws = _store_workspace(tmp_path, monkeypatch, status)
    hits = [hit["_id"] for hit in query_index(ws, "quokka ledger", limit=5)]
    assert RELEASED in hits, "a released row whose status cell is an empty non-text value was withheld from recall"
    assert index_status(ws)["blocks"] == 2, "the released row was not counted as admitted"


@pytest.mark.parametrize("status", [False, 0, b""], ids=["false", "zero", "empty-blob"])
def test_a_released_store_row_with_an_unreadable_empty_status_heads_the_chain_it_supersedes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: object
) -> None:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(RELEASE), encoding="utf-8")
    old = "INBOX-20260101-009"
    rows = [
        dict(RELEASE),
        {"_id": old, "Statement": "the tapir note", "Date": "2026-01-01", "Status": "active", "Type": "inbox"},
        {"_id": RELEASED, "Statement": "a newer note", "Date": "2026-01-02", "Status": status, "Type": "inbox", "Supersedes": old},
    ]
    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: _Rows(rows))
    build_index(ws, incremental=False)
    hits = [hit["_id"] for hit in query_index(ws, "tapir", limit=5)]
    assert RELEASED in hits and hits.index(RELEASED) < hits.index(old), (
        f"the released superseder was not put above the note it replaces: {hits}"
    )


def _index_edit(ws: str, sql: str, params: tuple[object, ...]) -> None:
    """One hand edit of the index database, as another writer or an operator could leave it."""
    conn = sqlite3.connect(Path(ws) / ".mind-mem-index" / "recall.db")
    try:
        conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize("status", [0, b""], ids=["zero", "empty-blob"])
def test_a_released_neighbour_with_an_unreadable_empty_status_cell_is_reached_by_the_graph(tmp_path: Path, status: object) -> None:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    notes = [
        {
            "_id": "INBOX-20260101-010",
            "Statement": "the zeppelin note is here",
            "Date": "2026-01-01",
            "Status": "active",
            "Type": "inbox",
        },
        {"_id": RELEASED, "Statement": "a plain neighbour", "Date": "2026-01-01", "Status": "pending", "Type": "inbox"},
    ]
    (Path(ws) / "memory" / "INBOX.md").write_text("\n".join(_render_block(b) for b in notes), encoding="utf-8")
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(RELEASE), encoding="utf-8")
    build_index(ws, incremental=False)
    _index_edit(ws, "INSERT OR IGNORE INTO xref_edges (src, dst) VALUES (?, ?)", ("INBOX-20260101-010", RELEASED))
    assert RELEASED in [hit["_id"] for hit in query_index(ws, "zeppelin", limit=5, graph_boost=True)]
    _index_edit(ws, "UPDATE blocks SET status = ? WHERE id = ?", (status, RELEASED))
    hits = [hit["_id"] for hit in query_index(ws, "zeppelin", limit=5, graph_boost=True)]
    assert RELEASED in hits, "a released neighbour whose status cell is an empty non-text value was dropped from the graph"


def _edge_db(ws: str, edges: list[tuple[str, str]]) -> None:
    """``co_retrieval`` rows ``(derived, source)`` of the lineage kind, as the closure reader reads them."""
    path = Path(ws) / ".mind-mem-index" / "recall.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE co_retrieval (mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT, PRIMARY KEY (mem1_id, mem2_id))")
        conn.executemany("INSERT INTO co_retrieval (mem1_id, mem2_id, kind) VALUES (?, ?, ?)", [(d, s, EDGE_KIND) for d, s in edges])
        conn.commit()
    finally:
        conn.close()


def test_an_edge_through_an_empty_id_does_not_cut_the_walk(tmp_path: Path) -> None:
    ws = str(tmp_path)
    _edge_db(ws, [("", "D-20260101-001"), ("IMP-20260101-009", "")])
    reached = derivation_closure(ws, ["D-20260101-001"], [])
    assert reached == {"": RELATION_EDGE, "IMP-20260101-009": RELATION_EDGE}, "a block behind an empty-id edge escaped the erase"


def test_an_edge_from_an_empty_id_is_followed(tmp_path: Path) -> None:
    ws = str(tmp_path)
    _edge_db(ws, [("IMP-20260101-010", "")])
    assert derivation_closure(ws, [""], []) == {"IMP-20260101-010": RELATION_EDGE}


HIT = [{"_id": "Q-20260101-001", "score": 1.0}]  # one result: a logged query that names no edge


def _now_minus_30_days(db: Path) -> str:
    conn = sqlite3.connect(db)
    try:
        return str(conn.execute("SELECT datetime('now', '-30 days')").fetchone()[0])
    finally:
        conn.close()


def _set_row(db: Path, updated_at: str) -> None:
    conn = sqlite3.connect(db)
    try:
        conn.execute("DELETE FROM co_retrieval")
        conn.execute(
            "INSERT INTO co_retrieval (mem1_id, mem2_id, weight, hit_count, updated_at) VALUES ('OLD-A', 'OLD-B', 1.0, 1, ?)",
            (updated_at,),
        )
        conn.commit()
    finally:
        conn.close()


def _kept(db: Path) -> bool:
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT COUNT(*) FROM co_retrieval WHERE mem1_id = 'OLD-A'").fetchone()[0] == 1
    finally:
        conn.close()


def test_a_co_retrieval_row_exactly_thirty_days_old_survives_the_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path)
    retrieval_graph.log_retrieval(ws, "first", HIT)  # makes the graph tables
    db = Path(retrieval_graph._db_path(ws))
    for _attempt in range(5):
        t0 = _now_minus_30_days(db)
        _set_row(db, t0)
        monkeypatch.setattr(retrieval_graph, "_retention_counter", 99)  # the next call is the 100th: it prunes
        retrieval_graph.log_retrieval(ws, "second", HIT)
        if _now_minus_30_days(db) == t0:
            assert _kept(db), "a row exactly 30 days old was pruned; the retention window is 'older than 30 days'"
            return
    pytest.fail("the clock moved to the next second in each of 5 tries, so the boundary was never measured")


def test_a_row_one_second_past_the_window_is_pruned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path)
    retrieval_graph.log_retrieval(ws, "first", HIT)
    db = Path(retrieval_graph._db_path(ws))
    _set_row(db, "2000-01-01 00:00:00")
    monkeypatch.setattr(retrieval_graph, "_retention_counter", 99)
    retrieval_graph.log_retrieval(ws, "second", HIT)
    assert not _kept(db)


def _ceiling_in_child(ws: str, extra_env: dict[str, str]) -> str:
    env = dict(os.environ)
    env.update(extra_env)
    code = "import sys; from mind_mem.derivation_closure import closure_ceiling; print(closure_ceiling(sys.argv[1]))"
    proc = subprocess.run(
        [sys.executable, "-c", code, ws], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout.strip()


def test_a_utf8_config_gives_its_ceiling_under_an_ascii_locale(tmp_path: Path) -> None:
    config = {"note": "réglage du café", CONFIG_SECTION: {CEILING_KEY: 7}}
    (tmp_path / "mind-mem.json").write_bytes(json.dumps(config, ensure_ascii=False).encode("utf-8"))
    assert DEFAULT_CEILING != 7
    ascii_locale = {"PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "C"}
    assert _ceiling_in_child(str(tmp_path), ascii_locale) == "7", "the configured ceiling was lost when the locale is not UTF-8"
    assert _ceiling_in_child(str(tmp_path), {}) == "7"
