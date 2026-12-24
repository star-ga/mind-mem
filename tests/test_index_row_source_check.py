# Copyright 2026 STARGA, Inc.
"""An indexed hit is served only while the row that matched is the row the indexer would write now.

The index is fresh by file state (size and ``mtime_ns``), so it serves. A row
that file state does not show as changed (a hand edit of ``recall.db``, or a
corpus edit that keeps the size and the time) must not be served: the query
compares the matched full-text row with the row the indexer derives now from
the file the hit names, and withholds the hit when they differ. The reply
carries no count or warning for it; the count goes to ``index_status`` and one
log line names the file and the id.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem import sqlite_index
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools.recall import _recall_impl

DEC = "decisions/DECISIONS.md"
LONG = "I bought a new bike last week. My sister Anna lives in Boston. I upgraded to 500 Mbps three weeks ago."
ACL = {"default_policy": "read", "agents": {"eve": {"namespaces": ["shared"], "read": ["shared"], "write": []}}}


def _block(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nType: Decision\nStatement: {statement}\nDate: 2026-12-01\nStatus: active\n\n"


def _workspace(tmp_path: Path, blocks: list[tuple[str, str]], extra: dict[str, str] | None = None) -> str:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": "sqlite", "vector_enabled": False})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / DEC).write_text("".join(_block(b, s) for b, s in blocks), encoding="utf-8")
    for rel, text in (extra or {}).items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text, encoding="utf-8")
    sqlite_index.build_index(str(ws), incremental=False)
    assert not sqlite_index.is_stale(str(ws))
    return str(ws)


def _edit_row(ws: str, table: str, block_id: str, statement: str) -> None:
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        changed = conn.execute(f"UPDATE {table} SET statement = ? WHERE block_id = ?", (statement, block_id)).rowcount  # nosec B608
    assert changed == 1
    sqlite_index.close_all_conn_managers()


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(json.dumps({"event": record.getMessage(), **(getattr(record, "data", None) or {})}))


@pytest.fixture
def logs() -> Iterator[list[str]]:
    handler = _Records()
    logger = logging.getLogger("mind-mem.index_row_source")
    logger.addHandler(handler)
    yield handler.lines
    logger.removeHandler(handler)


def _hide_from_file_state(ws: str, rel: str) -> None:
    """A hand edit of ``recall.db`` that makes the file state match the file again."""
    st = os.stat(os.path.join(ws, rel))
    observed = max(st.st_mtime_ns, st.st_ctime_ns) + sqlite_index._RACY_WINDOW_NS + 10**9
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        conn.execute(
            "UPDATE file_state SET size = ?, mtime_ns = ?, ctime_ns = ?, ino = ?, observed_ns = ? WHERE path = ?",
            (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, observed, rel),
        )
    sqlite_index.close_all_conn_managers()
    assert not sqlite_index.is_stale(ws)


def _replace_in(ws: str, rel: str, old: str, new: str) -> None:
    path = os.path.join(ws, rel)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(old, new))
    _hide_from_file_state(ws, rel)


def _ids(hits: list[dict]) -> list[str]:
    return [str(h.get("_id")) for h in hits]


def _mcp_ids(ws: str, query: str) -> list[str]:
    with use_workspace(ws):
        reply = json.loads(_recall_impl(query))
    return _ids(reply.get("results", []) if isinstance(reply, dict) else reply)


def test_a_hand_edited_root_row_is_withheld_through_each_door(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault merger plan"), ("D-20261201-002", "ospreyledger plan")])
    _edit_row(ws, "blocks_fts", "D-20261201-001", "zebrafinch merger plan")
    assert _ids(sqlite_index.query_index(ws, "zebrafinch", limit=5)) == []
    assert _ids(recall(ws, "zebrafinch", limit=5)) == []
    assert _mcp_ids(ws, "zebrafinch") == []
    assert _ids(recall(ws, "ospreyledger", limit=5)) == ["D-20261201-002"]


def test_a_withheld_row_is_counted_in_index_status_and_logged_without_text(tmp_path: Path, logs: list[str]) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault merger plan")])
    before = sqlite_index.index_status(ws)["rows_withheld_source_mismatch"]
    _edit_row(ws, "blocks_fts", "D-20261201-001", "zebrafinch merger plan")
    assert sqlite_index.query_index(ws, "zebrafinch", limit=5) == []
    assert sqlite_index.index_status(ws)["rows_withheld_source_mismatch"] == before + 1
    lines = [line for line in logs if "index_rows_withheld" in line]
    assert len(lines) == 1 and DEC in lines[0] and "D-20261201-001" in lines[0]
    assert "zebrafinch" not in lines[0] and "kestrelvault" not in lines[0]


def test_a_corpus_edit_that_file_state_does_not_show_is_withheld(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault merger plan")])
    _replace_in(ws, DEC, "kestrelvault", "harrierroost")
    assert _ids(recall(ws, "kestrelvault", limit=5)) == []


def test_a_withheld_row_leaves_its_slot_to_the_next_row(tmp_path: Path) -> None:
    blocks = [(f"D-20261201-00{n}", f"common tern sighting {'tern ' * (4 - n)}") for n in (1, 2, 3)]
    ws = _workspace(tmp_path, blocks)
    _edit_row(ws, "blocks_fts", "D-20261201-001", "common tern sighting tern tern tern tern")
    hits = sqlite_index.query_index(ws, "tern", limit=2, retrieve_wide_k=2, rerank=False)
    assert _ids(hits) == ["D-20261201-002", "D-20261201-003"]


def test_a_hand_edited_fact_card_is_withheld(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", LONG), ("D-20261201-002", "ospreyledger zebrafinch note")])
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        cards = [r[0] for r in conn.execute("SELECT block_id FROM blocks_fts_facts ORDER BY block_id")]
    assert cards and cards[0] == "D-20261201-001::F1"
    assert _ids(recall(ws, "Mbps", limit=5)) == ["D-20261201-001"]
    _edit_row(ws, "blocks_fts_facts", cards[0], "zebrafinch card text")
    assert _ids(sqlite_index.query_index(ws, "zebrafinch", limit=5)) == ["D-20261201-002"]
    assert _ids(recall(ws, "zebrafinch", limit=5)) == ["D-20261201-002"]


def test_a_card_whose_parent_changed_unseen_by_file_state_is_withheld(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", LONG)])
    assert _ids(recall(ws, "bike", limit=5)) == ["D-20261201-001"]
    _replace_in(ws, DEC, "bike", "boat")
    assert _ids(recall(ws, "bike", limit=5)) == []


def test_a_hand_edited_namespace_row_is_withheld(tmp_path: Path) -> None:
    shared = "shared/decisions/DECISIONS.md"
    extra = {shared: _block("SHARED-1", "orchid ledger shared"), "mind-mem-acl.json": json.dumps(ACL)}
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault plan")], extra)
    assert _ids(sqlite_index.query_index(ws, "orchid", limit=5, agent_id="eve")) == ["SHARED-1"]
    table = sqlite_index._ns_fts_table_name("shared")
    _edit_row(ws, table, "SHARED-1", "zebrafinch ledger shared")
    assert _ids(sqlite_index.query_index(ws, "zebrafinch", limit=5, agent_id="eve")) == []


def test_control_with_the_check_removed_the_edited_row_is_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import index_row_source

    monkeypatch.setattr(index_row_source, "current_rows", lambda conn, workspace, table, rows: list(rows))
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault merger plan")])
    _edit_row(ws, "blocks_fts", "D-20261201-001", "zebrafinch merger plan")
    assert _ids(sqlite_index.query_index(ws, "zebrafinch", limit=5)) == ["D-20261201-001"]


def test_on_a_fresh_index_the_reply_is_byte_equal_with_and_without_the_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import index_row_source

    blocks = [(f"D-20261201-00{n}", f"plan {w} for the harbour crane") for n, w in enumerate(("alder", "birch", "cedar"), 1)]
    ws = _workspace(tmp_path, blocks + [("D-20261201-009", LONG)])
    queries = ("harbour crane", "birch", "bike Boston", "plan", "Mbps", "upgraded")
    before = sqlite_index.index_status(ws)["rows_withheld_source_mismatch"]
    with_check = [json.dumps(recall(ws, q, limit=5), sort_keys=True) for q in queries]
    assert sqlite_index.index_status(ws)["rows_withheld_source_mismatch"] == before
    monkeypatch.setattr(index_row_source, "current_rows", lambda conn, workspace, table, rows: list(rows))
    without = [json.dumps(recall(ws, q, limit=5), sort_keys=True) for q in queries]
    assert with_check == without


def test_a_hand_edited_blocks_row_is_withheld(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault merger plan")])
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        blob = json.loads(conn.execute("SELECT json_blob FROM blocks WHERE id = 'D-20261201-001'").fetchone()[0])
        blob["Statement"] = "a different excerpt"
        conn.execute("UPDATE blocks SET json_blob = ? WHERE id = 'D-20261201-001'", (json.dumps(blob),))
    sqlite_index.close_all_conn_managers()
    assert _ids(recall(ws, "kestrelvault", limit=5)) == []


def test_the_live_supplement_checks_its_rows_too(tmp_path: Path) -> None:
    blocks = [("D-20261201-001", "tern tern tern tern")]
    ws = _workspace(tmp_path, blocks)
    with open(os.path.join(ws, DEC), "a", encoding="utf-8") as handle:
        handle.write(_block("D-20261201-002", "tern sighting with plain words").replace("Status: active", "Status: active"))
    path = os.path.join(ws, DEC)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            text.replace(
                "Statement: tern tern tern tern\nDate: 2026-12-01\nStatus: active",
                "Statement: tern tern tern tern\nDate: 2026-12-01\nStatus: superseded",
            )
        )
    sqlite_index.build_index(ws, incremental=False)
    assert _ids(sqlite_index.query_index(ws, "tern", limit=1, retrieve_wide_k=1, rerank=False)) == ["D-20261201-002"]
    _edit_row(ws, "blocks_fts", "D-20261201-002", "tern sighting with other words")
    assert "D-20261201-002" not in _ids(sqlite_index.query_index(ws, "tern", limit=1, retrieve_wide_k=1, rerank=False))


def test_a_row_whose_block_left_its_file_is_withheld(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, [("D-20261201-001", "kestrelvault merger plan"), ("D-20261201-002", "ospreyledger plan")])
    _replace_in(ws, DEC, "[D-20261201-001]", "[D-20261201-009]")
    assert _ids(sqlite_index.query_index(ws, "kestrelvault", limit=5)) == []
    assert _ids(recall(ws, "kestrelvault", limit=5)) == []
    assert _ids(recall(ws, "ospreyledger", limit=5)) == ["D-20261201-002"]


_OPENS: list[str] | None = None


def _note_open(event: str, args: tuple) -> None:
    if _OPENS is not None and event == "open" and args and isinstance(args[0], str) and args[0].endswith(".md"):
        _OPENS.append(args[0])


sys.addaudithook(_note_open)  # one hook for the module; a cell turns it on


def test_one_query_opens_each_named_file_once_across_its_legs(tmp_path: Path) -> None:
    """The stale check and the row check of one query: one open of the file the hit names, by any reader."""
    global _OPENS
    ws = _workspace(tmp_path, [("D-20261201-001", LONG)])
    sqlite_index.query_index(ws, "Mbps", limit=5)  # a first query warms the caches of other modules
    _OPENS = []
    try:
        hits = sqlite_index.query_index(ws, "Mbps", limit=5)
        opened = [os.path.relpath(p, ws).replace(os.sep, "/") for p in _OPENS]
    finally:
        _OPENS = None
    assert _ids(hits) == ["D-20261201-001"]
    assert opened.count(DEC) == 1, opened
