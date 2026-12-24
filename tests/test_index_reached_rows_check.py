# Copyright 2026 STARGA, Inc.
"""A block the index reaches by id is served only while its row is the row the indexer would write now.

Three hits come from a ``blocks`` row that the query did not match: a parent
injected because one of its fact cards matched, the live head of a chain that
a retired hit names, and a neighbour that the cross-reference graph adds. Each
takes its excerpt, file, line and status from that row. The row's
``json_blob`` must equal the current block of that id in the file it names, or
the hit is not injected, not pulled and not added, through each door.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mind_mem import sqlite_index
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools.recall import _recall_impl

DEC = "decisions/DECISIONS.md"
LONG = "I bought a new bike last week. My sister Anna lives in Boston. I upgraded to 500 Mbps three weeks ago."
FORGED = "a forged excerpt from no file"


def _block(block_id: str, statement: str, extra: str = "") -> str:
    return f"[{block_id}]\nType: Decision\nStatement: {statement}\nDate: 2026-12-01\nStatus: active\n{extra}\n"


def _workspace(tmp_path: Path, body: str) -> str:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": "sqlite", "vector_enabled": False})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / DEC).write_text(body, encoding="utf-8")
    sqlite_index.build_index(str(ws), incremental=False)
    assert not sqlite_index.is_stale(str(ws))
    return str(ws)


def _forge_blob(ws: str, block_id: str) -> None:
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        blob = json.loads(conn.execute("SELECT json_blob FROM blocks WHERE id = ? AND parent_id = ''", (block_id,)).fetchone()[0])
        blob["Statement"] = FORGED
        conn.execute("UPDATE blocks SET json_blob = ? WHERE id = ? AND parent_id = ''", (json.dumps(blob), block_id))
    sqlite_index.close_all_conn_managers()


def _served(hits: list[dict], block_id: str) -> list[str]:
    return [str(h.get("excerpt")) for h in hits if h.get("_id") == block_id]


def _mcp(ws: str, query: str) -> list[dict]:
    with use_workspace(ws):
        reply = json.loads(_recall_impl(query))
    return reply.get("results", []) if isinstance(reply, dict) else reply


def _parent_by_card(tmp_path: Path) -> str:
    others = ("I moved to Denver last year. My brother Tom works in Austin.", "I adopted a cat last month. My aunt Rosa lives in Lisbon.")
    others += ("I sold my old car last spring. My friend Omar lives in Cairo.",)
    fillers = "".join(_block(f"D-20261201-01{n}", text) for n, text in enumerate(others))  # cards that make the card table score
    ws = _workspace(tmp_path, _block("D-20261201-001", LONG) + fillers)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        assert conn.execute("DELETE FROM blocks_fts WHERE block_id = 'D-20261201-001'").rowcount == 1  # only the card can match
    sqlite_index.close_all_conn_managers()
    return ws


def _chain(tmp_path: Path) -> str:
    body = _block("D-20261201-001", "orchid ledger old plan", "Status: superseded\n") + _block(
        "D-20261201-002", "the moved record", "Supersedes: D-20261201-001\n"
    )
    return _workspace(tmp_path, body.replace("Status: active\nStatus: superseded\n", "Status: superseded\n"))


def _graph(tmp_path: Path) -> str:
    body = _block("D-20261201-001", "kestrelvault crane plan", "Context: see D-20261201-002 for the rest\n") + _block(
        "D-20261201-002", "harbour paperwork"
    )
    return _workspace(tmp_path, body)


CASES = {
    "a parent reached by its card": (_parent_by_card, "D-20261201-001", "Mbps", {}),
    "a chain head the query does not match": (_chain, "D-20261201-002", "orchid ledger", {}),
    "a graph neighbour the query does not match": (_graph, "D-20261201-002", "kestrelvault", {"graph_boost": True}),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_row_is_served_while_it_is_current(tmp_path: Path, case: str) -> None:
    build, block_id, query, kwargs = CASES[case]
    ws = build(tmp_path)
    assert _served(sqlite_index.query_index(ws, query, limit=5, **kwargs), block_id), case


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_forged_row_is_withheld_through_each_door(tmp_path: Path, case: str) -> None:
    build, block_id, query, kwargs = CASES[case]
    ws = build(tmp_path)
    before = sqlite_index.index_status(ws)["rows_withheld_source_mismatch"]
    _forge_blob(ws, block_id)
    assert not any(FORGED in e for e in _served(sqlite_index.query_index(ws, query, limit=5, **kwargs), block_id))
    assert not any(FORGED in e for e in _served(recall(ws, query, limit=5, **kwargs), block_id))
    if not kwargs:
        assert not any(FORGED in e for e in _served(_mcp(ws, query), block_id))
    assert sqlite_index.index_status(ws)["rows_withheld_source_mismatch"] > before


def test_a_chain_head_pulled_for_another_leg_on_a_stale_index_is_checked(tmp_path: Path) -> None:
    ws = _chain(tmp_path)
    _forge_blob(ws, "D-20261201-002")
    with open(f"{ws}/{DEC}", "a", encoding="utf-8") as handle:
        handle.write(_block("D-20261201-003", "an unrelated note"))
    assert sqlite_index.is_stale(ws)
    retired = {"_id": "D-20261201-001", "file": DEC, "excerpt": "orchid ledger old plan", "score": 1.0, "status": "superseded"}
    hits = sqlite_index._supersession_view(ws, [retired])
    assert not any(FORGED in e for e in _served(hits, "D-20261201-002"))


def test_control_with_the_check_removed_the_forged_rows_are_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_index, "current_block_rows", lambda workspace, rows: list(rows))
    for case, (build, block_id, query, kwargs) in sorted(CASES.items()):
        ws = build(tmp_path / case.replace(" ", "_"))
        _forge_blob(ws, block_id)
        assert any(FORGED in e for e in _served(sqlite_index.query_index(ws, query, limit=5, **kwargs), block_id)), case


def test_on_a_fresh_index_the_reply_is_byte_equal_with_and_without_the_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = []
    for check in (True, False):
        if not check:
            monkeypatch.setattr(sqlite_index, "current_block_rows", lambda workspace, rows: list(rows))
        one = []
        for case, (build, _block_id, query, kwargs) in sorted(CASES.items()):
            ws = build(tmp_path / f"{check}-{case.replace(' ', '_')}")
            one.append(json.dumps(recall(ws, query, limit=5, **kwargs), sort_keys=True).replace(ws, "<ws>"))
        replies.append(one)
    assert replies[0] == replies[1]
