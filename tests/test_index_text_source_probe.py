# Copyright 2026 STARGA, Inc.
"""An indexed hit must not be served on text that its named source does not hold.

Two root corpus files carry a block under one id. The root index keys a block
row by id, so the row names the file indexed last, while the full-text table
keeps the text of both files. A query for a word that only the other file holds
then returns a hit that names the last file. No ``recall.db`` row is edited by
hand: the files are plain corpus writes and the index is built by its own code.

The caller is bound to ``intelligence`` only. ``decisions`` is outside its reach;
the positive control shows that the same caller gets no root row with a true
claim there.
"""

from __future__ import annotations

import json
from pathlib import Path

from mind_mem import sqlite_index
from mind_mem._recall_core import recall
from mind_mem.audit_context import bind_current_agent
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools.recall import _recall_impl

INSIDE = "intelligence/SCAN_LOG.md"
OUTSIDE = "decisions/DECISIONS.md"
SHARED_ID = "D-20261201-001"


def _add(ws: Path, rel: str, block_id: str, statement: str) -> None:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(old + f"[{block_id}]\nType: Decision\nStatement: {statement}\nStatus: active\n\n", encoding="utf-8")


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {})["backend"] = "sqlite"
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    acl = {"default_policy": "read", "agents": {"alice": {"namespaces": ["intelligence"], "read": ["intelligence"], "write": []}}}
    (ws / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
    _add(ws, OUTSIDE, SHARED_ID, "kestrelvault merger plan")
    _add(ws, OUTSIDE, "D-20261201-002", "ospreyledger budget line")
    _add(ws, INSIDE, SHARED_ID, "lunch menu note")
    sqlite_index.build_index(str(ws), incremental=False)
    return ws


def _named(hits: list[dict], rel: str) -> list[str]:
    return [str(h.get("_id")) for h in hits if h.get("file") == rel]


def test_the_crossing_row_is_built_by_the_indexer(tmp_path: Path) -> None:
    import sqlite3

    ws = _workspace(tmp_path)
    with sqlite3.connect(sqlite_index._db_path(str(ws))) as conn:
        files = conn.execute("SELECT file FROM blocks WHERE id = ?", (SHARED_ID,)).fetchall()
        texts = sorted(r[0] for r in conn.execute("SELECT statement FROM blocks_fts WHERE block_id = ?", (SHARED_ID,)))
    assert files == [(INSIDE,)]
    assert texts == ["kestrelvault merger plan", "lunch menu note"]


def test_positive_control_the_bound_caller_reads_no_root_decision(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    assert recall(str(ws), "ospreyledger", limit=5) != []
    assert recall(str(ws), "ospreyledger", limit=5, agent_id="alice") == []


def test_core_recall_serves_no_hit_on_text_its_source_lacks(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    for agent in (None, "alice"):
        assert _named(recall(str(ws), "kestrelvault", limit=5, agent_id=agent), INSIDE) == [], agent


def test_mcp_recall_serves_no_hit_on_text_its_source_lacks(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    with use_workspace(str(ws)), bind_current_agent("alice"):
        reply = json.loads(_recall_impl("kestrelvault"))
    hits = reply.get("results", reply) if isinstance(reply, dict) else reply
    assert _named(hits, INSIDE) == []
