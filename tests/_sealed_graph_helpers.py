"""Helpers for the sealed graph-row tests: a workspace whose knowledge graph
holds an approved edge of a block of the file that is sealed, a reviewed edge
that stays, and readers of the graph rows and of the bytes of the graph files."""

from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from _sealed_purge_helpers import indexed_workspace
from _sealed_workspace import SEALED_ID

from mind_mem.sqlite_uri import read_only_uri

#: The subject of the approved edge of the sealed file: lowercase letters only.
GRAPH_TOKEN = "quillbarrowgraph"
#: The object of that edge, also the subject of the edge that stays.
SHARED = "harborledger"
#: A source that names no block of any corpus file, so its edge stays.
OUTSIDE_SOURCE = "X-20260601-009"
GRAPH_FILES = ("memory/knowledge_graph.db", "memory/knowledge_graph.db-wal", "memory/knowledge_graph.db-shm")


def _approve(subject: str, obj: str, source: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Propose as one identity and approve as another, as the review flow does."""
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.tools.graph import approve_edge, propose_edge

    monkeypatch.delenv("MIND_MEM_SCOPE", raising=False)
    with bind_current_agent("graph-proposer"):
        proposal = json.loads(propose_edge(subject, "supports", obj, source, 0.8))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with bind_current_agent("graph-reviewer"):
        approved = json.loads(approve_edge(proposal["proposal_id"]))
    assert approved.get("approved") == proposal["proposal_id"], approved
    monkeypatch.delenv("MIND_MEM_SCOPE", raising=False)


def graph_workspace(root: Path, monkeypatch: pytest.MonkeyPatch, *, with_graph: bool = True) -> Path:
    """An indexed workspace; with *with_graph*, an approved edge of the sealed
    block, a staged proposal on a sub-id of it, and an approved edge that stays."""
    from mind_mem.mcp.tools.graph import propose_edge

    ws = indexed_workspace(root, monkeypatch)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    if with_graph:
        _approve(GRAPH_TOKEN, SHARED, SEALED_ID, monkeypatch)
        _approve(SHARED, "keelstone", OUTSIDE_SOURCE, monkeypatch)
        staged = json.loads(propose_edge(f"{GRAPH_TOKEN} staged", "supports", "lanternquay", f"{SEALED_ID}::F1", 0.5))
        assert staged["status"] == "staged", staged
    return ws


def graph_tables(ws: Path) -> dict[str, list[dict[str, Any]]]:
    """Every row of every table of the graph file, by table, in rowid order."""
    db = ws / "memory" / "knowledge_graph.db"
    if not db.is_file():
        return {}
    conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
    try:
        out = {}
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
            cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid')  # nosec B608 - names from sqlite_master
            cols = [d[0] for d in cur.description]
            out[table] = [dict(zip(cols, r)) for r in cur.fetchall()]
        return out
    finally:
        conn.close()


def rows_naming(ws: Path, ids: tuple[str, ...] = (SEALED_ID,)) -> dict[str, int]:
    """Rows of each graph table (names from ``sqlite_master``) with a value that names a block of *ids*."""
    out = {}
    for table, rows in graph_tables(ws).items():
        n = sum(1 for row in rows if any(isinstance(v, str) and (v in ids or v.split("::", 1)[0] in ids) for v in row.values()))
        if n:
            out[table] = n
    return out


def forms(token: str) -> tuple[bytes, ...]:
    """The token as raw bytes, in base64 and in hex: an encoded text is not a sealed text."""
    raw = token.encode("utf-8")
    return raw.lower(), base64.b64encode(raw).lower(), raw.hex().encode("ascii")


def graph_files_holding(ws: Path, token: str) -> list[str]:
    """Each graph file (the database, its WAL and its shared memory) whose bytes hold *token* in any form."""
    found = []
    for rel in GRAPH_FILES:
        path = ws / rel
        if path.is_file():
            data = path.read_bytes().lower()
            if any(f in data for f in forms(token)):
                found.append(rel)
    return found


def tree(ws: Path) -> dict[str, bytes]:
    """Each file under *ws* with its bytes."""
    return {p.relative_to(ws).as_posix(): p.read_bytes() for p in sorted(ws.rglob("*")) if p.is_file()}
