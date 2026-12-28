# Copyright 2026 STARGA, Inc.
"""``find_similar`` and ``memory_evolution`` filter first, then cut to the limit.

A co-occurrence list holds ids only, so what the caller may see is decided when
it is read. A cut before that decision gives the places to withheld blocks and
answers short although servable partners remain.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import mind_mem.mcp.infra.acl as acl
from mind_mem.block_metadata import BlockMetadataManager, block_meta_db_path
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools.governance import memory_evolution
from mind_mem.mcp.tools.recall import find_similar

SEED = "D-20260101-000"
WITHHELD = [f"D-20260101-{n:03d}" for n in range(1, 6)]
ACTIVE = [f"D-20260101-{n:03d}" for n in range(11, 14)]


def _write(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"[{bid}]\nType: Decision\nStatement: note {bid}\nStatus: {status}\n\n---\n\n" for bid, status in rows),
        encoding="utf-8",
    )


def _connect(ws: Path, block_id: str, partners: list[str]) -> None:
    """Store *partners* for *block_id* in exactly this order."""
    manager = BlockMetadataManager(block_meta_db_path(str(ws)))
    manager.record_access([block_id])
    with manager._conn_mgr.write_lock:
        conn = manager._conn_mgr.get_write_connection()
        conn.execute("UPDATE block_meta SET connections = ? WHERE id = ?", (json.dumps(partners), block_id))
        conn.commit()


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ws"
    init(str(root))
    rows = [(SEED, "active")] + [(b, "quarantined") for b in WITHHELD] + [(b, "active") for b in ACTIVE]
    _write(root / "decisions" / "DECISIONS.md", rows)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    return root


def _similar(ws: Path, limit: int, kind: str = "") -> list:
    with use_workspace(str(ws)):
        return json.loads(find_similar.__wrapped__(SEED, limit=limit, kind=kind))["similar"]


def test_co_occurrence_limit_counts_only_servable_partners(ws: Path) -> None:
    _connect(ws, SEED, WITHHELD + ACTIVE)
    assert _similar(ws, limit=8) == ACTIVE, "positive control: the active partners are stored and servable"
    assert _similar(ws, limit=3) == ACTIVE
    assert _similar(ws, limit=2) == ACTIVE[:2], "the limit still holds"


def test_memory_evolution_limit_counts_only_readable_partners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "acl-ws"
    init(str(root))
    private = [f"D-BOB-{n}" for n in range(5)]
    readable = [f"D-ALICE-{n}" for n in range(7)]
    _write(root / "shared/decisions/DECISIONS.md", [(SEED, "active")])
    _write(root / "agents/alice/decisions/DECISIONS.md", [(b, "active") for b in readable])
    _write(root / "agents/bob/decisions/DECISIONS.md", [(b, "active") for b in private])
    agents = {name: {"read": ["shared", f"agents/{name}"], "namespaces": ["shared", f"agents/{name}"]} for name in ("alice", "bob")}
    (root / "mind-mem-acl.json").write_text(json.dumps({"default_policy": "read", "agents": agents}), encoding="utf-8")
    _connect(root, SEED, private + readable)
    monkeypatch.setattr(acl, "get_access_token", lambda: SimpleNamespace(claims={"sub": "alice"}))

    with use_workspace(str(root)):
        payload = json.loads(memory_evolution.__wrapped__(SEED))

    assert payload["co_occurring_blocks"] == readable[:5]
