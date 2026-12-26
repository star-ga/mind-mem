# Copyright 2026 STARGA, Inc.
"""Three readers that left out a status or a time of day: the recall cache, the vault links and the weekly briefing."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from mind_mem import agent_bridge, intel_scan, recall_cache
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, Predicate, edge_id


def test_a_status_change_in_a_database_moves_the_cache_stamp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    from mind_mem.block_store_postgres import PostgresBlockStore, _sql

    monkeypatch.setattr(recall_cache, "_RACY_WINDOW_NS", 0)
    schema = f"mm_stamp_{uuid.uuid4().hex[:12]}"
    config = {"block_store": {"backend": "postgres", "dsn": dsn, "schema": schema}}
    (tmp_path / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    store = PostgresBlockStore(dsn=dsn, schema=schema, workspace=str(tmp_path))
    store._ensure_schema()

    def run(statement: str) -> None:
        with store._get_pool().connection() as conn, conn.cursor() as cur:
            cur.execute(_sql(store._schema, statement))

    try:
        run("INSERT INTO {s}.blocks (id, file_path, content, metadata) VALUES ('D-1', 'd.md', 'x', '{{}}'::jsonb)")
        before = recall_cache.corpus_stamp(str(tmp_path), config)
        assert before is not None and before == recall_cache.corpus_stamp(str(tmp_path), config), "positive control"
        run('UPDATE {s}.blocks SET metadata = \'{{"Status": "quarantined"}}\'::jsonb, updated_at = clock_timestamp()')
        assert recall_cache.corpus_stamp(str(tmp_path), config) != before
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


def test_a_vault_note_links_no_withheld_block(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    text = "".join(
        f"[{bid}]\nStatement: note\nStatus: {status}\n\n"
        for bid, status in (("D-20260101-001", "active"), ("D-20260101-002", "active"), ("D-20260101-003", "quarantined"))
    )
    (ws / "decisions" / "DECISIONS.md").write_text(text, encoding="utf-8")
    kg_path = str(tmp_path / "kg.db")
    with KnowledgeGraph(kg_path) as graph:
        for target in ("D-20260101-002", "D-20260101-003"):
            subject = "D-20260101-001"
            eid = edge_id(subject, Predicate.DEPENDS_ON, target, subject)
            with get_gate(str(ws)).admit_edge(edge_id=eid, content=f"{subject}\t{target}", actor="pytest"):
                graph.add_edge(subject, Predicate.DEPENDS_ON, target, source_block_id=subject)
    vault = tmp_path / "vault"
    vault.mkdir()
    block = agent_bridge.VaultBlock(relative_path="n.md", block_id="D-20260101-001", block_type="note", title="t", body="b")
    written = agent_bridge.VaultBridge(vault_root=str(vault)).write(block, kg_path=kg_path, workspace=str(ws))
    note = Path(written).read_text(encoding="utf-8").casefold()
    assert "d-20260101-002" in note, "positive control: a served target is linked"
    assert "d-20260101-003" not in note


def test_the_weekly_briefing_holds_a_sunday_decision_with_a_time(tmp_path: Path) -> None:
    today = datetime.now()
    sunday = (today - timedelta(days=today.weekday()) + timedelta(days=6)).strftime("%Y-%m-%d")
    decision: dict[str, Any] = {"_id": "D-20260101-001", "Date": f"{sunday}T10:00", "Status": "active", "Statement": "sunday"}
    (tmp_path / "intelligence").mkdir()
    intel_scan.generate_briefing({"decisions": [decision], "tasks": []}, [], [], [], str(tmp_path), MagicMock())
    written = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "intelligence").rglob("*.md"))
    assert "D-20260101-001" in written
