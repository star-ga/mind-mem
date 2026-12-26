# Copyright 2026 STARGA, Inc.
"""The text search of a database store serves active rows only, and a sharded store applies ``active_only``."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from mind_mem import storage
from mind_mem.recall import recall

STATUSES = {"D-20260301-001": "active", "D-20260301-002": "quarantined", "D-20260301-003": "superseded", "D-20260301-004": "rejected"}


@pytest.fixture
def database(tmp_path: Path) -> Iterator[tuple[str, Any]]:
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    from mind_mem.block_store_postgres import PostgresBlockStore, _active_from_status_sql, _block_to_row, _sql

    schema = f"mm_text_{uuid.uuid4().hex[:12]}"
    root = tmp_path / "pgws"
    root.mkdir()
    config = {"block_store": {"backend": "postgres", "dsn": dsn, "schema": schema}}
    (root / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    store = PostgresBlockStore(dsn=dsn, schema=schema, workspace=str(root))
    store._ensure_schema()
    blocks = [
        {"_id": i, "_source_file": "decisions/DECISIONS.md", "Date": "2026-03-01", "Status": s, "Statement": "zebra"}
        for i, s in STATUSES.items()
    ]
    try:
        with store._get_pool().connection() as conn, conn.cursor() as cur:
            insert = "INSERT INTO {s}.blocks (id, file_path, content, metadata) VALUES (%s, %s, %s, %s::jsonb)"
            cur.executemany(_sql(store._schema, insert), [_block_to_row(b) for b in blocks])
            cur.execute(_sql(store._schema, "UPDATE {s}.blocks SET active = {a}", a=_active_from_status_sql()))
        yield str(root), store
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


def _ids(blocks: list[dict[str, Any]]) -> set[str]:
    return {b["_id"] for b in blocks}


def _sharded(store: Any) -> Any:
    from mind_mem.storage.sharded_pg import ShardConfig, ShardedPostgresBlockStore, ShardRouter

    return ShardedPostgresBlockStore(ShardRouter(shards=[ShardConfig(index=0, dsn="shard")]), {0: store})


def test_the_text_search_leaves_out_what_is_not_admitted(database: tuple[str, Any]) -> None:
    _root, store = database
    for found in (store.search("zebra", limit=10), _sharded(store).search("zebra", limit=10)):
        assert "D-20260301-001" in _ids(found)
        assert "D-20260301-002" not in _ids(found)  # quarantined: admitted by no search


def test_a_sharded_store_applies_active_only(database: tuple[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    root, store = database
    sharded = _sharded(store)
    monkeypatch.setattr(storage, "get_block_store", lambda *_a, **_k: sharded)
    assert _ids(recall(root, "zebra", limit=10, active_only=True)) == {"D-20260301-001"}
