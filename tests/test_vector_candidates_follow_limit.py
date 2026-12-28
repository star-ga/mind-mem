# Copyright 2026 STARGA, Inc.
"""A vector search reads as many candidates as the caller asks for, up to one upper bound."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.recall_vector import VectorBackend

ROWS = 300


@pytest.fixture
def database() -> Iterator[Any]:
    """A store whose server prefers the vector index, as it does for a large table."""
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    from mind_mem.block_store_postgres import PostgresBlockStore, _embedding_to_pg, _sql

    schema = f"mm_near_{uuid.uuid4().hex[:12]}"
    indexed = dsn + ("&" if "?" in dsn else "?") + "options=-c%20enable_seqscan%3Doff%20-c%20enable_sort%3Doff"
    store = PostgresBlockStore(dsn=indexed, schema=schema)
    store._ensure_schema()
    try:
        if not store._has_vector:
            pytest.skip("no vector extension on this server")
        with store._get_pool().connection() as conn, conn.cursor() as cur:
            insert = "INSERT INTO {s}.blocks (id, file_path, content, metadata, active, embedding) VALUES (%s, %s, %s, %s, TRUE, %s)"
            rows = [
                (f"D-20260301-{n:03d}", "decisions/DECISIONS.md", "note", "{}", _embedding_to_pg([1.0, n / 1000] + tail))
                for tail in ([0.0] * (store._embedding_dim - 2),)
                for n in range(ROWS)
            ]
            cur.executemany(_sql(store._schema, insert), rows)
            cur.execute(_sql(store._schema, "ANALYZE {s}.blocks"))
        yield store
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


@pytest.mark.parametrize("limit", (100, 250))
def test_the_database_gives_as_many_nearest_rows_as_asked(database: Any, limit: int) -> None:
    query = [1.0] + [0.0] * (database._embedding_dim - 1)
    assert len(database.vector_search(query, limit=limit)) == limit
    hybrid = database.hybrid_search("nothing", query_embedding=query, limit=limit)
    assert len(hybrid) == limit


@pytest.mark.parametrize(("asked", "index_used"), [(200, True), (1000, True), (1001, False)])
def test_the_index_reads_up_to_its_bound_and_the_whole_table_is_compared_past_it(database: Any, asked: int, index_used: bool) -> None:
    from mind_mem.block_store_postgres import _embedding_to_pg, _nearest_sql, _sql

    vector = _embedding_to_pg([1.0] + [0.0] * (database._embedding_dim - 1))
    with database._get_pool().connection() as conn, conn.cursor() as cur:
        nearest = _nearest_sql(cur, None, asked)
        query = "EXPLAIN SELECT id FROM {s}.blocks WHERE active AND embedding IS NOT NULL ORDER BY {n} LIMIT %s".replace("{n}", nearest)
        cur.execute(_sql(database._schema, query), (vector, asked))
        plan = "\n".join(str(row[0]) for row in cur.fetchall())
    assert ("blocks_embedding" in plan) is index_used, plan


def test_rows_that_are_not_served_do_not_use_up_the_limit(database: Any) -> None:
    """The 150 nearest rows are inactive: the 100 rows asked for lie behind them."""
    from mind_mem.block_store_postgres import _sql

    with database._get_pool().connection() as conn:
        version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        conn.execute(_sql(database._schema, "UPDATE {s}.blocks SET active = FALSE WHERE id < 'D-20260301-150'"))
    if tuple(int(part) for part in version.split(".")[:2]) < (0, 8):
        pytest.skip("this version of the extension ends an index read at its bound")
    found = [row["_id"] for row in database.vector_search([1.0] + [0.0] * (database._embedding_dim - 1), limit=100)]
    assert len(found) == 100 and min(found) == "D-20260301-150"


def test_one_upper_bound_ends_a_very_large_limit(database: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import block_store_postgres

    monkeypatch.setattr(block_store_postgres, "VECTOR_CANDIDATE_CAP", 120)
    query = [1.0] + [0.0] * (database._embedding_dim - 1)
    assert len(database.vector_search(query, limit=10**9)) == 120


def _embed(_self: Any, texts: list[str]) -> list[list[float]]:
    return [[1.0, len(t) % 97 / 1000, 0.0, 0.0] for t in texts]


_CONFIG = {"vector_enabled": True, "provider": "local", "index_path": ".mind-mem-vectors", "model": "stub", "dimension": 4}


def _files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict[str, Any]) -> str:
    for name in ("embed", "_embed_for_provider"):
        monkeypatch.setattr(VectorBackend, name, _embed)
    root = str(tmp_path / "ws")
    init(root)
    text = "".join(f"[D-20260301-{n:03d}]\nDate: 2026-03-01\nStatus: active\nStatement: note {n}\n\n" for n in range(ROWS))
    Path(root, "decisions/DECISIONS.md").write_text(text, encoding="utf-8")
    path = Path(root, "mind-mem.json")
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "recall": config}), encoding="utf-8")
    VectorBackend(config).index(root)
    return root


@pytest.mark.parametrize("provider", ("local", "sqlite_vec"))
def test_a_local_index_gives_as_many_rows_as_asked_up_to_the_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    from mind_mem import recall_vector

    if provider == "sqlite_vec":
        pytest.importorskip("sqlite_vec")
    config = {**_CONFIG, "provider": provider}
    root = _files(tmp_path, monkeypatch, config)
    assert len(VectorBackend(config).search(root, "note", limit=250)) == 250
    monkeypatch.setattr(recall_vector, "VECTOR_CANDIDATE_CAP", 120)
    assert len(VectorBackend(config).search(root, "note", limit=10**9)) == 120


def test_the_fusion_asks_each_leg_for_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _files(tmp_path, monkeypatch, _CONFIG)
    asked: list[int] = []
    real = HybridBackend._vector_search

    def spy(self: HybridBackend, *args: Any, **kwargs: Any) -> list[dict]:
        asked.append(kwargs["limit"])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(HybridBackend, "_vector_search", spy)
    HybridBackend({**_CONFIG, "query_expansion": {"auto_enable": False}}).search("note", root, limit=250)
    assert asked == [250]
