# Copyright 2026 STARGA, Inc.
"""``active_only`` gives the same blocks on PostgreSQL as on the Markdown and SQLite paths.

A store lists what the Markdown store lists. A search serves what the SQLite index serves, and it
applies the condition before it cuts its candidates.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from mind_mem import sqlite_index
from mind_mem.closed_slots import find_active_slot_occupant
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.recall import recall
from mind_mem.recall_vector import VectorBackend
from mind_mem.storage import get_block_store

QUERY = "zebra launch"


def _id(number: int) -> str:
    return f"D-20260301-{number:03d}"


#: block id -> its Status; None = the block has no Status line.
STATUSES: dict[str, str | None] = {
    _id(1): "active",
    _id(2): "Active",
    _id(3): "ACTIVE",
    _id(4): "superseded",
    _id(5): "completed",
    _id(6): "deprecated",
    _id(7): "todo",
    _id(8): "doing",
    _id(9): "open",
    _id(10): None,
}
LOWER = {i: s for i, s in STATUSES.items() if s is None or s == s.lower()}
#: What a list of active blocks holds, and what a search under ``active_only`` serves.
LISTED = {_id(1), _id(2), _id(3)}
SEARCHED = LISTED | {_id(7), _id(8), _id(9)}


def _block(block_id: str, status: str | None, statement: str = "", **fields: str) -> dict[str, Any]:
    block = {
        "_id": block_id,
        "_source_file": "decisions/DECISIONS.md",
        "Date": "2026-03-01",
        "Statement": statement or f"{QUERY} note {block_id[-3:]}",
        **fields,
    }
    return block if status is None else {**block, "Status": status}


def _seed(statuses: dict[str, str | None]) -> list[dict[str, Any]]:
    return [_block(block_id, status) for block_id, status in statuses.items()]


def _markdown(tmp_path: Path, blocks: list[dict[str, Any]]) -> str:
    """A Markdown workspace with the same blocks and a SQLite index."""
    root = str(tmp_path / "md")
    init(root)
    text = "".join(f"[{b['_id']}]\n" + "".join(f"{k}: {v}\n" for k, v in b.items() if k[0] != "_") + "\n" for b in blocks)
    Path(root, "decisions/DECISIONS.md").write_text(text, encoding="utf-8")
    path = Path(root, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**config, "recall": {"backend": "sqlite", "knee_cutoff": False}}), encoding="utf-8")
    sqlite_index.build_index(root)
    return root


@pytest.fixture
def database(tmp_path: Path) -> Iterator[tuple[str, Any]]:
    """A workspace on a scratch schema of a live Postgres."""
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    from mind_mem.block_store_postgres import PostgresBlockStore

    schema = f"mm_active_{uuid.uuid4().hex[:12]}"
    root = tmp_path / "pgws"
    root.mkdir()
    config = {"block_store": {"backend": "postgres", "dsn": dsn, "schema": schema}}
    (root / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    store = PostgresBlockStore(dsn=dsn, schema=schema, workspace=str(root))
    store._ensure_schema()
    try:
        yield str(root), store
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


def _fill(store: Any, blocks: list[dict[str, Any]]) -> None:
    """The rows as ``write_block`` stores them. A block with "farword" lies farther from the query."""
    from mind_mem.block_store_postgres import _active_from_status_sql, _block_to_row, _embedding_to_pg, _sql

    with store._get_pool().connection() as conn, conn.cursor() as cur:
        insert = "INSERT INTO {s}.blocks (id, file_path, content, metadata) VALUES (%s, %s, %s, %s::jsonb)"
        cur.executemany(_sql(store._schema, insert), [_block_to_row(b) for b in blocks])
        cur.execute(_sql(store._schema, "UPDATE {s}.blocks SET active = {a}", a=_active_from_status_sql()))
        if store._has_vector:
            for block in blocks:
                head = [0.5, 1.0] if "farword" in block["Statement"] else [1.0, len(block["Statement"]) % 97 / 1000]
                vector = _embedding_to_pg(head + [0.0] * (store._embedding_dim - 2))
                update = "UPDATE {s}.blocks SET embedding = %s::vector WHERE id = %s"
                cur.execute(_sql(store._schema, update), (vector, block["_id"]))


def _ids(blocks: list[dict[str, Any]]) -> set[str]:
    return {b["_id"] for b in blocks}


def _configure(root: str, **sections: Any) -> None:
    path = Path(root, "mind-mem.json")
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **sections}), encoding="utf-8")


def test_a_list_of_active_blocks_is_the_list_of_the_markdown_store(database, tmp_path) -> None:
    root, store = database
    _fill(store, _seed(STATUSES))
    markdown = get_block_store(_markdown(tmp_path, _seed(STATUSES)))
    assert _ids(markdown.get_all()) == _ids(store.get_all()) == set(STATUSES)
    assert _ids(markdown.get_all(active_only=True)) == LISTED
    assert _ids(store.get_all(active_only=True)) == LISTED


def test_a_search_gives_the_answer_of_the_sqlite_index(database, tmp_path) -> None:
    root, store = database
    _fill(store, _seed(LOWER))
    markdown = _markdown(tmp_path, _seed(LOWER))
    assert _ids(recall(root, QUERY, limit=20)) == _ids(recall(markdown, QUERY, limit=20)) == set(LOWER)
    expected = SEARCHED & set(LOWER)
    assert _ids(recall(markdown, QUERY, limit=20, active_only=True)) == expected
    assert _ids(recall(root, QUERY, limit=20, active_only=True)) == expected


def test_a_search_reads_a_status_in_any_case(database) -> None:
    root, store = database
    _fill(store, _seed({**STATUSES, _id(11): "  Doing "}))
    assert _ids(recall(root, QUERY, limit=20)) == set(STATUSES) | {_id(11)}
    assert _ids(recall(root, QUERY, limit=20, active_only=True)) == SEARCHED | {_id(11)}


def test_the_limit_counts_only_blocks_that_are_served(database) -> None:
    root, store = database
    done = [_block(_id(i), "completed", f"{QUERY} {QUERY} {QUERY} {i}") for i in range(1, 7)]
    _fill(store, [*done, _block(_id(20), "active", f"one long note that names the {QUERY} once among many plain words")])
    assert _ids(recall(root, QUERY, limit=2)) <= _ids(done)
    assert _ids(recall(root, QUERY, limit=2, active_only=True)) == {_id(20)}


_VECTOR = {"vector_enabled": True, "provider": "postgres", "dedup": {"enabled": False}, "knee_cutoff": False}
VECTOR_PATHS = {
    "recall": lambda root, only: recall(root, QUERY, limit=2, active_only=only),
    "recall_vector": lambda root, only: recall(root, QUERY, limit=2, active_only=only),
    "vector_backend": lambda root, only: VectorBackend(_VECTOR).search(root, QUERY, limit=2, active_only=only),
    "hybrid_backend": lambda root, only: HybridBackend(_VECTOR).search(QUERY, root, limit=2, active_only=only),
}


@pytest.mark.parametrize("path", VECTOR_PATHS)
def test_the_vector_search_finds_the_served_block_behind_many_others(database, monkeypatch, path) -> None:
    root, store = database
    if not store._has_vector:
        pytest.skip("no vector extension on this server")
    # 60 rows nearer to the query than the one that is served: more than a vector index hands on.
    nearer = [_block(_id(i), "superseded") for i in range(1, 61)]
    _fill(store, [*nearer, _block(_id(99), "active", "a farword note about another thing")])
    _configure(root, recall={**_VECTOR, "backend": "vector"} if path == "recall_vector" else _VECTOR)
    query = [1.0] + [0.0] * (store._embedding_dim - 1)
    monkeypatch.setattr(VectorBackend, "_embed_for_provider", lambda _self, texts: [query for _ in texts])
    without = _ids(VECTOR_PATHS[path](root, False))
    assert without and without <= _ids(nearer)
    assert _ids(VECTOR_PATHS[path](root, True)) == {_id(99)}


def test_a_replaced_block_does_not_occupy_its_slot(database) -> None:
    root, store = database
    slot = {"SlotNamespace": "project", "SlotName": "database"}
    _fill(store, [_block(_id(1), "superseded", **slot), _block(_id(2), "active", **slot)])
    occupant = find_active_slot_occupant(root, "project", "database")
    assert occupant is not None and occupant["_id"] == _id(2)


def test_a_store_with_a_replica_applies_the_condition(database) -> None:
    root, store = database
    _fill(store, _seed(STATUSES))
    config = json.loads(Path(root, "mind-mem.json").read_text(encoding="utf-8"))
    _configure(root, block_store={**config["block_store"], "replicas": [os.environ["MIND_MEM_TEST_PG_DSN"]]})
    replicated = get_block_store(root)
    assert type(replicated).__name__ == "ReplicatedPostgresBlockStore"
    assert _ids(replicated.get_all()) == set(STATUSES)
    assert _ids(replicated.get_all(active_only=True)) == LISTED
    assert _ids(recall(root, QUERY, limit=20, active_only=True)) == SEARCHED
