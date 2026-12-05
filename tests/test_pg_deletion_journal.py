# Copyright 2026 STARGA, Inc.
"""The Postgres deletion journal keeps every deletion of an id, and its migration changes no row.

Up to the 5.0.4 review ``<schema>.deleted_blocks`` was keyed by ``block_id``
and ``delete_block`` wrote ``ON CONFLICT DO NOTHING``: an id deleted, created
again and deleted a second time kept only the first content. Reads
``MIND_MEM_TEST_PG_DSN`` and skips without it.
"""

from __future__ import annotations

import os
import uuid

import pytest

from mind_mem.deleted_journal_pg import MIGRATION_JOURNAL_KEY
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
BID = "D-20261201-001"


@pytest.fixture
def pg(tmp_path, monkeypatch):
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    schema = f"dj_{uuid.uuid4().hex[:10]}"
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    get_block_store(path)._ensure_schema()
    with psycopg.connect(_DSN, autocommit=True) as conn:
        yield path, schema, conn
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _block(statement: str) -> dict:
    return {"_id": BID, "Statement": statement, "Date": "2026-12-01", "Status": "active", "Type": "decision", "Rationale": "seed"}


def _write_then_delete(path: str, statement: str) -> None:
    store = get_block_store(path)
    with get_gate(path).admit_proposal(proposal_id="P", content="[]", actor="test"):
        store.write_block(_block(statement))
    with get_gate(path).admit_delete(BID, rationale="test delete", actor="test"):
        assert store.delete_block(BID)


def _journal(conn, schema: str) -> list:
    return conn.execute(f"SELECT block_id, content, deleted_at FROM {schema}.deleted_blocks ORDER BY deleted_at").fetchall()


def _key_columns(conn, schema: str) -> int:
    sql = (
        "SELECT array_length(con.conkey, 1) FROM pg_constraint con JOIN pg_class c ON c.oid = con.conrelid"
        " JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = %s AND c.relname = 'deleted_blocks' AND con.contype = 'p'"
    )
    return conn.execute(sql, (schema,)).fetchone()[0]


def test_an_id_deleted_twice_keeps_both_contents_in_the_journal(pg):
    path, schema, conn = pg
    _write_then_delete(path, "FIRST content of the record.")
    _write_then_delete(path, "SECOND content of the record.")
    rows = _journal(conn, schema)
    assert [r[0] for r in rows] == [BID, BID], rows
    assert "FIRST" in rows[0][1] and "SECOND" in rows[1][1], "the second deletion of the id was not journaled"


def test_the_migration_of_an_existing_journal_changes_no_row(pg):
    path, schema, conn = pg
    conn.execute(f"DROP TABLE {schema}.deleted_blocks")  # the table as 5.0.3 created it, with two journaled rows
    legacy = "block_id TEXT PRIMARY KEY, content TEXT NOT NULL DEFAULT '', deleted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
    conn.execute(f"CREATE TABLE {schema}.deleted_blocks ({legacy})")
    rows = "('D-1', 'one', '2026-01-01T00:00:00Z'), ('D-2', 'two', '2026-01-02T00:00:00Z')"
    conn.execute(f"INSERT INTO {schema}.deleted_blocks VALUES {rows}")
    conn.execute(f"DELETE FROM {schema}.schema_migrations WHERE version = %s", (MIGRATION_JOURNAL_KEY,))
    before = _journal(conn, schema)
    assert _key_columns(conn, schema) == 1
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    get_block_store(path)._ensure_schema()  # a fresh store runs the migration
    assert _journal(conn, schema) == before, "the migration changed a journaled row"
    assert _key_columns(conn, schema) == 2
    _write_then_delete(path, "FIRST content of the record.")
    _write_then_delete(path, "SECOND content of the record.")
    assert len(_journal(conn, schema)) == 4


def test_a_journal_created_after_the_migration_ran_has_the_two_column_key(pg):
    path, schema, conn = pg
    conn.execute(f"DROP TABLE {schema}.deleted_blocks")  # the migration is already recorded: only the DDL can key the new table
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    get_block_store(path)._ensure_schema()
    assert _key_columns(conn, schema) == 2
    _write_then_delete(path, "FIRST content of the record.")
    _write_then_delete(path, "SECOND content of the record.")
    assert [r[1].count("SECOND") for r in _journal(conn, schema)] == [0, 1]
