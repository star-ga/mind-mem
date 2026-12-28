# Copyright 2026 STARGA, Inc.
"""A reader never stops another reader: a process that finds the schema current takes no table lock.

Up to 5.0.5 each new store ran ``ALTER TABLE ... ADD COLUMN IF NOT EXISTS``
at its first statement. PostgreSQL takes the ACCESS EXCLUSIVE lock before it
looks at ``IF NOT EXISTS``, so one open read transaction made the ALTER wait,
and each later search waited behind the ALTER. Reads ``MIND_MEM_TEST_PG_DSN``
and skips without it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import uuid

import pytest

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_TABLES = ("blocks", "snapshots", "snapshot_blocks", "workspace_lock", "schema_migrations", "deleted_blocks")

#: The schema as 5.0.3 created it: no ``apply_undo``, no ``snapshots.apply_status``, a journal keyed by ``block_id`` alone.
_SCHEMA_503 = """
CREATE SCHEMA {s};
CREATE TABLE {s}.blocks (id TEXT PRIMARY KEY, file_path TEXT NOT NULL, content TEXT NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{{}}', created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), active BOOLEAN NOT NULL DEFAULT TRUE);
CREATE INDEX blocks_file_path ON {s}.blocks(file_path);
CREATE INDEX blocks_active ON {s}.blocks(active) WHERE active;
CREATE INDEX blocks_fts ON {s}.blocks USING GIN (to_tsvector('english', content || ' ' || COALESCE(metadata->>'Statement', '')));
CREATE INDEX blocks_updated_at ON {s}.blocks(updated_at DESC);
CREATE INDEX blocks_active_file_path ON {s}.blocks(file_path) WHERE active;
CREATE TABLE {s}.snapshots (snap_id TEXT PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), manifest JSONB NOT NULL);
CREATE TABLE {s}.snapshot_blocks (snap_id TEXT REFERENCES {s}.snapshots(snap_id) ON DELETE CASCADE, block_id TEXT NOT NULL,
  content TEXT NOT NULL, metadata JSONB NOT NULL, file_path TEXT NOT NULL DEFAULT '', PRIMARY KEY (snap_id, block_id));
CREATE TABLE {s}.workspace_lock (lock_id TEXT PRIMARY KEY, holder TEXT NOT NULL, acquired_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  expires_at TIMESTAMPTZ NOT NULL DEFAULT NOW() + INTERVAL '5 minutes');
CREATE INDEX workspace_lock_expires_at ON {s}.workspace_lock(expires_at);
CREATE TABLE {s}.schema_migrations (version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), description TEXT NOT NULL);
CREATE TABLE {s}.deleted_blocks (block_id TEXT PRIMARY KEY, content TEXT NOT NULL DEFAULT '',
  deleted_at TIMESTAMPTZ NOT NULL DEFAULT NOW());
INSERT INTO {s}.schema_migrations (version, description) VALUES (1, 'derive blocks.active');
INSERT INTO {s}.blocks (id, file_path, content, metadata) VALUES
  ('D-1', 'decisions/DECISIONS.md', 'alpha record', '{{"Statement": "alpha record", "Status": "active"}}');
INSERT INTO {s}.deleted_blocks (block_id, content) VALUES ('D-0', 'an old deletion');
"""

_CHILD = """
import logging, sys
from mind_mem.block_store_postgres import PostgresBlockStore
class Out(logging.Handler):
    def emit(self, record):
        if record.getMessage() == "postgres_block_store_schema_step_applied":
            print("APPLIED")
log = logging.getLogger("mind_mem.block_store_postgres"); log.setLevel(logging.INFO); log.addHandler(Out())
store = PostgresBlockStore(sys.argv[1], schema=sys.argv[2])
if sys.argv[3] == "search":
    print("HITS", len(store.search("alpha")), len(store.hybrid_search("alpha")), len(store.get_all()), len(store.list_blocks()))
else:
    store._ensure_schema()
print("OK")
"""


def _store(schema: str):
    from mind_mem.block_store_postgres import PostgresBlockStore

    return PostgresBlockStore(_DSN, schema=schema)


def _children(schema: str, act: str, count: int, limit: float) -> list[tuple[int, str]]:
    """Start *count* processes together; ``(exit status, output)`` of each, status -1 for one that did not end in *limit* seconds."""
    argv = [sys.executable, "-c", _CHILD, _DSN, schema, act]
    procs = [subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8") for _ in range(count)]
    end, out = time.monotonic() + limit, []
    for proc in procs:
        try:
            text, _ = proc.communicate(timeout=max(0.1, end - time.monotonic()))
            out.append((proc.returncode, text))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            out.append((-1, "did not end: it waits for a lock"))
    return out


def _shape(conn, schema: str) -> set[tuple[str, ...]]:
    """Each column, index, constraint and recorded migration of *schema*, without the schema name."""
    cols = "SELECT 'col', table_name::text, column_name::text, udt_name::text FROM information_schema.columns WHERE table_schema = %s"
    idx = "SELECT 'idx', tablename::text, replace(indexdef, %s || '.', '') FROM pg_indexes WHERE schemaname = %s"
    rows = conn.execute(cols, (schema,)).fetchall() + conn.execute(idx, (schema, schema)).fetchall()
    versions = conn.execute(f"SELECT version::text FROM {schema}.schema_migrations").fetchall()
    # The key change of the journal drops and adds the key in one ALTER, so PostgreSQL gives the new index the next free name.
    named = {tuple(col.replace("deleted_blocks_pkey1", "deleted_blocks_pkey") for col in r) for r in rows}
    return named | {("version", v[0]) for v in versions}


@pytest.fixture
def pg():
    """``(admin connection, new schema name, opener of a transaction that stays open)``."""
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    schema, held = f"sl_{uuid.uuid4().hex[:10]}", []

    def hold(*statements: str):
        conn = psycopg.connect(_DSN)
        held.append(conn)
        for statement in statements:
            conn.execute(statement)
        return conn

    with psycopg.connect(_DSN, autocommit=True) as admin:
        try:
            yield admin, schema, hold
        finally:
            for conn in held:
                conn.close()
            admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _reads(schema: str) -> list[str]:
    return [f"SELECT count(*) FROM {schema}.{table}" for table in _TABLES]


def test_twelve_searches_pass_while_a_read_transaction_is_open(pg):
    admin, schema, hold = pg
    _store(schema)._ensure_schema()
    admin.execute(f"INSERT INTO {schema}.blocks (id, file_path, content) VALUES ('D-1', 'a.md', 'alpha record')")
    hold(*_reads(schema))
    out = _children(schema, "search", 12, 60)
    assert [rc for rc, _ in out] == [0] * 12, out
    assert all("HITS 1 1 1 1" in text for _, text in out), out


def test_a_current_schema_takes_no_table_lock_beside_open_readers_and_writers(pg):
    admin, schema, hold = pg
    _store(schema)._ensure_schema()
    # ROW EXCLUSIVE on each table also stops the SHARE lock of CREATE INDEX, not only the lock of ALTER TABLE.
    hold(*_reads(schema), *(f"LOCK TABLE {schema}.{table} IN ROW EXCLUSIVE MODE" for table in _TABLES))
    out = _children(schema, "ensure", 3, 40)
    assert [rc for rc, _ in out] == [0] * 3, out
    assert not any("APPLIED" in text for _, text in out), out


@pytest.mark.parametrize("old", [False, True], ids=["empty database", "schema of 5.0.3"])
def test_ten_processes_run_the_migration_one_time(pg, old):
    admin, schema, _ = pg
    if old:
        admin.execute(_SCHEMA_503.format(s=schema))
    out = _children(schema, "ensure", 10, 90)
    assert [rc for rc, _ in out] == [0] * 10, out
    assert sum(text.count("APPLIED") for _, text in out) == 1, out
    assert {("version", "1"), ("version", "2")} <= _shape(admin, schema)


def test_a_store_of_503_gets_the_same_schema_as_a_new_one_and_keeps_its_rows(pg):
    admin, schema, _ = pg
    _store(schema)._ensure_schema()
    new = _shape(admin, schema)
    admin.execute(f"DROP SCHEMA {schema} CASCADE")
    admin.execute(_SCHEMA_503.format(s=schema))
    assert _shape(admin, schema) != new, "positive control: the old schema is not the new one"
    _store(schema)._ensure_schema()
    assert _shape(admin, schema) == new
    assert admin.execute(f"SELECT block_id, content FROM {schema}.deleted_blocks").fetchall() == [("D-0", "an old deletion")]
    assert admin.execute(f"SELECT id FROM {schema}.blocks").fetchall() == [("D-1",)]


def test_a_search_on_a_store_of_503_reads_it_and_leaves_the_schema_as_it_is(pg):
    admin, schema, hold = pg
    admin.execute(_SCHEMA_503.format(s=schema))
    before = _shape(admin, schema)
    hold(*_reads(schema))
    out = _children(schema, "search", 2, 40)
    assert [rc for rc, _ in out] == [0, 0] and all("HITS 1 1 1 1" in text for _, text in out), out
    assert _shape(admin, schema) == before


def test_a_migration_that_gets_no_lock_ends_with_a_clear_error_and_changes_nothing(pg, monkeypatch):
    from mind_mem import schema_state_pg
    from mind_mem.block_store import BlockStoreError

    monkeypatch.setattr(schema_state_pg, "LOCK_WAIT_MS", 200)
    monkeypatch.setattr(schema_state_pg, "STEP_TRIES", 2)
    admin, schema, hold = pg
    admin.execute(_SCHEMA_503.format(s=schema))
    before = _shape(admin, schema)
    reader = hold(f"SELECT count(*) FROM {schema}.deleted_blocks")
    with pytest.raises(BlockStoreError, match="Nothing was changed.*idle in transaction"):
        _store(schema)._ensure_schema()
    assert _shape(admin, schema) == before, "the migration stopped half done"
    reader.rollback()
    _store(schema)._ensure_schema()
    assert _shape(admin, schema) != before


def test_a_process_that_gets_no_turn_says_so(pg, monkeypatch):
    from mind_mem import schema_state_pg
    from mind_mem.block_store import BlockStoreError

    monkeypatch.setattr(schema_state_pg, "TURN_WAIT_MS", 200)
    admin, schema, hold = pg
    admin.execute(_SCHEMA_503.format(s=schema))
    hold(f"SELECT pg_advisory_xact_lock(hashtextextended('mind_mem:schema_step:{schema}', 0))")
    with pytest.raises(BlockStoreError, match="did not get its turn"):
        _store(schema)._ensure_schema()


def test_a_migration_tries_again_and_lets_readers_through(pg, monkeypatch):
    from mind_mem import schema_state_pg

    monkeypatch.setattr(schema_state_pg, "LOCK_WAIT_MS", 300)
    admin, schema, hold = pg
    admin.execute(_SCHEMA_503.format(s=schema))
    reader = hold(f"SELECT count(*) FROM {schema}.snapshots")
    failed: list[BaseException] = []

    def migrate() -> None:
        try:
            _store(schema)._ensure_schema()
        except BaseException as exc:  # shown by the assertion below
            failed.append(exc)

    step = threading.Thread(target=migrate)
    step.start()
    slowest = 0.0
    for _ in range(8):  # a second reader of the same table, while the migration waits for the first
        start = time.monotonic()
        admin.execute(f"SELECT count(*) FROM {schema}.snapshots").fetchone()
        slowest = max(slowest, time.monotonic() - start)
        time.sleep(0.1)
    reader.rollback()
    step.join(30)
    assert not step.is_alive() and not failed, failed
    assert slowest < 2.0, "a reader waited behind the migration for longer than its lock limit"
    assert ("version", "2") in _shape(admin, schema)


def test_a_migration_that_fails_part_way_changes_nothing(pg, monkeypatch):
    from mind_mem import block_store_postgres as bsp

    admin, schema, _ = pg
    admin.execute(_SCHEMA_503.format(s=schema))
    before = _shape(admin, schema)

    def broken(*_args) -> bool:
        raise RuntimeError("the machine stopped here")

    with monkeypatch.context() as patch:
        patch.setattr(bsp, "migrate_deleted_journal", broken)
        with pytest.raises(bsp.BlockStoreError, match="the machine stopped here"):
            _store(schema)._ensure_schema()
    assert _shape(admin, schema) == before
