# Copyright 2026 STARGA, Inc.
"""A Postgres delete whose journal write fails fails, and the row stays.

Up to the 5.0.4 review the journal insert of ``PostgresBlockStore.delete_block``
ran in a SAVEPOINT that swallowed any error at debug level: the row was gone,
its content was journaled nowhere, and the delete reported success. The first
test drives the real ``delete_block`` against the stand-in driver of
``test_governed_delete_stores`` (no database needed); the second reads
``MIND_MEM_TEST_PG_DSN`` and skips without it.
"""

from __future__ import annotations

import os
import uuid

import pytest
from test_governed_delete_stores import SEED_ID, _FakeCursor, _postgres_case

from mind_mem.block_store_postgres import BlockStoreError
from mind_mem.governance_gate import evict_gate, get_gate
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")


def test_a_failed_journal_write_fails_the_delete(tmp_path, monkeypatch):
    case = _postgres_case(tmp_path, monkeypatch)
    case.seed(SEED_ID, "the block under test")
    real = _FakeCursor.execute

    def journal_fails(self, sql, params=()):
        if "deleted_blocks" in str(sql):
            raise RuntimeError("the journal table refused the row")
        return real(self, sql, params)

    monkeypatch.setattr(_FakeCursor, "execute", journal_fails)
    try:
        with pytest.raises(BlockStoreError, match="the journal table refused the row"):
            with get_gate(case.workspace).admit_delete(SEED_ID, rationale="journal failure", actor="pytest"):
                case.store.delete_block(SEED_ID)
    finally:
        evict_gate(case.workspace)


def test_on_postgres_a_delete_with_no_journal_keeps_the_row(tmp_path, monkeypatch):
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    schema, path = f"dr_{uuid.uuid4().hex[:10]}", str(tmp_path / "ws")
    os.makedirs(path)
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    store = get_block_store(path)
    store._ensure_schema()
    block = {"_id": SEED_ID, "Statement": "kept when its journal fails", "Date": "2026-12-01", "Status": "active", "Type": "decision"}
    with psycopg.connect(_DSN, autocommit=True) as conn:
        try:
            with get_gate(path).admit_proposal(proposal_id="P", content="[]", actor="test"):
                store.write_block(block)
            conn.execute(f"DROP TABLE {schema}.deleted_blocks")
            with pytest.raises(BlockStoreError):
                with get_gate(path).admit_delete(SEED_ID, rationale="journal missing", actor="test"):
                    store.delete_block(SEED_ID)
            assert store.get_by_id(SEED_ID) is not None, "the row is gone although its content was journaled nowhere"
        finally:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
