# Copyright 2026 STARGA, Inc.
"""``mm migrate-store`` never replaces a destination record that holds other content.

The destination schema may already hold an id (another workspace on the same
database). The copy is create-only: the same content is left as it is, other
content is skipped, reported in the receipt by id, and the command exits 1.
Reads ``MIND_MEM_TEST_PG_DSN`` and skips without it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import uuid

import pytest

from mind_mem import mm_cli
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")


def _decision(block_id: str, statement: str) -> dict:
    return {"_id": block_id, "Statement": statement, "Date": "2026-12-04", "Status": "active", "Type": "decision", "Rationale": "r"}


@pytest.fixture
def schema(tmp_path, monkeypatch):
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    pytest.importorskip("psycopg")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    name = f"mg_{uuid.uuid4().hex[:10]}"
    other = str(tmp_path / "other")
    os.makedirs(other)
    init(other, backend="postgres", dsn=_DSN, schema=name)
    with get_gate(other).admit_proposal(proposal_id="SEED", content="[]", actor="other-workspace"):
        get_block_store(other).write_block(_decision("D-20261204-001", "BETA, written by the other workspace."))
    yield name
    import psycopg

    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")


def _migrate(workspace: str, schema: str, monkeypatch) -> tuple[int, dict]:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", workspace)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = mm_cli.main(["migrate-store", "--from", "markdown", "--to", "postgres", "--dsn", _DSN, "--schema", schema, "--execute"])
    return code, json.loads(out.getvalue()[out.getvalue().index("{") :])


def test_a_destination_id_with_other_content_is_skipped_reported_and_kept(schema, tmp_path, monkeypatch) -> None:
    workspace = str(tmp_path / "md")
    os.makedirs(workspace)
    init(workspace)
    store = get_block_store(workspace)
    for block in (_decision("D-20261204-001", "ALPHA, the markdown record."), _decision("D-20261204-002", "GAMMA, free id.")):
        with get_gate(workspace).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(block)
    code, receipt = _migrate(workspace, schema, monkeypatch)
    assert code == 1 and receipt["conflicts"] == 1 and receipt["conflict_ids"] == ["D-20261204-001"]
    from mind_mem.block_store_postgres import PostgresBlockStore

    dst = PostgresBlockStore(_DSN, schema=schema)
    assert dst.get_by_id("D-20261204-001")["Statement"] == "BETA, written by the other workspace."
    assert dst.get_by_id("D-20261204-002")["Statement"] == "GAMMA, free id."
    code, again = _migrate(workspace, schema, monkeypatch)  # a re-run changes nothing and says so
    assert again["rows_written"] == 0 and again["rows_unchanged"] >= 1 and again["conflict_ids"] == ["D-20261204-001"]
