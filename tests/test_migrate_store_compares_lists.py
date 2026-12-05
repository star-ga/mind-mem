# Copyright 2026 STARGA, Inc.
"""``mm migrate-store`` compares every field, lists included, before it calls a record unchanged.

The copy is create-only. Up to the 5.0.4 review a destination record with the
same id and the same scalar fields counted as "unchanged" even when a list
field (``Sources``, ``Tags``) held other values: the source's list was dropped
and nothing said so. The Postgres leg reads ``MIND_MEM_TEST_PG_DSN`` and skips
without it.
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
from mind_mem.migrate_copy import copy_blocks
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")


def _decision(block_id: str, sources: list[str]) -> dict:
    return {
        "_id": block_id,
        "Statement": "One statement.",
        "Date": "2026-12-04",
        "Status": "active",
        "Type": "decision",
        "Sources": sources,
    }


def _workspace(path: str, blocks: list[dict]) -> str:
    os.makedirs(path)
    init(path)
    for block in blocks:
        with get_gate(path).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            get_block_store(path).write_block(block)
    return path


def test_a_record_with_other_list_values_is_a_conflict_not_unchanged(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    dst_path = _workspace(str(tmp_path / "dst"), [_decision("D-20261204-001", ["dst-a", "dst-b"])])
    dst = get_block_store(dst_path)
    with get_gate(dst_path).admit_proposal(proposal_id="MIGRATE", content="[]", actor="test"):
        result = copy_blocks(dst, [_decision("D-20261204-001", ["src-a"]), _decision("D-20261204-002", ["src-b"])])
        again = copy_blocks(dst, [_decision("D-20261204-002", ["src-b"])])
    assert result.conflicts == ["D-20261204-001"] and result.unchanged == [] and result.written == ["D-20261204-002"]
    assert again.unchanged == ["D-20261204-002"] and again.conflicts == []
    assert dst.get_by_id("D-20261204-001")["Sources"] == ["dst-a", "dst-b"]


def test_mm_migrate_store_reports_a_list_difference_on_postgres(tmp_path, monkeypatch) -> None:
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    pytest.importorskip("psycopg")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    schema = f"ml_{uuid.uuid4().hex[:10]}"
    other = str(tmp_path / "other")
    os.makedirs(other)
    init(other, backend="postgres", dsn=_DSN, schema=schema)
    try:
        with get_gate(other).admit_proposal(proposal_id="SEED", content="[]", actor="other-workspace"):
            get_block_store(other).write_block(_decision("D-20261204-001", ["dst-a"]))
        workspace = _workspace(str(tmp_path / "md"), [_decision("D-20261204-001", ["src-a"])])
        monkeypatch.setenv("MIND_MEM_WORKSPACE", workspace)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = mm_cli.main(["migrate-store", "--from", "markdown", "--to", "postgres", "--dsn", _DSN, "--schema", schema, "--execute"])
        receipt = json.loads(out.getvalue()[out.getvalue().index("{") :])
        assert code == 1 and receipt["conflict_ids"] == ["D-20261204-001"] and receipt["rows_unchanged"] == 0
    finally:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
