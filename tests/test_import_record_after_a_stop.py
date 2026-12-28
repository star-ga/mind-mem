# Copyright 2026 STARGA, Inc.
"""``mm import`` writes the audit record of blocks that an earlier run landed and did not record."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from _ended import run_until

from mind_mem.audit_chain import AuditChain
from mind_mem.importers import run_import
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store

DUMP = str(Path(__file__).parent / "fixtures" / "importers" / "mem0_export.json")
_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
STEP = "from mind_mem.importers import run_import\nrun_import(sys.argv[1], 'mem0', sys.argv[2])\n"
RECORD = "mind_mem.importers.engine:record_import_in_chain"


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    if request.param == "markdown":
        init(path)
        yield path
        return
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    schema = f"ir_{uuid.uuid4().hex[:10]}"
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    yield path
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _records(ws: str) -> list[dict]:
    path = Path(ws, ".mind-mem-audit", "chain.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    return [row for row in rows if row["agent"] == "importer:mem0"]


def _landed(ws: str) -> dict[str, str]:
    return {b["_id"]: b["ImportBatch"] for b in get_block_store(ws).get_all(active_only=False) if b["_id"].startswith("IMP-")}


def test_the_next_run_writes_the_record_that_a_stopped_one_did_not(ws: str) -> None:
    run_until(RECORD, STEP, ws, DUMP)
    landed = _landed(ws)
    assert landed and _records(ws) == [], "control: the blocks are there, their record is not"
    assert run_import(ws, "mem0", DUMP).imported == 0
    (row,) = _records(ws)
    (batch,) = set(landed.values())
    assert batch in row["reason"] and f"({len(landed)} block(s))" in row["reason"]
    assert "written later" in row["reason"] and row["late_for"] in row["reason"]
    assert datetime.fromisoformat(row["late_for"]) < datetime.fromisoformat(row["timestamp"])
    assert AuditChain(ws).verify() == (True, [])
    run_import(ws, "mem0", DUMP)
    assert len(_records(ws)) == 1, "a third run writes nothing"


def test_a_run_that_ended_as_it_should_gets_no_second_record(ws: str) -> None:
    assert run_import(ws, "mem0", DUMP).imported
    (row,) = _records(ws)
    assert "late_for" not in row and "written later" not in row["reason"]
    run_import(ws, "mem0", DUMP)
    assert _records(ws) == [row]


def test_the_record_of_an_older_release_counts_although_it_names_no_batch(tmp_path) -> None:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    run_import(ws, "mem0", DUMP)
    path = Path(ws, ".mind-mem-audit", "chain.jsonl")
    (batch,) = set(_landed(ws).values())
    path.write_text(path.read_text(encoding="utf-8").replace(f" {batch}", ""), encoding="utf-8")
    run_import(ws, "mem0", DUMP)
    assert len(_records(ws)) == 1


def test_a_run_that_is_still_at_work_is_left_alone(tmp_path, monkeypatch) -> None:
    """The blocks of another process are there, and its record is on the way."""
    from mind_mem import step_owner

    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    run_until(RECORD, STEP, ws, DUMP)
    with monkeypatch.context() as patch:
        patch.setattr(step_owner, "_lives", lambda _pid, _started: True)
        run_import(ws, "mem0", DUMP)
        assert _records(ws) == []
        patch.setattr(step_owner, "LONGEST_STEP", timedelta(seconds=-1))
        run_import(ws, "mem0", DUMP)
    assert len(_records(ws)) == 1


def test_a_step_of_this_process_runs_until_its_block_ends() -> None:
    from mind_mem.step_owner import has_ended, mark, running

    now = datetime.now(timezone.utc)
    with running("one"):
        assert not has_ended(mark(), "one", now) and has_ended(mark(), "another", now)
    assert has_ended(mark(), "one", now)
    assert not has_ended("", "one", now) and has_ended("", "one", now - timedelta(hours=2))
    assert not has_ended("0123456789ab 1 x", "one", now), "a process of another machine can not be asked"
