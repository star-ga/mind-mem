# Copyright 2026 STARGA, Inc.
"""``mm import`` writes the audit record of blocks that an earlier run landed and did not record."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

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


def _plain(tmp_path: Path, name: str = "ws") -> str:
    ws = str(tmp_path / name)
    os.makedirs(ws)
    init(ws)
    return ws


def test_an_import_of_an_older_release_is_no_missing_record(tmp_path) -> None:
    """Its blocks have no note, so nothing says that its record is missing."""
    ws = _plain(tmp_path)
    run_import(ws, "mem0", DUMP)
    path = Path(ws, ".mind-mem-audit", "chain.jsonl")
    path.write_text("", encoding="utf-8")
    assert "records_not_known" not in run_import(ws, "mem0", DUMP).as_dict()
    assert _records(ws) == []


@pytest.mark.parametrize("gone", ["memory/evidence_chain.jsonl", ".mind-mem-audit/chain.jsonl"])
def test_no_record_is_written_where_the_ledgers_of_the_run_are_not(tmp_path, gone: str) -> None:
    ws = _plain(tmp_path)
    run_until(RECORD, STEP, ws, DUMP)
    Path(ws, *gone.split("/")).unlink()
    for _ in range(2):
        assert len(run_import(ws, "mem0", DUMP).as_dict()["records_not_known"]) == 1
    assert _records(ws) == []


def test_no_record_is_written_into_another_audit_chain(tmp_path) -> None:
    ws = _plain(tmp_path)
    AuditChain(ws).append("create_block", "memory/IMPORTED.md", agent="test", reason="before")
    run_until(RECORD, STEP, ws, DUMP)
    path = Path(ws, ".mind-mem-audit", "chain.jsonl")
    path.unlink()
    AuditChain(ws).append("create_block", "memory/IMPORTED.md", agent="test", reason="a new chain")
    assert run_import(ws, "mem0", DUMP).records_not_known and _records(ws) == []


def test_no_record_is_written_when_the_run_found_an_empty_chain_and_it_has_rows_now(tmp_path) -> None:
    """The first import of a workspace ended behind its record and before its note went, and a copy lost the chain."""
    ws = _plain(tmp_path)
    run_until(RECORD, STEP, ws, DUMP)
    AuditChain(ws).append("create_block", "memory/IMPORTED.md", agent="test", reason="a row of the copy")
    for _ in range(2):
        assert run_import(ws, "mem0", DUMP).records_not_known and _records(ws) == []


def test_an_import_again_after_a_restore_writes_nothing(tmp_path) -> None:
    from mind_mem.backup_restore import backup_workspace, restore_workspace

    ws = _plain(tmp_path)
    run_import(ws, "mem0", DUMP)
    new = _plain(tmp_path, "new")
    restore_workspace(new, backup_workspace(ws, str(tmp_path / "b.tar.gz")), force=True)
    assert _landed(new), "control: the blocks are there"
    assert "records_not_known" not in run_import(new, "mem0", DUMP).as_dict() and _records(new) == []


def test_one_note_that_does_not_parse_stops_no_other_one(tmp_path) -> None:
    ws = _plain(tmp_path)
    run_until(RECORD, STEP, ws, DUMP)
    Path(ws, "memory", "import_pending", "0.json").write_text("{", encoding="utf-8")
    assert run_import(ws, "mem0", DUMP).records_not_known == ("note 0.json",)
    assert len(_records(ws)) == 1


def test_a_known_block_does_not_load_the_whole_database(ws: str, monkeypatch) -> None:
    run_import(ws, "mem0", DUMP)
    store = type(get_block_store(ws))
    monkeypatch.setattr(store, "get_all", lambda *_args, **_kwargs: pytest.fail("the whole corpus was read"))
    assert run_import(ws, "mem0", DUMP).imported == 0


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


@pytest.mark.skipif(not os.path.exists("/proc/self/ns/pid"), reason="only Linux names its process namespaces")
def test_a_process_number_of_another_container_or_run_of_the_machine_says_nothing(monkeypatch) -> None:
    from mind_mem import lock_owner, step_owner

    now, here = datetime.now(timezone.utc), step_owner.mark()
    real = os.stat

    def other_namespace(path, *args, **kwargs):
        return SimpleNamespace(st_ino=1) if path == "/proc/self/ns/pid" else real(path, *args, **kwargs)

    for target, name, value in ((step_owner.os, "stat", other_namespace), (lock_owner, "_boot", lambda: "another")):
        with monkeypatch.context() as patch:
            step_owner._machine.cache_clear()
            patch.setattr(target, name, value)
            assert not step_owner.has_ended(here, "one", now)
        step_owner._machine.cache_clear()
    assert step_owner.has_ended(here, "one", now), "control"
