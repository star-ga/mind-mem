# Copyright 2026 STARGA, Inc.
"""``mm doctor`` sends no DDL and no write to PostgreSQL, with and without ``--rebuild-cache``.

The store class, the storage factory and the SQL composition are the real
ones. ``tests/_pg_recorder.py`` stands under the driver and keeps each
statement, so no server is reached and no DSN of a server is read. The
PostgreSQL job of the CI selects this file by the name MIND_MEM_TEST_PG_DSN,
because only that job installs the driver.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")

from _doctor_store import db_path, doctor  # noqa: E402
from _pg_recorder import Recorder, configure, is_write, pg_row, record  # noqa: E402
from _status_forms import new_workspace  # noqa: E402

from mind_mem.schema_step import schema_step_is_off, without_schema_step  # noqa: E402
from mind_mem.sqlite_index import query_index  # noqa: E402
from mind_mem.storage import get_block_store, iter_active_blocks  # noqa: E402

A_ID = "D-20260101-001"
B_ID = "IMP-20260101-001"
ROWS = [pg_row(A_ID, "zebras note"), pg_row(B_ID, "owls payload", "quarantined")]
BOTH = pytest.mark.parametrize("flags", [(), ("--rebuild-cache",)], ids=["read-only", "rebuild"])


def _workspace(root: Any, monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]] | None, **block_store: Any) -> tuple[str, Recorder]:
    ws = new_workspace(root, {}, backend="sqlite")
    configure(ws, **block_store)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.chdir(ws)
    return ws, record(monkeypatch, rows)


def _cache_rows(ws: str) -> list[Any]:
    conn = sqlite3.connect(db_path(ws))
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return [(t, conn.execute(f'SELECT * FROM "{t}"').fetchall()) for t in tables if not t.startswith(("blocks_fts", "ns_"))]
    finally:
        conn.close()


def _action(report: dict[str, Any]) -> dict[str, Any]:
    return next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)


READS = [
    "SELECT 1",
    'SELECT b.id AS n FROM "s".blocks AS b ORDER BY b.id',
    'SELECT id, updated_at, "update" FROM "delete".blocks WHERE note = \'INSERT INTO x; DROP y\'',
    "SHOW search_path",
    "SET LOCAL statement_timeout = 5",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
]
WRITES = [
    "INSERT INTO s.blocks (id) VALUES ('x')",
    "CREATE TABLE s.t (id int)",
    "SELECT id FROM s.blocks FOR UPDATE",
    "SELECT id FROM s.blocks FOR NO KEY UPDATE SKIP LOCKED",
    "SELECT id FROM s.blocks FOR KEY SHARE",
    "WITH gone AS (DELETE FROM s.blocks RETURNING id) SELECT id FROM gone",
    "SELECT id INTO s.copy FROM s.blocks",
    "SELECT 1; DROP TABLE s.blocks",
    "SELECT nextval('s.q')",
    "SELECT set_config('search_path', 's', false)",
    "SELECT pg_advisory_lock(1)",
    "SET search_path = s",
    "VACUUM",
]


@pytest.mark.parametrize(("statement", "write"), [*((s, False) for s in READS), *((s, True) for s in WRITES)])
def test_the_recorder_tells_a_read_from_a_write(statement: str, write: bool) -> None:
    assert is_write(statement) is write


def test_the_recorder_sees_the_schema_step_of_any_other_read(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: the same store sends DDL and writes on a plain read, and the recorder counts them."""
    ws, recorder = _workspace(tmp_path / "ws", monkeypatch, ROWS)
    assert [b["_id"] for b in get_block_store(ws).get_all()] == [A_ID, B_ID]
    sent = " ".join(recorder.writes())
    assert "CREATE TABLE" in sent and "INSERT INTO" in sent, recorder.sent


@BOTH
@pytest.mark.parametrize("replicas", [None, ["host=replica.invalid port=1 dbname=none"]], ids=["primary", "replicated"])
def test_the_doctor_sends_only_reads(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...], replicas: list[str] | None
) -> None:
    ws, recorder = _workspace(tmp_path / "ws", monkeypatch, ROWS, **({"replicas": replicas} if replicas else {}))
    rc, report, _out = doctor(monkeypatch, capsys, *flags)
    assert recorder.writes() == [], recorder.sent
    assert recorder.row_reads == 1 + len(flags), recorder.sent  # one read for the parity, one for the rebuild
    assert (report["block_store_health"]["ok"], report["in_sync"], rc) == (True, bool(flags), 0 if flags else 1), report
    assert (report["store_admitted_count"], report["store_withheld_count"], report["postgres_active_blocks"]) == (1, 1, 2), report
    assert {h["_id"] for h in query_index(ws, "zebras")} == ({A_ID} if flags else set())
    assert schema_step_is_off() is False  # the switch is back on for the next user of the store


def test_the_switch_leaves_no_mark_on_a_replicated_store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first read after the switch runs the schema step on the primary, as it does on a new store."""
    ws, recorder = _workspace(tmp_path / "ws", monkeypatch, ROWS, replicas=["host=replica.invalid port=1 dbname=none"])
    store = get_block_store(ws)
    with without_schema_step():
        assert [b["_id"] for b in store.get_all()] == [A_ID, B_ID]
    assert recorder.writes() == [], recorder.sent
    assert [b["_id"] for b in store.get_all()] == [A_ID, B_ID]
    assert "CREATE TABLE" in " ".join(recorder.writes()), recorder.sent


def test_the_expected_set_is_what_iter_active_blocks_gives(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, _recorder = _workspace(tmp_path / "ws", monkeypatch, ROWS)
    doctor(monkeypatch, capsys, "--rebuild-cache")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["in_sync"], report["pg_only_count"], report["sqlite_only_count"]) == (0, True, 0, 0), report
    assert [b["_id"] for b in iter_active_blocks(ws)] == [A_ID]


def test_the_read_only_doctor_changes_no_row_of_the_cache(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, recorder = _workspace(tmp_path / "ws", monkeypatch, ROWS)
    doctor(monkeypatch, capsys, "--rebuild-cache")
    recorder.rows = [*ROWS, pg_row("D-20260101-002", "lions note")]
    before = _cache_rows(ws)
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["pg_only_count"]) == (1, 1), report  # control: there is a drift it could repair
    assert _cache_rows(ws) == before
    assert any(rows for _table, rows in before)


@BOTH
def test_a_store_with_no_blocks_table_is_left_as_it_is(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...]
) -> None:
    """A DSN that names the wrong database: the doctor says so, on each call, and creates nothing there."""
    ws, recorder = _workspace(tmp_path / "ws", monkeypatch, ROWS)
    doctor(monkeypatch, capsys, "--rebuild-cache")
    before, pools = _cache_rows(ws), recorder.pools
    recorder.rows, recorder.row_reads = None, 0
    for _call in range(2):
        rc, report, _out = doctor(monkeypatch, capsys, *flags)
        assert (rc, report["block_store_health"]["ok"], report["in_sync"]) == (1, False, False), report
        assert "blocks table unavailable" in report["block_store_health"]["error"], report
        assert report["parity"].startswith("skipped: ") and "pg_only_count" not in report, report
        if flags:
            assert _action(report)["skipped"].startswith("not started: "), report
            assert _action(report)["error"] == report["block_store_health"]["error"], report
    assert (recorder.writes(), recorder.row_reads, recorder.pools) == ([], 0, pools), recorder.sent
    assert _cache_rows(ws) == before


def test_a_rebuild_with_a_store_that_is_down_creates_no_cache(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, _recorder = _workspace(tmp_path / "ws", monkeypatch, None)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["sqlite_recall_db"]["exists"], os.path.exists(db_path(ws))) == (1, False, False), report
