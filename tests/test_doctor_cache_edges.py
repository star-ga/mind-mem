# Copyright 2026 STARGA, Inc.
"""``mm doctor`` on a store workspace: the edges of the recall-cache checks.

Every case runs the command as the CLI runs it, against the stand-in store
and the stand-in ``psycopg`` of ``tests/_doctor_store.py``: no database is
reached.

* A ``recall.db`` in rollback-journal mode with the journal a crashed writer
  left (a hot journal): ``--rebuild-cache`` rolls it back and rebuilds.
* A store whose every row is withheld: after a good rebuild the read-only
  doctor is healthy, because the empty full-text table is what the builder
  writes for that store.
* A replicated store gets the parity and the old-row count too.
* The parity reads the store one time.
* No store error in the report holds a connection string or a password.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
from typing import Any

import pytest
from _doctor_store import db_path, doctor, row, store_ws
from test_doctor_rebuild_cache import _plant_old_writer_row

from mind_mem import mm_cli
from mind_mem.block_store import BlockStoreError
from mind_mem.doctor_cache import rows_without_index_meta
from mind_mem.sqlite_index import _init_schema, query_index
from mind_mem.storage.refusal import StoreRefused

A_ID = "D-20260101-001"  # admitted
B_ID = "IMP-20260101-001"  # withheld
STALE_ID = "D-20260101-007"  # in the cache, not in the store
MARKED_DSN = "postgresql://doctor:PASSWORDMARKER@db.invalid:1/none"


def _served(ws: str, query: str) -> set[str]:
    return {h["_id"] for h in query_index(ws, query)}


def _action(report: dict[str, Any]) -> dict[str, Any]:
    return next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)


def _plant_hot_journal(db: str, *, index_schema: bool) -> None:
    """*db* and the journal of a writer that stopped inside its transaction (no process holds a lock).

    A copy of the files of an open transaction is the state a crash leaves.
    With *index_schema* the cache holds the builder's tables and one root
    row, and the stopped writer had deleted that row.
    """
    os.makedirs(os.path.dirname(db), exist_ok=True)
    src = os.path.join(os.path.dirname(db), "writer.db")
    conn = sqlite3.connect(src, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        if index_schema:
            _init_schema(conn)
            conn.execute("INSERT INTO blocks (id, type, file) VALUES (?, 'decision', '')", (STALE_ID,))
        conn.execute("CREATE TABLE side_log (x TEXT)")
        conn.execute("PRAGMA cache_size=1")
        conn.execute("BEGIN")
        conn.executemany("INSERT INTO side_log VALUES (?)", [("x" * 500,) for _ in range(2000)])
        if index_schema:
            conn.execute("DELETE FROM blocks")
        shutil.copyfile(src, db)
        shutil.copyfile(src + "-journal", db + "-journal")
        conn.execute("ROLLBACK")
    finally:
        conn.close()
    os.remove(src)


@pytest.mark.parametrize("index_schema", [False, True], ids=["side-tables-only", "index-schema"])
def test_the_rebuild_rolls_back_a_hot_journal(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], index_schema: bool
) -> None:
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    _plant_hot_journal(db_path(ws), index_schema=index_schema)
    ro = sqlite3.connect(f"file:{db_path(ws)}?mode=ro", uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):  # control: the journal is hot, a read-only reader cannot roll it back
            ro.execute("SELECT name FROM sqlite_master").fetchall()
    finally:
        ro.close()
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report
    action = _action(report)
    assert (action["written"], action["removed"], action["errors"]) == (1, int(index_schema), 0), action
    assert not os.path.exists(db_path(ws) + "-journal")
    assert A_ID in _served(ws, "zebras")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], report["sqlite_only_count"], rc) == (True, 0, 0), report


@pytest.mark.parametrize("admitted", [False, True], ids=["every-row-withheld", "one-admitted-row"])
def test_a_store_whose_every_row_is_withheld_is_healthy_after_a_rebuild(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], admitted: bool
) -> None:
    rows = [row(B_ID, "owls payload", "quarantined")] + ([row(A_ID, "zebras note")] if admitted else [])
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, rows)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, _action(report)["written"]) == (0, int(admitted)), report
    for flags in ((), ("--rebuild-cache",), ()):
        rc, report, _out = doctor(monkeypatch, capsys, *flags)
        assert "fts_index_empty" not in report, report
        assert (report["in_sync"], report["store_withheld_count"], report["store_admitted_count"]) == (True, 1, int(admitted)), report
        assert rc == 0, report
    assert B_ID not in _served(ws, "owls")


def test_an_admitted_row_with_an_empty_fts_table_is_still_flagged(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control of the case above: the check counts the admitted rows, and one admitted row with no FTS row is red."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note"), row(B_ID, "owls payload", "quarantined")])
    doctor(monkeypatch, capsys, "--rebuild-cache")
    conn = sqlite3.connect(db_path(ws))
    try:
        conn.execute("DELETE FROM blocks_fts")
        conn.commit()
    finally:
        conn.close()
    rc, report, _out = doctor(monkeypatch, capsys)
    entry = next(a["fts_index_empty"] for a in report["actions"] if "fts_index_empty" in a)
    assert (report["fts_index_empty"], entry["store_active_blocks"], rc) == (True, 1, 1), report
    assert "`mm doctor --rebuild-cache`" in entry["advice"], entry


def test_a_workspace_path_with_uri_characters_is_read_as_it_is(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The cache is opened by a ``file:`` URI: a ``#`` or a ``%`` in the path must not change it."""
    ws, _store = store_ws(tmp_path / "w#s %3Fx", monkeypatch, [row(A_ID, "zebras note")])
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, _action(report)["written"]) == (0, 1), report
    _plant_old_writer_row(ws, B_ID, "owls payload")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert "sqlite_fts_error" not in report and "fts_index_empty" not in report, report
    assert (report["sqlite_fts_rows"], report["sqlite_only_count"], report["cache_rows_without_index_meta"], rc) == (2, 1, 1, 1), report


def test_a_replicated_store_gets_the_parity_and_the_old_row_count(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [row(A_ID, "zebras note"), row(B_ID, "owls payload", "quarantined")]
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, rows, store_class="ReplicatedPostgresBlockStore")
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["block_store_class"]) == (0, "ReplicatedPostgresBlockStore"), report
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], report["store_withheld_count"], report["cache_rows_without_index_meta"], rc) == (True, 1, 0, 0), report
    _plant_old_writer_row(ws, B_ID, "owls payload")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], report["cache_rows_without_index_meta"], rc) == (False, 1, 1), report
    assert "--rebuild-cache" in report["parity_advice"], report
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, _action(report)["removed"], report["cache_rows_without_index_meta"]) == (0, 1, 0), report
    assert B_ID not in _served(ws, "owls")


def test_the_read_only_doctor_reads_the_store_one_time(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The parity and the count of rows the store marks active come from one read: no second connection."""
    rows = [row(A_ID, "zebras note"), row(B_ID, "owls payload", "quarantined", _pg_active=False)]
    ws, store = store_ws(tmp_path / "ws", monkeypatch, rows)
    doctor(monkeypatch, capsys, "--rebuild-cache")
    calls: list[Any] = []
    get_all, connect = store.get_all, sys.modules["psycopg"].connect

    def counted(**kw: Any) -> list[dict[str, Any]]:
        calls.append(kw)
        return get_all(**kw)

    monkeypatch.setattr(store, "get_all", counted)
    monkeypatch.setattr(sys.modules["psycopg"], "connect", lambda *a, **kw: calls.append("psycopg.connect") or connect(*a, **kw))
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], report["store_withheld_count"], report["postgres_active_blocks"], rc) == (True, 1, 1, 0), report
    assert calls == [{"active_only": False}], calls
    assert "install_hint" not in report  # the driver hint is for a missing driver only


@pytest.mark.parametrize("carried", [0, 1], ids=["no-row", "one-row"])
def test_no_active_count_when_a_row_lacks_the_column(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], carried: int
) -> None:
    """A store whose rows do not all carry the ``active`` column gets no count: a part count would be wrong."""
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note"), row(B_ID, "owls payload")])
    get_all = store.get_all
    monkeypatch.setattr(
        store, "get_all", lambda **kw: [{k: v for k, v in r.items() if k != "_active" or i < carried} for i, r in enumerate(get_all(**kw))]
    )
    doctor(monkeypatch, capsys, "--rebuild-cache")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["in_sync"], "postgres_active_blocks" in report) == (0, True, False), report


def test_the_old_row_count_reads_a_relative_cache_path(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path relative to the working folder is read as the same file (a file URI needs an absolute path)."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    doctor(monkeypatch, capsys, "--rebuild-cache")
    _plant_old_writer_row(ws, STALE_ID, "lynx note")
    monkeypatch.chdir(ws)
    relative = os.path.join(".mind-mem-index", "recall.db")
    assert (rows_without_index_meta(relative), rows_without_index_meta(db_path(ws))) == (1, 1)


def _fail_store_construction(monkeypatch: pytest.MonkeyPatch, _store: Any) -> None:
    def broken(workspace: str, config: Any = None) -> Any:
        raise RuntimeError(f"connection to {MARKED_DSN} failed")

    monkeypatch.setattr("mind_mem.storage.get_block_store", broken)


def _fail_store_import(monkeypatch: pytest.MonkeyPatch, _store: Any) -> None:
    def broken(workspace: str, config: Any = None) -> Any:
        raise ModuleNotFoundError(f"No module named 'psycopg' ({MARKED_DSN})")

    monkeypatch.setattr("mind_mem.storage.get_block_store", broken)


def _fail_ping_text(monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    failed = {"backend": "postgres", "ok": False, "error": f"connection to {MARKED_DSN} failed"}
    monkeypatch.setattr(store, "ping", lambda timeout=5.0: failed)


def _fail_ping_raise(monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    def broken(timeout: float = 5.0) -> dict[str, Any]:
        raise RuntimeError(f"connection to {MARKED_DSN} failed")

    monkeypatch.setattr(store, "ping", broken)


def _fail_with_a_password_fragment(_monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    store.fail = RuntimeError("bad option password=PASSWORDMARKER and PASSWORD=PASSWORDMARKER and password = 'secret PASSWORDMARKER'")


DOWN = {"backend": "postgres", "ok": False, "error": "connection to <dsn> failed"}
#: A store error that the doctor itself catches is named by its type only: its text can name the host of the store.
RAISED = {"backend": "postgres", "ok": False, "error": "RuntimeError"}


@pytest.mark.parametrize(
    ("fault", "field", "expected"),
    [
        (_fail_store_construction, "block_store_error", "RuntimeError"),
        (_fail_store_import, "block_store_error", "No module named 'psycopg' (<dsn>)"),
        (_fail_ping_text, "block_store_health", DOWN),
        (_fail_ping_raise, "block_store_health", RAISED),
        (_fail_with_a_password_fragment, "parity_error", "RuntimeError"),
    ],
    ids=["store-construction", "store-import", "ping-error", "ping-raises", "password-fragment"],
)
def test_no_store_error_in_the_report_holds_a_connection_string(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fault: Any, field: str, expected: Any
) -> None:
    dsn = "host=db.invalid port=1 dbname=none" if fault is _fail_with_a_password_fragment else MARKED_DSN
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")], dsn=dsn)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0 and A_ID in _served(ws, "zebras"), report  # control: the store works before the fault
    assert report["block_store_health"] == {"backend": "postgres", "ok": True, "error": None}, report
    fault(monkeypatch, store)
    for flags in ((), ("--rebuild-cache",)):
        _rc, report, out = doctor(monkeypatch, capsys, *flags)
        assert "PASSWORDMARKER" not in out, out
        assert report[field] == expected, report  # a status text of the store stays with its secret masked; a raised error is its type


@pytest.mark.parametrize("error", ["server is down", None], ids=["text", "no-text"])
def test_a_store_that_is_down_gets_no_driver_hint(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: str | None
) -> None:
    """The hint to install the driver is for a missing driver. Another store error does not name it."""
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    monkeypatch.setattr(store, "ping", lambda timeout=5.0: {"backend": "postgres", "ok": False, "error": error})
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["block_store_health"]["error"], "install_hint" in report) == (1, error, False), report
    for missing in ("The PostgreSQL backend requires psycopg. Install it", "No module named 'psycopg'"):  # control
        monkeypatch.setattr(store, "ping", lambda timeout=5.0, text=missing: {"backend": "postgres", "ok": False, "error": text})
        rc, report, _out = doctor(monkeypatch, capsys)
        assert (rc, "mind-mem[postgres]" in report["install_hint"]) == (1, True), report


def test_a_host_with_the_name_of_the_driver_gets_no_driver_hint(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    error = "failed to resolve host 'psycopg.invalid'"
    monkeypatch.setattr(store, "ping", lambda timeout=5.0: {"backend": "postgres", "ok": False, "error": error})
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["block_store_health"]["error"], "install_hint" in report) == (1, error, False), report


def test_a_ping_that_is_not_ok_with_no_error_text_still_stops_the_reads(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The guard is the ``ok`` field, for the parity and for the rebuild."""
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    reads: list[Any] = []
    get_all = store.get_all
    monkeypatch.setattr(store, "get_all", lambda **kw: reads.append(kw) or get_all(**kw))
    doctor(monkeypatch, capsys)
    assert len(reads) == 1  # control: a good ping is followed by the read
    monkeypatch.setattr(store, "ping", lambda timeout=5.0: {"backend": "postgres", "ok": False, "error": None})
    for flags in ((), ("--rebuild-cache",)):
        rc, report, _out = doctor(monkeypatch, capsys, *flags)
        assert (rc, report["parity"].partition(":")[0], len(reads), os.path.exists(db_path(ws))) == (1, "skipped", 1, False), report
        assert ("rebuild_cache" in report["failed_checks"]) is bool(flags), report  # not started is not completed


def test_a_cache_that_cannot_be_written_is_still_read(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """SQLite opens a file it may not write for reading, so the read-only doctor works on it."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    doctor(monkeypatch, capsys, "--rebuild-cache")
    os.chmod(db_path(ws), 0o400)
    try:
        rc, report, _out = doctor(monkeypatch, capsys)
    finally:
        os.chmod(db_path(ws), 0o600)
    assert (rc, report["in_sync"], "parity_error" in report) == (0, True, False), report


def test_a_failed_parity_read_gets_no_driver_hint(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    store.fail = RuntimeError("server is down")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["parity_error"], "install_hint" in report) == (1, "RuntimeError", False), report


@pytest.mark.parametrize("flags", [(), ("--rebuild-cache",)], ids=["read-only", "rebuild"])
def test_a_refused_start_is_the_answer_of_the_door_and_a_store_error_is_a_report_line(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...]
) -> None:
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")], dsn=MARKED_DSN)
    store.fail = BlockStoreError(f"get_all failed: connection to {MARKED_DSN} failed")
    rc, report, out = doctor(monkeypatch, capsys, *flags)  # control: every store error is a BlockStoreError too
    assert (rc, report["parity_error"]) == (1, "BlockStoreError"), report  # the type only: the text can name the host
    assert "PASSWORDMARKER" not in out
    store.fail, get_all = None, store.get_all
    refusals = [StoreRefused("the store cannot start", cause="salt_damaged", workspace=ws)]  # one: the next read would succeed

    def refused_once(**kw: Any) -> list[dict[str, Any]]:
        if refusals:
            raise refusals.pop()
        return get_all(**kw)

    monkeypatch.setattr(store, "get_all", refused_once)
    monkeypatch.setattr("sys.argv", ["mm", "doctor", *flags])
    with pytest.raises(SystemExit) as stopped:
        mm_cli.main()
    captured = capsys.readouterr()
    assert (stopped.value.code, captured.out) == (1, "")
    assert captured.err.splitlines()[-1].startswith("ERROR: the store cannot start (cause: salt_damaged;"), captured.err


def test_a_store_with_no_ping_is_read_with_no_guard(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    monkeypatch.delattr("_doctor_store.PostgresBlockStore.ping")
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["in_sync"], "block_store_health" in report) == (0, True, False), report


def test_the_sqlite_error_fields_hold_no_connection_string(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The cache errors come from SQLite, which never sees the store's DSN: measured on a file that is not a database."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")], dsn=MARKED_DSN)
    with open(os.path.join(ws, "mind-mem.json"), encoding="utf-8") as handle:
        assert "PASSWORDMARKER" in handle.read()  # control: the doctor reads a config that holds the marker
    os.makedirs(os.path.dirname(db_path(ws)))
    with open(db_path(ws), "wb") as handle:
        handle.write(b"not a database " * 200)
    rc, report, out = doctor(monkeypatch, capsys)
    assert report["sqlite_count_error"] and report["sqlite_fts_error"] and report["parity_error"], report
    assert "PASSWORDMARKER" not in out and rc == 1, report
