# Copyright 2026 STARGA, Inc.
"""``mm doctor --rebuild-cache`` on a store workspace rebuilds the index with the index builder.

Every case runs the command as the CLI runs it, against a stand-in store and a
stand-in ``psycopg`` (``tests/_doctor_store.py``): no database is reached.

* A block that admission withholds is not served by any door after the
  rebuild, and the same block released is served (control).
* A store row with a non-text ``Status`` neither stops the rebuild nor loses
  the other rows.
* A rebuild that fails is loud: the error class and text are in the report,
  the exit status is not 0, the rows the cache held before are still served,
  no write transaction stays open, and the report holds no connection string.
* After a good rebuild the read-only doctor reports parity (exit 0) for a
  store with an admitted row that has a fact card and a withheld row.
* A cache row with no ``index_meta`` row (written by an earlier copy of the
  rebuild) is counted, and the rebuild removes it.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

import pytest
from _doctor_store import STATEMENT_WITH_FACT, cell, db_path, doctor, row, second_writer_is_free, store_ws
from _status_forms import ABSENT, FORM_IDS, FORMS, verdict

from mind_mem import sqlite_index
from mind_mem._recall_core import recall
from mind_mem.sqlite_index import _init_schema, build_index, index_status, query_index
from mind_mem.storage.refusal import StoreRefused

A_ID = "D-20260101-001"  # admitted
B_ID = "IMP-20260101-001"  # the row under test
C_ID = "D-20260101-003"  # admitted
REL_ID = "D-20260101-009"
OTHER = "IMP-20260101-099"


def _rows(b_status: object, released: bool, *, b_extra: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], str]:
    target = B_ID if released else OTHER
    rel = row(REL_ID, "release", Releases=target)
    rows = [row(A_ID, "zebras note"), row(B_ID, "owls payload", b_status, **(b_extra or {})), row(C_ID, "otters note"), rel]
    disk = f"[{REL_ID}]\nStatus: active\nReleases: {target}\nStatement: release\n\n"
    return rows, disk


def _served(ws: str, query: str) -> set[str]:
    return {h["_id"] for h in query_index(ws, query)}


def _cli_query(ws: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], query: str) -> str:
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["sqlite_index", "query", "-q", query, "-w", ws])
    sqlite_index.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("released", [False, True], ids=["unreleased", "released"])
def test_a_withheld_row_is_served_by_no_door_after_the_rebuild(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], released: bool
) -> None:
    """T1. A quarantined row whose ``active`` column still says true."""
    rows, disk = _rows("quarantined", released)
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, rows, disk=disk)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert (action["written"], action["blocks_admitted"]) == (3 + int(released),) * 2, action
    assert (action["errors"], action["source"], report["in_sync"]) == (0, "block_store", True), report
    assert A_ID in _served(ws, "zebras")  # control: the rebuild wrote the admitted rows
    assert (B_ID in _served(ws, "owls")) is released
    assert (B_ID in {h["_id"] for h in recall(ws, "owls")}) is released
    assert A_ID in _cli_query(ws, monkeypatch, capsys, "zebras")
    assert (B_ID in _cli_query(ws, monkeypatch, capsys, "owls")) is released
    assert index_status(ws)["blocks"] == 3 + int(released)


def test_a_failed_rebuild_is_loud_and_keeps_the_cache(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """T3. The second row cannot be bound (a list ``_source_file``)."""
    rows, disk = _rows("active", False)
    ws, store = store_ws(tmp_path / "ws", monkeypatch, rows, disk=disk)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0 and B_ID in _served(ws, "owls"), report  # control: the first rebuild is good
    store.rows = [row(A_ID, "zebras note"), row("D-20260101-004", "bad row", _source_file=["x"]), row(C_ID, "otters note")]
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 1, report
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert action["error_class"] == "ProgrammingError", action
    assert action["error"], action
    with sqlite3.connect(db_path(ws)) as con:  # the cache of before, its row of B too
        assert {r[0] for r in con.execute("SELECT id FROM blocks")} >= {A_ID, B_ID, C_ID}
    # A door serves a row only for a block that its source holds now: the store holds A and C, and no longer B.
    assert [A_ID in _served(ws, "zebras"), B_ID in _served(ws, "owls"), C_ID in _served(ws, "otters")] == [True, False, True]
    assert second_writer_is_free(ws)
    store.rows = [row(A_ID, "zebras note"), row(C_ID, "otters note")]
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report  # the retry builds
    assert B_ID not in _served(ws, "owls")


@pytest.mark.parametrize(
    ("dsn", "replicas", "named"),
    [
        ("postgresql://doctor:PASSWORDMARKER@db.invalid:1/none", None, "postgresql://doctor:PASSWORDMARKER@db.invalid:1/none"),
        ("host=db.invalid port=1 password=PASSWORDMARKER dbname=none", None, "host=db.invalid port=1 password=PASSWORDMARKER dbname=none"),
        ("host=db.invalid port=1 dbname=none", None, "postgres://doctor:PASSWORDMARKER@replica.invalid:1/none"),
        (
            "host=db.invalid port=1 dbname=none",
            ["host=replica.invalid password=PASSWORDMARKER"],
            "host=replica.invalid password=PASSWORDMARKER",
        ),
        ("host=db.invalid port=1 dbname=none", None, "POSTGRES://doctor:PASSWORDMARKER@replica.invalid:1/none"),
        (
            "host=db.invalid port=1 dbname=none",
            [" ", "", "host=replica.invalid password=PASSWORDMARKER"],
            "host=replica.invalid password=PASSWORDMARKER",
        ),
    ],
    ids=["configured-url", "configured-key-value", "other-url", "replica-key-value", "upper-case-url", "blank-replicas"],
)
def test_a_failed_rebuild_reports_no_connection_string(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dsn: str, replicas: list[str] | None, named: str
) -> None:
    """T3. A store that is down: its error names a connection string, and the report must not."""
    rows, disk = _rows("active", False)
    ws, store = store_ws(tmp_path / "ws", monkeypatch, rows, disk=disk, dsn=dsn, replicas=replicas)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0 and A_ID in _served(ws, "zebras"), report  # control
    store.fail = RuntimeError(f"connection to {named} failed")
    rc, report, out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 1, report
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert action["error_class"] == "RuntimeError", action
    configured = named in (dsn, *(replicas or ()))
    want = "<dsn>" if configured else named.replace(":PASSWORDMARKER@", ":***@")  # another URL keeps its user and host
    assert action["error"] == f"connection to {want} failed", action  # the text stays, the secret goes
    assert "PASSWORDMARKER" not in out
    with pytest.raises(StoreRefused) as refused:  # no row of a store that cannot be read is checked, so none is served
        _served(ws, "zebras")
    assert refused.value.cause == "store_unavailable" and "PASSWORDMARKER" not in str(refused.value), refused.value
    assert second_writer_is_free(ws)
    rc, report, out = doctor(monkeypatch, capsys)  # the read-only doctor, store still down
    assert (report["in_sync"], rc) == (False, 1), report
    assert report["parity_error"].startswith("RuntimeError: connection to"), report
    assert report["failed_checks"][0] == "block_store", report
    assert "PASSWORDMARKER" not in out


@pytest.mark.parametrize("column", [True, False], ids=["column-true", "column-false"])
def test_parity_after_a_good_rebuild(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], column: bool
) -> None:
    """T4. An admitted row with a fact card and a withheld row: the read-only doctor is in sync."""
    rows = [row(A_ID, STATEMENT_WITH_FACT), row(B_ID, "owls payload", "quarantined", _pg_active=column)]
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, rows)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report
    conn = sqlite3.connect(db_path(ws))
    try:
        facts = conn.execute("SELECT count(*) FROM blocks WHERE parent_id = ?", (A_ID,)).fetchone()[0]
    finally:
        conn.close()
    assert facts >= 1  # control: the parity must hold with fact rows in the cache
    rc, report, _out = doctor(monkeypatch, capsys)
    assert report["in_sync"] is True, report
    assert (report["pg_only_count"], report["sqlite_only_count"]) == (0, 0), report
    assert report["store_withheld_count"] == 1, report
    assert rc == 0, report
    assert B_ID not in _served(ws, "owls")


def test_parity_sees_a_missing_and_a_stale_row(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """T4 control: an admitted row the cache lacks and a cache row the store no longer admits are both reported."""
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note"), row(C_ID, "otters note")])
    doctor(monkeypatch, capsys, "--rebuild-cache")
    store.rows = [row(A_ID, "zebras note"), row("D-20260101-004", "lions note")]
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], report["pg_only_count"], report["sqlite_only_count"], rc) == (False, 1, 1, 1), report
    assert "--rebuild-cache" in str(report), report
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert (rc, action["removed"]) == (0, 1), report
    assert (report["in_sync"], report["pg_only_count"], report["sqlite_only_count"]) == (True, 0, 0), report  # after the rebuild
    assert "parity_advice" not in report, report
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], rc) == (True, 0), report
    assert C_ID not in _served(ws, "otters")


def _plant_old_writer_row(ws: str, bid: str, text: str) -> None:
    """What the earlier copy wrote: a root row and an FTS row, and no ``index_meta`` row."""
    conn = sqlite3.connect(db_path(ws))
    try:
        conn.execute(
            "INSERT INTO blocks (id, type, file, line, status, date, speaker, tags, dia_id, parent_id, json_blob) "
            "VALUES (?, 'decision', '', 0, 'quarantined', '', '', '[]', '', '', '{}')",
            (bid,),
        )
        conn.execute(
            "INSERT INTO blocks_fts (block_id, statement, title, name, description, tags, context, all_text) "
            "VALUES (?, ?, '', '', '', '[]', '', ?)",
            (bid, text, text),
        )
        conn.commit()
    finally:
        conn.close()


def test_a_cache_with_no_index_meta_table_is_flagged(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ``blocks`` table with no ``index_meta`` table (not written by the builder): each root row is counted."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    build_index(ws, incremental=False)
    conn = sqlite3.connect(db_path(ws))
    try:
        conn.execute("DROP TABLE index_meta")
        conn.commit()
    finally:
        conn.close()
    _plant_old_writer_row(ws, B_ID, "owls payload")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert "parity_error" not in report, report
    assert (report["cache_rows_without_index_meta"], report["sqlite_only_count"], rc) == (2, 1, 1), report
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["cache_rows_without_index_meta"], report["in_sync"]) == (0, 0, True), report
    assert B_ID not in _served(ws, "owls") and A_ID in _served(ws, "zebras")


@pytest.mark.parametrize(("planted", "removed"), [(B_ID, 1), (A_ID, 0)], ids=["withheld-row", "admitted-row"])
def test_a_row_of_the_old_copy_is_flagged_and_then_removed(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], planted: str, removed: int
) -> None:
    """T5. The fingerprint: a root row with no ``index_meta`` row (a withheld row, or a cache of the old copy only)."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    if planted == B_ID:
        build_index(ws, incremental=False)
        rc, report, _out = doctor(monkeypatch, capsys)
        assert report["cache_rows_without_index_meta"] == 0, report  # control: a builder cache gives 0
        assert rc == 0, report
    else:
        os.makedirs(os.path.dirname(db_path(ws)))
        conn = sqlite3.connect(db_path(ws))
        try:
            _init_schema(conn)
            conn.commit()
        finally:
            conn.close()
    _plant_old_writer_row(ws, planted, "owls payload")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert report["cache_rows_without_index_meta"] == 1, report
    assert report["in_sync"] is (planted == A_ID), report  # the admitted row: only the fingerprint is red
    assert rc == 1, report
    assert "--rebuild-cache" in str(report), report
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert action["removed"] == removed, action
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["cache_rows_without_index_meta"], rc) == (0, 0), report
    assert B_ID not in _served(ws, "owls")


def test_the_rebuild_works_with_no_recall_db(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """T7 (#524, #525): a store workspace whose recall cache was never created."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    assert not os.path.exists(db_path(ws))  # control: no cache yet
    rc, report, _out = doctor(monkeypatch, capsys)
    assert "parity_error" not in report, report
    assert (report["pg_only_count"], report["cache_rows_without_index_meta"], rc) == (1, 0, 1), report
    assert not os.path.exists(db_path(ws))  # the read-only doctor creates no cache
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report
    assert A_ID in _served(ws, "zebras")
    assert A_ID in {h["_id"] for h in recall(ws, "zebras")}


@pytest.mark.parametrize("released", [False, True], ids=["unreleased", "released"])
@pytest.mark.parametrize(("label", "raw"), FORMS, ids=FORM_IDS)
def test_a_status_form_loses_no_row(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], label: str, raw: object, released: bool
) -> None:
    """T2. Each form of the table: B is served exactly when admitted, and every other row is written."""
    rows, disk = _rows("active", released)
    if raw is ABSENT:
        rows[1].pop("Status")
    else:
        rows[1]["Status"] = raw
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, rows, disk=disk)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 0, report
    assert A_ID in _served(ws, "zebras") and C_ID in _served(ws, "otters")
    assert (B_ID in _served(ws, "owls")) is verdict(raw, released)
    assert second_writer_is_free(ws)
    if label == "list-active" and released:
        assert cell(ws, B_ID) == "!unreadable"


@pytest.mark.parametrize("door", ["zero-bytes", "retrieval-log-only", "graph-tables", "calibration"])
def test_the_rebuild_works_on_a_cache_file_with_no_index_schema(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], door: str
) -> None:
    """Other writers create ``recall.db`` with their own tables only: the advice of the doctor works there."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note"), row(B_ID, "owls payload", "quarantined")])
    os.makedirs(os.path.dirname(db_path(ws)))
    if door == "graph-tables":
        from mind_mem.retrieval_graph import ensure_graph_tables

        ensure_graph_tables(ws)
    elif door == "calibration":
        from mind_mem.calibration import CalibrationManager

        CalibrationManager(ws)
    else:
        conn = sqlite3.connect(db_path(ws))
        if door == "retrieval-log-only":
            conn.execute("CREATE TABLE retrieval_log (id INTEGER)")
            conn.commit()
        conn.close()
    conn = sqlite3.connect(db_path(ws))
    try:
        assert "blocks" not in {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}  # control: no index schema
    finally:
        conn.close()
    rc, report, _out = doctor(monkeypatch, capsys)
    assert "parity_error" not in report, report
    assert (report["in_sync"], report["pg_only_count"], report["cache_rows_without_index_meta"], rc) == (False, 1, 0, 1), report
    advice = next(a["fts_index_empty"]["advice"] for a in report["actions"] if "fts_index_empty" in a)
    assert "`mm doctor --rebuild-cache`" in advice and "--rebuild-cache" in report["parity_advice"], report
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert (rc, action["written"], action["removed"]) == (0, 1, 0), report
    assert (report["in_sync"], report.get("fts_index_empty", False)) == (True, False), report  # the report of after
    assert A_ID in _served(ws, "zebras") and B_ID not in _served(ws, "owls")
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (report["in_sync"], rc) == (True, 0), report
