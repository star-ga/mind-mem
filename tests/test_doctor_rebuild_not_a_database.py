# Copyright 2026 STARGA, Inc.
"""``mm doctor --rebuild-cache`` on a ``recall.db`` that is no SQLite database: kept aside, and a new cache built.

The cache holds nothing that the block store does not have, so the command can repair it. The old file and its
``-wal``, ``-shm`` and ``-journal`` files are kept beside the new one under ``recall.db.not-a-database-<UTC>``,
and the report names both. A file that opens as a database is never moved, and nothing moves without the flag.
The count of removed rows is unknown then.
"""

from __future__ import annotations

import glob
import os
import sqlite3
from typing import Any

import pytest
from _doctor_store import db_path, doctor, row, store_ws

from mind_mem import doctor_cache
from mind_mem.sqlite_index import query_index

A_ID = "D-20260101-001"
JUNK = b"this is no database, only bytes a crash or a copy left here\n" * 40


def _junk_cache(ws: str, *, sides: tuple[str, ...] = ()) -> str:
    path = db_path(ws)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(JUNK)
    for side in sides:
        with open(path + side, "wb") as fh:
            fh.write(b"side " + side.encode())
    return path


def _kept(ws: str) -> list[str]:
    return sorted(glob.glob(db_path(ws) + ".not-a-database-*"))


def _action(report: dict[str, Any]) -> dict[str, Any]:
    return next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)


def test_a_cache_file_that_is_no_database_is_kept_aside_and_rebuilt(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    path = _junk_cache(ws, sides=("-wal", "-shm", "-journal"))
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    action = _action(report)
    assert rc == 0, report
    kept = _kept(ws)
    assert sorted(action["kept_aside"]) == kept and action["not_a_database"] == path, action
    assert [os.path.basename(k)[len("recall.db") :].split("Z", 1)[1] for k in kept] == ["", "-journal", "-shm", "-wal"]
    with open(kept[0], "rb") as fh:
        assert fh.read() == JUNK, "the old file was not kept as it was"
    assert (action["removed"], action["written"]) == (None, 1) and "could not be counted" in action["removed_note"], action
    assert A_ID in {h["_id"] for h in query_index(ws, "zebras")}
    assert not any(os.path.exists(path + side) for side in ("-journal",)), "an old side file is beside the new cache"
    assert (report["in_sync"], report["sqlite_recall_db"]["exists"]) == (True, True), report


def test_without_the_flag_the_file_stays_and_the_report_says_so(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    path = _junk_cache(ws)
    rc, report, _out = doctor(monkeypatch, capsys)
    assert rc == 1 and _kept(ws) == [], report
    with open(path, "rb") as fh:
        assert fh.read() == JUNK


def test_a_file_that_opens_as_a_database_is_never_moved(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """A damaged database keeps its SQLite header: the rebuild fails as before and the file stays where it is."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    path = _junk_cache(ws)
    with open(path, "wb") as fh:
        fh.write(b"SQLite format 3\x00" + JUNK)  # the header of a database, then no page SQLite can read
    before = open(path, "rb").read()
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert rc == 1 and _kept(ws) == [] and "kept_aside" not in _action(report), report
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("content", [b"", b"SQLite format 3\x00"], ids=["empty", "header-only"])
def test_an_empty_file_or_a_bare_header_is_no_such_file(tmp_path: Any, content: bytes) -> None:
    path = tmp_path / "recall.db"
    path.write_bytes(content)
    assert doctor_cache.is_not_a_database(str(path)) is False


def test_a_real_database_is_no_such_file_and_junk_is(tmp_path: Any) -> None:
    real = tmp_path / "real.db"
    sqlite3.connect(real).execute("CREATE TABLE t (x)").connection.close()
    junk = tmp_path / "junk.db"
    junk.write_bytes(JUNK)
    assert (doctor_cache.is_not_a_database(str(real)), doctor_cache.is_not_a_database(str(junk))) == (False, True)
    assert doctor_cache.is_not_a_database(str(tmp_path / "missing.db")) is False


def test_a_name_that_is_taken_is_never_replaced(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "recall.db"
    path.write_bytes(JUNK)

    class Frozen:
        @staticmethod
        def now(tz: Any) -> Any:
            from datetime import datetime

            return datetime(2026, 12, 23, 2, 0, 0, tzinfo=tz)

    monkeypatch.setattr(doctor_cache, "datetime", Frozen)
    taken = tmp_path / "recall.db.not-a-database-20261223T020000Z"
    taken.write_bytes(b"an earlier kept file")
    kept = doctor_cache.keep_aside(str(path))
    assert kept == [str(taken) + ".1"] and taken.read_bytes() == b"an earlier kept file" and not path.exists()


@pytest.mark.skipif(os.name == "nt", reason="the POSIX move; Windows' rename refuses a taken name by itself")
def test_the_move_refuses_a_name_that_is_taken(tmp_path: Any) -> None:
    src, dst = tmp_path / "recall.db", tmp_path / "kept"
    src.write_bytes(JUNK)
    dst.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        doctor_cache._move_no_replace(str(src), str(dst))
    assert (src.read_bytes(), dst.read_bytes()) == (JUNK, b"keep me")


def test_a_failed_build_after_the_move_still_names_the_kept_file(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    _junk_cache(ws)
    store.fail = RuntimeError("the store went away")
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    action = _action(report)
    assert rc == 1 and action["kept_aside"] == _kept(ws) and len(_kept(ws)) == 1, report


def test_another_open_error_leaves_the_file_where_it_is(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Only SQLite's answer "file is not a database" moves the file; a lock, a permission or an I/O fault does not."""
    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    path = _junk_cache(ws)
    real = doctor_cache.sqlite3.connect

    class Busy:
        def execute(self, *_a: Any) -> Any:
            exc = sqlite3.OperationalError("database is locked")
            exc.sqlite_errorcode = sqlite3.SQLITE_BUSY  # type: ignore[attr-defined]
            raise exc

        def close(self) -> None:
            pass

    monkeypatch.setattr(doctor_cache.sqlite3, "connect", lambda target, **kw: Busy() if "mode=ro" in str(target) else real(target, **kw))
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    action = _action(report)
    assert rc == 1 and _kept(ws) == [] and action.get("error_class") == "OperationalError", report
    with open(path, "rb") as fh:
        assert fh.read() == JUNK


def test_the_move_waits_for_a_build_of_this_process(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check and the move run under the lock that the index build takes."""
    import threading

    from mind_mem.sqlite_index import _get_conn_manager

    ws, _store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    path = _junk_cache(ws)
    lock = _get_conn_manager(ws).write_lock
    lock.acquire()
    result: dict[str, Any] = {}
    worker = threading.Thread(target=lambda: result.update(zip(("ok", "action"), doctor_cache.rebuild(ws, path))))
    try:
        worker.start()
        worker.join(0.5)
        assert worker.is_alive() and _kept(ws) == [], "the file moved while a build held the lock"
        with open(path, "rb") as fh:
            assert fh.read() == JUNK
    finally:
        lock.release()
    worker.join(30)
    assert result["ok"] and len(_kept(ws)) == 1, result
