"""The builder drops the bytes of the sealed rows it removes, and a scrub that a reader blocks says so.

The builder removed the rows of a file sealed since the last build, but their
bytes stayed in the pages and in the write-ahead log of the index. The
builder's connection now zeroes a removed row in its page, and once its
transaction commits it drops the freed pages and empties the log. The
checkpoint that empties the log answers "busy" when a reader still holds the
old pages; the seal run reads that answer, counts the run as not complete and
says to run it again, where it said nothing and counted no failure.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from _sealed_purge_helpers import files_holding, indexed_workspace, rows_of
from _sealed_workspace import PASSPHRASE, SEALED_SECRET, seal

from mind_mem import sealed_purge
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.sqlite_index import build_index


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


@pytest.mark.parametrize("incremental", [True, False], ids=["incremental", "full"])
def test_a_build_after_a_seal_leaves_no_byte_of_the_sealed_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, incremental: bool) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    seal(ws)  # sealed outside the seal run: the next build removes its rows
    summary = build_index(str(ws), incremental=incremental)
    assert summary.get("scrub") == "done", summary
    assert rows_of(ws).keys() <= {"vectors"}  # the vector index is the vector builder's
    assert [f for f in files_holding(ws, SEALED_SECRET) if f.startswith(".mind-mem-index/")] == []


def test_the_builder_connection_zeroes_a_removed_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sqlite_index import _get_conn_manager

    ws = indexed_workspace(tmp_path, monkeypatch)
    mgr = _get_conn_manager(str(ws))
    conn = mgr.get_write_connection()
    conn.execute("PRAGMA secure_delete = OFF")  # as an SQLite built without it on by default starts
    build_index(str(ws), incremental=True)
    assert mgr.get_write_connection().execute("PRAGMA secure_delete").fetchone()[0] == 1


def _short_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    real = sealed_purge._connect

    def connect(workspace: str, *, side: bool = False) -> sqlite3.Connection | None:
        conn = real(workspace, side=side)
        if conn is not None:
            conn.execute("PRAGMA busy_timeout = 300")  # the checkpoint waits this long for the reader, not 30 seconds
        return conn

    monkeypatch.setattr(sealed_purge, "_connect", connect)


def test_a_scrub_that_a_reader_blocks_is_not_complete_and_says_to_run_it_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    _short_wait(monkeypatch)
    reader = sqlite3.connect(ws / ".mind-mem-index" / "recall.db")
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM blocks").fetchone()  # a read transaction holds the old pages
    try:
        report = encrypt_workspace(str(ws))
    finally:
        reader.close()
    assert report["failed"] >= 1 and "run it again" in report.get("incomplete", ""), report
    assert encrypt_workspace(str(ws))["failed"] == 0  # run again once the reader is gone: complete
    assert [f for f in files_holding(ws, SEALED_SECRET) if f.startswith(".mind-mem-index/")] == []


def test_a_build_opens_each_corpus_file_once_for_its_header_and_its_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import collections

    from mind_mem import file_share

    ws = indexed_workspace(tmp_path, monkeypatch)
    for i in range(20):
        (ws / "decisions" / f"D{i:02d}.md").write_text(
            f"[D-20260601-1{i:02d}]\nStatement: plain {i}\nStatus: active\n\n---\n", encoding="utf-8"
        )
    build_index(str(ws), incremental=False)
    reads: collections.Counter[str] = collections.Counter()
    real = file_share.open_bytes

    def counted(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if str(path).endswith(".md"):  # a look at the header and the read of the whole file both count
            reads[str(path)] += 1
        return real(path, *args, **kwargs)

    monkeypatch.setattr(file_share, "open_bytes", counted)
    build_index(str(ws), incremental=True)
    assert reads and max(reads.values()) == 1, reads.most_common(3)
