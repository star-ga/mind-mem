"""The seal run removes the index rows of a file renamed or deleted after the build, and of a file of any size.

A file renamed after the index was built is still named in the index by its
old path, and its new path finds no row: its rows kept the text of the blocks
that are now sealed. The ids parsed from the file now go to the removal, and
the run removes the rows of each file that the index names and that is gone.
The ids are bound through a temporary table, so a file with more ids than one
statement may bind is removed whole.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from _sealed_purge_helpers import SEALED_REL, files_holding, indexed_workspace, rows_of
from _sealed_workspace import PASSPHRASE, SEALED_SECRET

from mind_mem.block_store_encrypted import encrypt_workspace


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def test_a_file_renamed_after_the_build_keeps_no_row_once_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    renamed = "tasks/RENAMED.md"
    (ws / SEALED_REL).rename(ws / renamed)
    report = encrypt_workspace(str(ws))
    assert report["failed"] == 0, report
    assert rows_of(ws, SEALED_REL) == {} and rows_of(ws, renamed) == {}
    assert [f for f in files_holding(ws, SEALED_SECRET) if f != renamed] == []


def test_a_file_deleted_after_the_build_keeps_no_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    (ws / SEALED_REL).unlink()
    assert encrypt_workspace(str(ws))["failed"] == 0
    assert rows_of(ws, SEALED_REL) == {}
    assert files_holding(ws, SEALED_SECRET) == []


def test_a_file_with_more_ids_than_one_statement_binds_is_removed_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sealed_index

    ws = indexed_workspace(tmp_path, monkeypatch)
    db = ws / ".mind-mem-index" / "recall.db"
    conn = sqlite3.connect(db)
    many = [f"T-20260601-{n:05d}" for n in range(2, 3002)]
    with conn:
        conn.executemany("INSERT INTO blocks (id, type, file) VALUES (?, 'task', ?)", [(i, SEALED_REL) for i in many])
    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)  # below the count of ids of the file
    try:
        with conn:
            removed = sealed_index.purge_file(conn, SEALED_REL)
        left = conn.execute("SELECT COUNT(*) FROM blocks WHERE file = ?", (SEALED_REL,)).fetchone()[0]
    finally:
        conn.close()
    assert removed == len(many) + 1 and left == 0  # the vector copies go in the seal run, beside this removal
