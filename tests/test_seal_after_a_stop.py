# Copyright 2026 STARGA, Inc.
"""What a stopped process leaves behind does not stop a seal or a sealed write.

A first index build that stopped between two of its tables made each seal run fail for every file, so the corpus stayed
plain. An empty lock file whose time is in the future (the clock went back) refused each write until the clock was there.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from pathlib import Path

import pytest
from test_sealed_proposal_append import GOOD

from mind_mem import sealed_purge, sqlite_index
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import has_magic
from mind_mem.mind_filelock import FileLock, LockTimeout

TEXT = "[D-20260101-00{0}]\nDate: 2026-01-01\nStatus: active\nStatement: the plank service uses plan {0}\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    for number, rel in enumerate(("decisions/DECISIONS.md", "tasks/TASKS.md"), 1):
        (tmp_path / "ws" / rel).parent.mkdir(parents=True)
        (tmp_path / "ws" / rel).write_text(TEXT.format(number), encoding="utf-8")
    (tmp_path / "ws" / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    return tmp_path / "ws"


def _db(ws: Path) -> contextlib.closing[sqlite3.Connection]:
    return contextlib.closing(sqlite3.connect(ws / ".mind-mem-index" / "recall.db"))


def _sealed(ws: Path) -> list[bool]:
    return [has_magic(p.read_bytes()) for p in sorted(ws.glob("*/*.md"))]


@pytest.mark.parametrize("missing", sealed_purge._ROWS_OF)
def test_a_first_build_that_stopped_is_no_index_and_the_report_says_it(ws: Path, missing: str) -> None:
    sqlite_index.build_index(str(ws))
    with _db(ws) as db, db:
        for table in sealed_purge._ROWS_OF:
            db.execute(f"DELETE FROM {table}")
        db.execute(f"DROP TABLE {missing}")
    report = encrypt_workspace(str(ws))
    assert (report["encrypted"], report["failed"]) == (2, 0) and _sealed(ws) == [True, True]
    assert report["index"] == sealed_purge.UNFINISHED
    sqlite_index.build_index(str(ws))
    assert "index" not in encrypt_workspace(str(ws)), "the build made the index whole"


def test_an_index_with_rows_and_a_missing_table_fails_the_seal(ws: Path) -> None:
    """The rows may hold the text of the file, so it is not sealed over them."""
    sqlite_index.build_index(str(ws))
    with _db(ws) as db, db:
        db.execute("DROP TABLE supersede_edges")
    report = encrypt_workspace(str(ws))
    assert (report["encrypted"], report["failed"]) == (0, 3) and _sealed(ws) == [False, False] and "index" not in report


@pytest.mark.parametrize(("content", "ahead", "taken"), [("", 86400, True), ("", 5, False), ("junk", 86400, True)])
def test_an_empty_lock_with_a_time_far_ahead_is_a_dead_one(tmp_path: Path, content: str, ahead: int, taken: bool) -> None:
    lock = tmp_path / "x.md.lock"
    lock.write_text(content, encoding="utf-8")
    then = time.time() + ahead
    os.utime(lock, (then, then))
    with contextlib.nullcontext() if taken else pytest.raises(LockTimeout), FileLock(str(tmp_path / "x.md"), timeout=0.3):
        assert taken


def test_a_live_holder_keeps_a_lock_with_a_time_far_ahead(tmp_path: Path) -> None:
    lock = tmp_path / "x.md.lock"
    lock.write_text(str(os.getppid()), encoding="utf-8")
    then = time.time() + 86400
    os.utime(lock, (then, then))
    with pytest.raises(LockTimeout), FileLock(str(tmp_path / "x.md"), timeout=0.3):
        pass
