# Copyright 2026 STARGA, Inc.
"""The index status reads an index that an earlier version built, whose ``file_state`` has fewer columns."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index, index_status

BLOCK = "[D-20261223-001]\nDate: 2026-12-23\nStatus: active\nStatement: tigers\n"


@pytest.mark.parametrize("columns", [("ctime_ns", "ino", "observed_ns"), ("mtime_ns", "ctime_ns", "ino", "observed_ns")])
def test_the_status_of_an_earlier_index_counts_every_file_as_changed(tmp_path: Path, columns: tuple[str, ...]) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    Path(ws, "decisions", "DECISIONS.md").write_text(BLOCK, encoding="utf-8")
    build_index(ws)
    assert index_status(ws)["stale_files"] == 0
    db = sqlite3.connect(Path(ws, ".mind-mem-index", "recall.db"))
    for column in columns:
        db.execute(f"ALTER TABLE file_state DROP COLUMN {column}")
    db.commit()
    db.close()

    status = index_status(ws)
    assert status["blocks"] == 1 and status["stale_files"] > 0

    build_index(ws)
    assert index_status(ws)["stale_files"] == 0
