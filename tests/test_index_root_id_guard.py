# Copyright 2026 STARGA, Inc.
"""The index builder makes no row that one block id shares between two root files.

The root tables key a block by id. When a second root file holds an id that
``blocks`` already holds for another file, the builder writes no row for the
second block in any table, counts it, and logs the file and the id. The count
is kept in ``meta`` and reported by the build summary and ``index_status``.
While the count is above 0 the index does not serve: the whole query goes to
the scan leg, so both blocks are found. When the duplicate goes away, the next
build indexes the block that it left out.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path

import pytest

from mind_mem import sqlite_index
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init

FIRST = "decisions/DECISIONS.md"
SECOND = "intelligence/SCAN_LOG.md"
SHARED = "D-20261201-001"


def _block(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nType: Decision\nStatement: {statement}\nStatus: active\n\n"


def _write(ws: Path, rel: str, text: str) -> None:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {})["backend"] = "sqlite"
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    _write(ws, FIRST, _block(SHARED, "kestrelvault merger plan") + _block("D-20261201-002", "ospreyledger budget line"))
    _write(ws, SECOND, _block(SHARED, "harrierlunch menu note"))
    return ws


def _rows(ws: Path, sql: str, params: tuple = ()) -> list[tuple]:
    with sqlite3.connect(sqlite_index._db_path(str(ws))) as conn:
        return conn.execute(sql, params).fetchall()


def _served(ws: Path, word: str) -> list[tuple[str, str]]:
    return [(str(h.get("_id")), str(h.get("file"))) for h in recall(str(ws), word, limit=5)]


def test_the_second_block_of_an_id_gets_no_row_in_any_table(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    summary = sqlite_index.build_index(str(ws), incremental=False)
    assert _rows(ws, "SELECT file FROM blocks WHERE id = ?", (SHARED,)) == [(FIRST,)]
    assert _rows(ws, "SELECT statement FROM blocks_fts WHERE block_id = ?", (SHARED,)) == [("kestrelvault merger plan",)]
    assert _rows(ws, "SELECT file_path FROM index_meta WHERE block_id = ?", (SHARED,)) == [(FIRST,)]
    for table in ("blocks_fts_withheld", "blocks_fts_facts", "blocks_fts_facts_withheld"):
        assert _rows(ws, f"SELECT COUNT(*) FROM {table} WHERE block_id LIKE ?", (SHARED + "%",)) == [(0,)], table  # nosec B608
    assert summary["duplicate_root_ids"] == 1
    assert _rows(ws, "SELECT value FROM meta WHERE key = 'duplicate_root_ids'") == [("1",)]
    assert sqlite_index.index_status(str(ws))["duplicate_root_ids"] == 1


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(json.dumps({"event": record.getMessage(), **(getattr(record, "data", None) or {})}))


def test_the_skip_is_logged_with_the_file_and_the_id_and_no_text(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    handler = _Records()
    logger = logging.getLogger("mind-mem.index_serving")
    logger.addHandler(handler)
    try:
        sqlite_index.build_index(str(ws), incremental=False)
    finally:
        logger.removeHandler(handler)
    lines = [line for line in handler.lines if "index_duplicate_root_id" in line]
    assert len(lines) == 1, lines
    assert SECOND in lines[0] and SHARED in lines[0] and FIRST in lines[0]
    assert "harrierlunch" not in lines[0] and "kestrelvault" not in lines[0]


def test_an_index_with_a_duplicate_serves_through_the_scan_leg(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    sqlite_index.build_index(str(ws), incremental=False)
    assert _served(ws, "harrierlunch") == [(SHARED, SECOND)]
    assert _served(ws, "kestrelvault") == [(SHARED, FIRST)]
    assert _served(ws, "ospreyledger") == [("D-20261201-002", FIRST)]


def test_a_duplicate_that_an_incremental_build_meets_is_skipped_too(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    _write(ws, SECOND, "")
    assert sqlite_index.build_index(str(ws), incremental=False)["duplicate_root_ids"] == 0
    _write(ws, SECOND, _block(SHARED, "harrierlunch menu note"))
    assert sqlite_index.build_index(str(ws), incremental=True)["duplicate_root_ids"] == 1
    assert _rows(ws, "SELECT file FROM blocks WHERE id = ?", (SHARED,)) == [(FIRST,)]
    assert _served(ws, "harrierlunch") == [(SHARED, SECOND)]


@pytest.mark.parametrize("remove_from", [FIRST, SECOND])
def test_when_the_duplicate_goes_away_the_next_build_indexes_both(tmp_path: Path, remove_from: str) -> None:
    ws = _workspace(tmp_path)
    sqlite_index.build_index(str(ws), incremental=False)
    path = ws / remove_from
    path.write_text(path.read_text(encoding="utf-8").replace(f"[{SHARED}]", "[D-20261201-009]"), encoding="utf-8")
    summary = sqlite_index.build_index(str(ws), incremental=True)
    assert summary["duplicate_root_ids"] == 0
    assert sqlite_index.index_status(str(ws))["duplicate_root_ids"] == 0
    moved = "D-20261201-009"
    files = dict(_rows(ws, "SELECT id, file FROM blocks WHERE id IN (?, ?)", (SHARED, moved)))
    other = SECOND if remove_from == FIRST else FIRST
    assert files == {moved: remove_from, SHARED: other}
    assert sorted(_served(ws, "harrierlunch") + _served(ws, "kestrelvault")) == sorted(
        [(SHARED if other == SECOND else moved, SECOND), (SHARED if other == FIRST else moved, FIRST)]
    )


def test_a_full_rebuild_clears_a_count_that_no_longer_holds(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    sqlite_index.build_index(str(ws), incremental=False)
    os.remove(ws / SECOND)
    assert sqlite_index.build_index(str(ws), incremental=False)["duplicate_root_ids"] == 0
    assert _rows(ws, "SELECT value FROM meta WHERE key = 'duplicate_root_ids'") == [("0",)]


def test_one_id_twice_in_one_file_is_not_a_root_duplicate(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    _write(ws, SECOND, "")
    first = ws / FIRST
    first.write_text(first.read_text(encoding="utf-8") + _block(SHARED, "kestrelvault second copy"), encoding="utf-8")
    assert sqlite_index.build_index(str(ws), incremental=False)["duplicate_root_ids"] == 0
