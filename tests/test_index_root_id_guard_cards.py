"""The duplicate-id guard sees fact cards, its count must be a count, and its own file is not a duplicate.

A root block whose id is a fact-card id of another block would replace that
card's ``blocks`` row, and a card whose id a root block holds would replace
the root block's row. Either way the later one is left out and counted, so
the index stops serving and the scan leg finds both blocks. A block that its
own file's ``index_meta`` row lost is no duplicate of itself. A stored count
that is not a whole number at or above 0 stops the index serving.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mind_mem import index_serving, sqlite_index
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init

DEC = "decisions/DECISIONS.md"
LONG = "I bought a new bike last week. My sister Anna lives in Boston. I upgraded to 500 Mbps three weeks ago."
CARD = "D-20261201-001::F1"


def _block(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nType: Decision\nStatement: {statement}\nDate: 2026-12-01\nStatus: active\n\n"


def _workspace(tmp_path: Path, files: dict[str, str]) -> str:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": "sqlite", "vector_enabled": False})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    for rel, text in files.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text, encoding="utf-8")
    return str(ws)


def _rows(ws: str, sql: str, params: tuple = ()) -> list[tuple]:
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        return conn.execute(sql, params).fetchall()


def _found(ws: str, word: str) -> list[tuple[str, str]]:
    return [(str(h.get("_id")), str(h.get("file"))) for h in recall(ws, word, limit=5)]


@pytest.mark.parametrize("card_file", ["tasks/TASKS.md", DEC], ids=["another-file", "the-same-file"])
def test_a_root_block_with_a_card_id_is_counted_and_both_blocks_are_found(tmp_path: Path, card_file: str) -> None:
    files = {DEC: _block("D-20261201-001", LONG)}
    files[card_file] = files.get(card_file, "") + _block(CARD, "harrierword secret text here")
    ws = _workspace(tmp_path, files)
    summary = sqlite_index.build_index(ws, incremental=False)
    assert summary["duplicate_root_ids"] == 1
    assert sqlite_index.index_status(ws)["duplicate_root_ids"] == 1
    assert index_serving.serve_reason(ws) == index_serving.DUPLICATE_KEY
    assert len(_rows(ws, "SELECT file FROM blocks WHERE id = ?", (CARD,))) == 1
    assert _found(ws, "harrierword") == [(CARD, card_file)]
    assert _found(ws, "bike") == [("D-20261201-001", DEC)]


def _card_after_the_root_block(tmp_path: Path) -> str:
    """A root block with a card id is indexed first; the block whose card has that id comes in a later build."""
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-009", "plain note"), "tasks/TASKS.md": _block(CARD, "harrierword secret text")})
    sqlite_index.build_index(ws, incremental=False)
    with open(Path(ws) / DEC, "a", encoding="utf-8") as handle:
        handle.write(_block("D-20261201-001", LONG))
    return ws


def test_a_card_whose_id_a_root_block_holds_is_counted_and_both_blocks_are_found(tmp_path: Path) -> None:
    ws = _card_after_the_root_block(tmp_path)
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["duplicate_root_ids"] == 1
    # The full build of these bytes decides the holder, not the order of the edits: the card, indexed first there.
    assert _rows(ws, "SELECT file, parent_id FROM blocks WHERE id = ?", (CARD,)) == [(DEC, "D-20261201-001")]
    assert index_serving.serve_reason(ws) == index_serving.DUPLICATE_KEY
    assert _found(ws, "harrierword") == [(CARD, "tasks/TASKS.md")]
    assert _found(ws, "bike") == [("D-20261201-001", DEC)]


def test_an_unchanged_build_retries_no_file_while_a_card_holds_the_id(tmp_path: Path) -> None:
    import logging

    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", LONG), "tasks/TASKS.md": _block(CARD, "harrierword secret text")})
    sqlite_index.build_index(ws, incremental=False)
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())  # type: ignore[method-assign]
    logger = logging.getLogger("mind-mem.index_serving")
    logger.addHandler(handler)
    try:
        summary = sqlite_index.build_index(ws, incremental=True)
    finally:
        logger.removeHandler(handler)
    assert summary["duplicate_root_ids"] == 1
    assert "index_duplicate_root_id" not in lines


def test_when_the_root_block_with_a_card_id_goes_the_card_comes_back(tmp_path: Path) -> None:
    ws = _card_after_the_root_block(tmp_path)
    sqlite_index.build_index(ws, incremental=True)
    (Path(ws) / "tasks" / "TASKS.md").write_text(_block("D-20261201-005", "plain other note"), encoding="utf-8")
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["duplicate_root_ids"] == 0
    assert _rows(ws, "SELECT file, parent_id FROM blocks WHERE id = ?", (CARD,)) == [(DEC, "D-20261201-001")]
    assert _rows(ws, "SELECT block_id FROM blocks_fts_facts WHERE block_id = ?", (CARD,)) == [(CARD,)]
    assert index_serving.serve_reason(ws) is None


def test_a_block_whose_own_index_meta_row_was_lost_is_no_duplicate(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan") + _block("D-20261201-002", "ospreyledger plan")})
    sqlite_index.build_index(ws, incremental=False)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        conn.execute("DELETE FROM index_meta WHERE block_id = 'D-20261201-001'")
    sqlite_index.close_all_conn_managers()
    with open(Path(ws) / DEC, "a", encoding="utf-8") as handle:
        handle.write(_block("D-20261201-003", "harrier plan"))
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["duplicate_root_ids"] == 0
    assert sqlite_index.index_status(ws)["duplicate_root_ids"] == 0
    assert index_serving.serve_reason(ws) is None


@pytest.mark.parametrize("value", ["x", "-3", "1.5", ""])
def test_a_stored_count_that_is_not_a_count_stops_the_index_serving(tmp_path: Path, value: str) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    assert index_serving.serve_reason(ws) is None
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        conn.execute("UPDATE meta SET value = ? WHERE key = ?", (value, index_serving.DUPLICATE_KEY))
    sqlite_index.close_all_conn_managers()
    assert index_serving.serve_reason(ws) == index_serving.DUPLICATE_KEY
    assert sqlite_index.index_status(ws)["duplicate_root_ids"] == -1


def test_one_indexed_query_reads_the_backend_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    from mind_mem import storage

    calls: list[str] = []
    real = storage._backend_name

    def counted(workspace: str, config: dict | None = None) -> str:
        calls.append(workspace)
        return real(workspace, config)

    monkeypatch.setattr(storage, "_backend_name", counted)
    assert sqlite_index.query_index(ws, "kestrelvault", limit=5)
    assert len(calls) == 1
