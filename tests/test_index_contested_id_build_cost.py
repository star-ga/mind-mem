# Copyright 2026 STARGA, Inc.
"""While a contested id stands, a build with no edit does nothing, and the summary names the id.

A contested id makes each build with an edit a full one, so that no history
decides its holder. A build in which no file changed since then visits no file.
The summary of each build names each contested id once, with the file that
holds it and the files that were skipped, so that a person can end the state.
"""

from __future__ import annotations

from pathlib import Path

from test_index_root_id_guard_cards import CARD, DEC, _block, _workspace

from mind_mem import sqlite_index

PARENT = "D-20261201-001"
TASKS = "tasks/TASKS.md"
CARDS = "I bought a new bike last week. My sister Anna lives in Boston. I upgraded to 500 Mbps three weeks ago."


def _contested(tmp_path: Path) -> str:
    ws = _workspace(tmp_path, {DEC: _block(PARENT, CARDS), TASKS: _block(CARD, "harrierword root text")})
    summary = sqlite_index.build_index(ws, incremental=False)
    assert summary["contested_ids"], summary  # the card and the root block claim one id
    return ws


def test_a_build_with_no_edit_visits_no_file(tmp_path: Path) -> None:
    ws = _contested(tmp_path)
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["files_indexed"] == 0 and summary["contested_ids"], summary


def test_an_edit_in_a_file_with_no_contested_id_still_builds_in_full(tmp_path: Path) -> None:
    ws = _contested(tmp_path)
    (Path(ws) / "decisions" / "OTHER.md").parent.mkdir(exist_ok=True)
    path = Path(ws) / "entities" / "people.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n" + _block("D-20261201-009", "plain note"), encoding="utf-8")
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["files_indexed"] == summary["files_checked"], summary  # the full build decides the holder


def test_the_summary_names_each_contested_id_once_with_its_files(tmp_path: Path) -> None:
    ws = _contested(tmp_path)
    (entry,) = sqlite_index.build_index(ws, incremental=True)["contested_ids"]
    assert entry["id"] == CARD and sorted([entry["kept_file"], *entry["skipped_files"]]) == sorted([DEC, TASKS])


def test_once_the_id_goes_an_edit_visits_its_file_only(tmp_path: Path) -> None:
    ws = _contested(tmp_path)
    (Path(ws) / TASKS).write_text(_block("T-20261201-001", "harrierword root text"), encoding="utf-8")
    assert sqlite_index.build_index(ws, incremental=True)["contested_ids"] == []  # the edit ends the state in full
    path = Path(ws) / DEC
    path.write_text(path.read_text(encoding="utf-8").replace("Status: active", "Status: active\nTags: later"), encoding="utf-8")
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["files_indexed"] == 1 and summary["contested_ids"] == [], summary


def _lines(ws: str) -> list[tuple]:
    import json
    import sqlite3

    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        rows = conn.execute("SELECT id, line, json_blob FROM blocks WHERE parent_id IS NULL OR parent_id = '' ORDER BY id").fetchall()
    return [(bid, line, json.loads(blob).get("_line")) for bid, line, blob in rows]


def test_blocks_that_change_places_get_their_new_line_and_count_as_unchanged(tmp_path: Path) -> None:
    a, b = _block("D-20261201-001", "first plan"), _block("D-20261201-002", "second plan")
    ws = _workspace(tmp_path, {DEC: a + b})
    sqlite_index.build_index(ws, incremental=False)
    (Path(ws) / DEC).write_text(b + a, encoding="utf-8")  # same blocks, other places
    summary = sqlite_index.build_index(ws, incremental=True)
    moved = _lines(ws)
    sqlite_index.build_index(ws, incremental=False)
    assert moved == _lines(ws) and summary["blocks_modified"] == 0 and summary["blocks_unchanged"] == 2, summary
