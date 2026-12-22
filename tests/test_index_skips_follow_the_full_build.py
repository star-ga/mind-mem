"""After each build the stored skips, and the holder of a contested id, are what a full build of the same bytes records.

A contested id is one that a root block and a fact card both claim. A file
visit used to forget the skips of that file and record again only those of its
new or changed blocks, so an unchanged parent lost its skipped card for good,
and the holder depended on the order of earlier edits. An incremental build
that finds a contested id, before or after its pass, is now built again in
full, so the full build decides.
"""

from __future__ import annotations

import random
import shutil
import sqlite3
from pathlib import Path

import pytest
from test_index_root_id_guard_cards import CARD, DEC, _block, _found, _workspace

from mind_mem import index_serving, sqlite_index

PARENT = "D-20261201-001"
TWO_CARDS = "I bought a new bike last week. My sister Anna lives in Boston. I upgraded to 500 Mbps three weeks ago."
TASKS = "tasks/TASKS.md"
R = _block(CARD, "harrierword secret text here")
P = _block(PARENT, TWO_CARDS)
OTHER = _block("D-20261201-009", "plain unrelated note")


def _state(ws: str) -> tuple[list[tuple], list[tuple], int]:
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        rows = conn.execute("SELECT id, file, parent_id FROM blocks ORDER BY id").fetchall()
        skips = conn.execute("SELECT file_path, block_id, kept_file FROM root_id_skips ORDER BY file_path, block_id").fetchall()
        return rows, skips, index_serving.stored_count(conn)


def _full_of_the_same_bytes(ws: str, tmp_path: Path) -> tuple[list[tuple], list[tuple], int]:
    other = tmp_path / "full"
    if other.exists():
        shutil.rmtree(other)
    shutil.copytree(ws, other, ignore=shutil.ignore_patterns(".mind-mem-index"))
    sqlite_index.build_index(str(other), incremental=False)
    return _state(str(other))


def _write(ws: str, rel: str, text: str) -> None:
    (Path(ws) / rel).write_text(text, encoding="utf-8")


def test_one_file_root_then_parent_then_the_root_goes(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: R})
    sqlite_index.build_index(ws, incremental=False)
    _write(ws, DEC, R + P)
    sqlite_index.build_index(ws, incremental=True)
    _write(ws, DEC, P)
    sqlite_index.build_index(ws, incremental=True)
    sqlite_index.build_index(ws, incremental=True)  # no edit
    rows, skips, count = _state(ws)
    assert [r[0] for r in rows] == [PARENT, f"{PARENT}::F1", f"{PARENT}::F2"]
    assert skips == [] and count == 0


def test_an_unrelated_edit_of_the_parent_file_keeps_the_count_and_the_card_returns(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {TASKS: R, DEC: OTHER})
    sqlite_index.build_index(ws, incremental=False)
    _write(ws, DEC, OTHER + P)
    sqlite_index.build_index(ws, incremental=True)
    _write(ws, DEC, OTHER.replace("plain unrelated note", "plain unrelated note edited") + P)
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["duplicate_root_ids"] == 1 and _state(ws)[2] == 1
    assert index_serving.serve_reason(ws) == index_serving.DUPLICATE_KEY
    assert ("D-20261201-001", DEC) in _found(ws, "bike") and (CARD, TASKS) in _found(ws, "harrierword")
    assert _state(ws) == _full_of_the_same_bytes(ws, tmp_path)
    _write(ws, TASKS, _block("D-20261201-005", "plain other note"))
    sqlite_index.build_index(ws, incremental=True)
    rows, skips, count = _state(ws)
    assert (CARD, DEC, PARENT) in rows and skips == [] and count == 0


def test_one_file_with_the_root_staying_keeps_its_count_when_a_block_is_added(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: R + P})
    sqlite_index.build_index(ws, incremental=False)
    _write(ws, DEC, R + P + OTHER)
    sqlite_index.build_index(ws, incremental=True)
    assert _state(ws)[2] == 1
    assert _state(ws) == _full_of_the_same_bytes(ws, tmp_path)


def test_one_edit_that_gives_the_parent_its_cards_and_adds_the_root_leaves_the_id_to_the_card(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: _block(PARENT, "short note")})
    sqlite_index.build_index(ws, incremental=False)
    _write(ws, DEC, P + R)
    sqlite_index.build_index(ws, incremental=True)
    rows, skips, count = _state(ws)
    assert (CARD, DEC, PARENT) in rows and skips == [(DEC, CARD, DEC)] and count == 1


PIECES = {
    "R": R,
    "P": P,
    "short P": _block(PARENT, "short note"),
    "other": OTHER,
    "other edited": OTHER.replace("plain unrelated note", "plain unrelated note edited"),
}


@pytest.mark.parametrize("seed", range(6))
def test_random_edits_end_where_a_full_build_of_the_same_bytes_ends(tmp_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    ws = _workspace(tmp_path, {DEC: OTHER, TASKS: ""})
    sqlite_index.build_index(ws, incremental=False)
    for step in range(6):
        for rel in (DEC, TASKS):
            chosen = [name for name in PIECES if rng.random() < 0.4]
            if "P" in chosen and "short P" in chosen:
                chosen.remove("short P")
            if "other" in chosen and "other edited" in chosen:
                chosen.remove("other edited")
            _write(ws, rel, "".join(PIECES[name] for name in chosen))
        sqlite_index.build_index(ws, incremental=True)
        assert _state(ws) == _full_of_the_same_bytes(ws, tmp_path), (seed, step)


def test_an_incremental_build_with_a_standing_contested_id_visits_each_file_once(tmp_path: Path) -> None:
    import logging

    ws = _workspace(tmp_path, {DEC: P, TASKS: R})
    sqlite_index.build_index(ws, incremental=False)
    assert _state(ws)[2] == 1  # a contested id stands
    _write(ws, DEC, P + OTHER)  # an edit that leaves the id contested
    visits: list[str] = []

    class Visits(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage() == "indexed_file":
                visits.append(str(getattr(record, "data", {}).get("file")))

    handler, logger = Visits(), logging.getLogger("mind-mem.sqlite_index")
    logger.addHandler(handler)
    try:
        sqlite_index.build_index(ws, incremental=True)
    finally:
        logger.removeHandler(handler)
    assert sorted(visits) == sorted(set(visits)) and DEC in visits  # one full pass, no first incremental pass
    assert _state(ws) == _full_of_the_same_bytes(ws, tmp_path)
