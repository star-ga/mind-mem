"""The card guard keeps its rule in each order, retries nothing it cannot free, and the query reads its config once.

A block whose own ``index_meta`` row was lost keeps its fact cards on the next
build: its own cards are no duplicates. The build inserts the blocks of a file
in a stable order, so a root block whose id is a card id of the same file is
the one left out whatever the hash seed is, and a build with no edit retries
no file while a block of that file holds the id. ``serve_reason`` takes the
caller's reading of the backend. A recall that the index hands to its scan leg
writes nothing to the index file even with the cross-encoder on. One indexed
query reads ``mind-mem.json`` once.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from test_index_root_id_guard_cards import CARD, DEC, LONG, _block, _rows, _workspace
from test_index_scan_leg_leaves_index_file import _index_files, _tables
from test_recall_cache_corpus_stamp import Q, _seed

from mind_mem import index_serving, sqlite_index
from mind_mem.storage.refusal import StoreRefused

_OPENED: list[str] | None = None


def _note_open(event: str, args: tuple) -> None:
    if _OPENED is not None and event == "open" and args:
        _OPENED.append(str(args[0]))


sys.addaudithook(_note_open)  # one hook for the module; a test turns it on


def _same_file_card(tmp_path: Path) -> str:
    return _workspace(tmp_path, {DEC: _block("D-20261201-001", LONG) + _block(CARD, "harrierword secret text here")})


def test_a_block_that_lost_its_index_meta_row_keeps_its_cards(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", LONG) + _block("D-20261201-002", "the osprey plan")})
    sqlite_index.build_index(ws, incremental=False)
    cards = _rows(ws, "SELECT id FROM blocks WHERE parent_id = 'D-20261201-001' ORDER BY id")
    assert cards
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        conn.execute("DELETE FROM index_meta WHERE block_id = 'D-20261201-001'")
    sqlite_index.close_all_conn_managers()
    with open(Path(ws) / DEC, "a", encoding="utf-8") as fh:
        fh.write(_block("D-20261201-003", "the heron plan"))
    summary = sqlite_index.build_index(ws, incremental=True)
    assert summary["duplicate_root_ids"] == 0 and index_serving.serve_reason(ws) is None
    assert _rows(ws, "SELECT id FROM blocks WHERE parent_id = 'D-20261201-001' ORDER BY id") == cards
    assert _rows(ws, "SELECT block_id FROM root_id_skips") == []


_BUILD = textwrap.dedent(
    """
    import json, sqlite3, sys
    from mind_mem import sqlite_index
    ws = sys.argv[1]
    sqlite_index.build_index(ws, incremental=False)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        skips = conn.execute("SELECT file_path, block_id, kept_file FROM root_id_skips ORDER BY block_id").fetchall()
        row = conn.execute("SELECT file, parent_id FROM blocks WHERE id = ?", (sys.argv[2],)).fetchone()
    print(json.dumps({"skips": skips, "card_row": row}))
    """
)


def test_the_same_file_card_is_kept_and_the_root_left_out_at_every_hash_seed(tmp_path: Path) -> None:
    outcomes = []
    for seed in range(8):
        ws = _same_file_card(tmp_path / f"seed{seed}")
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        done = subprocess.run([sys.executable, "-c", _BUILD, ws, CARD], capture_output=True, text=True, encoding="utf-8", env=env)
        assert done.returncode == 0, done.stderr
        outcomes.append(json.loads(done.stdout.strip().splitlines()[-1]))
    assert outcomes == [{"skips": [[DEC, CARD, DEC]], "card_row": [DEC, "D-20261201-001"]}] * 8


@pytest.mark.parametrize("order", ["both at once", "card block added later"])
def test_an_unchanged_build_retries_no_file_while_a_block_of_the_same_file_holds_the_id(tmp_path: Path, order: str) -> None:
    if order == "both at once":
        ws = _same_file_card(tmp_path)
        sqlite_index.build_index(ws, incremental=False)
    else:  # the root block with the card id is indexed first; the full build of the bytes still decides the holder
        ws = _workspace(tmp_path, {DEC: _block(CARD, "harrierword secret text here")})
        sqlite_index.build_index(ws, incremental=False)
        with open(Path(ws) / DEC, "a", encoding="utf-8") as fh:
            fh.write(_block("D-20261201-001", LONG))
        sqlite_index.build_index(ws, incremental=True)
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = logging.getLogger("mind-mem.index_serving")
    logger.addHandler(handler)
    try:
        for _ in range(3):
            sqlite_index.build_index(ws, incremental=True)
    finally:
        logger.removeHandler(handler)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        assert index_serving.files_to_retry(conn) == []
    assert [r for r in records if r.getMessage() == "index_duplicate_root_id"] == []
    assert _rows(ws, "SELECT file_path, block_id FROM root_id_skips") == [(DEC, CARD)]
    assert _rows(ws, "SELECT parent_id FROM blocks WHERE id = ?", (CARD,)) == [("D-20261201-001",)]  # whatever the history


def test_serve_reason_takes_the_caller_s_reading_of_the_backend(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    with open(Path(ws) / DEC, "a", encoding="utf-8") as fh:
        fh.write(_block("D-20261201-002", "the heron plan"))
    assert sqlite_index.is_stale(ws)
    assert index_serving.serve_reason(ws) == "stale"
    assert index_serving.serve_reason(ws, False) is None  # a store of record that is not Markdown: no scan
    assert index_serving.serve_reason(ws, True) == "stale"


@pytest.mark.parametrize("backend", ["postgres", "markdown"])
def test_a_query_whose_backend_is_not_markdown_does_not_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    cfg_path = Path(ws) / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cfg["block_store"] = {"backend": backend}  # written after the build: no store is opened
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with open(Path(ws) / DEC, "a", encoding="utf-8") as fh:
        fh.write(_block("D-20261201-002", "the heron plan"))
    monkeypatch.setattr(index_serving, "scan_leg", lambda *a, **k: [{"_id": "SCAN-LEG", "score": 1.0}])
    if backend == "postgres":  # no store is reachable here: no row of it can be checked, so the search refuses, and never scans
        with pytest.raises(StoreRefused, match="cannot be read now") as refused:
            sqlite_index.query_index(ws, "kestrelvault", limit=5)
        assert refused.value.cause == "store_unavailable"
        return
    hits = sqlite_index.query_index(ws, "kestrelvault", limit=5)
    assert "SCAN-LEG" in [h["_id"] for h in hits]


def test_a_stand_in_scan_with_the_cross_encoder_on_writes_nothing_to_the_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import cross_encoder_reranker

    class StandIn:
        @staticmethod
        def is_available() -> bool:
            return True

        def __init__(self, **_kw: object) -> None:
            pass

        def rerank(self, query: str, hits: list[dict], top_k: int = 10, blend_weight: float = 0.6) -> list[dict]:
            return [{**h, "ce_score": 0.0} for h in hits][:top_k]

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(cross_encoder_reranker, "CrossEncoderReranker", StandIn)
    ws = _seed(tmp_path, index=True)
    cfg_path = Path(ws) / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["recall"]["cross_encoder"] = {"enabled": True}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert sqlite_index.is_stale(ws)
    before, tables = _index_files(ws), _tables(ws)
    assert sqlite_index.query_index(ws, Q, limit=3)
    assert _index_files(ws) == before and _tables(ws) == tables


def test_one_indexed_query_reads_its_configuration_once(tmp_path: Path) -> None:
    global _OPENED
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    sqlite_index.query_index(ws, "kestrelvault", limit=5)  # a first query warms the caches of other modules
    _OPENED = []
    try:
        assert sqlite_index.query_index(ws, "kestrelvault", limit=5)
        config = [p for p in _OPENED if os.path.basename(p) == "mind-mem.json"]
    finally:
        _OPENED = None
    assert len(config) == 1, config
