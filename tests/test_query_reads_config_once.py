# Copyright 2026 STARGA, Inc.
"""One query reads ``mind-mem.json`` once at every public door, and the index row check keeps its own rules.

Core recall, MCP recall, hybrid and ``query_index`` each open the file once
for one query, on a fresh and on a stale index. Inside one query every reader
gets the same outcome of that read and applies its own rule to a missing or a
broken file. The backend reading follows a request-bound configuration, and an
encrypted store counts as Markdown, so its stale index does not serve. The
reads that the row check shares within one query are kept apart by workspace,
and one query logs one warning that counts the rows it withheld. A plain scan
with the cross-encoder on still records its hard negatives.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from test_index_root_id_guard_cards import DEC, _block, _workspace
from test_recall_cache_corpus_stamp import Q, _seed

from mind_mem import index_row_source, index_serving, sqlite_index
from mind_mem.query_config_scope import config_scope, read_config
from mind_mem.request_context import RequestContext, bind_request_context

_OPENED: list[str] | None = None


def _note_open(event: str, args: tuple) -> None:
    if _OPENED is not None and event == "open" and args and os.path.basename(str(args[0])) == "mind-mem.json":
        _OPENED.append(str(args[0]))


sys.addaudithook(_note_open)  # one hook for the module; a test turns it on


def _hybrid(ws: str) -> object:
    from mind_mem.hybrid_recall import HybridBackend
    from mind_mem.mcp.infra.config import _load_config

    cfg = _load_config(ws).get("recall", {})
    return lambda: HybridBackend(config=cfg).search("kestrelvault", ws, limit=5)


def _core(ws: str) -> object:
    from mind_mem._recall_core import recall

    return lambda: recall(ws, "kestrelvault", limit=5)


def _mcp(ws: str) -> object:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall

    def run() -> object:
        with use_workspace(ws):
            return recall.recall("kestrelvault", limit=5)

    return run


def _index(ws: str) -> object:
    return lambda: sqlite_index.query_index(ws, "kestrelvault", limit=5)


def _batch(ws: str) -> object:
    from mind_mem.recall_vector import search_batch

    def run() -> object:
        with config_scope():  # inside a query: the batch takes the query's read, not one of its own
            read_config(ws)
            return search_batch(ws, "kestrelvault", limit=5)

    return run


DOORS: dict[str, Callable[[str], object]] = {
    "core recall": _core,
    "mcp recall": _mcp,
    "hybrid": _hybrid,
    "query_index": _index,
    "search_batch": _batch,
}


@pytest.mark.parametrize("state", ["fresh", "stale", "cold", "broken"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_one_query_opens_the_configuration_once_at_each_door(tmp_path: Path, door: str, state: str) -> None:
    global _OPENED
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    run = DOORS[door](ws)
    run()  # a first query warms the caches of other modules
    if state == "stale":
        with open(Path(ws) / DEC, "a", encoding="utf-8") as fh:
            fh.write(_block("D-20261201-002", "kestrelvault other"))
    if state in ("cold", "broken"):  # the engine's own cache of the file is empty, as in a new process
        from mind_mem import _recall_core

        _recall_core._config_cache.clear()
        _recall_core._config_mtime.clear()
    if state == "broken":
        (Path(ws) / "mind-mem.json").write_text("{ not json", encoding="utf-8")
    _OPENED = []
    try:
        run()
        opened = list(_OPENED)
    finally:
        _OPENED = None
    assert len(opened) == 1, opened


def test_each_reader_keeps_its_own_rule_for_a_broken_file_read_once(tmp_path: Path) -> None:
    global _OPENED
    from mind_mem.init_workspace import DEFAULT_CONFIG
    from mind_mem.mcp.infra.config import _load_config
    from mind_mem.served_ledger import ledger_enabled
    from mind_mem.storage import _load_workspace_config

    ws = str(tmp_path)
    (tmp_path / "mind-mem.json").write_text("{ not json", encoding="utf-8")
    _OPENED = []
    try:
        with config_scope():
            assert _load_workspace_config(ws, quiet=True) == {}
            assert _load_config(ws) == dict(DEFAULT_CONFIG)
            assert ledger_enabled(ws) is False
        opened = list(_OPENED)
    finally:
        _OPENED = None
    assert len(opened) == 1, opened


def test_a_reader_that_changes_its_copy_changes_no_other_reader_s(tmp_path: Path) -> None:
    from mind_mem.storage import _load_workspace_config

    (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": {"backend": "bm25"}}), encoding="utf-8")
    with config_scope():
        first = _load_workspace_config(str(tmp_path))
        first["recall"]["backend"] = "zebrafinch"
        assert _load_workspace_config(str(tmp_path))["recall"]["backend"] == "bm25"
        assert read_config(str(tmp_path))[1]["recall"]["backend"] == "bm25"


def test_outside_a_query_each_call_reads_the_file(tmp_path: Path) -> None:
    (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": {"backend": "bm25"}}), encoding="utf-8")
    assert read_config(str(tmp_path))[1] == {"recall": {"backend": "bm25"}}
    (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": {"backend": "hybrid"}}), encoding="utf-8")
    assert read_config(str(tmp_path))[1] == {"recall": {"backend": "hybrid"}}


def _stale(tmp_path: Path, backend: str | None = None) -> str:
    """A stale index; with *backend*, the file names that store after the build (no store is opened)."""
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan")})
    sqlite_index.build_index(ws, incremental=False)
    if backend is not None:
        cfg_path = Path(ws) / "mind-mem.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        cfg["block_store"] = {"backend": backend}
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with open(Path(ws) / DEC, "a", encoding="utf-8") as fh:
        fh.write(_block("D-20261201-002", "kestrelvault heron plan"))
    assert sqlite_index.is_stale(ws)
    return ws


def _ids(hits: list[dict]) -> list[str]:
    return sorted(h["_id"] for h in hits)


def test_a_stale_index_of_a_markdown_store_hands_the_query_to_its_scan_leg(tmp_path: Path) -> None:
    ws = _stale(tmp_path)
    assert _ids(sqlite_index.query_index(ws, "kestrelvault", limit=5)) == ["D-20261201-001", "D-20261201-002"]


def test_a_request_bound_configuration_names_the_backend(tmp_path: Path) -> None:
    ws = _stale(tmp_path)
    with bind_request_context(RequestContext(workspace=ws, config={"block_store": {"backend": "postgres"}})):
        assert index_serving.markdown_in_query(ws) is False
        assert index_serving.serve_reason(ws, index_serving.markdown_in_query(ws)) is None
    other = _stale(tmp_path / "other", "postgres")
    with bind_request_context(RequestContext(workspace=other, config={"block_store": {"backend": "markdown"}})):
        assert index_serving.markdown_in_query(other) is True


def test_an_encrypted_store_counts_as_markdown_so_its_stale_index_does_not_serve(tmp_path: Path) -> None:
    ws = _stale(tmp_path)
    with bind_request_context(RequestContext(workspace=ws, config={"block_store": {"backend": "encrypted"}})):
        assert index_serving.markdown_in_query(ws) is True
        assert index_serving.serve_reason(ws, index_serving.markdown_in_query(ws)) == "stale"


def test_the_reads_of_one_query_are_kept_apart_by_workspace(tmp_path: Path) -> None:
    first = _workspace(tmp_path / "a", {DEC: _block("D-20261201-001", "kestrelvault plan")})
    second = _workspace(tmp_path / "b", {DEC: _block("D-20261201-001", "harrierroost plan")})
    want = [{"_id": "D-20261201-001", "file": DEC}]
    with index_row_source.query_scope():
        one = index_row_source._sources(first, want)
        two = index_row_source._sources(second, want)
    blocks = [[v for v in read.values() if v and v.get("_id") == "D-20261201-001"] for read in (one, two)]
    assert ["kestrelvault" in json.dumps(b) for b in blocks[0]] == [True]
    assert ["harrierroost" in json.dumps(b) for b in blocks[1]] == [True]


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_one_query_logs_one_warning_that_counts_its_withheld_rows(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, {DEC: _block("D-20261201-001", "kestrelvault plan") + _block("D-20261201-002", "kestrelvault heron")})
    sqlite_index.build_index(ws, incremental=False)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        conn.execute("UPDATE blocks SET json_blob = '{}' WHERE id IN ('D-20261201-001', 'D-20261201-002')")
    sqlite_index.close_all_conn_managers()
    handler = _Records()
    logger = logging.getLogger("mind-mem.index_row_source")
    logger.addHandler(handler)
    try:
        sqlite_index.query_index(ws, "kestrelvault", limit=5)
    finally:
        logger.removeHandler(handler)
    warnings = [r for r in handler.records if r.levelno == logging.WARNING and "withheld" in r.getMessage()]
    assert [r.getMessage() for r in warnings] == ["index_rows_withheld"]
    data = json.dumps(getattr(warnings[0], "data", {}))
    assert '"rows": 2' in data and "D-20261201-001" in data and "D-20261201-002" in data and "kestrelvault" not in data


def test_a_plain_scan_with_the_cross_encoder_on_records_its_hard_negatives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import cross_encoder_reranker, retrieval_graph
    from mind_mem._recall_core import recall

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
    ws = _seed(tmp_path, index=False)
    cfg_path = Path(ws) / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["recall"]["cross_encoder"] = {"enabled": True}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert recall(ws, Q, limit=3)
    with sqlite3.connect(retrieval_graph._db_path(ws)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM hard_negatives").fetchone()[0] > 0


@pytest.mark.parametrize("door", ["hybrid with a vector leg", "search_batch alone"])
def test_a_search_with_a_vector_leg_opens_the_configuration_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    """The worker threads of the hybrid search and a batch called alone take one read, as every other door, cold too."""
    global _OPENED
    from _search_exits import QUERY, make

    from mind_mem import _recall_core
    from mind_mem.hybrid_recall import HybridBackend
    from mind_mem.recall_vector import search_batch

    ws = make(tmp_path, monkeypatch, "hybrid")
    config = Path(ws) / "mind-mem.json"
    hybrid = HybridBackend.from_config(json.loads(config.read_text(encoding="utf-8")))
    run = (lambda: hybrid.search(QUERY, ws, limit=5)) if door.startswith("hybrid") else lambda: search_batch(ws, QUERY, limit=5)
    run()
    _recall_core._config_cache.clear()  # cold, as in a new process: every reader goes to the file
    _recall_core._config_mtime.clear()
    config.write_text(config.read_text(encoding="utf-8") + " ", encoding="utf-8")
    _OPENED = []
    try:
        assert run()
        opened = list(_OPENED)
    finally:
        _OPENED = None
    assert len(opened) == 1, opened
