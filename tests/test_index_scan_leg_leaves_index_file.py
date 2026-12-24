"""The scan leg that stands in for a stale index writes nothing to the index file.

An indexed recall logs no retrieval and writes no table. When the index gives
a query to its scan leg (a stale index), the answer comes from the engine, and
the engine logs each retrieval into ``.mind-mem-index/recall.db``. That write
moved the corpus stamp on every recall against a stale index, so the recall
cache never held an answer. The stand-in now logs nothing, and the graph's
readers make no schema: a missing table is an empty graph. A plain scan recall
still logs its retrieval.
"""

from __future__ import annotations

import os
import sqlite3

import pytest
from test_recall_cache_corpus_stamp import Q, _seed

from mind_mem import retrieval_graph
from mind_mem.sqlite_index import is_stale


def _index_files(ws: str) -> dict[str, tuple[int, int]]:
    idx = os.path.join(ws, ".mind-mem-index")
    out = {}
    for name in sorted(os.listdir(idx)):
        if name.endswith("-shm"):
            continue
        st = os.stat(os.path.join(idx, name))
        out[name] = (st.st_size, st.st_mtime_ns)
    return out


def _tables(ws: str) -> set[str]:
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


@pytest.fixture(autouse=True)
def _admin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")


@pytest.mark.parametrize("door", ["mcp", "query_index"])
def test_a_recall_on_a_stale_index_leaves_the_index_file(tmp_path, door: str) -> None:
    ws = _seed(tmp_path, index=True)
    assert is_stale(ws)
    before, tables = _index_files(ws), _tables(ws)
    if door == "mcp":
        from mind_mem.mcp.infra.workspace import use_workspace
        from mind_mem.mcp.tools.recall import _recall_impl

        with use_workspace(ws):
            _recall_impl(Q, limit=1, backend="bm25")
    else:
        from mind_mem.sqlite_index import query_index

        assert query_index(ws, Q, limit=1)
    assert _index_files(ws) == before
    assert _tables(ws) == tables


def test_the_graph_readers_make_no_schema(tmp_path) -> None:
    ws = _seed(tmp_path, index=True)
    tables = _tables(ws)
    assert "hard_negatives" not in tables and "co_retrieval" not in tables
    assert retrieval_graph.get_hard_negative_ids(ws) == set()
    assert retrieval_graph.propagate_scores(ws, {"D-20261006-001": 1.0}) == {"D-20261006-001": 1.0}
    assert _tables(ws) == tables


def test_a_plain_scan_recall_still_logs_its_retrieval(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _seed(tmp_path, index=True)
    assert recall(ws, Q, limit=1)
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM retrieval_log").fetchone()[0] == 1
