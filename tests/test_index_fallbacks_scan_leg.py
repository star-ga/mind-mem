# Copyright 2026 STARGA, Inc.
"""Both fallbacks of the indexed leg give the query to the scan leg.

A missing index and an index whose full-text query fails give the query to the
scan leg in the form of a stale index, for a Markdown store: the engine, the
BM25 leg of hybrid and the MCP recall find a block by a word that it holds,
whatever ``recall.backend`` is, the failing index never re-enters the indexed
leg, and validity runs once. The failing index keeps its ``_fallback`` mark.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mind_mem import index_serving, sqlite_index
from mind_mem._recall_core import recall

DEC = "decisions/DECISIONS.md"
WORD = "quincewood"


def _workspace(tmp_path: Path, backend: str = "sqlite") -> str:
    from mind_mem.init_workspace import init

    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": backend, "vector_enabled": False})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / DEC).write_text(
        f"[D-20261201-001]\nType: Decision\nStatement: the {WORD} plan\nDate: 2026-12-01\nStatus: active\n\n"
        "[D-20261201-002]\nType: Decision\nStatement: the birch plan\nDate: 2026-12-01\nStatus: active\n\n",
        encoding="utf-8",
    )
    return str(ws)


def _missing(ws: str) -> None:
    assert not Path(sqlite_index._db_path(ws)).exists()


def _failing(ws: str) -> None:
    sqlite_index.build_index(ws, incremental=False)
    conn = sqlite3.connect(sqlite_index._db_path(ws))
    conn.execute("DROP TABLE blocks_fts")  # the index state and the file state are fresh; the full-text query fails
    conn.commit()
    conn.close()
    assert not sqlite_index.is_stale(ws)


STATES = {"missing": _missing, "failing": _failing}


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = index_serving.scan_leg

    def spy(workspace: str, query: str, **kwargs: object) -> list[dict]:
        seen.append(query)
        return real(workspace, query, **kwargs)

    monkeypatch.setattr(index_serving, "scan_leg", spy)
    return seen


@pytest.mark.parametrize("state", sorted(STATES))
def test_the_engine_finds_a_block_by_its_word(tmp_path: Path, scans: list[str], state: str) -> None:
    ws = _workspace(tmp_path)
    STATES[state](ws)
    assert [h["_id"] for h in recall(ws, WORD, limit=5)] == ["D-20261201-001"]
    assert scans == [WORD]


@pytest.mark.parametrize("state", sorted(STATES))
def test_the_hybrid_bm25_leg_finds_a_block_by_its_word(tmp_path: Path, scans: list[str], state: str) -> None:
    from mind_mem.hybrid_recall import HybridBackend

    ws = _workspace(tmp_path)
    STATES[state](ws)
    assert [h["_id"] for h in HybridBackend({"vector_enabled": False})._bm25_search(WORD, ws, limit=5)] == ["D-20261201-001"]
    assert scans == [WORD]


def test_a_failing_index_never_re_enters_the_indexed_leg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    _failing(ws)
    calls: list[str] = []
    real = sqlite_index._query_index_impl

    def counting(*args: object, **kwargs: object) -> list[dict]:
        calls.append("x")
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlite_index, "_query_index_impl", counting)
    hits = sqlite_index.query_index(ws, WORD, limit=5)
    assert [(h["_id"], h.get("_fallback")) for h in hits] == [("D-20261201-001", "bm25_scan")]
    assert calls == ["x"]


@pytest.mark.parametrize("backend", ["sqlite", "bm25"])
def test_a_missing_index_queried_directly_gives_the_scan_reply(tmp_path: Path, scans: list[str], backend: str) -> None:
    ws = _workspace(tmp_path, backend)
    hits = sqlite_index.query_index(ws, WORD, limit=5)
    assert [h["_id"] for h in hits] == ["D-20261201-001"]
    assert scans == [WORD]


@pytest.mark.parametrize("state", sorted(STATES))
def test_the_fallback_applies_validity_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    from tests.test_mcp_content_lifecycle import NOW, recall_tool
    from tests.test_mcp_content_lifecycle import _workspace as lifecycle_workspace

    workspace = lifecycle_workspace(tmp_path)
    monkeypatch.setattr(recall_tool, "_workspace", lambda: workspace)

    def scores() -> dict[str, float]:
        reply = json.loads(recall_tool._recall_impl_ranked("orchid", limit=10, backend="bm25", scoring_instant=NOW))
        return {row["_id"]: row["score"] for row in reply["results"]}

    config_path = Path(workspace) / "mind-mem.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["recall"]["backend"] = "scan"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    direct = scores()
    assert direct
    config["recall"]["backend"] = "sqlite"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    db = Path(sqlite_index._db_path(workspace))
    if db.exists():
        db.unlink()
    STATES[state](workspace)
    assert scores() == direct
