# Copyright 2026 STARGA, Inc.
"""A stale index gives the whole query to the scan leg.

``is_stale`` reads the index state and the file state only (size and
``mtime_ns``). When it is true, the indexed leg and the BM25 leg of hybrid
give the whole query to the scan leg, whatever the query is, and the reply
names the same backend with no new key.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem import index_serving, sqlite_index
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init

DEC = "decisions/DECISIONS.md"


def _block(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nType: Decision\nStatement: {statement}\nDate: 2026-12-01\nStatus: active\n\n"


def _workspace(tmp_path: Path) -> str:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": "sqlite", "vector_enabled": False})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / DEC).write_text(_block("D-20261201-001", "alder plan") + _block("D-20261201-002", "birch plan"), encoding="utf-8")
    sqlite_index.build_index(str(ws), incremental=False)
    return str(ws)


def _make_stale(ws: str) -> None:
    with open(f"{ws}/{DEC}", "a", encoding="utf-8") as handle:
        handle.write(_block("D-20261201-003", "cedar plan"))
    assert sqlite_index.is_stale(ws)


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = index_serving.scan_leg

    def spy(workspace: str, query: str, **kwargs: object) -> list[dict]:
        seen.append(query)
        return real(workspace, query, **kwargs)

    monkeypatch.setattr(index_serving, "scan_leg", spy)
    return seen


def test_a_fresh_index_serves_and_runs_no_scan(tmp_path: Path, scans: list[str]) -> None:
    ws = _workspace(tmp_path)
    assert [h["_id"] for h in recall(ws, "alder", limit=5)] == ["D-20261201-001"]
    assert scans == []


def test_a_stale_index_gives_every_query_to_the_scan_leg(tmp_path: Path, scans: list[str]) -> None:
    ws = _workspace(tmp_path)
    _make_stale(ws)
    assert [h["_id"] for h in recall(ws, "alder", limit=5)] == ["D-20261201-001"]
    assert [h["_id"] for h in recall(ws, "cedar", limit=5)] == ["D-20261201-003"]
    assert scans == ["alder", "cedar"]


def test_the_scan_reply_has_the_keys_of_an_indexed_reply(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    fresh = recall(ws, "alder", limit=5)
    _make_stale(ws)
    stale = recall(ws, "alder", limit=5)
    assert [sorted(h) for h in stale] == [sorted(h) for h in fresh]
    assert getattr(stale, "execution_backend", None) == getattr(fresh, "execution_backend", None)


def test_the_hybrid_bm25_leg_gives_a_stale_query_to_the_scan_leg(tmp_path: Path, scans: list[str]) -> None:
    from mind_mem.hybrid_recall import HybridBackend

    ws = _workspace(tmp_path)
    _make_stale(ws)
    backend = HybridBackend({"vector_enabled": False})
    assert [h["_id"] for h in backend._bm25_search("cedar", ws, limit=5)] == ["D-20261201-003"]
    assert scans == ["cedar"]


def test_a_rebuild_ends_the_scan(tmp_path: Path, scans: list[str]) -> None:
    ws = _workspace(tmp_path)
    _make_stale(ws)
    sqlite_index.build_index(ws, incremental=True)
    assert [h["_id"] for h in recall(ws, "cedar", limit=5)] == ["D-20261201-003"]
    assert scans == []


def test_a_filtered_stale_query_scans_the_wide_pool(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": "sqlite", "vector_enabled": False})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    strong = "".join(
        f"[D-20261201-{n:03d}]\nType: Decision\nStatement: tern tern tern tern {n}\nLifecycle: ephemeral\nStatus: active\n\n"
        for n in range(1, 9)
    )
    weak = "[D-20261201-099]\nType: Decision\nStatement: tern sighting with other plain words\nLifecycle: durable\nStatus: active\n\n"
    (ws / DEC).write_text(strong + weak, encoding="utf-8")
    sqlite_index.build_index(str(ws), incremental=False)
    assert [h["_id"] for h in recall(str(ws), "tern", limit=2, lifecycle="durable")] == ["D-20261201-099"]
    _make_stale(str(ws))
    assert [h["_id"] for h in recall(str(ws), "tern", limit=2, lifecycle="durable")] == ["D-20261201-099"]


def test_the_stale_scan_applies_validity_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    sqlite_index.build_index(workspace, incremental=False)
    with open(f"{workspace}/intelligence/SCAN_LOG.md", "a", encoding="utf-8") as handle:
        handle.write("\n")
    assert sqlite_index.is_stale(workspace)
    assert scores() == direct


def test_an_index_whose_build_record_cannot_be_read_gives_the_query_to_the_scan_leg(tmp_path: Path, scans: list[str]) -> None:
    import sqlite3

    ws = _workspace(tmp_path)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        conn.execute("DROP TABLE meta")
    sqlite_index.close_all_conn_managers()
    assert not sqlite_index.is_stale(ws)
    assert [h["_id"] for h in recall(ws, "alder", limit=5)] == ["D-20261201-001"]
    assert scans == ["alder"]
