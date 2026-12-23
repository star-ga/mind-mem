# Copyright 2026 STARGA, Inc.
"""Each value of ``recall.backend``, with one sealed file: every door finds a plain block and a sealed block.

With ``sqlite`` the index serves no query while a sealed file is out of it, and its fallback asks for the scan
itself, so it never dispatches back to the index. The guard against a second entry raises; it never answers [].
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_ID, PLAIN_TOKEN, SEALED_ID, SEALED_TOKEN, make_workspace, seal

from mind_mem.block_create import BlockStoreError
from mind_mem.sqlite_index import build_index, query_index

INSTANT = "2026-06-02"
BACKENDS = ("scan", "bm25", "tfidf", "sqlite")
QUERIES = ((PLAIN_TOKEN, PLAIN_ID), (SEALED_TOKEN, SEALED_ID))


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recall_backend: str, store: str = "encrypted") -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path, backend=store)
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config["recall"]["backend"] = recall_backend
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    seal(ws)
    build_index(str(ws), incremental=False)
    return ws


def _mcp(ws: Path, query: str, backend: str) -> dict:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall as recall_tool

    with use_workspace(str(ws)):
        return json.loads(recall_tool.recall(query, limit=5, backend=backend, scoring_instant=INSTANT))


def _doors(ws: Path, query: str) -> dict[str, list[str]]:
    from mind_mem._recall_core import recall as core
    from mind_mem.recall import recall

    found = {
        "core": [h["_id"] for h in core(str(ws), query, limit=5)],
        "recall": [h["_id"] for h in recall(str(ws), query, limit=5)],
        "query_index": [h["_id"] for h in query_index(str(ws), query, limit=5, scoring_instant=INSTANT)],
    }
    for backend in ("bm25", "hybrid", "auto"):
        found[f"mcp {backend}"] = [r.get("_id") for r in _mcp(ws, query, backend).get("results", [])]
    return found


@pytest.mark.parametrize("recall_backend", BACKENDS)
@pytest.mark.parametrize(("query", "block_id"), QUERIES)
def test_each_door_finds_the_block_with_one_sealed_file(tmp_path, monkeypatch, recall_backend, query, block_id) -> None:
    ws = _workspace(tmp_path, monkeypatch, recall_backend)
    found = _doors(ws, query)
    assert {door: block_id in ids for door, ids in found.items()} == dict.fromkeys(found, True), found


def test_the_command_line_recall_finds_both_blocks_with_the_sqlite_backend(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, monkeypatch, "sqlite")
    for query, block_id in QUERIES:
        run = subprocess.run(
            [sys.executable, "-m", "mind_mem.mm_cli", "recall", query],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "MIND_MEM_WORKSPACE": str(ws)},
            timeout=240,
        )
        assert run.returncode == 0 and block_id in run.stdout, (query, run.returncode, run.stdout[-400:], run.stderr[-400:])


@pytest.mark.parametrize("recall_backend", BACKENDS)
def test_with_no_passphrase_each_door_refuses_a_sealed_file(tmp_path, monkeypatch, recall_backend) -> None:
    from mind_mem._recall_core import recall as core

    ws = _workspace(tmp_path, monkeypatch, recall_backend, store="markdown")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(BlockStoreError, match="sealed corpus file"):
        core(str(ws), PLAIN_TOKEN, limit=5)
    with pytest.raises(BlockStoreError, match="sealed corpus file"):
        query_index(str(ws), PLAIN_TOKEN, limit=5, scoring_instant=INSTANT)
    for backend in ("bm25", "hybrid", "auto"):
        envelope = _mcp(ws, PLAIN_TOKEN, backend)
        assert envelope.get("cause") == "passphrase_missing" and envelope.get("results", []) == [], (backend, envelope)


def test_a_second_entry_of_the_index_query_raises(tmp_path, monkeypatch) -> None:
    from mind_mem import sqlite_index

    ws = _workspace(tmp_path, monkeypatch, "sqlite")
    sqlite_index._query_index_active.workspaces = {str(ws)}
    try:
        with pytest.raises(RuntimeError, match="re-entered"):
            query_index(str(ws), PLAIN_TOKEN, limit=5, scoring_instant=INSTANT)
    finally:
        sqlite_index._query_index_active.workspaces = set()


@pytest.mark.parametrize("backend", ["bm25", "hybrid"])
def test_a_bound_agent_gets_the_sealed_sentence_without_a_number(tmp_path, monkeypatch, backend) -> None:
    from mind_mem.mcp.infra import acl

    ws = _workspace(tmp_path, monkeypatch, "bm25")
    unbound = " ".join(_mcp(ws, PLAIN_TOKEN, backend).get("warnings", []))
    assert "1 sealed corpus files" in unbound, unbound  # the operator's own call keeps the count
    monkeypatch.setattr(acl, "authenticated_agent_id", lambda: "alice")
    bound = " ".join(_mcp(ws, PLAIN_TOKEN, backend).get("warnings", []))
    assert "Sealed corpus files are not in the index" in bound, bound
    assert not any(ch.isdigit() for ch in bound.split("index.")[0]), bound  # no count of files that the agent may not read
