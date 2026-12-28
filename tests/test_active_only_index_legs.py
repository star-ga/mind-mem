# Copyright 2026 STARGA, Inc.
"""``active_only`` on the legs that read a local index: the SQLite text index and the two local vector indexes.

A status is read stripped and case-folded, a fact card is served only when its block is, and the graph
boost adds no neighbour that the search would not serve.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem import sqlite_index
from mind_mem.init_workspace import init
from mind_mem.recall import recall
from mind_mem.recall_vector import VectorBackend

QUERY = "zebra"
_VECTOR = {"index_path": ".mind-mem-vectors", "model": "stub", "dimension": 4, "vector_enabled": True, "dedup": {"enabled": False}}


def _id(number: int) -> str:
    return f"D-20260301-{number:03d}"


def _embed(_self: Any, texts: list[str]) -> list[list[float]]:
    """A block with "farword" lies farther from the query than every other one."""
    return [[0.5, 1.0, 0.0, 0.0] if "farword" in t else [1.0, len(t) % 97 / 1000, 0.0, 0.0] for t in texts]


def _workspace(tmp_path: Path, blocks: dict[str, dict[str, str]], recall_config: dict[str, Any]) -> str:
    root = str(tmp_path / "ws")
    init(root)
    text = "".join(f"[{i}]\nDate: 2026-03-01\n" + "".join(f"{k}: {v}\n" for k, v in f.items()) + "\n" for i, f in blocks.items())
    Path(root, "decisions/DECISIONS.md").write_text(text, encoding="utf-8")
    path = Path(root, "mind-mem.json")
    config = {**json.loads(path.read_text(encoding="utf-8")), "recall": {**recall_config, "knee_cutoff": False}}
    path.write_text(json.dumps(config), encoding="utf-8")
    sqlite_index.build_index(root)
    return root


def _ids(hits: list[dict[str, Any]]) -> set[str]:
    return {h["_id"] for h in hits}


def _block(status: str | None, statement: str = f"{QUERY} note", **fields: str) -> dict[str, str]:
    block = {"Statement": statement, **fields}
    return block if status is None else {**block, "Status": status}


def test_the_text_index_reads_a_status_in_any_case(tmp_path) -> None:
    statuses = ["active", "Active", "ACTIVE", "Todo", "DOING", "Open", "superseded", "Completed"]
    root = _workspace(tmp_path, {_id(n): _block(s) for n, s in enumerate(statuses, 1)}, {"backend": "sqlite"})
    assert _ids(recall(root, QUERY, limit=20)) == {_id(n) for n in range(1, 9)}
    assert _ids(recall(root, QUERY, limit=20, active_only=True)) == {_id(n) for n in range(1, 7)}


@pytest.mark.parametrize("provider", ("local", "sqlite_vec"))
def test_a_local_vector_index_reads_a_status_in_any_case(tmp_path, monkeypatch, provider) -> None:
    if provider == "sqlite_vec":
        pytest.importorskip("sqlite_vec")
    monkeypatch.setattr(VectorBackend, "embed", _embed)
    monkeypatch.setattr(VectorBackend, "_embed_for_provider", _embed)
    # More nearer rows than the first read of the index holds.
    blocks = {_id(n): _block("superseded") for n in range(1, 251)}
    served = {_id(901): _block("Active", "a farword note"), _id(902): _block("ACTIVE", "another farword note")}
    config = {**_VECTOR, "backend": "vector", "provider": provider}
    root = _workspace(tmp_path, {**blocks, **served}, config)
    VectorBackend(config).index(root)
    without = _ids(VectorBackend(config).search(root, QUERY, limit=2))
    assert without and without <= set(blocks)
    assert _ids(VectorBackend(config).search(root, QUERY, limit=2, active_only=True)) == set(served)


#: A statement that the index cuts into fact cards.
_FACTS = "[Alice] I am a nurse. I bought a zebra yesterday. I live in Berlin and I love hiking. I upgraded to 500 Mbps."


def test_a_fact_card_is_served_only_when_its_block_is(tmp_path) -> None:
    blocks = {_id(1): _block("active", _FACTS), _id(2): _block(None, _FACTS), _id(3): _block("Todo", _FACTS)}
    root = _workspace(tmp_path, blocks, {"backend": "sqlite"})
    assert _ids(recall(root, QUERY, limit=20)) == set(blocks)
    assert _ids(recall(root, QUERY, limit=20, active_only=True)) == {_id(1), _id(3)}


def test_the_graph_boost_adds_no_neighbour_that_is_not_served(tmp_path) -> None:
    blocks = {
        _id(1): _block("active", Context=f"{_id(2)}, {_id(3)}"),
        _id(2): _block("superseded", "an older plain note"),
        _id(3): _block("active", "a linked plain note"),
    }
    root = _workspace(tmp_path, blocks, {"backend": "sqlite"})
    assert _ids(recall(root, QUERY, limit=20, graph_boost=True)) == set(blocks)
    assert _ids(recall(root, QUERY, limit=20, graph_boost=True, active_only=True)) == {_id(1), _id(3)}
    # The index query itself: no later check of its rows stands behind it here.
    assert _ids(sqlite_index.query_index(root, QUERY, limit=20, graph_boost=True, active_only=True)) == {_id(1), _id(3)}
