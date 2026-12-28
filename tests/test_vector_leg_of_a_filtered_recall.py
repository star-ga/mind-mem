# Copyright 2026 STARGA, Inc.
"""The steps of a filtered vector search, and what a recall says when the configured index cannot answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem import recall_vector
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init
from mind_mem.recall_vector import VectorBackend
from mind_mem.vector_provenance import IndexBuildError, VectorIndexStale


def test_a_row_that_moves_between_two_steps_comes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = VectorBackend({"provider": "qdrant"})
    first = [{"_id": f"D-{i}"} for i in range(recall_vector.next_width(0))]
    moved = [first[-1], *first[:-1], {"_id": "D-last"}]
    answers = [first, moved]
    monkeypatch.setattr(backend, "_search_provider", lambda *_a, **_k: answers.pop(0))
    ids = [row["_id"] for batch, _, _ in backend._ranked_batches("ws", "q", 1, False, None, None) for row in batch]  # type: ignore[arg-type]
    assert len(ids) == len(set(ids)) == len(first) + 1


def test_an_index_of_another_model_is_named_also_when_the_scan_finds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    Path(ws, "mind-mem.json").write_text(json.dumps({"recall": {"backend": "vector", "provider": "local"}}), encoding="utf-8")

    def stale(*_args: Any, **_kwargs: Any) -> None:
        raise VectorIndexStale("index_model_mismatch")

    monkeypatch.setattr(VectorBackend, "search", stale)
    hits = recall(ws, "tigers", limit=3)
    assert list(hits) == [] and hits.degraded["reason"] == "index_model_mismatch"  # type: ignore[attr-defined]


def test_the_index_command_does_not_report_a_build_that_it_cannot_do(tmp_path: Path) -> None:
    with pytest.raises(IndexBuildError, match="PostgreSQL"):
        VectorBackend({"provider": "postgres"}).index(str(tmp_path))


def test_a_text_answer_of_the_database_names_an_index_of_another_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem._recall_core import PostgresRecallBackend

    class Store:
        def hybrid_search(self, _query: str, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"_id": "D-20260101-001", "Statement": "tigers", "Status": "active", "_score": 0.5}]

    def stale(*_args: Any) -> None:
        raise VectorIndexStale("index_model_mismatch")

    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda *_a, **_k: Store())
    monkeypatch.setattr("mind_mem.vector_postgres_generation.embed_store_query", stale)
    hits = PostgresRecallBackend("ws", {"recall": {"vector_enabled": True}}).search("ws", "tigers", limit=3)
    assert [hit["_id"] for hit in hits] == ["D-20260101-001"]
    assert hits.degraded == {"leg": "vector", "reason": "index_model_mismatch"}  # type: ignore[attr-defined]


def test_two_rows_with_one_id_in_two_files_both_come(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = VectorBackend({"provider": "qdrant"})
    first = [{"_id": f"D-{i}", "file": "a.md"} for i in range(recall_vector.next_width(0))]
    answers = [first, [*first, {"_id": "D-0", "file": "b.md"}]]
    monkeypatch.setattr(backend, "_search_provider", lambda *_a, **_k: answers.pop(0))
    rows = [row for batch, _, _ in backend._ranked_batches("ws", "q", 1, False, None, None) for row in batch]  # type: ignore[arg-type]
    assert rows[-1] == {"_id": "D-0", "file": "b.md"} and len(rows) == len(first) + 1
