"""Facts that several processes add to one entity at one time all stay."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import pytest

from mind_mem.knowledge_graph import KnowledgeGraph

WRITERS, FACTS = 6, 15


def _add(path: str, writer: int, ready, go) -> None:
    from mind_mem.v4 import feature_flags

    feature_flags.require_enabled = lambda _flag: None
    graph = KnowledgeGraph(path)
    ready.release()
    go.wait(60)
    for number in range(FACTS):
        graph.entities.add_observation("gateway", f"fact {writer}-{number}")
    graph.close()


def test_no_fact_is_lost(tmp_path: Path, monkeypatch) -> None:
    from mind_mem.v4 import feature_flags

    monkeypatch.setattr(feature_flags, "require_enabled", lambda _flag: None)
    path = str(tmp_path / "memory" / "knowledge_graph.db")
    KnowledgeGraph(path).close()  # without the column: the writers add it at one time too
    spawn = multiprocessing.get_context("spawn")
    ready, go = spawn.Semaphore(0), spawn.Event()
    writers = [spawn.Process(target=_add, args=(path, number, ready, go)) for number in range(WRITERS)]
    for writer in writers:
        writer.start()
    for _writer in writers:
        assert ready.acquire(timeout=120)
    go.set()
    for writer in writers:
        writer.join(120)
    assert [writer.exitcode for writer in writers] == [0] * WRITERS
    with KnowledgeGraph(path) as graph:
        assert len(graph.entities.observations("gateway")) == WRITERS * FACTS


def test_the_read_and_the_write_are_one_step(tmp_path: Path, monkeypatch) -> None:
    """While one writer has read the facts, no other one can write: it does not depend on the timing of processes."""
    import sqlite3

    from mind_mem import knowledge_graph
    from mind_mem.v4 import feature_flags

    monkeypatch.setattr(feature_flags, "require_enabled", lambda _flag: None)
    path = str(tmp_path / "memory" / "knowledge_graph.db")
    decode, refused = knowledge_graph._decode_observations, []

    def between(raw):
        with sqlite3.connect(path, timeout=0) as other:
            try:
                other.execute("UPDATE entities SET observations = '[]'")
            except sqlite3.OperationalError as exc:
                refused.append(str(exc))
        return decode(raw)

    with KnowledgeGraph(path) as graph:
        graph.entities.add_observation("gateway", "one")
        monkeypatch.setattr(knowledge_graph, "_decode_observations", between)
        graph.entities.add_observation("gateway", "two")
    assert refused == ["database is locked"]


def test_a_write_that_fails_leaves_the_facts_and_the_store_usable(tmp_path: Path, monkeypatch) -> None:
    from mind_mem import knowledge_graph
    from mind_mem.v4 import feature_flags

    monkeypatch.setattr(feature_flags, "require_enabled", lambda _flag: None)
    with KnowledgeGraph(str(tmp_path / "memory" / "knowledge_graph.db")) as graph:
        graph.entities.add_observation("gateway", "one")
        with monkeypatch.context() as broken:
            broken.setattr(knowledge_graph, "_decode_observations", lambda _raw: (_ for _ in ()).throw(RuntimeError("stop")))
            with pytest.raises(RuntimeError):
                graph.entities.add_observation("gateway", "two")
        assert graph.entities.add_observation("gateway", "three") == ["one", "three"]
