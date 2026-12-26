# Copyright 2026 STARGA, Inc.
"""A sqlite-vec rebuild keeps the old index until the new one is complete (ROADMAP, 2026-12-24).

Each refusal and each stop is compared with the index that was live before it: the vector tables, the metadata
rows and the metadata files. The controls build first, so an index that never existed cannot pass a test.
"""

from __future__ import annotations

import os
import sqlite3

import pytest
from _vector_rebuild_harness import QUERY, Stop, Vec0Conn, backend, corpus, install, install_embedders, served, state

from mind_mem import block_parser, vector_sqlite_generation
from mind_mem.recall_vector import search_batch

A, B = "D-20260101-001", "D-20260101-002"
TASK = "T-20260101-001"
OLD = {A: "old text of the first block", B: "old text of the second block"}
NEW = {A: "new text of the first block", B: "new text of the second block"}


@pytest.mark.parametrize("table", vector_sqlite_generation.TABLES)
@pytest.mark.parametrize("count", [4096, 4097])
def test_vector_queries_use_fixed_table_statements(table, count, tmp_path):
    from unittest.mock import Mock

    class Table(str):
        def __format__(self, spec):
            pytest.fail("the table name must select a fixed statement")

    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [(A,)]
    record = {"table": Table(table), "generation": ""}
    assert vector_sqlite_generation._indexed_blocks(conn, str(tmp_path), record) == {A: ""}
    assert conn.execute.call_args.args[0].endswith(" FROM " + table)
    conn.execute.return_value.fetchall.return_value = [(A, 0.25)]
    assert vector_sqlite_generation._nearest(conn, Table(table), b"vector", count) == [(A, 0.25)]
    sql, values = conn.execute.call_args.args
    assert " FROM " + table + " " in sql
    assert (" MATCH " in sql) == (count == 4096)
    assert values == (b"vector", count)


def test_each_generation_has_a_literal_insert():
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(vector_sqlite_generation._switch)))
    literals = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    inserts = [s for s in literals if s.startswith("INSERT INTO ") and s.endswith("VALUES (?, ?)")]
    assert {s.split("(", 1)[0].split()[-1] for s in inserts} == set(vector_sqlite_generation.TABLES)


@pytest.fixture()
def built(tmp_path, monkeypatch):
    """A workspace with a live index made by ``model-a``."""
    models = install(monkeypatch)
    ws = corpus(tmp_path, OLD)
    backend().index(ws)
    assert [block_id for block_id, _excerpt in served(backend(), ws)] == [A, B]
    return ws, models


# ── a build that fails keeps the old index, and the caller hears it ──────


def test_a_provider_that_fails_after_a_model_change_keeps_the_old_index(built) -> None:
    """Planted fault: drop the live table before the embeddings exist."""
    ws, models = built
    before = state(ws)
    models.down.update({"ollama", "fastembed", "sentence-transformers"})
    with pytest.raises(RuntimeError):
        backend("model-b").index(ws)
    assert state(ws) == before


def test_a_provider_that_gives_only_a_part_keeps_the_old_index(built) -> None:
    ws, models = built
    before = state(ws)
    models.short = 1
    with pytest.raises(RuntimeError):
        backend("model-b").index(ws)
    assert state(ws) == before


def test_a_complete_rebuild_with_a_new_model_switches_and_serves(built) -> None:
    """Positive control of the two tests above."""
    ws, models = built
    corpus(ws, NEW)
    backend("model-b").index(ws)
    assert served(backend("model-b"), ws) == [(A, NEW[A]), (B, NEW[B])]
    assert models.texts_embedded("model-b") >= 2
    meta = dict(state(ws)["meta"])
    assert meta["model_name"] == "model-b" and meta["provider"] == "ollama"


@pytest.mark.parametrize("stop", [("INSERT INTO vec_blocks", 1), ("vec_meta_info (key, value)", 0)], ids=["inserts", "metadata"])
def test_a_stop_inside_the_switch_keeps_the_old_index(built, stop) -> None:
    """Planted fault: commit the new table before the metadata rows are written."""
    ws, _models = built
    before = state(ws)
    corpus(ws, NEW)
    Vec0Conn.stops = list(stop)
    with pytest.raises(Stop):
        backend("model-b").index(ws)
    Vec0Conn.stops = []
    after = state(ws)
    assert (after["tables"], after["meta"]) == (before["tables"], before["meta"])
    assert served(backend(), ws) == [(A, OLD[A]), (B, OLD[B])]


def test_a_stop_at_the_metadata_file_leaves_one_generation(built, monkeypatch) -> None:
    """Planted fault: write the block metadata file after the table switch."""
    ws, _models = built
    corpus(ws, NEW)
    real = os.replace

    def die(source, target):
        if "vec_meta" in str(target):
            raise Stop("metadata file")
        real(source, target)

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(Stop):
        backend().index(ws)
    monkeypatch.setattr(os, "replace", real)
    assert served(backend(), ws) == [(A, OLD[A]), (B, OLD[B])]


def test_two_rebuilds_alternate_the_two_tables_and_keep_one_live(built) -> None:
    ws, _models = built
    seen = []
    for text in (NEW, OLD, NEW):
        corpus(ws, text)
        backend().index(ws)
        tables = state(ws)["tables"]
        seen.append(sorted(tables))
        assert served(backend(), ws) == [(A, text[A]), (B, text[B])]
    assert all(len(names) == 1 for names in seen) and seen[0] != seen[1] and seen[0] == seen[2]
    assert len(state(ws)["files"]) <= 2, "old metadata files pile up"


# ── coverage and fallback ────────────────────────────────────────────────


def test_a_rebuild_that_covers_fewer_blocks_is_refused_and_force_allows_it(tmp_path, monkeypatch) -> None:
    install(monkeypatch)
    ws = corpus(tmp_path, OLD, tasks={TASK: "a task that stays in the workspace"})
    backend().index(ws)
    before = state(ws)
    real = block_parser.parse_file

    def unreadable(path, *args, **kwargs):
        if str(path).endswith("TASKS.md"):
            raise OSError("cannot be read")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(block_parser, "parse_file", unreadable)
    with pytest.raises(RuntimeError, match="fewer"):
        backend().index(ws)
    assert state(ws) == before
    backend().index(ws, allow_lesser=True)
    assert [block_id for block_id, _excerpt in served(backend(), ws)] == [A, B]
    assert '"lost_blocks": 1' in dict(state(ws)["meta"])["allowed"]


def test_a_deleted_block_does_not_count_as_lost_coverage(built) -> None:
    ws, _models = built
    corpus(ws, {A: OLD[A]})
    backend().index(ws)
    assert served(backend(), ws) == [(A, OLD[A])]


def test_a_deleted_block_is_not_served_after_a_refused_rebuild(built) -> None:
    """The kept index still holds the row of B; the exit does not show it."""
    ws, models = built
    corpus(ws, {A: OLD[A]})
    models.down.update({"ollama", "fastembed", "sentence-transformers"})
    with pytest.raises(RuntimeError):
        backend("model-b").index(ws)
    models.down.clear()
    hits = search_batch(ws, QUERY, limit=10, config={"provider": "sqlite_vec", "model": "model-a"})
    assert [hit["_id"] for hit in hits] == [A]


def test_a_fallback_model_does_not_replace_the_configured_one(tmp_path, monkeypatch) -> None:
    models = install(monkeypatch)
    ws = corpus(tmp_path, OLD)
    configured = {"ollama_embed_model": "model-ollama"}
    backend(**configured).index(ws)
    before = state(ws)
    corpus(ws, NEW)
    models.down.add("ollama")
    with pytest.raises(RuntimeError, match="fallback"):
        backend(**configured).index(ws)
    assert state(ws) == before
    backend(**configured).index(ws, allow_lesser=True)
    meta = dict(state(ws)["meta"])
    assert meta["model_name"] == "model-a" and '"fallback_model": true' in meta["allowed"]


# ── one index, one model ─────────────────────────────────────────────────


def test_a_new_ollama_model_embeds_every_block_again(tmp_path, monkeypatch) -> None:
    """Planted fault: key the embedding cache by ``recall.model`` and not by the model that made the vector."""
    models = install(monkeypatch)
    ws = corpus(tmp_path, OLD)
    backend(ollama_embed_model="first").index(ws)
    backend(ollama_embed_model="second").index(ws)
    assert models.texts_embedded("second") == 2
    assert dict(state(ws)["meta"])["model_name"] == "second"


def test_an_unchanged_model_reuses_the_cached_vectors(built) -> None:
    """Positive control of the test above: the cache still works."""
    ws, models = built
    models.calls.clear()
    backend().index(ws)
    assert models.calls == []


def test_the_cache_of_the_old_model_survives_a_failed_rebuild(built) -> None:
    ws, models = built
    models.short = 1
    with pytest.raises(RuntimeError):
        backend("model-b").index(ws)
    models.short = 0
    models.calls.clear()
    backend().index(ws)
    assert models.calls == [], "the vectors of the live model were thrown away"


# ── with the real extension, where it is installed ───────────────────────


def test_the_switch_works_with_the_real_vec0_module(tmp_path, monkeypatch) -> None:
    """DROP and CREATE of a vec0 table inside one transaction, which the stand-in cannot show."""
    pytest.importorskip("sqlite_vec")
    if not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("this Python cannot load SQLite extensions")
    install_embedders(monkeypatch)
    ws = corpus(tmp_path, OLD)
    backend().index(ws)
    corpus(ws, NEW)
    backend("model-b").index(ws)
    assert served(backend("model-b"), ws) == [(A, NEW[A]), (B, NEW[B])]
    backend("model-b").index(ws)
    assert served(backend("model-b"), ws) == [(A, NEW[A]), (B, NEW[B])]
