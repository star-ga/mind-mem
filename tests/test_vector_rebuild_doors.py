# Copyright 2026 STARGA, Inc.
"""The doors of a vector index build say when it failed, and a query never meets the vectors of another model."""

from __future__ import annotations

import json
import os
import sys

import pytest
from _vector_rebuild_harness import QUERY, Stop, backend, corpus, install

from mind_mem import recall_vector
from mind_mem.recall_vector import VectorBackend, rebuild_index, search_batch

A, B = "D-20260101-001", "D-20260101-002"
BLOCKS = {A: "rotate the signing key", B: "keep the audit chain"}
ALL_PROVIDERS = {"ollama", "fastembed", "sentence-transformers"}


def _configure(ws: str, **recall) -> None:
    with open(os.path.join(ws, "mind-mem.json"), "w", encoding="utf-8") as handle:
        json.dump({"recall": {"model": "model-a", **recall}}, handle)


def _index_bytes(ws: str) -> bytes:
    with open(os.path.join(ws, ".mind-mem-vectors", "index.json"), "rb") as handle:
        return handle.read()


@pytest.fixture()
def local(tmp_path, monkeypatch):
    """A workspace with a live local JSON index made by ``model-a``."""
    models = install(monkeypatch)
    ws = corpus(tmp_path, BLOCKS)
    _configure(ws, provider="local")
    backend(provider="local").index(ws)
    return ws, models


# ── the local JSON index ─────────────────────────────────────────────────


@pytest.mark.parametrize("fault", ["down", "short"])
def test_a_failed_local_build_keeps_the_old_file(local, fault) -> None:
    ws, models = local
    before = _index_bytes(ws)
    if fault == "down":
        models.down.update(ALL_PROVIDERS)
    else:
        models.short = 1
    with pytest.raises(RuntimeError):
        backend("model-b", provider="local").index(ws)
    assert _index_bytes(ws) == before


def test_a_stop_while_the_local_file_is_written_keeps_the_old_file(local, monkeypatch) -> None:
    """Planted fault: open ``index.json`` itself for writing."""
    ws, _models = local
    before = _index_bytes(ws)

    def die(_payload, handle, **_kwargs):
        handle.write('{"blocks": [')
        raise Stop("in the middle of the file")

    monkeypatch.setattr(recall_vector.json, "dump", die)
    with pytest.raises(Stop):
        backend(provider="local").index(ws)
    assert _index_bytes(ws) == before
    assert os.listdir(os.path.join(ws, ".mind-mem-vectors")) == ["index.json"], "a temporary file was left"


def test_the_local_index_records_who_made_its_vectors(local) -> None:
    ws, _models = local
    payload = json.loads(_index_bytes(ws))
    assert (payload["provider"], payload["model"]) == ("ollama", "model-a")


# ── the reindex door and the command line ────────────────────────────────


def _reindex(ws: str, monkeypatch) -> dict:
    from mind_mem.mcp.tools import memory_ops

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return json.loads(memory_ops.reindex(include_vectors=True))


@pytest.mark.parametrize("fault", ["down", "short"])
def test_the_reindex_door_reports_a_failed_vector_build(local, monkeypatch, fault) -> None:
    ws, models = local
    before = _index_bytes(ws)
    if fault == "down":
        models.down.update(ALL_PROVIDERS)
    else:
        models.short = 1
    reply = _reindex(ws, monkeypatch)
    assert reply["vectors"] is False and "old index" in reply["vectors_error"]
    assert _index_bytes(ws) == before


def test_the_reindex_door_reports_a_refused_fallback_model(local, monkeypatch) -> None:
    ws, models = local
    _configure(ws, provider="local", ollama_embed_model="model-ollama")
    before = _index_bytes(ws)
    models.down.add("ollama")
    reply = _reindex(ws, monkeypatch)
    assert reply["vectors"] is False and "refused" in reply["vectors_error"]
    assert _index_bytes(ws) == before


def test_the_reindex_door_covers_the_files_that_index_covers(local, monkeypatch) -> None:
    """The door walked four folders only, so a block of ``memory/INBOX.md`` left the index on each reindex."""
    ws, _models = local
    os.makedirs(os.path.join(ws, "memory"), exist_ok=True)
    with open(os.path.join(ws, "memory", "INBOX.md"), "w", encoding="utf-8") as handle:
        handle.write("[INBOX-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: from the inbox\n")
    backend(provider="local").index(ws)
    assert rebuild_index(ws) == 3
    assert "INBOX-20260101-001" in _index_bytes(ws).decode("utf-8")


@pytest.mark.parametrize("provider", ["sqlite_vec", "local"])
def test_the_command_line_exits_nonzero_when_the_build_fails(tmp_path, monkeypatch, capsys, provider) -> None:
    models = install(monkeypatch)
    ws = corpus(tmp_path, BLOCKS)
    _configure(ws, provider=provider)
    models.down.update(ALL_PROVIDERS)
    monkeypatch.setattr(sys, "argv", ["recall_vector", "--index", "--workspace", ws])
    with pytest.raises(SystemExit) as stopped:
        recall_vector.main()
    assert stopped.value.code == 1
    assert "indexing failed" in capsys.readouterr().err


# ── one query, one model ─────────────────────────────────────────────────


@pytest.mark.parametrize("provider", ["sqlite_vec", "local"])
def test_a_query_of_another_model_is_refused_as_degraded(tmp_path, monkeypatch, provider) -> None:
    """Planted fault: embed the query with the configured model and compare anyway."""
    models = install(monkeypatch)
    ws = corpus(tmp_path, BLOCKS)
    backend(provider=provider).index(ws)
    assert backend(provider=provider).search(ws, QUERY), "positive control: the same model is served"
    models.calls.clear()
    with pytest.raises(ValueError, match="index_model_mismatch"):
        backend("model-b", provider=provider).search(ws, QUERY)
    with pytest.raises(ValueError):
        search_batch(ws, QUERY, config={"provider": provider, "model": "model-b"})
    assert models.calls == [], "the query was embedded with a model that the index cannot use"


def test_the_hybrid_vector_leg_names_the_mismatch(local) -> None:
    from mind_mem.hybrid_recall import HybridBackend, VectorLegError

    ws, _models = local
    hybrid = HybridBackend({"provider": "local", "model": "model-b", "vector_enabled": True})
    with pytest.raises(VectorLegError) as refused:
        hybrid._vector_search(QUERY, ws)
    assert refused.value.reason == "index_model_mismatch"


def test_a_query_falls_back_only_to_a_provider_of_the_same_model(local) -> None:
    ws, models = local
    models.down.add("ollama")
    models.calls.clear()
    assert backend(provider="local").search(ws, QUERY)
    assert {model for _provider, model, _count in models.calls} == {"model-a"}


def test_the_query_method_of_an_index_without_a_record_is_unchanged(tmp_path, monkeypatch) -> None:
    """An index that names no model is read as before: nothing is known that could be compared."""
    install(monkeypatch)
    ws = str(tmp_path)
    vector_backend = VectorBackend({"provider": "local", "model": "model-a"})
    os.makedirs(os.path.join(ws, ".mind-mem-vectors"))
    record = {"_id": A, "file": "decisions/DECISIONS.md", "status": "active", "excerpt": "x"}
    with open(os.path.join(ws, ".mind-mem-vectors", "index.json"), "w", encoding="utf-8") as handle:
        json.dump({"blocks": [record], "embeddings": [[1.0, 0.0, 1.0]]}, handle)
    assert [hit["_id"] for hit in vector_backend.search(ws, QUERY)] == [A]
