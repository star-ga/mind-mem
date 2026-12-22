"""A recall never downloads a model.

A cross-encoder that turns on by itself (a temporal or multi-hop query), a
configured one, the sentence-transformers and fastembed embedders and the
transformers extraction backend load from the local cache only while a
recall runs. A model that is not on the disk is skipped: the recall answers
without it, its result's ``degraded`` field names the model and the fetch
command, the miss is logged once per process and model, and no later query
tries again. ``mm doctor --fetch-models`` is the one fetch.

Most cells use a stand-in library that records each construction; the last
one runs the real library with an empty model cache and no network.
"""

from __future__ import annotations

import json
import logging
import socket
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from mind_mem import cross_encoder_reranker as ce_mod
from mind_mem import model_cache
from mind_mem.hybrid_recall import HybridBackend

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TEMPORAL = "When did we decide to use PostgreSQL yesterday?"
HIT = [{"_id": "D-20260420-001", "score": 5.0, "content": "Use PostgreSQL.", "excerpt": "Use PostgreSQL."}]


def _stand_in(cached: set[str]) -> type:
    class CrossEncoder:
        calls: list[dict[str, Any]] = []
        on_disk = cached  # what is on the disk; a test can add to it

        def __init__(self, model: str, device: str = "cpu", local_files_only: bool = False) -> None:
            type(self).calls.append({"model": model, "local_files_only": local_files_only})
            if model not in type(self).on_disk:
                if local_files_only:
                    raise OSError(f"We couldn't connect to the hub, and couldn't find them in the cached files: {model}")
                raise AssertionError(f"a download of {model} was started")

        def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
            return [float(len(text)) for _q, text in pairs]

    return CrossEncoder


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch):
    """A stand-in sentence_transformers; ``library(cached={...})`` sets what is on the disk."""

    def make(cached: set[str] = frozenset()) -> type:
        cls = _stand_in(set(cached))
        mod = types.ModuleType("sentence_transformers")
        mod.CrossEncoder = cls  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
        monkeypatch.setattr(ce_mod, "_CE_AVAILABLE", True)
        monkeypatch.setattr(ce_mod, "_CE_MODELS", {})
        return cls

    monkeypatch.setattr("mind_mem.query_planner.decompose_query", lambda query, **_: [query])
    monkeypatch.setattr("mind_mem.query_expansion.expand_queries", lambda query, **_: [query])
    model_cache.forget()
    yield make
    model_cache.forget()


def _workspace(tmp_path: Path, recall: dict | None = None) -> str:
    for d in ("decisions", "tasks", "entities", "intelligence", "memory", ".mind-mem-index"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "decisions" / "DECISIONS.md").write_text(
        "[D-20260420-001]\ntype: decision\nStatement: Use PostgreSQL.\nStatus: active\nDate: 2026-04-20\n---\n", encoding="utf-8"
    )
    if recall is not None:
        (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": recall}), encoding="utf-8")
    return str(tmp_path)


def _hybrid(ce: dict) -> HybridBackend:
    return HybridBackend({"backend": "bm25", "vector_enabled": False, "cross_encoder": ce})


def _search(backend: HybridBackend, tmp_path: Path, query: str = TEMPORAL):
    with patch.object(backend, "_bm25_search", return_value=[dict(h) for h in HIT]):
        return backend.search(query, _workspace(tmp_path), limit=5)


def _not_cached_marker(result: Any) -> dict:
    marker = getattr(result, "degraded", None) or {}
    assert marker.get("reason") == "model_not_cached", marker
    assert marker.get("fetch") == model_cache.FETCH_COMMAND
    return marker


def _noted() -> list[str]:
    return [str(row["model"]) for row in model_cache.not_cached_report()]


def test_no_cache_and_automatic_answers_without_the_reranker_and_notes_it(library, tmp_path, caplog) -> None:
    encoder = library()
    with caplog.at_level(logging.WARNING):
        first = _search(_hybrid({"enabled": False}), tmp_path)
        second = _search(_hybrid({"enabled": False}), tmp_path / "again")
    assert [r["_id"] for r in first] == ["D-20260420-001"] and "ce_score" not in first[0]
    assert getattr(first, "degraded", None) is None and getattr(second, "degraded", None) is None, "not asked for: no degraded"
    assert _noted() == [CE_MODEL], "the miss is a note in the diagnostics"
    assert encoder.calls == [{"model": CE_MODEL, "local_files_only": True}], "one cache-only try, then remembered"
    assert sum("model_not_cached" in r.getMessage() for r in caplog.records) == 1, "one log line per process and model"


def test_no_cache_and_configured_answers_without_the_reranker_and_names_the_command(library, tmp_path) -> None:
    encoder = library()
    result = _search(_hybrid({"enabled": True, "auto_enable": False}), tmp_path, query="PostgreSQL")
    assert [r["_id"] for r in result] == ["D-20260420-001"]
    _not_cached_marker(result)
    assert all(c["local_files_only"] for c in encoder.calls) and encoder.calls


def test_the_core_recall_with_a_configured_reranker_says_so_too(library, tmp_path) -> None:
    from mind_mem.recall import recall

    encoder = library()
    ws = _workspace(tmp_path, {"cross_encoder": {"enabled": True}})
    result = recall(ws, "PostgreSQL", limit=5)
    assert result and result[0]["_id"] == "D-20260420-001" and "ce_score" not in result[0]
    _not_cached_marker(result)
    assert encoder.calls and all(c["local_files_only"] for c in encoder.calls)


def test_the_fused_path_says_so_too(library, tmp_path) -> None:
    encoder = library()
    backend = HybridBackend({"backend": "hybrid", "vector_enabled": True, "cross_encoder": {"enabled": True}})
    backend._vector_available = True
    with (
        patch.object(backend, "_bm25_search", return_value=[dict(h) for h in HIT]),
        patch.object(backend, "_vector_search", return_value=[dict(h) for h in HIT]),
    ):
        result = backend.search("PostgreSQL", _workspace(tmp_path), limit=5)
    assert [r["_id"] for r in result] == ["D-20260420-001"] and "ce_score" not in result[0]
    _not_cached_marker(result)
    assert encoder.calls and all(c["local_files_only"] for c in encoder.calls)


def test_enrichment_runs_inside_the_recall_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import llm_extractor

    seen: list[bool] = []
    monkeypatch.setattr(llm_extractor, "load_config", lambda _ws=".": {"enabled": True, "enrich_on_recall": True})
    monkeypatch.setattr(llm_extractor, "enrich_block", lambda block, **_: seen.append(model_cache._IN_RECALL.get()) or block)
    llm_extractor.enrich_results([{"_id": "D-1", "excerpt": "x"}])
    assert seen == [True] and model_cache._IN_RECALL.get() is False


def test_two_loads_at_once_log_the_miss_once(caplog) -> None:
    """A second load that passed the remembered-miss check before the first one failed logs nothing more."""
    import threading
    import time

    model_cache.forget()
    entered, release, calls = threading.Event(), threading.Event(), []

    def factory(local: bool) -> None:
        calls.append(local)
        entered.set()
        release.wait(timeout=10)
        raise OSError("couldn't find them in the cached files")

    def load() -> None:
        try:
            model_cache._load("cross-encoder", "m", factory, False, factory)
        except model_cache.ModelNotCached:
            pass

    with caplog.at_level(logging.WARNING):
        first = threading.Thread(target=load)
        first.start()
        entered.wait(timeout=10)
        second = threading.Thread(target=load)
        second.start()
        time.sleep(0.3)  # the second load is past the remembered-miss check, waiting for the first
        release.set()
        first.join(timeout=20)
        second.join(timeout=20)
    model_cache.forget()
    assert calls == [True, True]
    assert sum("model_not_cached" in r.getMessage() for r in caplog.records) == 1


def test_a_missing_ensemble_member_degrades_though_the_cross_encoder_ran(library, tmp_path) -> None:
    from mind_mem.rerank_ensemble import _BGE_MODEL_NAME

    library(cached={CE_MODEL})
    cfg = {"backend": "bm25", "vector_enabled": False, "cross_encoder": {"enabled": False}}  # turned on by the query
    backend = HybridBackend({**cfg, "retrieval": {"reranker_ensemble": {"enabled": True, "rerankers": ["cross_encoder", "bge"]}}})
    result = _search(backend, tmp_path)
    assert result and _not_cached_marker(result)["model"] == _BGE_MODEL_NAME, "a configured ensemble member degrades"


def test_the_same_miss_twice_is_one_marker_with_its_model(library, tmp_path) -> None:
    library()  # the ensemble's cross-encoder misses, then the single cross-encoder misses the same model
    cfg = {"backend": "bm25", "vector_enabled": False, "cross_encoder": {"enabled": True}}
    backend = HybridBackend({**cfg, "retrieval": {"reranker_ensemble": {"enabled": True, "rerankers": ["cross_encoder"]}}})
    assert _not_cached_marker(_search(backend, tmp_path, query="PostgreSQL"))["model"] == CE_MODEL


def test_the_automatic_case_attests_as_a_recall_with_no_reranker(library, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_attestation import derive_recall_attestation

    def attest(result: Any) -> dict:
        return derive_recall_attestation(
            result, vector_requested=False, vector_available=False, config_hash="0" * 64, query=TEMPORAL, scoring_instant="2026-04-20"
        ).to_dict()

    library()
    missing = attest(_search(_hybrid({"enabled": False}), tmp_path / "a"))
    monkeypatch.setattr(ce_mod, "_CE_AVAILABLE", False)  # no reranker library at all: today's answer
    assert missing == attest(_search(_hybrid({"enabled": False}), tmp_path / "b"))


def test_the_diagnostics_tool_names_the_missing_model(library, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import recall as recall_tools

    library()
    ws = _workspace(tmp_path)
    _search(_hybrid({"enabled": False}), tmp_path / "q")
    monkeypatch.setattr(recall_tools, "_workspace", lambda: ws)
    rows = json.loads(recall_tools.retrieval_diagnostics.__wrapped__())["models_not_cached"]
    assert [(r["model"], r["fetch"]) for r in rows] == [(CE_MODEL, model_cache.FETCH_COMMAND)]


def test_a_remembered_miss_looks_at_the_disk_again_after_ten_minutes(library, caplog, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(model_cache, "_clock", lambda: now[0])
    encoder = library()
    with caplog.at_level(logging.WARNING):
        for step in (0.0, 599.0, 2.0):  # a miss, still remembered, then past the ten minutes
            now[0] += step
            with pytest.raises(model_cache.ModelNotCached):
                model_cache.load_cross_encoder(CE_MODEL)
    assert len(encoder.calls) == 2, "remembered for ten minutes, then the disk again"
    assert sum("model_not_cached" in r.getMessage() for r in caplog.records) == 1, "the same miss is not logged twice"
    encoder.on_disk.add(CE_MODEL)  # fetched by another process meanwhile
    now[0] += 601.0
    assert model_cache.load_cross_encoder(CE_MODEL) is not None and len(encoder.calls) == 3 and _noted() == []


def test_a_cached_model_reranks_with_no_marker(library, tmp_path) -> None:
    encoder = library(cached={CE_MODEL})
    result = _search(_hybrid({"enabled": False}), tmp_path)
    assert "ce_score" in result[0]
    assert not (getattr(result, "degraded", None) or {}).get("reason") == "model_not_cached"
    assert encoder.calls == [{"model": CE_MODEL, "local_files_only": True}]


def test_the_off_path_does_no_new_work(library, tmp_path) -> None:
    encoder = library()
    result = _search(_hybrid({"enabled": False, "auto_enable": False}), tmp_path)
    assert encoder.calls == [] and model_cache._NOT_CACHED == {}
    assert getattr(result, "degraded", None) is None


def test_the_ensemble_bge_member_is_cache_only(library) -> None:
    from mind_mem import rerank_ensemble

    encoder = library()
    with pytest.raises(model_cache.ModelNotCached):
        rerank_ensemble._load_bge(rerank_ensemble._BGE_MODEL_NAME, "cpu")
    assert encoder.calls == [{"model": rerank_ensemble._BGE_MODEL_NAME, "local_files_only": True}]


def test_fastembed_is_cache_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class TextEmbedding:
        def __init__(self, model: str, **kwargs: Any) -> None:
            calls.append(kwargs)
            raise ValueError(f"Could not load model {model}: cannot find an appropriate cached snapshot")

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    from mind_mem.recall_vector import VectorBackend

    with pytest.raises(model_cache.ModelNotCached):
        VectorBackend({"model": "BAAI/bge-small-en-v1.5"}).embed_fastembed(["q"])
    assert calls == [{"local_files_only": True}]


def test_the_query_embedder_is_cache_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class SentenceTransformer:
        def __init__(self, model: str, **kwargs: Any) -> None:
            calls.append(kwargs)
            raise OSError(f"{model} is not in the local cache")

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=SentenceTransformer))
    from mind_mem.recall_vector import VectorBackend

    backend = VectorBackend({"model": "all-MiniLM-L6-v2"})
    with pytest.raises(model_cache.ModelNotCached, match="mm doctor --fetch-models"):
        backend.embed(["a query"])  # the _search_local and _search_qdrant query path, and the dedup filter
    assert calls and all(c["local_files_only"] is True for c in calls)


def test_the_transformers_backend_is_cache_only_inside_a_recall_only() -> None:
    seen: list[bool] = []

    def loader(local: bool) -> str:
        seen.append(local)
        return "model"

    assert model_cache.load_transformers("org/llm", loader) == "model"  # write-path ingestion: as before
    with model_cache.recall_scope():
        assert model_cache.load_transformers("org/llm", loader) == "model"
    assert seen == [False, True]


def test_the_doctor_fetches_what_a_recall_will_not(library) -> None:
    encoder = library()
    report = model_cache.fetch_configured({"recall": {"cross_encoder": {"enabled": False}}})
    assert encoder.calls == [{"model": CE_MODEL, "local_files_only": False}]
    assert report == [{"kind": "cross-encoder", "model": CE_MODEL, "status": "failed", "detail": report[0]["detail"]}]
    assert "download" in report[0]["detail"]  # the stand-in refuses to download: reported, not raised


def test_the_doctor_cli_flag_runs_the_fetch(tmp_path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from mind_mem import mm_cli

    seen: list[dict] = []
    monkeypatch.setattr(
        model_cache, "fetch_configured", lambda cfg: seen.append(cfg) or [{"kind": "k", "model": "m", "status": "failed", "detail": "x"}]
    )
    monkeypatch.setenv("MIND_MEM_WORKSPACE", _workspace(tmp_path, {"cross_encoder": {"enabled": True}}))
    parser = mm_cli.build_parser()
    args = parser.parse_args(["doctor", "--fetch-models"])
    assert args.func(args) == 1, "a failed fetch is not a healthy doctor"
    assert seen and seen[0]["recall"]["cross_encoder"]["enabled"] is True
    out = json.loads(capsys.readouterr().out)
    assert out["models"][0]["status"] == "failed" and out["models_note"] == model_cache.RELOAD_NOTE


def _sentence_transformers_installed() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _sentence_transformers_installed(), reason="the real library is needed for this cell")
def test_with_the_real_library_a_recall_opens_no_connection(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("HF_HOME", "HF_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME", "TRANSFORMERS_CACHE"):
        monkeypatch.setenv(var, str(tmp_path / "empty-cache"))
    import sentence_transformers  # noqa: F401  (imported before the network goes, as a recall would have it)

    attempts: list[object] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        attempts.append(args[:2])
        raise OSError("network refused by the test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", lambda self, *a: refuse(*a))
    monkeypatch.setattr(ce_mod, "_CE_AVAILABLE", None)
    monkeypatch.setattr(ce_mod, "_CE_MODELS", {})
    monkeypatch.setattr("mind_mem.query_planner.decompose_query", lambda query, **_: [query])
    monkeypatch.setattr("mind_mem.query_expansion.expand_queries", lambda query, **_: [query])
    model_cache.forget()
    try:
        result = _search(_hybrid({"enabled": True}), tmp_path / "ws")
    finally:
        model_cache.forget()
    assert result and result[0]["_id"] == "D-20260420-001"
    _not_cached_marker(result)
    assert attempts == [], f"a recall tried the network: {attempts}"
