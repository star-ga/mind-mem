# Copyright 2026 STARGA, Inc.
"""A vector search embeds the query by the route that embedded the blocks, and says so when it cannot.

``index()`` embeds the blocks through the provider chain (ollama, llama_cpp,
fastembed, then cached sentence-transformers). The local search embedded the
query with ``embed`` (the local sentence-transformers model) or
``embed_llama_cpp``, so a chain whose first provider answered gave the blocks
and the query vectors of two different models.

Each provider here is a stand-in: two orthogonal directions, chosen by whether
a text names the harbour. The local model's stand-in gives the opposite
direction, so a query embedded by the wrong route ranks the other block first.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem import embed_route
from mind_mem.recall_vector import VectorBackend

HARBOUR, FERRY = "DEC-20260101-001", "DEC-20260101-002"


def _workspace(tmp_path: Path, recall: dict | None = None) -> str:
    import json

    from mind_mem.block_store import _render_block
    from mind_mem.init_workspace import init

    root = str(tmp_path / "ws")
    os.makedirs(root)
    init(root)
    blocks = [(HARBOUR, "the sky over the harbour was grey"), (FERRY, "the ferry left at noon")]
    text = "\n".join(
        _render_block({"_id": bid, "Statement": st, "Date": "2026-01-01", "Status": "active", "Type": "decision"}) for bid, st in blocks
    )
    Path(root, "decisions", "DECISIONS.md").write_text(text, encoding="utf-8")
    if recall is not None:
        config = json.loads(Path(root, "mind-mem.json").read_text(encoding="utf-8"))
        config["recall"] = recall
        Path(root, "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def _direction(text: str, *, flipped: bool = False) -> list[float]:
    near = "harbour" in text.lower()
    return [0.0, 1.0] if near != flipped else [1.0, 0.0]


def _providers(monkeypatch: pytest.MonkeyPatch, answering: str) -> dict[str, int]:
    """Make *answering* the first provider of the chain that answers; the others decline."""
    calls = {"local_model": 0}

    def provider(name: str):
        def embed(self, texts):
            if name != answering:
                raise RuntimeError(f"{name} is down")
            return [_direction(t) for t in texts]

        return embed

    for name in ("ollama", "llama_cpp", "fastembed"):
        monkeypatch.setattr(VectorBackend, f"embed_{name}", provider(name))

    def local_model(self, texts):
        calls["local_model"] += 1
        if answering == "sentence_transformers":
            return [_direction(t) for t in texts]
        return [_direction(t, flipped=True) for t in texts]

    monkeypatch.setattr(VectorBackend, "embed", local_model)
    return calls


def test_the_local_search_embeds_the_query_by_the_route_that_embedded_the_blocks(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path)
    calls = _providers(monkeypatch, "ollama")
    backend = VectorBackend({"provider": "local"})
    backend.index(ws)
    hits = backend.search(ws, "the harbour", limit=2)
    assert [h["_id"] for h in hits][:1] == [HARBOUR]
    assert calls["local_model"] == 0


STORES = ["local", "llama_cpp", "qdrant", "sqlite_vec"]


def _first(store: str) -> str:
    """The provider that answers at index time: llama_cpp is in the chain only for its own store."""
    return "llama_cpp" if store == "llama_cpp" else "ollama"


def _backend(store: str, monkeypatch: pytest.MonkeyPatch) -> VectorBackend:
    if store == "qdrant":
        from test_remote_vector_admission import _install_qdrant

        _install_qdrant(monkeypatch)
    if store == "sqlite_vec":
        pytest.importorskip("sqlite_vec")
    return VectorBackend({"provider": store, "dimension": 2} if store == "qdrant" else {"provider": store})


def _forget_the_route(ws: str, backend: VectorBackend, store: str) -> None:
    """Make the index look like one written before the route was recorded."""
    import json

    if store in ("local", "llama_cpp"):
        path = Path(ws, backend.index_path, "index.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload.pop(embed_route.KEY)["provider"] == _first(store)
        path.write_text(json.dumps(payload), encoding="utf-8")
    elif store == "qdrant":
        path = Path(embed_route._remote_file(ws, backend, "qdrant"))
        assert json.loads(path.read_text(encoding="utf-8"))["provider"] == "ollama"
        path.unlink()
    else:
        conn = backend._connect_sqlite_vec(ws)
        assert embed_route.read_meta(backend, conn)["provider"] == "ollama"
        conn.execute("DELETE FROM vec_meta_info WHERE key = ?", (embed_route.KEY,))
        conn.commit()
        conn.close()


@pytest.mark.parametrize("store", STORES)
def test_the_same_route_ranks(store, tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path)
    calls = _providers(monkeypatch, _first(store))
    backend = _backend(store, monkeypatch)
    backend.index(ws)
    hits = backend.search(ws, "the harbour", limit=2)
    assert hits and getattr(hits, "degraded", None) is None
    if store != "qdrant":  # the qdrant stand-in returns its rows in stored order
        assert hits[0]["_id"] == HARBOUR
    assert calls["local_model"] == 0 and backend.last_route_diagnostic is None


@pytest.mark.parametrize("store", STORES)
def test_another_route_at_query_time_does_not_rank_and_names_both_routes(store, tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path)
    _providers(monkeypatch, _first(store))
    backend = _backend(store, monkeypatch)
    backend.index(ws)
    _providers(monkeypatch, "fastembed")  # the first provider is down now
    hits = backend.search(ws, "the harbour", limit=2)
    assert list(hits) == []
    marker = hits.degraded
    assert marker["reason"] == embed_route.ROUTE_MISMATCH and marker["leg"] == "vector"
    assert marker["index_route"].startswith(f"{_first(store)}/") and marker["query_route"].startswith("fastembed/")
    assert "--index" in marker["rebuild"]


@pytest.mark.parametrize("store", STORES)
def test_an_index_without_a_route_record_still_serves_and_says_so(store, tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path)
    _providers(monkeypatch, _first(store))
    backend = _backend(store, monkeypatch)
    backend.index(ws)
    _forget_the_route(ws, backend, store)
    _providers(monkeypatch, "fastembed")
    hits = backend.search(ws, "the harbour", limit=2)
    assert hits and getattr(hits, "degraded", None) is None
    assert backend.last_route_diagnostic == embed_route.NOT_RECORDED


def test_a_hybrid_recall_keeps_its_lexical_answer_and_carries_the_mismatch(tmp_path, monkeypatch) -> None:
    from mind_mem.hybrid_recall import HybridBackend

    recall_cfg = {"backend": "hybrid", "provider": "local", "vector_enabled": True}
    ws = _workspace(tmp_path, recall_cfg)
    _providers(monkeypatch, "ollama")
    VectorBackend({"provider": "local"}).index(ws)
    _providers(monkeypatch, "fastembed")
    result = HybridBackend.from_config({"recall": recall_cfg}).search("harbour", ws, limit=5)
    assert [r["_id"] for r in result][:1] == [HARBOUR]
    marker = result.degraded
    assert embed_route.ROUTE_MISMATCH in str(marker["reason"]) and "fastembed/" in str(marker["query_route"])


def test_the_sqlite_vec_cache_is_embedded_again_when_the_route_changes(tmp_path, monkeypatch) -> None:
    pytest.importorskip("sqlite_vec")
    ws = _workspace(tmp_path)
    _providers(monkeypatch, "ollama")
    backend = VectorBackend({"provider": "sqlite_vec"})
    backend.index(ws)
    embedded: list[str] = []
    real = embed_route.embed_with_route

    def counted(b, texts):
        embedded.extend(texts)
        return real(b, texts)

    monkeypatch.setattr(embed_route, "embed_with_route", counted)
    _providers(monkeypatch, "fastembed")
    Path(ws, "decisions", "DECISIONS.md").write_text(
        Path(ws, "decisions", "DECISIONS.md").read_text(encoding="utf-8").replace("noon", "dawn"), encoding="utf-8"
    )
    backend.index(ws)  # one block changed; the other one is cached from the ollama route
    assert len(embedded) == 3  # the changed block, then both blocks under the new route
    conn = backend._connect_sqlite_vec(ws)
    assert embed_route.read_meta(backend, conn)["provider"] == "fastembed"
    conn.close()
    assert backend.search(ws, "the harbour", limit=2)[0]["_id"] == HARBOUR


def test_a_recall_with_no_vector_leg_does_no_route_work(tmp_path, monkeypatch) -> None:
    from mind_mem.recall import recall

    ws = _workspace(tmp_path, {"backend": "bm25"})
    monkeypatch.setattr(embed_route, "embed_with_route", lambda *a: pytest.fail("the lexical recall embedded"))
    monkeypatch.setattr(embed_route, "judge", lambda *a: pytest.fail("the lexical recall judged a route"))
    assert [r["_id"] for r in recall(ws, "harbour", limit=5, rerank=False)][:1] == [HARBOUR]


def test_the_reindex_tool_records_the_route_too(tmp_path, monkeypatch) -> None:
    import json

    from mind_mem.recall_vector import rebuild_index

    ws = _workspace(tmp_path)
    _providers(monkeypatch, "ollama")
    assert rebuild_index(ws) == 2
    payload = json.loads(Path(ws, ".mind-mem-vectors", "index.json").read_text(encoding="utf-8"))
    assert payload[embed_route.KEY] == {"provider": "ollama", "model": "all-MiniLM-L6-v2", "dimension": 2}
    _providers(monkeypatch, "fastembed")
    assert VectorBackend({"provider": "local"}).search(ws, "the harbour", limit=2).degraded["reason"] == embed_route.ROUTE_MISMATCH


def test_the_marker_says_first_that_the_index_provider_did_not_answer(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path)
    _providers(monkeypatch, "ollama")
    backend = VectorBackend({"provider": "local"})
    backend.index(ws)
    _providers(monkeypatch, "fastembed")
    marker = backend.search(ws, "the harbour", limit=2).degraded
    assert list(marker)[-2:] == ["cause", "rebuild"]
    assert "did not answer" in marker["cause"] and marker["rebuild"].startswith("rebuild only when the change of provider is meant")


def test_an_old_sqlite_vec_table_with_cached_rows_is_embedded_again_under_a_new_route(tmp_path, monkeypatch) -> None:
    pytest.importorskip("sqlite_vec")
    ws = _workspace(tmp_path)
    _providers(monkeypatch, "ollama")
    backend = VectorBackend({"provider": "sqlite_vec"})
    backend.index(ws)
    _forget_the_route(ws, backend, "sqlite_vec")  # a table of an older version
    embedded: list[str] = []
    real = embed_route.embed_with_route
    monkeypatch.setattr(embed_route, "embed_with_route", lambda b, texts: embedded.extend(texts) or real(b, texts))
    _providers(monkeypatch, "fastembed")
    source = Path(ws, "decisions", "DECISIONS.md")
    source.write_text(source.read_text(encoding="utf-8").replace("noon", "dawn"), encoding="utf-8")
    backend.index(ws)
    assert len(embedded) == 3  # the changed block, then both blocks, so no cached row of an unknown route stays
    conn = backend._connect_sqlite_vec(ws)
    assert embed_route.read_meta(backend, conn)["provider"] == "fastembed"
    conn.close()


def _mismatched(tmp_path, monkeypatch, recall_cfg: dict | None = None) -> str:
    ws = _workspace(tmp_path, recall_cfg)
    _providers(monkeypatch, "ollama")
    VectorBackend({"provider": "local"}).index(ws)
    _providers(monkeypatch, "fastembed")
    return ws


def test_a_vector_recall_answers_with_the_keyword_leg_and_the_marker(tmp_path, monkeypatch) -> None:
    from mind_mem.recall import recall

    ws = _mismatched(tmp_path, monkeypatch, {"backend": "vector", "provider": "local"})
    result = recall(ws, "harbour", limit=5, rerank=False)
    assert [r["_id"] for r in result][:1] == [HARBOUR]
    assert embed_route.ROUTE_MISMATCH in str(result.degraded["reason"])


def test_the_recall_command_line_says_why_and_answers_with_the_scan(tmp_path, monkeypatch, capsys) -> None:
    import sys

    from mind_mem import _recall_core

    ws = _mismatched(tmp_path, monkeypatch, {"backend": "vector", "provider": "local"})
    monkeypatch.setattr(sys, "argv", ["recall", "--query", "harbour", "--workspace", ws])
    _recall_core.main()
    out = capsys.readouterr()
    assert "did not rank" in out.err and "rebuild only when" in out.err and "keyword scan" in out.err
    assert HARBOUR in out.out


def test_the_vector_command_line_says_why_and_does_not_exit_zero(tmp_path, monkeypatch, capsys) -> None:
    import sys

    from mind_mem import recall_vector

    ws = _mismatched(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["recall_vector", "--query", "harbour", "--workspace", ws])
    with pytest.raises(SystemExit) as stop:
        recall_vector.main()
    assert stop.value.code == 3
    err = capsys.readouterr().err
    assert "ollama/" in err and "fastembed/" in err and "--index" in err


def test_the_benchmark_adapter_counts_the_vector_leg_as_degraded(monkeypatch) -> None:
    from mind_mem.bench.eval_adapter import SessionDoc
    from mind_mem.bench.eval_adapters import MindMemAdapter

    _providers(monkeypatch, "ollama")
    docs = [SessionDoc("harbour", "the sky over the harbour was grey"), SessionDoc("ferry", "the ferry left at noon")]
    cfg = {"recall": {"backend": "hybrid", "provider": "local", "vector_enabled": True, "knee_cutoff": False, "dedup": {"enabled": False}}}
    adapter = MindMemAdapter()
    state = adapter.init(docs, cfg)
    try:
        _providers(monkeypatch, "fastembed")
        hits = adapter.query("harbour", state, 2)
        assert hits and "vector" in state.probe.extra["legs_degraded"]
    finally:
        adapter.teardown(state)


class _Pool:
    """A stand-in PostgreSQL pool: one route table, created on first write."""

    def __init__(self) -> None:
        self.table: str | None = None

    def connection(self):
        import contextlib

        pool = self

        class Conn:
            def transaction(self):
                return contextlib.nullcontext()

            def execute(self, sql, params=()):
                if sql.startswith("CREATE TABLE"):
                    pool.table = pool.table or ""
                elif sql.startswith("INSERT"):
                    pool.table = params[0]
                elif pool.table is None:
                    raise RuntimeError("relation embed_route does not exist")
                row = (pool.table,) if pool.table else None
                return type("Cursor", (), {"fetchone": lambda self: row})()

        return contextlib.nullcontext(Conn())


def _pg(tmp_path, monkeypatch, recorded: dict | None):
    from mind_mem import storage

    store = type("Store", (), {})()
    store._schema, pool = "mind_mem", _Pool()
    store._get_pool = lambda: pool
    store.searched = []
    store.vector_search = lambda vec, limit: store.searched.append(vec) or [{"_id": HARBOUR, "Statement": "harbour", "_score": 0.9}]
    if recorded is not None:
        embed_route.pg_write(store, recorded)
    monkeypatch.setattr(storage, "get_block_store", lambda workspace, config=None: store)
    _providers(monkeypatch, "ollama")
    return store, VectorBackend({"provider": "postgres"})


@pytest.mark.parametrize("recorded", ["same", "other", "none"])
def test_the_postgres_search_judges_the_route_recorded_with_its_embeddings(recorded, tmp_path, monkeypatch) -> None:
    route = {"same": {"provider": "ollama", "model": "all-MiniLM-L6-v2", "dimension": 2}, "none": None}
    route["other"] = {"provider": "ollama", "model": "mxbai-embed-large", "dimension": 1024}
    store, backend = _pg(tmp_path, monkeypatch, route[recorded])
    hits = backend.search(str(tmp_path), "the harbour", limit=2)
    if recorded == "other":
        assert list(hits) == [] and store.searched == [] and hits.degraded["index_route"].startswith("ollama/mxbai")
    else:
        assert [h["_id"] for h in hits] == [HARBOUR] and getattr(hits, "degraded", None) is None
        assert backend.last_route_diagnostic == (embed_route.NOT_RECORDED if recorded == "none" else None)
