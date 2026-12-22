# Copyright 2026 STARGA, Inc.
"""The route of a PostgreSQL store's embeddings, and how model names compare.

The stand-in pool holds the one route table; no database is reached.
"""

from __future__ import annotations

import pytest
from test_query_embed_route import HARBOUR, _providers

from mind_mem import embed_route
from mind_mem.recall_vector import VectorBackend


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


@pytest.mark.parametrize(
    ("index_model", "query_model"), [("nomic-embed-text", "nomic-embed-text:latest"), ("nomic-embed-text:latest", "nomic-embed-text")]
)
def test_an_ollama_name_without_a_tag_is_the_latest_tag(index_model, query_model) -> None:
    backend = VectorBackend({"provider": "local"})
    route = {"provider": "ollama", "dimension": 768}
    assert embed_route.judge(backend, {**route, "model": index_model}, {**route, "model": query_model}) is None
    other = embed_route.judge(backend, {**route, "model": index_model}, {**route, "model": "nomic-embed-text:v1.5"})
    assert other is not None and other["reason"] == embed_route.ROUTE_MISMATCH
    fast = {"provider": "fastembed", "dimension": 768}
    assert embed_route.judge(backend, {**fast, "model": index_model}, {**fast, "model": query_model}) is not None


def _migrated_store(recorded: dict | None, elsewhere: int):
    store = type("Store", (), {})()
    store._schema, store._embedding_dim, pool = "mind_mem", 1024, _Pool()
    real_connection = pool.connection

    class Counting:
        def connection(self):
            import contextlib

            inner = real_connection()

            @contextlib.contextmanager
            def conn():
                with inner as c:
                    execute = c.execute

                    def counted(sql, params=()):
                        if sql.startswith("SELECT count(*)"):
                            return type("Cursor", (), {"fetchone": lambda self: (elsewhere,)})()
                        return execute(sql, params)

                    c.execute = counted
                    yield c

            return conn()

    store._get_pool = lambda: Counting()
    if recorded is not None:
        embed_route.pg_write(store, recorded)
    return store


def test_a_second_migrate_with_another_model_is_refused_while_rows_of_the_first_stay() -> None:
    first = {"provider": "ollama", "model": "mxbai-embed-large", "dimension": 1024}
    store = _migrated_store(first, elsewhere=7)
    refusal = embed_route.pg_refusal(store, "nomic-embed-text", ["D-NEW-1"])
    assert refusal is not None and "mxbai-embed-large" in refusal and "nomic-embed-text" in refusal and "Nothing was embedded" in refusal
    assert embed_route.pg_refusal(store, "mxbai-embed-large:latest", ["D-NEW-1"]) is None  # the same model
    assert embed_route.pg_refusal(_migrated_store(first, elsewhere=0), "nomic-embed-text", ["D-ALL"]) is None  # every row embedded again
    assert embed_route.pg_refusal(_migrated_store(None, elsewhere=7), "nomic-embed-text", ["D-NEW-1"]) is None


def test_a_migrate_records_its_route_unless_unrecorded_rows_stay_beside_it() -> None:
    fresh = _migrated_store(None, elsewhere=0)
    embed_route.pg_record_migrate(fresh, "mxbai-embed-large", ["D-1"])
    assert embed_route.pg_record(fresh) == {"provider": "ollama", "model": "mxbai-embed-large", "dimension": 1024}
    older = _migrated_store(None, elsewhere=3)
    embed_route.pg_record_migrate(older, "mxbai-embed-large", ["D-1"])
    assert embed_route.pg_record(older) is None
