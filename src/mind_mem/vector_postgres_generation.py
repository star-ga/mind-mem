# Copyright 2026 STARGA, Inc.
"""The pgvector column: written for every block or for none, and queried only with the model that wrote it.

``{schema}.vector_meta`` records the model of the last backfill. The vectors and that record change in one
transaction, so a stop between them leaves the old vectors and the old record.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .observability import get_logger
from .vector_provenance import IndexBuildError, identity, query_vector

__all__ = ["backfill_vectors", "embed_store_query", "read_record"]

_log = get_logger("vector_postgres_generation")


def _primary(store: Any) -> Any:
    """A replica router answers for its primary: that store holds the record."""
    return getattr(store, "_primary", store)


def read_record(store: Any) -> dict[str, str]:
    """``model``, ``provider`` and ``dimension`` of the last backfill; empty when none was recorded."""
    store = _primary(store)
    get_pool = getattr(store, "_get_pool", None)
    if get_pool is None:
        return {}
    from . import block_store_postgres as pg

    schema = store._schema
    name = '"' + str(schema).replace('"', '""') + '".vector_meta'
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s)", (name,))
            found = cur.fetchall()
            if not found or found[0][0] is None:
                return {}
            cur.execute(pg._sql(schema, "SELECT key, value FROM {s}.vector_meta"))
            rows = dict(cur.fetchall())
    return {"model": rows.get("model_name", ""), "provider": rows.get("provider", ""), "dimension": rows.get("dimension", "")}


def embed_store_query(backend: Any, store: Any, query: str) -> list[float] | None:
    """The query vector for the vectors of *store*, or None when the embedder gives none.

    Raises:
        VectorIndexStale: the stored vectors were made by a model that cannot embed this query.
    """

    def chain(text: str) -> list[float]:
        vectors = backend._embed_for_provider([text])
        return list(vectors[0]) if vectors and vectors[0] else []

    return query_vector(backend, query, read_record(store), chain) or None


def backfill_vectors(
    store: Any,
    blocks: list[dict],
    text_of: Callable[[dict], str],
    embed: Callable[..., list[list[float]]],
    model: str,
) -> tuple[int, list[dict[str, str]]]:
    """Embed every block with text, then write all vectors and their record in one transaction.

    Returns ``(rows written, errors)``. With any error nothing is written and the old vectors stay.
    """
    pairs: list[tuple[str, list[float]]] = []
    errors: list[dict[str, str]] = []
    for block in blocks:
        block_id = str(block.get("_id"))
        content = text_of(block)
        if not content:
            continue
        try:
            vectors = embed([content], model=model)
            if not vectors or not vectors[0]:
                raise RuntimeError("embedder returned empty list")
            if len(vectors[0]) != store._embedding_dim:
                raise RuntimeError(f"embedding dim mismatch: got {len(vectors[0])}, schema expects {store._embedding_dim}")
            pairs.append((block_id, vectors[0]))
        except Exception as exc:
            errors.append({"id": block_id, "error": str(exc)[:200]})
    if errors or not pairs:
        if errors:
            _log.error("pg_backfill_refused", failed=len(errors), embedded=len(pairs))
        return 0, errors
    try:
        _write(_primary(store), pairs, model)
    except Exception as exc:
        _log.error("pg_backfill_failed", error=str(exc))
        return 0, [{"id": "*", "error": str(exc)[:200]}]
    return len(pairs), []


def _write(store: Any, pairs: list[tuple[str, list[float]]], model: str) -> None:
    """All vectors and the record of their model, in one transaction."""
    from . import block_store_postgres as pg

    schema = store._schema
    ids = [block_id for block_id, _vector in pairs]
    with store._get_pool().connection() as conn:
        with conn.transaction():
            conn.execute(pg._sql(schema, "CREATE TABLE IF NOT EXISTS {s}.vector_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"))
            conn.execute(pg._sql(schema, "LOCK TABLE {s}.vector_meta IN EXCLUSIVE MODE"))
            rows = dict(conn.execute(pg._sql(schema, "SELECT key, value FROM {s}.vector_meta")).fetchall())
            old = rows.get("model_name")
            if old and identity(rows.get("provider", ""), old) != identity("ollama", model):
                left = conn.execute(
                    pg._sql(schema, "SELECT COUNT(*) FROM {s}.blocks WHERE active AND embedding IS NOT NULL AND NOT (id = ANY(%s))"),
                    (ids,),
                ).fetchone()[0]
                if left:
                    raise IndexBuildError(f"{left} other active blocks hold vectors of the model {old}; nothing was written")
            update = pg._sql(schema, "UPDATE {s}.blocks SET embedding = %s::vector, updated_at = NOW() WHERE id = %s")
            for block_id, vector in pairs:
                conn.execute(update, (pg._embedding_to_pg(vector), block_id))
            upsert = pg._sql(
                schema,
                "INSERT INTO {s}.vector_meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            )
            for key, value in (("model_name", model), ("provider", "ollama"), ("dimension", str(len(pairs[0][1])))):
                conn.execute(upsert, (key, value))
