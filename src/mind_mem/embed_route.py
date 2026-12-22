# Copyright 2026 STARGA, Inc.
"""Which embedding provider, model and dimension made a vector index, and the query's own.

``VectorBackend._embed_for_provider`` walks a chain (ollama, llama_cpp,
fastembed, then cached sentence-transformers), so the provider that answers can
differ between the index build and a later query, for instance while ollama is
down. Vectors of two models share no space: a cosine between them is a number
with no meaning, and the dense leg would rank on it.

So every store that ``index()`` writes records the route that embedded its
blocks, and every search embeds the query through the same chain and compares
the two routes. When they differ, the vector leg does not rank: it returns no
rows with a degraded marker that names both routes and the command that
rebuilds the index, and the lexical leg still answers. An index written before
this record existed has no route; it still serves, and the backend's
``last_route_diagnostic`` says that its route is not recorded.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, TypeVar

#: The key of the route inside a local index payload and the sqlite-vec meta table.
KEY = "embed_route"
#: The ``reason`` of the degraded marker when the routes differ.
ROUTE_MISMATCH = "embedding_route_mismatch"
#: What a mismatch most often means, said before the rebuild.
CAUSE = (
    "the provider that embedded the index did not answer this query, and the chain fell back to another one; it may be down for a moment"
)
#: How an operator rebuilds the vector index under the current route, and when that is right.
REBUILD = (
    "rebuild only when the change of provider is meant, because a rebuild now moves the whole index to the fallback model: "
    "python3 -m mind_mem.recall_vector --index, or the reindex tool with include_vectors"
)
NOT_RECORDED = "route_not_recorded"

_answer = threading.local()

Route = dict[str, Any]
_V = TypeVar("_V")


def model_for(backend: Any, provider: str) -> str:
    """The model name a provider of the chain embeds with."""
    if provider == "ollama":
        return str(backend.config.get("ollama_embed_model") or backend.model_name)
    return str(backend.model_name)


def answered(backend: Any, provider: str, vectors: _V) -> _V:
    """Note, for this thread, that *provider* answered with *vectors*; return them unchanged."""
    if vectors:
        first = vectors[0]  # type: ignore[index]
        _answer.route = {"provider": provider, "model": model_for(backend, provider), "dimension": len(first)}
    return vectors


def embed_with_route(backend: Any, texts: list[str]) -> tuple[list[list[float]], Route | None]:
    """Embed *texts* through the backend's provider chain and say which route answered."""
    _answer.route = None
    vectors = backend._embed_for_provider(texts)
    return vectors, getattr(_answer, "route", None)


def _name(route: Route) -> str:
    return f"{route.get('provider')}/{route.get('model')} ({route.get('dimension')} dimensions)"


def _model_key(route: Route) -> str:
    """The model name to compare: for ollama a name with no tag is the same model as ``name:latest``."""
    model = str(route["model"])
    if str(route["provider"]) == "ollama" and ":" not in model.rsplit("/", 1)[-1]:
        return model + ":latest"
    return model


def _same(a: Route, b: Route) -> bool:
    return str(a["provider"]) == str(b["provider"]) and _model_key(a) == _model_key(b) and str(a["dimension"]) == str(b["dimension"])


def _complete(route: Any) -> bool:
    return isinstance(route, dict) and all(route.get(k) not in (None, "") for k in ("provider", "model", "dimension"))


def judge(backend: Any, recorded: Any, query_route: Route | None) -> dict[str, object] | None:
    """The degraded marker when *query_route* is not the route the index *recorded*, else ``None``.

    ``None`` means rank. An index with no route record still serves, and
    ``backend.last_route_diagnostic`` says so; a query whose route is unknown
    (no provider of the chain reported) is not judged either.
    """
    backend.last_route_diagnostic = None
    if not _complete(recorded):
        backend.last_route_diagnostic = NOT_RECORDED
        return None
    if query_route is None or not _complete(query_route):
        return None
    if _same(recorded, query_route):
        return None
    return {
        "leg": "vector",
        "reason": ROUTE_MISMATCH,
        "index_route": _name(recorded),
        "query_route": _name(query_route),
        "cause": CAUSE,
        "rebuild": REBUILD,
    }


def degraded_results(marker: dict[str, object]) -> Any:
    """No rows, carrying *marker*, the way the vector leg reports a degraded search."""
    from .hybrid_recall import RecallResults

    empty = RecallResults([])
    empty.degraded = marker
    return empty


def mismatch(found: Any) -> dict[str, Any] | None:
    """The route mismatch marker that a search result carries, or ``None``."""
    marker = getattr(found, "degraded", None)
    return marker if isinstance(marker, dict) and marker.get("reason") == ROUTE_MISMATCH else None


def explain(marker: dict[str, Any]) -> str:
    """The marker as lines for a person at a command line."""
    return (
        f"vector search did not rank: the index was embedded by {marker['index_route']}, "
        f"the query by {marker['query_route']}.\n{marker['cause']}.\nTo {marker['rebuild']}."
    )


def stale_cache(backend: Any, conn: Any, route: Route | None) -> bool:
    """Whether a sqlite-vec table's cached rows may come by another route than *route*.

    True when the recorded route differs, and also when there is no record (a
    table of an older version): its cached rows came by a route nobody wrote
    down, so they are embedded again rather than recorded as *route*.
    """
    recorded = read_meta(backend, conn)
    return not _complete(recorded) or judge(backend, recorded, route) is not None


def leg_rows(found: Any) -> list[dict]:
    """The vector leg's rows for fusion; a route mismatch is raised as the leg's failure, with both routes."""
    marker = mismatch(found)
    if marker is not None:
        from .hybrid_recall import VectorLegError

        raise VectorLegError(ROUTE_MISMATCH, {k: str(v) for k, v in marker.items() if k not in ("leg", "reason")})
    return list(found)


def stamp(payload: dict[str, Any], route: Route | None) -> dict[str, Any]:
    """Put *route* into a local index *payload* (absent when the route is unknown)."""
    if route is not None:
        payload[KEY] = route
    return payload


def _remote_file(workspace: str, backend: Any, store: str) -> str:
    collection = str(backend.config.get(f"{store}_collection", "mind-mem"))
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in collection)
    return os.path.join(workspace, backend.index_path, f"{store}-{safe}.{KEY}.json")


def record_remote(workspace: str, backend: Any, store: str, route: Route | None) -> None:
    """Record the route of a remote store's collection beside the local index folder."""
    path = _remote_file(workspace, backend, store)
    if route is None:
        if os.path.exists(path):
            os.remove(path)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(route, f)
    os.replace(tmp, path)


def remote_record(workspace: str, backend: Any, store: str) -> Route | None:
    """The route recorded for a remote store's collection, or ``None`` when there is none."""
    try:
        with open(_remote_file(workspace, backend, store), encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def read_meta(backend: Any, conn: Any) -> Route | None:
    """The route recorded in an open sqlite-vec database, or ``None``."""
    try:
        raw = backend._get_vec_meta(conn, KEY)
        found = json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001 - an older database without the meta table, or a value that is not JSON
        return None
    return found if isinstance(found, dict) else None


def write_meta(backend: Any, conn: Any, route: Route | None) -> None:
    """Record *route* in an open sqlite-vec database (committed with the table it describes)."""
    if route is not None:
        backend._set_vec_meta(conn, KEY, json.dumps(route, sort_keys=True))


def sqlite_vec_record(backend: Any, workspace: str) -> Route | None:
    """The route recorded with the workspace's sqlite-vec table, or ``None`` when there is none."""
    try:
        conn = backend._connect_sqlite_vec(workspace, readonly=True)
    except Exception:  # noqa: BLE001 - no database yet: nothing recorded
        return None
    try:
        return read_meta(backend, conn)
    finally:
        conn.close()


def _pg_table(store: Any) -> str:
    return f'"{store._schema}".embed_route'  # the store validated its schema name as a plain identifier


def pg_record(store: Any) -> Route | None:
    """The route recorded with a PostgreSQL store's embeddings, or ``None`` (no table yet, or no row)."""
    try:
        with store._get_pool().connection() as conn:
            row = conn.execute(f"SELECT route FROM {_pg_table(store)} WHERE one").fetchone()  # nosec B608 - schema validated
        found = json.loads(row[0]) if row else None
    except Exception:  # noqa: BLE001 - an older database without the table
        return None
    return found if isinstance(found, dict) else None


def pg_write(store: Any, route: Route | None) -> None:
    """Record *route* with a PostgreSQL store's embeddings (one row, replaced)."""
    if route is None:
        return
    table = _pg_table(store)
    with store._get_pool().connection() as conn:
        with conn.transaction():
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (one boolean PRIMARY KEY DEFAULT true CHECK (one), route text NOT NULL)")
            conn.execute(
                f"INSERT INTO {table} (one, route) VALUES (true, %s) ON CONFLICT (one) DO UPDATE SET route = EXCLUDED.route",  # nosec B608
                (json.dumps(route, sort_keys=True),),
            )


def pg_migrate_route(store: Any, model: str) -> Route:
    """The route of ``mm migrate-store --with-embeddings``: ollama with ``--embed-model``."""
    return {"provider": "ollama", "model": model, "dimension": store._embedding_dim}


def _pg_embedded_elsewhere(store: Any, ids: list[str]) -> int:
    sql = f'SELECT count(*) FROM "{store._schema}".blocks WHERE embedding IS NOT NULL AND NOT (id = ANY(%s))'  # nosec B608
    with store._get_pool().connection() as conn:
        row = conn.execute(sql, (list(ids),)).fetchone()
    return int(row[0]) if row else 0


def pg_refusal(store: Any, model: str, ids: list[str]) -> str | None:
    """Why a migrate must not embed with *model*, or ``None``.

    Refused when the store records another route and keeps embedded rows that
    this migrate does not embed again: they would stay vectors of the other
    model beside the new ones, under one record.
    """
    recorded, route = pg_record(store), pg_migrate_route(store, model)
    if recorded is None or not _complete(recorded) or _same(recorded, route) or not _pg_embedded_elsewhere(store, ids):
        return None
    return (
        f"the store's embeddings were made by {_name(recorded)}; embedding with {_name(route)} would leave them beside "
        f"vectors of another model. Nothing was embedded: migrate with --embed-model {recorded['model']}, or embed every block again."
    )


def pg_record_migrate(store: Any, model: str, ids: list[str]) -> None:
    """Record the migrate's route, unless rows embedded by an unrecorded route stay beside it."""
    if pg_record(store) is None and _pg_embedded_elsewhere(store, ids):
        return  # an older store: its other rows came by a route nobody wrote down, so keep "not recorded"
    pg_write(store, pg_migrate_route(store, model))
