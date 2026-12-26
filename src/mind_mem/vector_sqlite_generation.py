# Copyright 2026 STARGA, Inc.
"""The sqlite-vec index in two fixed tables: build beside the live one, then switch in one transaction.

``vec_meta_info`` names the live table and its generation. A ``vec0`` table cannot be renamed (its storage
tables keep the old name in sqlite-vec 0.1.6), so the names are fixed and the pointer moves. The block
metadata file carries the generation in its name, is written before the switch, and a reader opens the file
of the generation that it read, so it never joins two generations.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import sys
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import uuid4

from .file_share import atomic_write, read_text
from .observability import get_logger
from .vector_guard import guard_rebuild
from .vector_provenance import (
    IncompleteEmbeddings,
    IndexBuildError,
    VectorIndexStale,
    configured_model,
    embed_all,
    identity,
    producer_model,
    query_vector,
)

__all__ = ["TABLES", "build", "live_table", "read_record", "search"]

_log = get_logger("vector_sqlite_generation")

TABLES = ("vec_blocks", "vec_blocks_b")
#: The most neighbours that one query of a ``vec0`` table may ask for.
_VEC0_MAX_K = 4096
#: A metadata file and what an interrupted write of one left: ``.tmp`` after the name (earlier versions), or the
#: temporary name of :func:`mind_mem.file_share.create_beside`.
_META_FILE = re.compile(r"vec_meta(\.[0-9a-f]{32})?\.json(\.tmp)?|\.vec_meta(\.[0-9a-f]{32})?\.json\.\w+\.tmp")


def meta_path(workspace: str, generation: str) -> str:
    """The block metadata file of *generation*; ``""`` is the file that an earlier version wrote."""
    name = f"vec_meta.{generation}.json" if generation else "vec_meta.json"
    return os.path.join(workspace, ".mind-mem-index", name)


def read_record(conn: Any) -> dict[str, Any]:
    """What the last switch stored: the live table, its generation, and who made its vectors."""
    try:
        rows = dict(conn.execute("SELECT key, value FROM vec_meta_info").fetchall())
    except sqlite3.OperationalError:  # no metadata table: an index was never built here
        rows = {}
    table = rows.get("live_table")
    return {
        "table": table if table in TABLES else TABLES[0],  # it goes into SQL: only a fixed name may
        "generation": rows.get("generation", ""),
        "model": rows.get("model_name", ""),
        "provider": rows.get("provider", ""),
        "dimension": rows.get("dimension", ""),
    }


def live_table(conn: Any) -> str:
    """The vec0 table that holds the live vectors."""
    return str(read_record(conn)["table"])


def _create_table(conn: Any, table: str, dimension: int) -> None:
    if not isinstance(dimension, int) or not (1 <= dimension <= 65536):
        raise ValueError(f"Invalid embedding dimension: {dimension}")
    conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0(block_id TEXT PRIMARY KEY, embedding FLOAT[{dimension}])")


def _load_meta(workspace: str, generation: str) -> dict:
    path = meta_path(workspace, generation)
    try:
        meta = json.loads(read_text(path))
    except (OSError, json.JSONDecodeError):
        meta = None
    if isinstance(meta, dict):
        return meta
    if generation:
        raise VectorIndexStale("index_metadata_missing")
    return {}


def _write_meta(path: str, meta: dict) -> None:
    atomic_write(path, json.dumps(meta))


def _drop_old_meta_files(workspace: str, keep: set[str]) -> None:
    """Remove the metadata files of older generations. The one that was live stays for a reader that holds it."""
    folder = os.path.join(workspace, ".mind-mem-index")
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if _META_FILE.fullmatch(name) and path not in keep:
            with contextlib.suppress(OSError):
                os.remove(path)


def _indexed_blocks(conn: Any, workspace: str, record: dict) -> dict[str, str] | None:
    """``{block id: source file}`` of the live table, or None when there is no live table."""
    try:
        sql = {"vec_blocks": "SELECT block_id FROM vec_blocks", "vec_blocks_b": "SELECT block_id FROM vec_blocks_b"}
        ids = [row[0] for row in conn.execute(sql[record["table"]]).fetchall()]
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    try:
        meta = _load_meta(workspace, record["generation"])
    except VectorIndexStale:
        meta = {}
    return {block_id: str(meta.get(block_id, {}).get("file", "")) for block_id in ids}


def _vectors(
    backend: Any, conn: Any, blocks: Sequence[dict], texts: Sequence[str], record: dict
) -> tuple[list[list[float]], str, str, list[int]]:
    """One vector per text from one model: ``(vectors, provider, model, positions that were embedded now)``.

    The cache is keyed by the model that made each vector. When the embedder answers with another model than
    the cached vectors have, every text is embedded again, so two models never meet in one index.
    """
    configured = configured_model(backend)
    recorded = record["model"]
    same = bool(recorded) and identity("", recorded) == identity("", configured)
    key = identity(record["provider"], recorded) if same else identity("", configured)
    found: dict[int, list[float]] = {}
    for i, (block, text) in enumerate(zip(blocks, texts)):
        cached = backend._get_cached_embedding(conn, block["_id"], backend._content_hash(text), key)
        if cached is not None:
            found[i] = cached
    misses = [i for i in range(len(texts)) if i not in found]
    _log.info("embedding_cache_stats", hits=len(found), misses=len(misses), total=len(texts))
    if not misses:  # every vector is cached: the provider is the recorded one when the key is its model
        here = bool(recorded) and identity(record["provider"], recorded) == key
        provider, model = (record["provider"], recorded) if here else ("", key.removeprefix("llama_cpp:"))
        vectors = [found[i] for i in range(len(texts))]
    else:
        fresh, provider = embed_all(backend, backend._embed_for_provider, [texts[i] for i in misses])
        model = producer_model(backend, provider) if provider else configured
        made = identity(provider, model)
        if found and (made != key or any(len(v) != len(fresh[0]) for v in found.values())):
            stale = sorted(found)
            again, second = embed_all(backend, backend._embed_for_provider, [texts[i] for i in stale])
            if identity(second, producer_model(backend, second) if second else configured) != made or len(again[0]) != len(fresh[0]):
                raise IncompleteEmbeddings("the embedder changed during the build")
            found, misses, fresh = {}, stale + misses, again + fresh
        found.update(zip(misses, fresh))
        vectors = [found[i] for i in range(len(texts))]
    if len({len(v) for v in vectors}) > 1:
        raise IncompleteEmbeddings("the vectors of the blocks have more than one width")
    return vectors, provider, model, misses


def build(backend: Any, workspace: str, blocks: list[dict], texts: list[str], *, allow_lesser: bool = False) -> None:
    """Build the sqlite-vec index beside the live one and switch to it.

    Every block has its vector before the database is written. The new table and its metadata rows become
    live in one transaction; a failure or a stop before the commit leaves the live table as it was. The
    cached vectors of the old model go after the switch.

    Raises:
        IndexBuildError: the live index is kept (see the subclasses of :mod:`mind_mem.vector_provenance`).
    """
    import sqlite_vec

    conn = backend._connect_sqlite_vec(workspace)
    try:
        backend._ensure_cache_tables(conn)
        conn.commit()
        conn.isolation_level = None  # from here each transaction is written out, so the DDL is inside it
        before = read_record(conn)
        vectors, provider, model, fresh = _vectors(backend, conn, blocks, texts, before)
        dimension = len(vectors[0])
        choice = guard_rebuild(
            backend,
            workspace,
            old=_indexed_blocks(conn, workspace, before),
            new_ids=[b["_id"] for b in blocks],
            provider=provider,
            allow_lesser=allow_lesser,
        )
        blobs = [sqlite_vec.serialize_float32(v) for v in vectors]
        _switch(backend, conn, workspace, before, blocks, blobs, dimension, provider, model, choice)
        if backend.dimension is None:
            backend.dimension = dimension
        _update_cache(backend, conn, blocks, texts, vectors, fresh, identity(provider, model))
        _log.info("sqlite_vec_indexed", blocks=len(blocks), dimension=dimension, model=model, provider=provider)
    finally:
        conn.close()


def _switch(
    backend: Any,
    conn: Any,
    workspace: str,
    before: dict,
    blocks: list[dict],
    blobs: list[bytes],
    dimension: int,
    provider: str,
    model: str,
    choice: dict,
) -> None:
    """Fill the other table, move the pointer and drop the old table, in one transaction."""
    generation = uuid4().hex
    path = meta_path(workspace, generation)
    conn.execute("BEGIN IMMEDIATE")
    try:
        live = read_record(conn)
        if live["generation"] != before["generation"]:
            raise IndexBuildError("another build replaced the index while this one ran; run the build again")
        _write_meta(path, {b["_id"]: b for b in blocks})  # first: the pointer never names a file that is not there
        other = TABLES[1] if live["table"] == TABLES[0] else TABLES[0]
        conn.execute(f"DROP TABLE IF EXISTS {other}")
        _create_table(conn, other, dimension)
        insert = {
            "vec_blocks": "INSERT INTO vec_blocks(block_id, embedding) VALUES (?, ?)",
            "vec_blocks_b": "INSERT INTO vec_blocks_b(block_id, embedding) VALUES (?, ?)",
        }[other]
        for block, blob in zip(blocks, blobs):
            conn.execute(insert, (block["_id"], blob))
        for key, value in (
            ("live_table", other),
            ("generation", generation),
            ("model_name", model),
            ("provider", provider),
            ("dimension", str(dimension)),
            ("built_at", datetime.now().isoformat()),
            ("block_count", str(len(blocks))),
            ("allowed", json.dumps(choice, sort_keys=True)),
        ):
            backend._set_vec_meta(conn, key, value)
        conn.execute(f"DROP TABLE IF EXISTS {live['table']}")
        _drop_old_meta_files(workspace, {path, meta_path(workspace, live["generation"])})
        conn.execute("COMMIT")
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        with contextlib.suppress(OSError):
            os.remove(path)
        raise


def _update_cache(
    backend: Any, conn: Any, blocks: list[dict], texts: list[str], vectors: list[list[float]], fresh: list[int], key: str
) -> None:
    """After the switch: keep the new vectors and drop those of other models. The index is already in place."""
    try:
        conn.execute("BEGIN")
        for i in fresh:
            backend._cache_embedding(conn, blocks[i]["_id"], backend._content_hash(texts[i]), vectors[i], key)
        backend._invalidate_cache_for_model(conn, key)
        conn.execute("COMMIT")
    except sqlite3.Error as exc:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        _log.warning("vec_cache_update_failed", error=str(exc))


def _nearest(conn: Any, table: str, blob: bytes, count: int) -> list[tuple[str, float]]:
    """The *count* nearest ``(block_id, distance)`` rows; above the bound of the index, by a plain scan."""
    if count <= _VEC0_MAX_K:
        sql = {
            "vec_blocks": "SELECT block_id, distance FROM vec_blocks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            "vec_blocks_b": "SELECT block_id, distance FROM vec_blocks_b WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        }[table]
    else:
        sql = {
            "vec_blocks": "SELECT block_id, vec_distance_L2(embedding, ?) AS distance FROM vec_blocks ORDER BY distance LIMIT ?",
            "vec_blocks_b": "SELECT block_id, vec_distance_L2(embedding, ?) AS distance FROM vec_blocks_b ORDER BY distance LIMIT ?",
        }[table]
    return list(conn.execute(sql, (blob, count)).fetchall())


def _is_active(block: Any) -> bool:
    """Whether the metadata of one row names the active status, in any case."""
    return str(block.get("status", "")).strip().lower() == "active"


def search(backend: Any, workspace: str, query: str, limit: int, active_only: bool) -> list[dict]:
    """ANN search of the live table, with the block metadata of the same generation.

    Raises:
        VectorIndexStale: the index was made by another model, or its metadata file is missing.
    """
    import sqlite_vec

    conn = backend._connect_sqlite_vec(workspace, readonly=True)
    try:
        conn.isolation_level = None
        record = read_record(conn)
        vector = query_vector(backend, query, record, lambda text: backend._embed_for_provider([text])[0])
        conn.execute("BEGIN")  # one snapshot: the pointer, the table and the generation of the metadata
        try:
            current = read_record(conn)
            if any(current[key] != record[key] for key in ("model", "provider", "dimension")):
                raise VectorIndexStale("index_changed")
            meta = _load_meta(workspace, current["generation"])
            # Over-fetch for ``active_only`` by the share of active blocks, with an upper bound.
            fetch_limit = limit
            if active_only:
                total = len(meta) or 1
                active = sum(1 for v in meta.values() if _is_active(v))
                ratio = max(active / total, 0.1) if active else 0.1
                fetch_limit = min(int(limit / ratio) + limit, max(limit * 10, 200), max(limit, _VEC0_MAX_K))
            blob = sqlite_vec.serialize_float32(vector)
            rows = _nearest(conn, current["table"], blob, fetch_limit)
            if active_only and len(rows) >= fetch_limit:
                held = sum(1 for block_id, _ in rows if _is_active(meta.get(block_id, {})))
                if held < limit:  # inactive rows took the places: read the whole ranking
                    rows = _nearest(conn, current["table"], blob, sys.maxsize)
        finally:
            conn.execute("COMMIT")
    finally:
        conn.close()

    results = []
    for block_id, distance in rows:
        block = meta.get(block_id, {})
        status = block.get("status", "")
        if active_only and not _is_active(block):
            continue
        results.append(
            {
                "_id": block_id,
                "type": block.get("type", "unknown"),
                "score": round(1.0 - distance / 2.0, 4),  # cosine distance 0..2 to a similarity
                "excerpt": block.get("excerpt", ""),
                "file": block.get("file", "?"),
                "line": block.get("line", 0),
                "status": status,
            }
        )
    return results[:limit]
