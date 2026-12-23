"""Remove the sqlite-vec rows of a sealed file: its vectors, its cached embeddings and its block metadata.

The sqlite-vec provider keeps three copies of a block beside the recall index:
the vector in ``vec_blocks``, the embedding and the SHA-256 of the block's text
in ``embedding_cache``, and the block's fields, its excerpt among them, in
``.mind-mem-index/vec_meta.json``. When a file is sealed each copy of its
blocks goes. A table that cannot be reached raises, so the seal of that file
fails and nothing is sealed over a copy that stays.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from .file_share import read_text, replace_file

#: Ids bound in one statement: SQLite's default limit is 32,766 variables.
CHUNK = 500


def _db_path(workspace: str) -> str:
    try:
        config = json.loads(read_text(os.path.join(workspace, "mind-mem.json")))
        custom = (config.get("recall") or {}).get("sqlite_vec_db") if isinstance(config, dict) else None
    except (OSError, ValueError):
        custom = None
    return os.path.join(workspace, str(custom)) if custom else os.path.join(workspace, ".mind-mem-index", "recall.db")


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}


def delete_in_chunks(conn: sqlite3.Connection, table: str, column: str, ids: list[str]) -> int:
    """Delete the rows of *table* whose *column* is one of *ids*, :data:`CHUNK` ids to a statement; return the count."""
    removed = 0
    for start in range(0, len(ids), CHUNK):
        part = ids[start : start + CHUNK]
        marks = ",".join("?" * len(part))
        removed += conn.execute(f'DELETE FROM "{table}" WHERE "{column}" IN ({marks})', part).rowcount  # nosec B608 - fixed names
    return removed


def _purge_tables(workspace: str, ids: list[str] | None) -> None:
    """Delete the rows of *ids*; ``None`` deletes every row."""
    path = _db_path(workspace)
    if ids == [] or not os.path.isfile(path):
        return
    conn = sqlite3.connect(path, timeout=30.0)
    try:
        tables = _tables(conn)
        if not tables & {"embedding_cache", "vec_blocks"}:
            return
        conn.execute("PRAGMA secure_delete = ON")
        if "vec_blocks" in tables:
            try:
                import sqlite_vec

                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
            except (ImportError, AttributeError, sqlite3.Error) as exc:
                why = type(exc).__name__
                raise RuntimeError(f"the sqlite-vec index holds vectors and its extension cannot be loaded to remove them ({why})") from exc
        with conn:
            for table in sorted(tables & {"embedding_cache", "vec_blocks"}):
                if ids is None:
                    conn.execute(f'DELETE FROM "{table}"')  # nosec B608 - a fixed name
                else:
                    delete_in_chunks(conn, table, "block_id", ids)
    finally:
        conn.close()


def _purge_meta(workspace: str, rel: str | None, ids: list[str] | None) -> None:
    path = os.path.join(workspace, ".mind-mem-index", "vec_meta.json")
    if not os.path.isfile(path):
        return
    try:
        meta: Any = json.loads(read_text(path))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"the sqlite-vec block metadata cannot be read, so the rows of {rel!r} cannot be removed") from exc
    if not isinstance(meta, dict):
        raise RuntimeError(f"the sqlite-vec block metadata is not a mapping, so the rows of {rel!r} cannot be removed")
    drop = set(ids or ())
    keep = {} if ids is None else {k: v for k, v in meta.items() if k not in drop and not (isinstance(v, dict) and v.get("file") == rel)}
    if len(keep) == len(meta):
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(keep, fh)
    replace_file(tmp, path)


def purge(workspace: str, rel: str, ids: list[str]) -> None:
    """Remove every sqlite-vec copy of the file *rel* and its block *ids*; raise when one cannot be removed."""
    _purge_tables(workspace, sorted(set(ids)))
    _purge_meta(workspace, rel, sorted(set(ids)))


def clear(workspace: str) -> None:
    """Empty every sqlite-vec copy: no block is left to index, so no row of an earlier build may stay."""
    _purge_tables(workspace, None)
    _purge_meta(workspace, None, None)


__all__ = ["CHUNK", "clear", "delete_in_chunks", "purge"]
