# Copyright 2026 STARGA, Inc.
"""The recall-cache part of ``mm doctor`` on a block-store workspace.

On a workspace whose blocks of record live in a block store (PostgreSQL),
the SQLite recall index is a cache derived from the store. Four checks and
one repair live here:

* :func:`store_health` asks the store with ``ping``. When the store does not
  answer, or has no blocks table, no other statement is sent: the parity is
  skipped and the rebuild is not started.
* :func:`store_parity` compares the ids the index builder writes (the blocks
  :func:`~mind_mem.storage.iter_active_blocks` admits) with the root rows of
  the cache. Fact rows are children of a root row and are not compared. The
  store rows that admission withholds are counted, never named. It reads the
  store one time with one ``SELECT`` (no schema step), and the count of rows
  the store marks active comes from that read too.
* :func:`rows_without_index_meta` counts root rows with no ``index_meta`` row.
  The index builder writes one for each root row it writes, so such a row
  comes from another writer (an earlier ``--rebuild-cache`` copied store rows
  without the admission step) and can hold a withheld block.
* :func:`rebuild` runs the index builder (``build_index``, the door reindex
  uses). It is a full rebuild: a cache row with no admitted store row goes,
  as at each reindex of a store workspace. When the build raises, the builder
  rolls its transaction back, the cache keeps the rows it held, and the
  report gives the error class and text with any connection string removed.
  Its read of the store runs no schema step. A ``recall.db`` that is no SQLite
  database at all (it holds bytes and no SQLite header, and SQLite refuses
  it) is kept beside the new cache under a clear name, with its ``-wal``,
  ``-shm`` and ``-journal`` files, and a new cache is built: the cache holds
  nothing that the store does not have. A file that opens as a database is
  never moved. The count of removed rows is unknown then (``removed`` is
  None), and the report names the file that was kept.

:func:`failed_checks` names each check of the report that decides the exit
status of ``mm doctor``.

This module writes nothing to the block store, and no index table itself.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .operator_text import index_build_hint, redact_dsn
from .schema_step import without_schema_step

REBUILD_ADVICE = "run `mm doctor --rebuild-cache` to rebuild the recall cache from the block store"
PARITY_SKIPPED = "skipped: the block store ping is not ok (see block_store_health)"
REBUILD_SKIPPED = "not started: the block store ping is not ok (see block_store_health); the cache is as it was"
_PING_SECONDS = 5.0
SQLITE_HEADER = b"SQLite format 3\x00"
KEPT_NAME = "not-a-database"
REMOVED_UNKNOWN = "unknown: the old file was no SQLite database, so its rows could not be counted"


def is_store_workspace(workspace: str) -> bool:
    """True when ``build_index`` rebuilds this workspace from its block store."""
    from .sqlite_index import _is_markdown_backend

    return not _is_markdown_backend(workspace)


def index_build_command(workspace: str) -> str:
    """The command that rebuilds the recall index of *workspace* on its backend.

    ``--rebuild-cache`` acts on a block-store workspace only. The index
    builder's own command rebuilds a Markdown workspace.
    """
    if is_store_workspace(workspace):
        return "mm doctor --rebuild-cache"
    return index_build_hint(workspace)


def store_health(store: Any, workspace: str) -> dict[str, Any] | None:
    """The ``ping`` of *store* with no secret in its error, or None for a store with no ``ping``."""
    if not hasattr(store, "ping"):
        return None
    try:
        health = dict(store.ping(timeout=_PING_SECONDS))
    except Exception as exc:  # defensive: ping() is documented to not raise
        health = {"backend": "postgres", "ok": False, "error": str(exc)}
    error = health.get("error")
    return {**health, "error": redact_dsn(error, workspace)} if isinstance(error, str) else health


def _read_cache(db_path: str, query: str, *, needs: tuple[str, ...]) -> list[tuple[Any, ...]] | None:
    """The rows of *query* on the cache, or None when the file or a table in *needs* is absent.

    Other writers (calibration, the retrieval log, the graph tables) create
    ``recall.db`` with their own tables only, before the index builder runs.
    The file is opened for writing (never created): a reader that can write
    rolls back the journal a crashed writer left, and a read-only one fails on it.
    """
    if not os.path.exists(db_path):
        return None
    conn = sqlite3.connect(f"{Path(os.path.abspath(db_path)).as_uri()}?mode=rw", uri=True)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        return conn.execute(query).fetchall() if set(needs) <= tables else None
    finally:
        conn.close()


def _root_ids(db_path: str) -> set[str]:
    rows = _read_cache(db_path, "SELECT id FROM blocks WHERE parent_id = ''", needs=("blocks",))
    return {r[0] for r in rows or ()}


def rows_without_index_meta(db_path: str) -> int:
    """Root rows of ``blocks`` that have no ``index_meta`` row (0 with no ``blocks`` table).

    With no ``index_meta`` table no root row has one: the builder creates both tables.
    """
    has_meta = _read_cache(db_path, "SELECT 1", needs=("index_meta",)) is not None
    query = "SELECT count(*) FROM blocks b WHERE b.parent_id = ''"
    if has_meta:
        query += " AND NOT EXISTS (SELECT 1 FROM index_meta m WHERE m.block_id = b.id)"
    rows = _read_cache(db_path, query, needs=("blocks",))
    return int(rows[0][0]) if rows else 0


def store_parity(workspace: str, db_path: str, health: dict[str, Any] | None = None) -> dict[str, Any]:
    """The parity fields of the doctor report for a block-store workspace whose store answered with *health*."""
    from .admissibility import admit_corpus
    from .storage import iter_blocks
    from .storage.refusal import StoreRefused

    if health is not None and not health.get("ok"):
        return {"parity": PARITY_SKIPPED, "in_sync": False}
    report: dict[str, Any] = {}
    try:
        with without_schema_step():
            rows = iter_blocks(workspace, active_only=False)  # one read; admitted as iter_active_blocks admits it
        expected = {b["_id"] for b in admit_corpus(rows) if b.get("_id")}
        every = {b["_id"] for b in rows if b.get("_id")}
        cached = _root_ids(db_path)
        report["cache_rows_without_index_meta"] = rows_without_index_meta(db_path)
    except StoreRefused:  # a refused start is the answer of the door. Any other store error is a line of the report.
        raise
    except Exception as exc:  # the store or the cache cannot be read: say so, not in sync
        report["parity_error"] = f"{type(exc).__name__}: {redact_dsn(str(exc), workspace)}"
        report["in_sync"] = False
        return report
    report["pg_only_count"] = len(expected - cached)
    report["sqlite_only_count"] = len(cached - expected)
    report["store_withheld_count"] = len(every - expected)
    report["store_admitted_count"] = len(expected)
    if all("_active" in b for b in rows):  # the store's own ``active`` column, from the same read
        report["postgres_active_blocks"] = sum(1 for b in rows if b["_active"])
    report["in_sync"] = not (expected ^ cached)
    if not report["in_sync"] or report["cache_rows_without_index_meta"]:
        report["parity_advice"] = REBUILD_ADVICE
    return report


def is_not_a_database(db_path: str) -> bool:
    """True when *db_path* holds bytes with no SQLite header and SQLite refuses to read it. A missing or empty file is no such file."""
    try:
        with open(db_path, "rb") as fh:
            head = fh.read(len(SQLITE_HEADER))
    except FileNotFoundError:
        return False
    if head == SQLITE_HEADER:  # an empty file is read by SQLite as an empty database
        return False
    # immutable: SQLite reads this file alone, so a -journal or -wal beside it cannot turn the answer into another error
    conn = sqlite3.connect(f"{Path(os.path.abspath(db_path)).as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        conn.execute("PRAGMA schema_version").fetchall()
    except sqlite3.DatabaseError as exc:
        if (getattr(exc, "sqlite_errorcode", 0) & 0xFF) == sqlite3.SQLITE_NOTADB:
            return True
        raise  # a lock, a permission or an I/O fault: the file stays where it is
    finally:
        conn.close()
    return False  # pragma: no cover - SQLite reads no file without its header


def _move_no_replace(src: str, dst: str) -> None:
    if os.name == "nt":
        os.rename(src, dst)  # refuses a name that is taken
    else:
        os.link(src, dst)  # create-only: never replaces a file
        os.unlink(src)


def keep_aside(db_path: str) -> list[str]:
    """Move *db_path* and its ``-wal``, ``-shm`` and ``-journal`` files to ``<name>.not-a-database-<UTC>``; the new paths."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base, n = f"{db_path}.{KEPT_NAME}-{stamp}", 1
    while any(os.path.lexists(base + s) for s in ("", "-wal", "-shm", "-journal")):
        base, n = f"{db_path}.{KEPT_NAME}-{stamp}.{n}", n + 1
    kept = []
    for suffix in ("", "-wal", "-shm", "-journal"):
        if os.path.lexists(db_path + suffix):
            _move_no_replace(db_path + suffix, base + suffix)
            kept.append(base + suffix)
    return kept


def rebuild(workspace: str, db_path: str, health: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    """Rebuild the cache with the index builder from a store that answered with *health*; return (ok, the action entry)."""
    from .sqlite_index import _get_conn_manager, build_index
    from .storage.refusal import StoreRefused

    if health is not None and not health.get("ok"):
        return False, {"skipped": REBUILD_SKIPPED, "error": health.get("error")}
    kept: dict[str, Any] = {}
    try:
        with _get_conn_manager(workspace).write_lock:  # no build of this process runs over the check and the move
            if is_not_a_database(db_path):
                kept = {"kept_aside": keep_aside(db_path), "not_a_database": db_path}
        before = None if kept else _root_ids(db_path)
        with without_schema_step():
            summary = build_index(workspace, incremental=False)
        after = _root_ids(db_path)
    except StoreRefused:
        raise
    except Exception as exc:  # loud: the caller exits non-zero with this entry
        return False, {"error_class": type(exc).__name__, "error": redact_dsn(str(exc), workspace), **kept}
    return True, {
        "written": summary.get("blocks_indexed", 0),
        "errors": 0,
        "removed": None if before is None else len(before - after),
        **({"removed_note": REMOVED_UNKNOWN} if before is None else {}),
        "blocks_admitted": summary.get("blocks_admitted", 0),
        "source": summary.get("source", ""),
        **kept,
    }


def failed_checks(report: dict[str, Any], *, rebuild_failed: bool = False) -> list[str]:
    """The checks of *report* that failed, by the name of the report field that tells more. Empty for a healthy workspace.

    ``vocabularies`` is absent while that feature is off, and then it cannot
    fail. A declaration that does not parse counts: the write path skips it, so
    nothing else says that its field is no longer enforced.
    """
    checks = {
        "rebuild_cache": rebuild_failed,
        "in_sync": not report.get("in_sync", False),
        "fts_index_empty": report.get("fts_index_empty", False),
        "cache_rows_without_index_meta": report.get("cache_rows_without_index_meta", 0) > 0,
        "vocabularies": not report.get("vocabularies", {}).get("ok", True),
    }
    return [name for name, failed in checks.items() if failed]
