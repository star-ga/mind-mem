# Copyright 2026 STARGA, Inc.
"""When the index may serve a query, and the root ids it leaves out.

Two states of the index give the WHOLE query to the scan leg, as the missing
index does. Each is read from the index state and the file state only, never
from the query or a hit, so one surface scores every file of the answer:

* the index is stale (:func:`~mind_mem.sqlite_index.is_stale`, a size and
  ``mtime_ns`` check), for example after a governed write and before a build;
* the last build left a root block out because ``blocks`` already held its id
  for another root file (``meta`` key ``duplicate_root_ids`` above 0).

The builder side of the second rule is here too. The root tables key a block
by id, so a second root file with an id that ``blocks`` holds for another file
would make a row whose claim and text disagree. The builder writes no row for
that second block in any table, records it in ``root_id_skips`` (file and id),
logs the file and the id with no text, and counts it in ``meta``. A later build
retries each recorded file once the id is free, so the block it left out is
indexed when the duplicate goes away.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .observability import get_logger, metrics

_log = get_logger("index_serving")

#: ``meta`` key that holds the number of root blocks the last build left out.
DUPLICATE_KEY = "duplicate_root_ids"

_scan_forced: ContextVar[bool] = ContextVar("mind_mem_index_scan_forced", default=False)


def scan_forced() -> bool:
    """True while :func:`scan_leg` runs: the engine then takes its scan path."""
    return _scan_forced.get()


@contextmanager
def _forced_scan() -> Iterator[None]:
    token = _scan_forced.set(True)
    try:
        yield
    finally:
        _scan_forced.reset(token)


def serve_reason(workspace: str) -> str | None:
    """Why the index must not serve a query of *workspace* now, or None when it may."""
    from . import sqlite_index

    stale = sqlite_index.is_stale(workspace)
    if stale:
        _log.info("index_stale", hint="Run 'reindex' tool to update the FTS5 index")
        metrics.inc("index_stale_queries")
    if not sqlite_index._is_markdown_backend(workspace):
        return None
    if stale:
        return "stale"
    try:
        conn = sqlite_index._get_conn_manager(workspace).get_read_connection()
        if stored_count(conn) > 0:
            return DUPLICATE_KEY
    except sqlite3.Error:
        return "stale"
    return None


def scan_leg(workspace: str, query: str, **kwargs: Any) -> list[dict]:
    """The whole query on the scan leg, as the missing-index fallback runs it.

    The scan path is forced for this call, because with ``recall.backend`` set
    to ``sqlite`` the engine would otherwise route the query back to the index.
    Validity is left to the caller of the indexed leg, which applies it once.
    """
    from .recall import recall

    metrics.inc("index_scan_served_queries")
    with _forced_scan():
        return recall(workspace, query, _skip_validity=True, **kwargs)


def ensure_skip_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS root_id_skips (file_path TEXT NOT NULL, block_id TEXT NOT NULL, "
        "kept_file TEXT NOT NULL, PRIMARY KEY (file_path, block_id))"
    )


def forget_file(conn: sqlite3.Connection, rel_path: str) -> None:
    """Drop the skips of *rel_path*; the visit that follows records them again."""
    conn.execute("DELETE FROM root_id_skips WHERE file_path = ?", (rel_path,))


def clear_skips(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM root_id_skips")


def claimed_elsewhere(conn: sqlite3.Connection, bid: str, rel_path: str) -> bool:
    """True, and the skip recorded and logged, when ``blocks`` holds *bid* for another root file."""
    row = conn.execute("SELECT file FROM blocks WHERE id = ? AND parent_id = ''", (bid,)).fetchone()
    if row is None or row[0] == rel_path:
        return False
    conn.execute(
        "INSERT OR REPLACE INTO root_id_skips (file_path, block_id, kept_file) VALUES (?, ?, ?)",
        (rel_path, bid, row[0]),
    )
    _log.warning("index_duplicate_root_id", file=rel_path, block_id=bid, kept_file=row[0])
    return True


def files_to_retry(conn: sqlite3.Connection) -> list[str]:
    """Root files with a skipped block whose id no other file holds now."""
    rows = conn.execute(
        """SELECT DISTINCT s.file_path FROM root_id_skips s
           WHERE NOT EXISTS (SELECT 1 FROM blocks b WHERE b.id = s.block_id AND b.parent_id = '' AND b.file != s.file_path)
           ORDER BY s.file_path"""
    ).fetchall()
    return [r[0] for r in rows]


def record_count(conn: sqlite3.Connection) -> int:
    """Store the number of skipped root blocks in ``meta`` and return it."""
    count = int(conn.execute("SELECT COUNT(*) FROM root_id_skips").fetchone()[0])
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (DUPLICATE_KEY, str(count)))
    return count


def stored_count(conn: sqlite3.Connection) -> int:
    """The count the last build stored; 0 for an index built before the guard."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (DUPLICATE_KEY,)).fetchone()
    try:
        return int(row[0]) if row is not None else 0
    except (TypeError, ValueError):
        return 0


def status_counts(conn: sqlite3.Connection, workspace: str) -> dict[str, int]:
    """The counts ``index_status`` reports: those of the full-text index, then those of the vector index."""
    from .index_row_source import withheld_count
    from .vector_row_source import stored_duplicates

    counts = {DUPLICATE_KEY: stored_count(conn), "rows_withheld_source_mismatch": withheld_count(workspace)}
    counts["vector_duplicate_ids"] = stored_duplicates(workspace)
    return counts


__all__ = ["DUPLICATE_KEY", "scan_forced", "scan_leg", "serve_reason", "status_counts"]
