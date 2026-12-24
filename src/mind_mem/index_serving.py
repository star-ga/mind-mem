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
from collections.abc import Iterable, Iterator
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


def backend_in_query(workspace: str) -> str:
    """The block store backend of *workspace*: the bound configuration's, else the file's, read once per indexed query."""
    import os

    from .index_row_source import _query_sources
    from .request_context import context_config_for
    from .storage import _backend_name

    shared = _query_sources.get()
    known = shared.setdefault(os.path.realpath(workspace), {}) if shared is not None else {}
    if known.get(("backend",)) is not None:
        return str(known[("backend",)]["name"])  # type: ignore[index]
    bound = context_config_for(workspace)
    name = _backend_name(workspace, dict(bound) if bound is not None else None)
    known[("backend",)] = {"name": name}
    return name


def markdown_in_query(workspace: str) -> bool:
    """True when the blocks of record of *workspace* live on the Markdown corpus (:func:`backend_in_query`)."""
    from .storage import _MARKDOWN_BACKENDS

    return backend_in_query(workspace) in _MARKDOWN_BACKENDS


def serve_reason(workspace: str, markdown: bool | None = None) -> str | None:
    """Why the index must not serve a query of *workspace* now, or None when it may.

    *markdown* is the caller's own reading of the backend, so one query reads
    the configuration once; None reads it here.
    """
    from . import sqlite_index

    stale = sqlite_index.is_stale(workspace)
    if stale:
        _log.info("index_stale", hint="Run 'reindex' tool to update the FTS5 index")
        metrics.inc("index_stale_queries")
    if not (sqlite_index._is_markdown_backend(workspace) if markdown is None else markdown):
        return None
    if stale:
        return "stale"
    try:
        conn = sqlite_index._get_conn_manager(workspace).get_read_connection()
        if stored_count(conn) != 0:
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


def has_skips(conn: sqlite3.Connection) -> bool:
    """True when the index holds a skipped root block or card: a contested id, which a full build decides."""
    ensure_skip_table(conn)
    return conn.execute("SELECT 1 FROM root_id_skips LIMIT 1").fetchone() is not None


def contested(conn: sqlite3.Connection) -> list[dict[str, object]]:
    """Each contested id once, with the file that holds it and the files whose block or card was skipped."""
    ensure_skip_table(conn)
    kept_of: dict[str, str] = {}
    skipped: dict[str, list[str]] = {}
    for file_path, bid, kept in conn.execute("SELECT file_path, block_id, kept_file FROM root_id_skips ORDER BY block_id, file_path"):
        kept_of.setdefault(str(bid), str(kept))
        skipped.setdefault(str(bid), []).append(str(file_path))
    return [{"id": bid, "kept_file": kept_of[bid], "skipped_files": files} for bid, files in skipped.items()]


def clear_skips(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM root_id_skips")


_known_skips: ContextVar[frozenset[tuple[str, str]]] = ContextVar("mind_mem_index_known_skips", default=frozenset())


@contextmanager
def known_skips(conn: sqlite3.Connection) -> Iterator[None]:
    """For one build: a skip that the index already held is recorded again without a second warning."""
    ensure_skip_table(conn)
    token = _known_skips.set(frozenset((str(r[0]), str(r[1])) for r in conn.execute("SELECT file_path, block_id FROM root_id_skips")))
    try:
        yield
    finally:
        _known_skips.reset(token)


def _skip(conn: sqlite3.Connection, rel_path: str, bid: str, kept_file: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO root_id_skips (file_path, block_id, kept_file) VALUES (?, ?, ?)",
        (rel_path, bid, kept_file),
    )
    if (rel_path, bid) not in _known_skips.get():
        _log.warning("index_duplicate_root_id", file=rel_path, block_id=bid, kept_file=kept_file)


def claimed_elsewhere(conn: sqlite3.Connection, bid: str, rel_path: str) -> bool:
    """True, and the skip recorded and logged, when ``blocks`` holds *bid* for another block.

    Another block is a root block of another file, or a fact card of any file:
    a root block whose id is a card id would replace that card's row.
    """
    row = conn.execute("SELECT file, parent_id FROM blocks WHERE id = ?", (bid,)).fetchone()
    if row is None or (row[0] == rel_path and not row[1]):
        return False
    _skip(conn, rel_path, bid, row[0])
    return True


def free_cards(conn: sqlite3.Connection, cards: Iterable[tuple[str, Any, Any]], rel_path: str) -> Iterator[tuple[str, Any, Any]]:
    """The fact cards of a block of *rel_path* whose id no root block holds; a held id is skipped as a duplicate."""
    for card in cards:
        row = conn.execute("SELECT file FROM blocks WHERE id = ? AND parent_id = ''", (card[0],)).fetchone()
        if row is None:
            yield card
        else:
            _skip(conn, rel_path, card[0], row[0])


def files_to_retry(conn: sqlite3.Connection) -> list[str]:
    """Root files with a skipped block or card whose id no block holds now: one held by a block of the same file is not retried."""
    rows = conn.execute(
        """SELECT DISTINCT s.file_path FROM root_id_skips s
           WHERE NOT EXISTS (SELECT 1 FROM blocks b WHERE b.id = s.block_id)
           ORDER BY s.file_path"""
    ).fetchall()
    return [r[0] for r in rows]


def record_count(conn: sqlite3.Connection) -> int:
    """Store the number of skipped root blocks in ``meta`` and return it."""
    count = int(conn.execute("SELECT COUNT(*) FROM root_id_skips").fetchone()[0])
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (DUPLICATE_KEY, str(count)))
    return count


def stored_count(conn: sqlite3.Connection) -> int:
    """The count the last build stored; 0 for an index built before the guard, -1 for a value that is not a count."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (DUPLICATE_KEY,)).fetchone()
    try:
        count = int(row[0]) if row is not None else 0
    except (TypeError, ValueError):
        return -1
    return count if count >= 0 else -1


def status_counts(conn: sqlite3.Connection, workspace: str) -> dict[str, int]:
    """The counts ``index_status`` reports: those of the full-text index, then those of the vector index."""
    from . import vector_row_source
    from .index_row_source import withheld_count

    counts = {DUPLICATE_KEY: stored_count(conn), "rows_withheld_source_mismatch": withheld_count(workspace)}
    counts["vector_duplicate_ids"] = vector_row_source.stored_duplicates(workspace)
    counts["vector_rows_withheld_source_mismatch"] = vector_row_source.withheld_count(workspace)
    return counts


def released_withheld_rows(
    conn: sqlite3.Connection,
    workspace: str,
    fts_query: str,
    weights: str,
    limit: int,
    *,
    date_sql: str = "",
    date_params: tuple[str, ...] = (),
) -> list:
    """Hits for blocks a governance RELEASE has admitted since the last index pass.

    A release names ids in ``decisions/DECISIONS.md``; it does not touch
    the file holding the released block, and it must take effect with no
    reindex — the index anchor is attested and a release must not churn
    it. Those blocks live in ``blocks_fts_withheld``, so this is where
    they come back from.

    They are matched in their own table, which is the point: a withheld
    document must not be a document of the admitted corpus, whatever the
    release set later says, or the corpus statistics would leak it in the
    window before the release. The consequence is that a just-released
    block is scored against the withheld pool until the next index pass
    moves it across — a transient scoring difference for the released
    block alone, never a perturbation of the admitted blocks' scores.

    Costs nothing when nothing is withheld: one indexed probe of an empty
    table, and the release set (a ``stat``, cached) is resolved only if
    that probe finds something. An index built before this table existed
    raises ``OperationalError``, which is caught here rather than
    escaping into the caller's full-scan fallback — such an index still
    carries withheld blocks in ``blocks_fts``, where the release path
    worked without any help from this function.
    """
    from .derivation_closure import is_tombstoned
    from .index_row_source import fetch_current
    from .sqlite_index import _release_set

    try:
        if conn.execute("SELECT 1 FROM blocks_fts_withheld LIMIT 1").fetchone() is None:
            return []
        released = _release_set(workspace)
        if not released:
            return []
        ids = sorted(released)
        placeholders = ",".join("?" for _ in ids)
        conn.create_function("mm_is_tombstoned", 1, is_tombstoned, deterministic=True)  # the one predicate, ahead of LIMIT
        return fetch_current(
            conn,
            workspace,
            "blocks_fts_withheld",
            f"""SELECT b.*, f.rank as fts_rank, f.rowid as fts_rowid,
                       -bm25(blocks_fts_withheld, {weights}) as bm25_score
                FROM blocks_fts_withheld f
                JOIN blocks b ON b.id = f.block_id
                WHERE blocks_fts_withheld MATCH ? AND b.id IN ({placeholders}) AND NOT mm_is_tombstoned(b.status){date_sql}
                ORDER BY bm25_score DESC
                LIMIT ?""",  # nosec B608 — `weights` is floats from the static FTS5_COLUMNS; `placeholders` is `? * N` with every id bound; `date_sql` is a fixed fragment whose bounds are bound parameters
            [fts_query, *ids, *date_params],
            limit,
        )  # a release never readmits an erase's tombstone, and a tombstone never takes a place in the window
    except sqlite3.OperationalError as exc:
        _log.debug("withheld_release_probe_skipped", error=type(exc).__name__)
        return []


__all__ = [
    "DUPLICATE_KEY",
    "backend_in_query",
    "markdown_in_query",
    "released_withheld_rows",
    "scan_forced",
    "scan_leg",
    "serve_reason",
    "status_counts",
]
