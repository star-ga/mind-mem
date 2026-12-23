# Copyright 2026 STARGA, Inc.
"""One pass of an index build: clear for a full build, visit the changed files, retry a freed id.

An incremental build that finds a contested id (a root block or a fact card
left out because another block holds its id), before or after its pass, is
built again in full: the full build of the same bytes decides which block
holds the id, so the holder and the stored skips never depend on the order
of earlier edits. A contested id is an error the duplicate count reports, and
the scan leg serves while it stands.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from . import index_serving

if TYPE_CHECKING:
    from .storage.corpus_files import Reader


def clear_for_rebuild(conn: sqlite3.Connection) -> None:
    """Empty every table a full build writes."""
    from .sqlite_index import _clear_namespace_index

    # Clear the index for a full rebuild — the SAME set of tables
    # ``_build_index_from_store`` clears, which is where this list
    # comes from. Clearing only file_state/index_meta made every
    # block "new" while its old rows survived, and ``blocks_fts``
    # has no primary key to absorb the second copy: three full
    # rebuilds of a one-block corpus left blocks=1 and
    # blocks_fts=3 (measured). Duplicated documents inflate the
    # bm25 document count and the length average — the same
    # corpus-statistics distortion this module's admission split
    # exists to prevent, arriving from the other direction — and
    # they double up in the result list. Stale rows for blocks
    # since deleted from the corpus were never dropped either.
    conn.execute("DELETE FROM file_state")
    conn.execute("DELETE FROM index_meta")
    conn.execute("DELETE FROM blocks")
    conn.execute("DELETE FROM blocks_fts")
    conn.execute("DELETE FROM blocks_fts_withheld")
    conn.execute("DELETE FROM blocks_fts_facts")
    conn.execute("DELETE FROM blocks_fts_facts_withheld")
    conn.execute("DELETE FROM xref_edges")
    index_serving.clear_skips(conn)
    _clear_namespace_index(conn)


def set_line(conn: sqlite3.Connection, bid: str, rel_path: str, line: object) -> None:
    """The stored line of an unchanged block, in its column and its ``json_blob``, as a full build writes it."""
    sql = "UPDATE blocks SET line = ?, json_blob = json_set(json_blob, '$._line', ?) WHERE id = ? AND file = ? AND line IS NOT ?"
    conn.execute(sql, (line, line, bid, rel_path, line))


def visit_files(
    conn: sqlite3.Connection,
    workspace: str,
    changed: list,
    all_block_ids: set,
    force: bool,
    releases: frozenset[str],
    *,
    read: Reader | None = None,
) -> tuple[int, int, int, int, int]:
    """Index each of *changed* with *read*, then retry the files whose skipped id is free; return the five block totals."""
    from .sqlite_index import _index_file, _index_namespace_file, _log, _namespace_of

    total_blocks = 0
    total_new = 0
    total_modified = 0
    total_deleted = 0
    total_unchanged = 0
    for label, rel_path in changed:
        if _namespace_of(rel_path) is not None:
            counts = _index_namespace_file(conn, workspace, rel_path, releases, read=read)
        else:
            counts = _index_file(conn, workspace, label, rel_path, all_block_ids, force=force, releases=releases, read=read)
        total_blocks += counts["total"]
        total_new += counts["new"]
        total_modified += counts["modified"]
        total_deleted += counts["deleted"]
        total_unchanged += counts["unchanged"]
        # Chunked commit: commit after each file to reduce lock hold time
        conn.commit()
        _log.info(
            "indexed_file",
            file=rel_path,
            new=counts["new"],
            modified=counts["modified"],
            deleted=counts["deleted"],
            unchanged=counts["unchanged"],
        )

    # A root block or card left out for a duplicate id is indexed once the id is free (the whole file, cards included).
    for rel_path in index_serving.files_to_retry(conn):
        _index_file(conn, workspace, "", rel_path, all_block_ids, force=True, releases=releases, read=read)
    return total_blocks, total_new, total_modified, total_deleted, total_unchanged


__all__ = ["clear_for_rebuild", "visit_files"]
