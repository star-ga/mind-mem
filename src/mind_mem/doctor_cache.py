# Copyright 2026 STARGA, Inc.
"""The recall-cache part of ``mm doctor`` on a block-store workspace.

On a workspace whose blocks of record live in a block store (PostgreSQL),
the SQLite recall index is a cache derived from the store. Three checks and
one repair live here:

* :func:`store_parity` compares the ids the index builder writes (the blocks
  :func:`~mind_mem.storage.iter_active_blocks` admits) with the root rows of
  the cache. Fact rows are children of a root row and are not compared. The
  store rows that admission withholds are counted, never named.
* :func:`rows_without_index_meta` counts root rows with no ``index_meta`` row.
  The index builder writes one for each root row it writes, so such a row
  comes from another writer (an earlier ``--rebuild-cache`` copied store rows
  without the admission step) and can hold a withheld block.
* :func:`rebuild` runs the index builder (``build_index``, the door reindex
  uses). It is a full rebuild: a cache row with no admitted store row goes,
  as at each reindex of a store workspace. When the build raises, the builder
  rolls its transaction back, the cache keeps the rows it held, and the
  report gives the error class and text with any connection string removed.

This module writes no index table itself.
"""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any

REBUILD_ADVICE = "run `mm doctor --rebuild-cache` to rebuild the recall cache from the block store"
_URL_DSN = re.compile(r"\bpostgres(?:ql)?://\S+", re.IGNORECASE)


def is_store_workspace(workspace: str) -> bool:
    """True when ``build_index`` rebuilds this workspace from its block store."""
    from .sqlite_index import _is_markdown_backend

    return not _is_markdown_backend(workspace)


def _configured_dsns(workspace: str) -> list[str]:
    from .storage import _block_store_section, _load_workspace_config

    section, _err = _block_store_section(_load_workspace_config(workspace, quiet=True))
    replicas = section.get("replicas")
    values = [section.get("dsn"), *(replicas if isinstance(replicas, list) else [])]
    return [v for v in values if isinstance(v, str) and v.strip()]


def redact(text: str, workspace: str) -> str:
    """*text* with each configured DSN and each ``postgres://`` URL replaced."""
    for dsn in _configured_dsns(workspace):
        text = text.replace(dsn, "<dsn>")
    return _URL_DSN.sub("<dsn>", text)


def _root_ids(db_path: str) -> set[str]:
    if not os.path.exists(db_path):
        return set()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT id FROM blocks WHERE parent_id = ''")}
    finally:
        conn.close()


def rows_without_index_meta(db_path: str) -> int:
    """Root rows of ``blocks`` that have no ``index_meta`` row (0 with no cache)."""
    if not os.path.exists(db_path):
        return 0
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        got = conn.execute(
            "SELECT count(*) FROM blocks b WHERE b.parent_id = '' AND NOT EXISTS (SELECT 1 FROM index_meta m WHERE m.block_id = b.id)"
        ).fetchone()
    finally:
        conn.close()
    return int(got[0]) if got else 0


def store_parity(workspace: str, db_path: str) -> dict[str, Any]:
    """The parity fields of the doctor report for a block-store workspace."""
    from .storage import iter_active_blocks, iter_blocks

    report: dict[str, Any] = {}
    try:
        expected = {b["_id"] for b in iter_active_blocks(workspace) if b.get("_id")}
        every = {b["_id"] for b in iter_blocks(workspace, active_only=False) if b.get("_id")}
        cached = _root_ids(db_path)
        report["cache_rows_without_index_meta"] = rows_without_index_meta(db_path)
    except Exception as exc:  # the store or the cache cannot be read: say so, not in sync
        report["parity_error"] = f"{type(exc).__name__}: {redact(str(exc), workspace)}"
        report["in_sync"] = False
        return report
    report["pg_only_count"] = len(expected - cached)
    report["sqlite_only_count"] = len(cached - expected)
    report["store_withheld_count"] = len(every - expected)
    report["in_sync"] = not (expected ^ cached)
    if not report["in_sync"] or report["cache_rows_without_index_meta"]:
        report["parity_advice"] = REBUILD_ADVICE
    return report


def rebuild(workspace: str, db_path: str) -> tuple[bool, dict[str, Any]]:
    """Rebuild the cache with the index builder; return (ok, the action entry)."""
    from .sqlite_index import build_index

    try:
        before = _root_ids(db_path)
        summary = build_index(workspace, incremental=False)
        after = _root_ids(db_path)
    except Exception as exc:  # loud: the caller exits non-zero with this entry
        return False, {"error_class": type(exc).__name__, "error": redact(str(exc), workspace)}
    return True, {
        "written": summary.get("blocks_indexed", 0),
        "errors": 0,
        "removed": len(before - after),
        "blocks_admitted": summary.get("blocks_admitted", 0),
        "source": summary.get("source", ""),
    }
