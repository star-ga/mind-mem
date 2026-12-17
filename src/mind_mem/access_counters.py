# Copyright 2026 STARGA, Inc.
"""Served and credited counters beside ``access_count`` (RA.1 counters).

``access_count`` counts every block recall *returned*, and it keeps doing so
unchanged. This module adds two stored counters next to it, behind the
default-off ``access_counters.enabled`` flag in ``mind-mem.json``:

* ``returned_count`` increments beside ``access_count`` each time recall
  returns the block. At first enablement it starts at the block's current
  ``access_count``, because that is what ``access_count`` counted.
* ``used_count`` increments only when ``report_outcome`` records a
  ``success`` through the run-bound join: the report named an explicit
  ``run_id`` that the served-set ledger validated. Each (outcome, block) pair
  counts once, so an idempotent replay does not count twice.

The counters write state and nothing reads them to rank, tier, score truth,
forget or consolidate. ``tests/test_access_counters.py`` holds a source rail
for that, with planted readers that turn it red. A change that lets credit
move a ranking or a tier is a design change, not an edit here.

With the flag off, nothing here alters a table, writes a row or logs a line.
A write failure with the flag on is absorbed inside a savepoint, so it can
never undo the access that ``record_access`` counted in the same transaction.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .observability import get_logger

__all__ = ["CONFIG_SECTION", "bump_returned", "counters_enabled", "read_counters", "record_used"]

#: ``mind-mem.json`` section. Only ``{"access_counters": {"enabled": true}}``
#: turns the counters on; a missing, malformed or non-boolean value is off.
CONFIG_SECTION = "access_counters"
_COLUMNS = ("returned_count", "used_count")
_CREDITS_TABLE = "access_counter_credits"
_CONFIG = "mind-mem.json"

_log = get_logger("access_counters")
_cache_lock = threading.Lock()
_flag_cache: dict[str, tuple[tuple[int, int], bool]] = {}


def counters_enabled(workspace: str) -> bool:
    """True only when ``access_counters.enabled`` is the literal ``true``.

    The answer is cached on the config file's (mtime, size), so the recall
    path re-reads the file only when it changed. Every failure is ``False``
    and silent: the OFF path logs nothing.
    """
    path = os.path.join(str(workspace), _CONFIG)
    try:
        st = os.stat(path)
    except OSError:
        return False
    key = (st.st_mtime_ns, st.st_size)
    with _cache_lock:
        cached = _flag_cache.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    try:
        with open(path, encoding="utf-8") as fh:
            config = json.load(fh)
    except (OSError, ValueError, RecursionError):
        config = None
    section = config.get(CONFIG_SECTION) if isinstance(config, dict) else None
    enabled = isinstance(section, dict) and section.get("enabled") is True
    with _cache_lock:
        _flag_cache[path] = (key, enabled)
    return enabled


def _workspace_of(db_path: str) -> str | None:
    """The workspace whose canonical store is *db_path*, else ``None``.

    The counters follow the workspace flag, so a store outside the canonical
    location (a test DB, a scratch file) has no flag and stays off.
    """
    from .block_metadata import block_meta_db_path

    store_dir = os.path.dirname(os.path.abspath(db_path))
    workspace = os.path.dirname(store_dir)
    if os.path.abspath(block_meta_db_path(workspace)) != os.path.abspath(db_path):
        return None
    return workspace


def _ensure_columns(conn: sqlite3.Connection) -> bool:
    """Add the counter columns once. The first add copies ``access_count``.

    Returns ``True`` when that copy happened, so the caller does not count the
    access that the copy already holds a second time.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(block_meta)").fetchall()}
    seeded = "returned_count" not in cols
    if seeded:
        conn.execute("ALTER TABLE block_meta ADD COLUMN returned_count INTEGER DEFAULT 0")
        conn.execute("UPDATE block_meta SET returned_count = COALESCE(access_count, 0)")
    if "used_count" not in cols:
        conn.execute("ALTER TABLE block_meta ADD COLUMN used_count INTEGER DEFAULT 0")
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_CREDITS_TABLE} "  # nosec B608 — constant table name
        "(outcome_id TEXT NOT NULL, block_id TEXT NOT NULL, PRIMARY KEY (outcome_id, block_id))"
    )
    return seeded


def _bump(conn: sqlite3.Connection, block_ids: Sequence[str]) -> None:
    if _ensure_columns(conn):
        return  # the seed copied access_count, which already holds this return
    for bid in block_ids:
        conn.execute("UPDATE block_meta SET returned_count = COALESCE(returned_count, 0) + 1 WHERE id = ?", (bid,))


def bump_returned(conn: sqlite3.Connection, db_path: str, block_ids: Sequence[str]) -> None:
    """Count one return for each block, inside the caller's transaction.

    Called by ``BlockMetadataManager.record_access`` after it counted
    ``access_count``. With the flag off this returns before touching *conn*.
    With it on, the update runs in a savepoint: on any SQLite error the
    savepoint rolls back alone and the access stays counted.
    """
    workspace = _workspace_of(db_path) if block_ids else None
    if workspace is None or not counters_enabled(workspace):
        return
    conn.execute("SAVEPOINT mm_access_counters")
    try:
        _bump(conn, block_ids)
    except sqlite3.Error as exc:
        conn.execute("ROLLBACK TO SAVEPOINT mm_access_counters")
        _log.warning("access_counter_returned_failed", blocks=len(block_ids), error=str(exc))
    finally:
        conn.execute("RELEASE SAVEPOINT mm_access_counters")


def _credit(conn: sqlite3.Connection, outcome_id: str, block_ids: Iterable[str]) -> int:
    _ensure_columns(conn)
    credited = 0
    for bid in block_ids:
        if conn.execute("SELECT 1 FROM block_meta WHERE id = ?", (bid,)).fetchone() is None:
            continue  # no telemetry row: never create one from a credit
        cur = conn.execute(
            f"INSERT OR IGNORE INTO {_CREDITS_TABLE} (outcome_id, block_id) VALUES (?, ?)",  # nosec B608 — constant table name
            (outcome_id, bid),
        )
        if cur.rowcount == 1:
            conn.execute("UPDATE block_meta SET used_count = COALESCE(used_count, 0) + 1 WHERE id = ?", (bid,))
            credited += 1
    return credited


def record_used(workspace: str, result: Mapping[str, Any]) -> int:
    """Count a run-bound ``success`` report once per (outcome, block).

    *result* is the envelope ``report_outcome`` returned. Anything but a
    ``success`` with a validated ``run_id`` counts nothing. Returns how many
    blocks were credited. Never raises: a failure is logged with the flag on
    and the outcome itself is already recorded.
    """
    if not counters_enabled(workspace):
        return 0
    if result.get("outcome") != "success" or not result.get("run_id") or not result.get("outcome_id"):
        return 0
    block_ids = [str(b) for b in result.get("block_ids") or () if b]
    if not block_ids:
        return 0
    from .block_metadata import block_meta_db_path

    db_path = block_meta_db_path(workspace)
    if not os.path.isfile(db_path):
        return 0
    try:
        conn = sqlite3.connect(db_path, timeout=10)
        try:
            with conn:
                return _credit(conn, str(result["outcome_id"]), block_ids)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        _log.warning("access_counter_used_failed", blocks=len(block_ids), error=str(exc))
        return 0


def read_counters(workspace: str, block_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
    """``{block_id: (returned_count, used_count)}`` for blocks that have them.

    An operator read. Empty when the counters were never enabled or the store
    is absent. Read-only: it never adds a column.
    """
    from .block_metadata import block_meta_db_path

    db_path = block_meta_db_path(workspace)
    if not block_ids or not os.path.isfile(db_path):
        return {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(block_meta)").fetchall()}
            if not set(_COLUMNS) <= cols:
                return {}
            out: dict[str, tuple[int, int]] = {}
            for bid in block_ids:
                row = conn.execute("SELECT returned_count, used_count FROM block_meta WHERE id = ?", (bid,)).fetchone()
                if row is not None:
                    out[bid] = (int(row[0] or 0), int(row[1] or 0))
            return out
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
