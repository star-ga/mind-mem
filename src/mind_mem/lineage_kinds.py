"""Every explicit lineage kind of a block pair, kept apart from the one-row ``co_retrieval`` edge.

``co_retrieval`` is keyed on the pair ``(mem1_id, mem2_id)`` and holds one
``kind``: the first explicit kind written for a pair wins there, so a
``derived_from`` written after a ``cites`` on the same pair was dropped,
and corroboration then counted a derived block as an independent source.
:func:`record_kind` keeps every explicit kind in ``lineage_kinds``, keyed on
pair plus kind; :func:`kind_pairs` and :func:`kind_neighbours` read a kind
from both tables, so no kind written by ``add_block_edge`` is lost.

Readers work on a read-only connection and on a store that predates the
table (then only ``co_retrieval`` is read). Stdlib only.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import sqlite3

__all__ = ["KINDS_TABLE", "ensure_kinds_table", "kind_neighbours", "kind_pairs", "prune_co_retrieval", "record_kind"]

#: The table of every explicit ``(mem1_id, mem2_id, kind)`` lineage edge.
KINDS_TABLE = "lineage_kinds"
# Every statement is a fixed literal (no SQL is built from a value); a test pins that each names KINDS_TABLE.
_CREATE = (
    "CREATE TABLE IF NOT EXISTS lineage_kinds ("
    "mem1_id TEXT NOT NULL, mem2_id TEXT NOT NULL, kind TEXT NOT NULL, PRIMARY KEY (mem1_id, mem2_id, kind))"
)
_INDEX = "CREATE INDEX IF NOT EXISTS idx_lineage_kinds_dst ON lineage_kinds (mem2_id, kind)"
_SEED = (
    "INSERT OR IGNORE INTO lineage_kinds (mem1_id, mem2_id, kind) "
    "SELECT mem1_id, mem2_id, kind FROM co_retrieval WHERE kind != 'cooccurrence'"
)
_INSERT = "INSERT OR IGNORE INTO lineage_kinds (mem1_id, mem2_id, kind) VALUES (?, ?, ?)"
_PAIRS = "SELECT mem1_id, mem2_id FROM lineage_kinds WHERE kind = ?"
#: The neighbour query of each table a reader may name: a fixed allow-list, not a template.
_NEIGHBOURS = {
    "co_retrieval": (
        "SELECT mem2_id FROM co_retrieval WHERE mem1_id = ? AND kind = ? "
        "UNION ALL SELECT mem1_id FROM co_retrieval WHERE mem2_id = ? AND kind = ?"
    ),
    KINDS_TABLE: (
        "SELECT mem2_id FROM lineage_kinds WHERE mem1_id = ? AND kind = ? "
        "UNION ALL SELECT mem1_id FROM lineage_kinds WHERE mem2_id = ? AND kind = ?"
    ),
}
#: The retention prune of ``co_retrieval``: with a ``kind`` column only co-occurrence rows go (typed edges stay).
_PRUNE = "DELETE FROM co_retrieval WHERE updated_at < datetime('now', '-30 days')"
_PRUNE_UNTYPED = "DELETE FROM co_retrieval WHERE updated_at < datetime('now', '-30 days') AND kind = 'cooccurrence'"


def _has_table(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (KINDS_TABLE,)).fetchone() is not None


def ensure_kinds_table(conn: sqlite3.Connection) -> None:
    """Create ``lineage_kinds`` once, seeded with the explicit kind each ``co_retrieval`` row holds."""
    if _has_table(conn):
        return
    conn.execute(_CREATE)
    conn.execute(_INDEX)
    conn.execute(_SEED)  # a kind dropped before this table existed is gone; the kind a row still holds is kept


def record_kind(conn: sqlite3.Connection, src: str, dst: str, kind: str) -> None:
    """Keep the explicit *kind* of ``src -> dst`` (idempotent). The caller holds the write and commits."""
    conn.execute(_INSERT, (src, dst, kind))


def kind_pairs(conn: sqlite3.Connection, kind: str) -> list[tuple[str, str]]:
    """Every ``(mem1_id, mem2_id)`` with *kind*, from ``co_retrieval`` and ``lineage_kinds``, sorted."""
    rows = conn.execute("SELECT mem1_id, mem2_id FROM co_retrieval WHERE kind = ?", (kind,)).fetchall()
    if _has_table(conn):
        rows += conn.execute(_PAIRS, (kind,)).fetchall()
    return sorted({(str(src), str(dst)) for src, dst in rows})


def kind_neighbours(conn: sqlite3.Connection, block_id: str, kind: str) -> list[tuple[str, str]]:
    """``(neighbour, kind)`` for each *kind* edge at *block_id*, either direction, from both tables."""
    tables = ["co_retrieval", KINDS_TABLE] if _has_table(conn) else ["co_retrieval"]
    seen: dict[str, None] = {}
    for table in tables:
        for (other,) in conn.execute(_NEIGHBOURS[table], (block_id, kind, block_id, kind)).fetchall():
            seen.setdefault(str(other), None)
    return [(other, kind) for other in seen]


def prune_co_retrieval(conn: sqlite3.Connection) -> None:
    """Remove the ``co_retrieval`` rows past their retention; a typed edge stays. The caller holds the write and commits."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(co_retrieval)")}
    conn.execute(_PRUNE_UNTYPED if "kind" in columns else _PRUNE)
