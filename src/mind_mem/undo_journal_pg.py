# Copyright 2026 STARGA, Inc.
"""The Postgres half of the apply undo journal: one ``apply_undo`` row per record, written in the write's own transaction.

Up to 5.0.3 the before-image of a row came from
``keep_before_image``, which inserted into ``snapshot_blocks`` with ``ON
CONFLICT DO NOTHING``. ``PostgresBlockStore.snapshot`` had already copied
every row of the files the apply touches into that table, so for such a row
the before-image was the snapshot-time copy, and a door write between the
snapshot and the apply's first write of the row was lost by the undo (B33).

Here the before-image is read from the live row, locked ``FOR UPDATE``, at
the apply's FIRST write of it, and kept in ``{schema}.apply_undo`` (first
write ``ON CONFLICT DO NOTHING``; later writes update ``wrote_digest``,
``wrote_xmin`` and set ``foreign_between`` when the row's ``xmin`` is not
the one the apply's previous write left). The write id is the row's
``xmin``, stamped by every writer. ``snapshot_blocks`` stays for ``snapshot``,
``diff`` and the explicit ``store.restore``; it is no longer an undo source.
"""

from __future__ import annotations

import json
from typing import Any

from .undo_journal import Record

#: ``(what it creates, statement)``, run by the schema step of ``PostgresBlockStore`` when the object is missing.
DDL_STEPS = (
    (
        "apply_undo",
        "CREATE TABLE IF NOT EXISTS {s}.apply_undo ("
        " snap_id TEXT NOT NULL, block_id TEXT NOT NULL, existed BOOLEAN NOT NULL,"
        " content TEXT, metadata JSONB, file_path TEXT, before_created TIMESTAMPTZ, before_updated TIMESTAMPTZ,"
        " before_xmin TEXT NOT NULL DEFAULT '',"
        " wrote_digest TEXT NOT NULL DEFAULT '', wrote_xmin TEXT NOT NULL DEFAULT '',"
        " foreign_between BOOLEAN NOT NULL DEFAULT FALSE, PRIMARY KEY (snap_id, block_id))",
    ),
    ("snapshots.apply_status", "ALTER TABLE {s}.snapshots ADD COLUMN IF NOT EXISTS apply_status TEXT"),
)


def ensure(conn: Any, schema: str, have: frozenset[str] = frozenset()) -> None:
    """Create the ``apply_undo`` table and the ``snapshots.apply_status`` column, each only when *have* lacks it."""
    from .block_store_postgres import _sql

    for name, statement in DDL_STEPS:
        if name not in have:
            conn.execute(_sql(schema, statement))


def _snap_id() -> str | None:
    from .undo_journal import _state, in_op_span

    state = _state()
    return str(state["snap_id"]) if in_op_span() and state is not None and state.get("snap_id") else None


def row_digest(row: dict[str, Any] | None) -> str:
    """The content digest of a ``blocks`` row (``""`` for an absent row)."""
    from .block_cas import record_digest
    from .block_store_postgres import _row_to_block

    if row is None:
        return ""
    return record_digest(_row_to_block({k: v for k, v in row.items() if k != "row_xmin"}))


def capture_before(conn: Any, schema: str, block_id: str, row: dict[str, Any] | None) -> None:
    """In the write's transaction, on the row locked by ``block_cas.lock_row``: keep the before-image at the apply's first write."""
    from .block_store_postgres import _sql

    snap_id = _snap_id()
    if snap_id is None:
        return
    xmin = str((row or {}).get("row_xmin") or "")
    meta = (row or {}).get("metadata")
    inserted = conn.execute(
        _sql(
            schema,
            "INSERT INTO {s}.apply_undo (snap_id, block_id, existed, content, metadata, file_path, before_created, before_updated,"
            " before_xmin) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)"
            " ON CONFLICT (snap_id, block_id) DO NOTHING RETURNING block_id",
        ),
        (
            snap_id,
            block_id,
            row is not None,
            (row or {}).get("content"),
            json.dumps(meta) if meta is not None else None,
            (row or {}).get("file_path"),
            (row or {}).get("created_at"),  # the undo puts the times back too, so a correct undo leaves no rewrite trace
            (row or {}).get("updated_at"),
            xmin,
        ),
    ).fetchone()
    if inserted is None:  # a later write of this apply: did another writer write the row since the apply's previous write?
        conn.execute(
            _sql(
                schema,
                "UPDATE {s}.apply_undo SET foreign_between = TRUE"
                " WHERE snap_id = %s AND block_id = %s AND (wrote_xmin <> %s OR wrote_digest <> %s)",
            ),
            (snap_id, block_id, xmin, row_digest(row)),
        )


def capture_after(conn: Any, schema: str, block_id: str) -> None:
    """In the write's transaction, after the upsert or delete: note the row as the apply left it (digest and ``xmin``)."""
    from .block_cas import lock_row
    from .block_store_postgres import _sql

    snap_id = _snap_id()
    if snap_id is None:
        return
    row = lock_row(conn, schema, block_id)
    conn.execute(
        _sql(schema, "UPDATE {s}.apply_undo SET wrote_digest = %s, wrote_xmin = %s WHERE snap_id = %s AND block_id = %s"),
        (row_digest(row), str((row or {}).get("row_xmin") or ""), snap_id, block_id),
    )


def rows(conn: Any, schema: str, snap_id: str) -> dict[str, Record]:
    """The journal rows of the apply *snap_id*, as undo records (``before`` is the row dict, or ``None``)."""
    from .block_store_postgres import _sql

    sql = (
        "SELECT block_id, existed, content, metadata, file_path, before_xmin, wrote_digest, wrote_xmin, foreign_between,"
        " before_created, before_updated"
        " FROM {s}.apply_undo WHERE snap_id = %s"
    )
    out: dict[str, Record] = {}
    for r in conn.execute(_sql(schema, sql), (snap_id,)).fetchall():
        before = {"content": r[2], "metadata": r[3], "file_path": r[4], "created_at": r[9], "updated_at": r[10]} if r[1] else None
        out[str(r[0])] = Record("", str(r[0]), before, str(r[5] or ""), str(r[6] or ""), str(r[7] or ""), bool(r[8]))
    return out


def set_status(target: Any, snap_id: str, status: str) -> None:
    """Record the apply's journal status on its ``snapshots`` row (seen by every folder on the schema)."""
    from .block_store_postgres import _sql

    with target._get_pool().connection() as conn, conn.transaction():
        conn.execute(_sql(target._schema, "UPDATE {s}.snapshots SET apply_status = %s WHERE snap_id = %s"), (status, snap_id))
