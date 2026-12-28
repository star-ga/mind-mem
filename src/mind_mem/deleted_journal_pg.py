# Copyright 2026 STARGA, Inc.
"""The Postgres deletion journal keeps every deletion, also of an id deleted before.

Up to 5.0.3 ``<schema>.deleted_blocks`` had ``block_id`` as its
primary key, and ``delete_block`` wrote ``ON CONFLICT DO NOTHING``: when an
id was deleted, created again and deleted a second time, the second content
was not journaled, and nothing said so. The Markdown journal appends, so it
kept both.

The journal key is now ``(block_id, deleted_at)``, and ``deleted_at`` is the
clock time of the delete (``clock_timestamp()``), not the start time of its
transaction. One id is deleted once per transaction that finds its row, so
two journal rows of one id never share a time. :func:`migrate_deleted_journal`
moves an existing table to the new key in place: it drops the old primary
key and adds the new one, and changes no row.
"""

from __future__ import annotations

from typing import Any

#: ``schema_migrations.version`` of the journal key change (1 is the ``active`` backfill).
MIGRATION_JOURNAL_KEY = 2
MIGRATION_JOURNAL_KEY_DESC = "deleted_blocks keyed by (block_id, deleted_at): every deletion of an id is kept"

#: The journal row of one deletion; no conflict clause, so no deletion is dropped quietly.
JOURNAL_INSERT = "INSERT INTO {s}.deleted_blocks (block_id, content, deleted_at, admission_id) VALUES (%s, %s, clock_timestamp(), %s)"

#: The same row for a table with no such column: its owner did not run this release yet, and this user may not change it.
JOURNAL_INSERT_507 = "INSERT INTO {s}.deleted_blocks (block_id, content, deleted_at) VALUES (%s, %s, clock_timestamp())"
#: The object of the schema that a write can do without.
ADMISSION_COLUMN = "deleted_blocks.admission_id"


def has_admission_column(cur: Any, schema: str) -> bool:
    cur.execute(
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_schema = %s AND table_name = 'deleted_blocks' AND column_name = 'admission_id'",
        (schema,),
    )
    return cur.fetchone() is not None


def deleted_blocks_ddl(schema_ident: Any) -> Any:
    """``CREATE TABLE IF NOT EXISTS`` of the journal with its two-column key (*schema_ident* is a quoted identifier)."""
    from psycopg import sql as pgsql

    return pgsql.SQL(
        "CREATE TABLE IF NOT EXISTS {s}.deleted_blocks ("
        "    block_id    TEXT NOT NULL,"
        "    content     TEXT NOT NULL DEFAULT '',"
        "    deleted_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),"
        "    PRIMARY KEY (block_id, deleted_at)"
        ")"
    ).format(s=schema_ident)


def admission_column_ddl(schema_ident: Any) -> Any:
    """The column that names the admission of a delete by its evidence id. Rows of 5.0.7 or older have none."""
    from psycopg import sql as pgsql

    return pgsql.SQL("ALTER TABLE {s}.deleted_blocks ADD COLUMN IF NOT EXISTS admission_id TEXT").format(s=schema_ident)


def _primary_key(conn: Any, schema: str) -> tuple[str, int] | None:
    """The name and column count of the journal's primary key, or ``None``."""
    from psycopg import sql as pgsql

    row = conn.execute(
        pgsql.SQL(
            "SELECT con.conname, array_length(con.conkey, 1) FROM pg_constraint con"
            " JOIN pg_class c ON c.oid = con.conrelid JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = %s AND c.relname = 'deleted_blocks' AND con.contype = 'p'"
        ),
        (schema,),
    ).fetchone()
    return None if row is None else (str(row[0]), int(row[1]))


def migrate_deleted_journal(conn: Any, schema: str) -> bool:
    """Move a journal keyed by ``block_id`` alone to ``(block_id, deleted_at)``, once. True: this call moved it.

    Claimed through ``<schema>.schema_migrations`` in the same transaction as
    the change, so a second process waits for the first and then does nothing.
    The rows stay as they are: the old key made each ``block_id`` unique, so
    the new key holds for every row already there.
    """
    from psycopg import sql as pgsql

    claim = pgsql.SQL(
        "INSERT INTO {s}.schema_migrations (version, description) VALUES (%s, %s) ON CONFLICT (version) DO NOTHING RETURNING version"
    ).format(s=pgsql.Identifier(schema))
    with conn.transaction():
        if conn.execute(claim, (MIGRATION_JOURNAL_KEY, MIGRATION_JOURNAL_KEY_DESC)).fetchone() is None:
            return False
        key = _primary_key(conn, schema)
        if key is None or key[1] != 1:
            return False  # created with the two-column key (or keyless): nothing to move
        conn.execute(
            pgsql.SQL("ALTER TABLE {s}.deleted_blocks DROP CONSTRAINT {k}, ADD PRIMARY KEY (block_id, deleted_at)").format(
                s=pgsql.Identifier(schema), k=pgsql.Identifier(key[0])
            )
        )
    return True
